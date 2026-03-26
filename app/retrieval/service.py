from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal

import httpx
from docx import Document as DocxDocument
from pypdf import PdfReader
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.clients.novatask.internal_client import NovaTaskInternalClient
from app.core.config import Settings
from app.core.exceptions import internal_service_request_error
from app.db.models import Document, DocumentChunk
from app.llm.base import EmbeddingOptions, EmbeddingModel
from app.schemas.contracts import SemanticSearchResultDto


@dataclass(slots=True)
class IndexDocumentInput:
    project_id: str
    entity_type: str
    entity_id: str
    title: str
    body: str
    source_updated_at: datetime | None = None
    parent_entity_id: str | None = None
    attachment_id: str | None = None
    source_url: str | None = None
    extra_metadata: dict | None = None


class TextChunker:
    def __init__(self, max_chunk_tokens: int) -> None:
        self.max_chunk_chars = max_chunk_tokens * 4
        self.overlap_chars = max(64, self.max_chunk_chars // 8)

    def chunk_text(self, text: str) -> list[str]:
        normalized = " ".join(text.split())
        if not normalized:
            return []
        chunks: list[str] = []
        start = 0
        while start < len(normalized):
            end = min(len(normalized), start + self.max_chunk_chars)
            chunks.append(normalized[start:end])
            if end >= len(normalized):
                break
            start = max(0, end - self.overlap_chars)
        return chunks


class AttachmentTextExtractor:
    def extract(self, content: bytes, mime_type: str | None, filename: str) -> str:
        mime_type = (mime_type or "").lower()
        suffix = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
        if mime_type == "application/pdf" or suffix == "pdf":
            return self._extract_pdf(content)
        if (
            mime_type
            == "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            or suffix == "docx"
        ):
            return self._extract_docx(content)
        try:
            return content.decode("utf-8")
        except UnicodeDecodeError:
            return content.decode("latin-1", errors="ignore")

    def _extract_pdf(self, content: bytes) -> str:
        from io import BytesIO

        reader = PdfReader(BytesIO(content))
        return "\n".join(page.extract_text() or "" for page in reader.pages).strip()

    def _extract_docx(self, content: bytes) -> str:
        from io import BytesIO

        document = DocxDocument(BytesIO(content))
        return "\n".join(paragraph.text for paragraph in document.paragraphs if paragraph.text).strip()


class RetrievalService:
    def __init__(
        self,
        settings: Settings,
        embedding_model: EmbeddingModel,
    ) -> None:
        self.settings = settings
        self.embedding_model = embedding_model
        self.chunker = TextChunker(settings.max_chunk_tokens)

    def index_document(
        self,
        db: Session,
        request_id: str | None,
        document_input: IndexDocumentInput,
    ) -> str:
        existing = db.execute(
            select(Document).where(
                Document.project_id == document_input.project_id,
                Document.entity_type == document_input.entity_type,
                Document.entity_id == document_input.entity_id,
            ),
        ).scalar_one_or_none()
        if existing is None:
            existing = Document(
                project_id=document_input.project_id,
                entity_type=document_input.entity_type,
                entity_id=document_input.entity_id,
                title=document_input.title,
                source_updated_at=document_input.source_updated_at,
                deleted_at=None,
            )
            db.add(existing)
            db.flush()
        else:
            existing.title = document_input.title
            existing.source_updated_at = document_input.source_updated_at
            existing.deleted_at = None
            db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == existing.id))
            db.flush()

        chunks = self.chunker.chunk_text(document_input.body)
        if not chunks:
            return existing.id
        embeddings = self.embedding_model.embed_texts(
            chunks,
            EmbeddingOptions(model=self.settings.embedding_model, request_id=request_id),
        )
        metadata = {
            "projectId": document_input.project_id,
            "entityType": document_input.entity_type,
            "entityId": document_input.entity_id,
            "parentEntityId": document_input.parent_entity_id,
            "attachmentId": document_input.attachment_id,
            "sourceUpdatedAt": document_input.source_updated_at.isoformat()
            if document_input.source_updated_at
            else None,
            "sourceUrl": document_input.source_url,
            **(document_input.extra_metadata or {}),
        }
        for index, (chunk, embedding) in enumerate(zip(chunks, embeddings, strict=True)):
            db.add(
                DocumentChunk(
                    document_id=existing.id,
                    project_id=document_input.project_id,
                    entity_type=document_input.entity_type,
                    entity_id=document_input.entity_id,
                    parent_entity_id=document_input.parent_entity_id,
                    attachment_id=document_input.attachment_id,
                    chunk_index=index,
                    content=chunk,
                    metadata_json=metadata,
                    embedding=embedding,
                ),
            )
        db.flush()
        return existing.id

    def delete_document(
        self,
        db: Session,
        project_id: str,
        entity_type: str,
        entity_id: str,
    ) -> None:
        document = db.execute(
            select(Document).where(
                Document.project_id == project_id,
                Document.entity_type == entity_type,
                Document.entity_id == entity_id,
            ),
        ).scalar_one_or_none()
        if document is None:
            return
        document.deleted_at = datetime.now(UTC)
        db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == document.id))
        db.flush()

    def search(
        self,
        db: Session,
        request_id: str | None,
        project_id: str,
        query: str,
        limit: int,
    ) -> list[SemanticSearchResultDto]:
        query_embedding = self.embedding_model.embed_texts(
            [query],
            EmbeddingOptions(model=self.settings.embedding_model, request_id=request_id),
        )[0]
        distance_expr = DocumentChunk.embedding.cosine_distance(query_embedding)
        rows = db.execute(
            select(DocumentChunk, Document, distance_expr.label("distance"))
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(DocumentChunk.project_id == project_id, Document.deleted_at.is_(None))
            .order_by(distance_expr)
            .limit(limit),
        ).all()
        results: list[SemanticSearchResultDto] = []
        for chunk, document, distance in rows:
            score = 1 - float(distance)
            results.append(
                SemanticSearchResultDto(
                    entity_type=chunk.entity_type,
                    entity_id=chunk.entity_id,
                    title=document.title,
                    snippet=chunk.content[:280],
                    score=Decimal(str(max(0.0, min(score, 1.0)))),
                    source_url=chunk.metadata_json.get("sourceUrl"),
                ),
            )
        return results

    def download_attachment_text(
        self,
        internal_client: NovaTaskInternalClient,
        request_id: str | None,
        attachment_id: str,
    ) -> tuple[str, dict]:
        attachment = internal_client.get_attachment_download_url(attachment_id, request_id)
        try:
            response = httpx.get(attachment.download_url, timeout=self.settings.internal_request_timeout_seconds)
            response.raise_for_status()
        except Exception as exc:
            raise internal_service_request_error(
                exc,
                service_name="attachment storage",
                base_url=attachment.download_url,
                timeout_seconds=self.settings.internal_request_timeout_seconds,
                operation=f"downloading attachment '{attachment_id}'",
            ) from exc
        extractor = AttachmentTextExtractor()
        text = extractor.extract(response.content, attachment.mime_type, attachment.filename)
        return text, attachment.as_dict()
