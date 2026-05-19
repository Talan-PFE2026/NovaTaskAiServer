from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
import logging

import httpx
from docx import Document as DocxDocument
from pypdf import PdfReader
from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)


class AttachmentTooLargeError(Exception):
    """Raised when a streamed attachment exceeds the configured byte cap."""

    def __init__(self, observed_bytes: int, max_bytes: int) -> None:
        super().__init__(
            f"Attachment exceeded the configured size cap: {observed_bytes} > {max_bytes}",
        )
        self.observed_bytes = observed_bytes
        self.max_bytes = max_bytes


def _read_capped_stream(chunks: Iterable[bytes], max_bytes: int) -> bytes:
    """Accumulate chunks into bytes, aborting once max_bytes is exceeded.

    Centralizes the size guard so it can be unit-tested without a live
    httpx stream.
    """
    buffer = bytearray()
    for chunk in chunks:
        if not chunk:
            continue
        buffer.extend(chunk)
        if len(buffer) > max_bytes:
            raise AttachmentTooLargeError(len(buffer), max_bytes)
    return bytes(buffer)

from app.clients.novatask.internal_client import NovaTaskInternalClient
from app.core.config import Settings
from app.core.exceptions import internal_service_request_error
from app.db.models import Document, DocumentChunk
from app.llm.base import EmbeddingOptions, EmbeddingModel
from app.schemas.contracts import SemanticSearchResultDto


def _as_utc(dt: datetime) -> datetime:
    """Return dt as a UTC-aware datetime, treating naive datetimes as UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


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
        # Race-free upsert: INSERT ... ON CONFLICT DO NOTHING relies on the
        # uq_documents_project_entity unique constraint so concurrent indexers
        # can't both insert the same (project, entity_type, entity_id) row.
        insert_stmt = pg_insert(Document).values(
            project_id=document_input.project_id,
            entity_type=document_input.entity_type,
            entity_id=document_input.entity_id,
            title=document_input.title,
            source_updated_at=document_input.source_updated_at,
            deleted_at=None,
        ).on_conflict_do_nothing(constraint="uq_documents_project_entity")
        db.execute(insert_stmt)
        existing = db.execute(
            select(Document).where(
                Document.project_id == document_input.project_id,
                Document.entity_type == document_input.entity_type,
                Document.entity_id == document_input.entity_id,
            ),
        ).scalar_one()

        if (
            existing.source_updated_at
            and document_input.source_updated_at
            and _as_utc(existing.source_updated_at) > _as_utc(document_input.source_updated_at)
        ):
            return existing.id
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
        *,
        source_updated_at: datetime | None = None,
    ) -> None:
        document = db.execute(
            select(Document).where(
                Document.project_id == project_id,
                Document.entity_type == entity_type,
                Document.entity_id == entity_id,
            ),
        ).scalar_one_or_none()
        if document is None:
            document = Document(
                project_id=project_id,
                entity_type=entity_type,
                entity_id=entity_id,
                title=f"Deleted {entity_type} {entity_id}",
                source_updated_at=source_updated_at,
                deleted_at=datetime.now(UTC),
            )
            db.add(document)
            db.flush()
            return
        if (
            document.source_updated_at
            and source_updated_at
            and document.source_updated_at > source_updated_at
        ):
            return
        document.deleted_at = datetime.now(UTC)
        document.source_updated_at = source_updated_at or document.source_updated_at
        db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == document.id))
        db.flush()

    def delete_project_documents(self, db: Session, project_id: str) -> None:
        documents = db.execute(select(Document).where(Document.project_id == project_id)).scalars().all()
        for document in documents:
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
        entity_rank = {
            "ISSUE": 0.03,
            "COMMENT": 0.0,
            "ATTACHMENT": 0.01,
        }
        query_embedding = self.embedding_model.embed_texts(
            [query],
            EmbeddingOptions(model=self.settings.embedding_model, request_id=request_id),
        )[0]
        distance_expr = DocumentChunk.embedding.cosine_distance(query_embedding)
        rows = db.execute(
            select(DocumentChunk, Document, distance_expr.label("distance"))
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(
                DocumentChunk.project_id == project_id,
                Document.deleted_at.is_(None),
                DocumentChunk.entity_type.in_(("ISSUE", "COMMENT", "ATTACHMENT")),
            )
            .order_by(distance_expr)
            .limit(max(limit * 8, limit)),
        ).all()
        # Build a lookup of issue titles from the result set so comment chunks
        # can resolve their parent issue title without an extra query.
        issue_titles: dict[str, str] = {}
        for chunk, document, _distance in rows:
            if chunk.entity_type == "ISSUE":
                issue_titles[chunk.entity_id] = document.title

        deduped: dict[tuple[str, str], dict[str, object]] = {}
        for chunk, document, distance in rows:
            score = 1 - float(distance)
            is_comment = chunk.entity_type == "COMMENT" and chunk.parent_entity_id
            result_entity_type = "ISSUE" if is_comment else chunk.entity_type
            result_entity_id = chunk.parent_entity_id if is_comment else chunk.entity_id
            if result_entity_type not in entity_rank:
                continue
            key = (result_entity_type, result_entity_id)
            bucket = deduped.get(key)
            if bucket is None:
                if is_comment:
                    title = issue_titles.get(result_entity_id, document.title)
                else:
                    title = document.title
                bucket = {
                    "entity_type": result_entity_type,
                    "entity_id": result_entity_id,
                    "title": title,
                    "source_url": chunk.metadata_json.get("sourceUrl"),
                    "parent_entity_id": chunk.parent_entity_id,
                    "score": Decimal("0"),
                    "evidence_parts": [],
                }
                deduped[key] = bucket
            bucket["score"] = max(bucket["score"], Decimal(str(max(0.0, min(score, 1.0)))))
            evidence_prefix = "Task details"
            if chunk.entity_type == "COMMENT":
                evidence_prefix = "Comment evidence"
            elif chunk.entity_type == "ATTACHMENT":
                evidence_prefix = "Attachment evidence"
            evidence = f"{evidence_prefix}: {chunk.content[:220].strip()}"
            evidence_parts = bucket["evidence_parts"]
            if evidence not in evidence_parts:
                evidence_parts.append(evidence)
            if not bucket["source_url"] and chunk.metadata_json.get("sourceUrl"):
                bucket["source_url"] = chunk.metadata_json.get("sourceUrl")
        results = sorted(
            [
                SemanticSearchResultDto(
                    entity_type=str(item["entity_type"]),
                    entity_id=str(item["entity_id"]),
                    title=str(item["title"]),
                    snippet=" \n".join(str(part) for part in item["evidence_parts"][:2]),
                    score=Decimal(str(item["score"])),
                    source_url=str(item["source_url"]) if item["source_url"] else None,
                    parent_entity_id=str(item["parent_entity_id"]) if item["parent_entity_id"] else None,
                )
                for item in deduped.values()
            ],
            key=lambda item: float(item.score) + entity_rank.get(item.entity_type, 0.0),
            reverse=True,
        )
        return results[:limit]

    def download_attachment_text(
        self,
        internal_client: NovaTaskInternalClient,
        request_id: str | None,
        attachment_id: str,
    ) -> tuple[str, dict]:
        attachment = internal_client.get_attachment_download_url(attachment_id, request_id)
        max_bytes = self.settings.attachment_max_bytes
        timeout_seconds = self.settings.internal_request_timeout_seconds
        metadata = attachment.as_dict()

        # Cheap pre-flight: if the storage backend advertised a Content-Length
        # that already exceeds the cap, skip the download entirely.
        try:
            with httpx.stream(
                "GET",
                attachment.download_url,
                timeout=timeout_seconds,
            ) as response:
                response.raise_for_status()
                declared = response.headers.get("Content-Length")
                if declared is not None:
                    try:
                        declared_bytes = int(declared)
                    except ValueError:
                        declared_bytes = None
                    if declared_bytes is not None and declared_bytes > max_bytes:
                        logger.warning(
                            "Skipping oversized attachment attachment_id=%s declared_bytes=%s max_bytes=%s",
                            attachment_id,
                            declared_bytes,
                            max_bytes,
                        )
                        return "", {
                            **metadata,
                            "extractionSkippedReason": "attachment_exceeds_max_bytes",
                            "observedBytes": declared_bytes,
                            "maxBytes": max_bytes,
                        }
                try:
                    content = _read_capped_stream(response.iter_bytes(), max_bytes)
                except AttachmentTooLargeError as exc:
                    logger.warning(
                        "Skipping oversized attachment attachment_id=%s observed_bytes=%s max_bytes=%s",
                        attachment_id,
                        exc.observed_bytes,
                        exc.max_bytes,
                    )
                    return "", {
                        **metadata,
                        "extractionSkippedReason": "attachment_exceeds_max_bytes",
                        "observedBytes": exc.observed_bytes,
                        "maxBytes": exc.max_bytes,
                    }
        except Exception as exc:
            raise internal_service_request_error(
                exc,
                service_name="attachment storage",
                base_url=attachment.download_url,
                timeout_seconds=timeout_seconds,
                operation=f"downloading attachment '{attachment_id}'",
            ) from exc

        extractor = AttachmentTextExtractor()
        text = extractor.extract(content, attachment.mime_type, attachment.filename)
        return text, metadata
