"""Add unique constraint on documents (project_id, entity_type, entity_id)."""

from alembic import op

revision = "0001_unique_documents_project_entity"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        WITH ranked AS (
            SELECT id,
                   ROW_NUMBER() OVER (
                       PARTITION BY project_id, entity_type, entity_id
                       ORDER BY source_updated_at DESC NULLS LAST, id ASC
                   ) AS rn
            FROM documents
        )
        DELETE FROM document_chunks
        WHERE document_id IN (SELECT id FROM ranked WHERE rn > 1)
        """
    )
    op.execute(
        """
        WITH ranked AS (
            SELECT id,
                   ROW_NUMBER() OVER (
                       PARTITION BY project_id, entity_type, entity_id
                       ORDER BY source_updated_at DESC NULLS LAST, id ASC
                   ) AS rn
            FROM documents
        )
        DELETE FROM documents
        WHERE id IN (SELECT id FROM ranked WHERE rn > 1)
        """
    )
    op.create_unique_constraint(
        "uq_documents_project_entity",
        "documents",
        ["project_id", "entity_type", "entity_id"],
    )
    op.execute("DROP INDEX IF EXISTS ix_documents_project_entity")


def downgrade() -> None:
    op.create_index(
        "ix_documents_project_entity",
        "documents",
        ["project_id", "entity_type", "entity_id"],
    )
    op.drop_constraint(
        "uq_documents_project_entity",
        "documents",
        type_="unique",
    )
