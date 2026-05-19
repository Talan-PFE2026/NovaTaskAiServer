"""Add claimed_at lease column to reindex_jobs."""

from alembic import op
import sqlalchemy as sa

revision = "0002_reindex_job_claimed_at"
down_revision = "0001_unique_documents_project_entity"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "reindex_jobs",
        sa.Column("claimed_at", sa.DateTime(timezone=True), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("reindex_jobs", "claimed_at")
