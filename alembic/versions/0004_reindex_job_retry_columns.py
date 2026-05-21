"""Add attempt_count + soft_delete_done to reindex_jobs."""

from alembic import op
import sqlalchemy as sa

revision = "0004_reindex_job_retry_columns"
down_revision = "0003_idempotency_records"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "reindex_jobs",
        sa.Column(
            "attempt_count",
            sa.Integer(),
            nullable=False,
            server_default="0",
        ),
    )
    op.add_column(
        "reindex_jobs",
        sa.Column(
            "soft_delete_done",
            sa.Boolean(),
            nullable=False,
            server_default=sa.false(),
        ),
    )


def downgrade() -> None:
    op.drop_column("reindex_jobs", "soft_delete_done")
    op.drop_column("reindex_jobs", "attempt_count")
