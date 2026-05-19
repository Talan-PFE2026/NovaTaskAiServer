"""Add idempotency_records table."""

from alembic import op
import sqlalchemy as sa

revision = "0003_idempotency_records"
down_revision = "0002_reindex_job_claimed_at"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "idempotency_records",
        sa.Column("key", sa.String(length=128), primary_key=True, nullable=False),
        sa.Column("feature", sa.String(length=64), nullable=False),
        sa.Column("response_json", sa.JSON(), nullable=False),
        sa.Column("status_code", sa.Integer(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index(
        "ix_idempotency_records_feature",
        "idempotency_records",
        ["feature"],
    )
    op.create_index(
        "ix_idempotency_records_expires_at",
        "idempotency_records",
        ["expires_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_idempotency_records_expires_at", "idempotency_records")
    op.drop_index("ix_idempotency_records_feature", "idempotency_records")
    op.drop_table("idempotency_records")
