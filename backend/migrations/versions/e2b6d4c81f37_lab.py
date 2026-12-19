"""Phase 5: laboratory experiments and their trials

Revision ID: e2b6d4c81f37
Revises: c5d81a7e4b92
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "e2b6d4c81f37"
down_revision = "c5d81a7e4b92"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "lab_experiments",
        sa.Column("id", sa.String(length=40), primary_key=True),
        sa.Column("user_id", sa.String(length=40), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("external_id", sa.String(length=160), nullable=False),
        sa.Column("experiment", sa.String(length=60), nullable=False),
        sa.Column("title", sa.String(length=200), nullable=False),
        sa.Column("question", sa.String(length=600), nullable=True),
        sa.Column("backend", sa.String(length=200), nullable=True),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("config", sa.JSON(), nullable=False),
        sa.Column("environment", sa.JSON(), nullable=False),
        sa.Column("findings", sa.JSON(), nullable=False),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_lab_experiments_user_id", "lab_experiments", ["user_id"])
    op.create_index("ix_lab_experiments_experiment", "lab_experiments", ["experiment"])
    op.create_index("ix_lab_experiments_user_created", "lab_experiments", ["user_id", "created_at"])
    op.create_index(
        "ix_lab_experiments_user_external", "lab_experiments", ["user_id", "external_id"], unique=True
    )
    op.create_table(
        "lab_trials",
        sa.Column("id", sa.String(length=40), primary_key=True),
        sa.Column(
            "experiment_id",
            sa.String(length=40),
            sa.ForeignKey("lab_experiments.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("variant", sa.String(length=80), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("status_reason", sa.String(length=1200), nullable=True),
        sa.Column("metrics", sa.JSON(), nullable=False),
        sa.Column("config", sa.JSON(), nullable=False),
        sa.Column("evidence", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_lab_trials_experiment_id", "lab_trials", ["experiment_id"])
    op.create_index("ix_lab_trials_experiment", "lab_trials", ["experiment_id", "position"])


def downgrade() -> None:
    op.drop_table("lab_trials")
    op.drop_table("lab_experiments")
