"""Phase 3: routing and scheduling provenance on inference_requests

Revision ID: a4e7c1d93b52
Revises: 9c1f4b7d2a10
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "a4e7c1d93b52"
down_revision = "9c1f4b7d2a10"
branch_labels = None
depends_on = None

COLUMNS = [
    ("complexity", sa.String(length=16)),
    ("complexity_confidence", sa.Float()),
    ("complexity_mode", sa.String(length=24)),
    ("routing_mode", sa.String(length=24)),
    ("admission_decision", sa.String(length=24)),
    ("priority", sa.String(length=16)),
    ("queue_wait_ms", sa.Float()),
    ("kv_cache_bytes", sa.Integer()),
    ("estimated_total_ms", sa.Float()),
    ("routing_decision", sa.JSON()),
]


def upgrade() -> None:
    with op.batch_alter_table("inference_requests") as batch:
        for name, column_type in COLUMNS:
            batch.add_column(sa.Column(name, column_type, nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("inference_requests") as batch:
        for name, _ in reversed(COLUMNS):
            batch.drop_column(name)
