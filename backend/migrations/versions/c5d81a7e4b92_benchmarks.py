"""Phase 4: benchmark runs and their per-concurrency measurements

Revision ID: c5d81a7e4b92
Revises: a4e7c1d93b52
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "c5d81a7e4b92"
down_revision = "a4e7c1d93b52"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "benchmark_runs",
        sa.Column("id", sa.String(length=40), primary_key=True),
        sa.Column("user_id", sa.String(length=40), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("external_id", sa.String(length=120), nullable=False),
        sa.Column("label", sa.String(length=200), nullable=False),
        sa.Column("scenario", sa.String(length=40), nullable=False),
        sa.Column("harness", sa.String(length=40), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("config", sa.JSON(), nullable=False),
        sa.Column("environment", sa.JSON(), nullable=False),
        sa.Column("summary", sa.JSON(), nullable=False),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_benchmark_runs_user_id", "benchmark_runs", ["user_id"])
    op.create_index("ix_benchmark_runs_scenario", "benchmark_runs", ["scenario"])
    op.create_index("ix_benchmark_runs_user_created", "benchmark_runs", ["user_id", "created_at"])
    op.create_index(
        "ix_benchmark_runs_user_external", "benchmark_runs", ["user_id", "external_id"], unique=True
    )

    op.create_table(
        "benchmark_measurements",
        sa.Column("id", sa.String(length=40), primary_key=True),
        sa.Column(
            "run_id",
            sa.String(length=40),
            sa.ForeignKey("benchmark_runs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("concurrency", sa.Integer(), nullable=False),
        sa.Column("phase", sa.String(length=16), nullable=False),
        sa.Column("requests", sa.Integer(), nullable=False),
        sa.Column("successes", sa.Integer(), nullable=False),
        sa.Column("errors", sa.Integer(), nullable=False),
        sa.Column("error_breakdown", sa.JSON(), nullable=False),
        sa.Column("wall_seconds", sa.Float(), nullable=False),
        sa.Column("rps", sa.Float(), nullable=True),
        sa.Column("output_tokens_total", sa.Integer(), nullable=False),
        sa.Column("tokens_per_second", sa.Float(), nullable=True),
        sa.Column("ttft_p50_ms", sa.Float(), nullable=True),
        sa.Column("ttft_p95_ms", sa.Float(), nullable=True),
        sa.Column("ttft_p99_ms", sa.Float(), nullable=True),
        sa.Column("tpot_p50_ms", sa.Float(), nullable=True),
        sa.Column("tpot_p95_ms", sa.Float(), nullable=True),
        sa.Column("tpot_p99_ms", sa.Float(), nullable=True),
        sa.Column("e2e_p50_ms", sa.Float(), nullable=True),
        sa.Column("e2e_p95_ms", sa.Float(), nullable=True),
        sa.Column("e2e_p99_ms", sa.Float(), nullable=True),
        sa.Column("queue_wait_p50_ms", sa.Float(), nullable=True),
        sa.Column("queue_wait_p95_ms", sa.Float(), nullable=True),
        sa.Column("queue_wait_p99_ms", sa.Float(), nullable=True),
        sa.Column("active_max", sa.Integer(), nullable=False),
        sa.Column("active_mean", sa.Float(), nullable=True),
        sa.Column("submitted_max", sa.Integer(), nullable=False),
        sa.Column("queue_depth_mean", sa.Float(), nullable=True),
        sa.Column("cache_hits", sa.Integer(), nullable=False),
        sa.Column("cache_misses", sa.Integer(), nullable=False),
        sa.Column("cache_bypasses", sa.Integer(), nullable=False),
        sa.Column("cache_disabled", sa.Integer(), nullable=False),
        sa.Column("hit_rate", sa.Float(), nullable=True),
        sa.Column("memory_rss_peak_mb", sa.Float(), nullable=True),
        sa.Column("memory_used_peak_mb", sa.Float(), nullable=True),
        sa.Column("skipped", sa.Boolean(), nullable=False),
        sa.Column("skip_reason", sa.String(length=400), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_benchmark_measurements_run_id", "benchmark_measurements", ["run_id"])
    op.create_index("ix_benchmark_measurements_run", "benchmark_measurements", ["run_id", "concurrency"])


def downgrade() -> None:
    op.drop_index("ix_benchmark_measurements_run", table_name="benchmark_measurements")
    op.drop_index("ix_benchmark_measurements_run_id", table_name="benchmark_measurements")
    op.drop_table("benchmark_measurements")
    op.drop_index("ix_benchmark_runs_user_external", table_name="benchmark_runs")
    op.drop_index("ix_benchmark_runs_user_created", table_name="benchmark_runs")
    op.drop_index("ix_benchmark_runs_scenario", table_name="benchmark_runs")
    op.drop_index("ix_benchmark_runs_user_id", table_name="benchmark_runs")
    op.drop_table("benchmark_runs")
