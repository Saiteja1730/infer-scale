"""cache provenance columns on inference_requests

Revision ID: 9c1f4b7d2a10
Revises: 4376b8a8e6db
Create Date: 2026-12-20 01:20:00.000000

Phase 2 records what the cache did for every request: whether it was a hit,
which cache served it, how similar the semantic match was, which key it used,
and — when the cache was bypassed — why. Tokens the cached answer originally
cost are stored separately from the tokens this request actually spent, so a
saved token can never be counted as a generated one.
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = '9c1f4b7d2a10'
down_revision = '4376b8a8e6db'
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table('inference_requests', schema=None) as batch_op:
        batch_op.add_column(
            sa.Column('cache_hit', sa.Boolean(), nullable=False, server_default=sa.false())
        )
        batch_op.add_column(sa.Column('cache_kind', sa.String(length=16), nullable=True))
        batch_op.add_column(sa.Column('cache_similarity', sa.Float(), nullable=True))
        batch_op.add_column(sa.Column('cache_key', sa.String(length=64), nullable=True))
        batch_op.add_column(
            sa.Column('cache_bypass_reason', sa.String(length=40), nullable=True)
        )
        batch_op.add_column(
            sa.Column(
                'saved_prompt_tokens', sa.Integer(), nullable=False, server_default='0'
            )
        )
        batch_op.add_column(
            sa.Column(
                'saved_completion_tokens', sa.Integer(), nullable=False, server_default='0'
            )
        )
        batch_op.create_index(
            batch_op.f('ix_requests_cache'), ['cache_hit', 'cache_kind'], unique=False
        )


def downgrade() -> None:
    with op.batch_alter_table('inference_requests', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_requests_cache'))
        batch_op.drop_column('saved_completion_tokens')
        batch_op.drop_column('saved_prompt_tokens')
        batch_op.drop_column('cache_bypass_reason')
        batch_op.drop_column('cache_key')
        batch_op.drop_column('cache_similarity')
        batch_op.drop_column('cache_kind')
        batch_op.drop_column('cache_hit')
