"""Alembic environment.

The app runs on an async driver; migrations run on the matching sync driver so
`alembic upgrade head` works with either SQLite or PostgreSQL.
"""

from __future__ import annotations

import os
import re
from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

from app.database.base import Base
from app.database import models  # noqa: F401 - imported for metadata

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _sync_url() -> str:
    """The async URL the app uses, rewritten for the driver alembic runs on.

    psycopg2 does not understand asyncpg's ``ssl=`` connect argument, and a hosted
    Postgres usually ships a URL with it, so the driver swap rewrites the one option
    that differs instead of failing on an invalid dsn.
    """
    url = os.environ.get("DATABASE_URL") or config.get_main_option("sqlalchemy.url")
    sync = (
        url.replace("+aiosqlite", "")
        .replace("+asyncpg", "+psycopg2")
        .replace("postgresql+psycopg://", "postgresql+psycopg2://")
    )
    if "postgresql" in sync:
        sync = re.sub(r"([?&])ssl=", r"\1sslmode=", sync)
    return sync


def run_migrations_offline() -> None:
    context.configure(
        url=_sync_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        render_as_batch=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    section = config.get_section(config.config_ini_section) or {}
    section["sqlalchemy.url"] = _sync_url()
    connectable = engine_from_config(
        section, prefix="sqlalchemy.", poolclass=pool.NullPool
    )
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            render_as_batch=True,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
