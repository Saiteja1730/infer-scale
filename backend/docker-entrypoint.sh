#!/usr/bin/env sh
set -eu

# Apply schema migrations before the API starts. Alembic is idempotent, so
# repeated container restarts are safe.
if [ "${RUN_MIGRATIONS:-true}" = "true" ]; then
  echo "Applying database migrations..."
  alembic upgrade head
fi

exec "$@"
