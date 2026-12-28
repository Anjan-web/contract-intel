#!/bin/sh
# Start the app: bring the database up to date, then serve.
# Hosting platforms set PORT; locally it is 8000.
set -e

if [ "${CI_SKIP_MIGRATIONS:-0}" != "1" ]; then
  echo "Applying database migrations..."
  alembic upgrade head
fi

echo "Starting the server on port ${PORT:-8000}..."
exec uvicorn contract_intel.main:app --host 0.0.0.0 --port "${PORT:-8000}" \
  --proxy-headers --forwarded-allow-ips="*"
