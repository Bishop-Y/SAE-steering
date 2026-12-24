#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [ ! -f .env ]; then
    (
        umask 077
        python3 - <<'SETUP_ENV'
from pathlib import Path
import secrets

config = Path(".env.example").read_text(encoding="utf-8")
config = config.replace(
    "replace-with-local-password", secrets.token_hex(24)
)
config = config.replace(
    "replace-with-at-least-32-characters", secrets.token_hex(32)
)

with Path(".env").open("x", encoding="utf-8") as file:
    file.write(config)
SETUP_ENV
    )
fi

docker compose build api
docker compose up -d
