#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
args=()
if [[ -f models/ppo-remaster.zip ]]; then
    args=(--model models/ppo-remaster.zip)
fi
exec .venv/bin/python -m src.remaster.run jogar "${args[@]}" "$@"
