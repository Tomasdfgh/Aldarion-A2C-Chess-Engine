#!/usr/bin/env bash
# Aldarion as a UCI engine, for chess programs and lichess-bot. Works from any directory.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
PYTHON="${ALDARION_PYTHON:-$HOME/miniconda3/envs/aldarion311/bin/python}"
exec "$PYTHON" -m src.uci "$@"
