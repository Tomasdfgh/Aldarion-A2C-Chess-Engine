#!/usr/bin/env bash
# Play on Lichess with the settings in lichess/config.yml, until Ctrl+C.
# Needs the token of a bot account:  read -rs LICHESS_BOT_TOKEN && export LICHESS_BOT_TOKEN
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
LICHESS_BOT_DIR="${LICHESS_BOT_DIR:-../lichess-bot}"
CONDA="${CONDA_EXE:-$HOME/miniconda3/bin/conda}"      # set by conda in any shell that uses it
PYTHON="${CONDA%/bin/conda}/envs/aldarion311/bin/python"

if [[ -z "${LICHESS_BOT_TOKEN:-}" ]]; then
    echo "LICHESS_BOT_TOKEN is not set. See the Lichess section in README.md."; exit 1
fi
exec "$PYTHON" "$LICHESS_BOT_DIR/lichess-bot.py" --config lichess/config.yml \
    --disable_auto_logging --logfile logs/lichess.log "$@"
