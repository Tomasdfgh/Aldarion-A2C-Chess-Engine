#!/usr/bin/env bash
# Play on Lichess with the settings in lichess/config.yml, until Ctrl+C. To keep it running all
# the time, use scripts/install_lichess_service.sh instead, which calls this script.
# Needs the token of a bot account:  read -rs LICHESS_BOT_TOKEN && export LICHESS_BOT_TOKEN
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
LICHESS_BOT_DIR="${LICHESS_BOT_DIR:-../lichess-bot}"
CONDA="${CONDA_EXE:-$HOME/miniconda3/bin/conda}"      # set by conda in any shell that uses it
PYTHON="${CONDA%/bin/conda}/envs/aldarion311/bin/python"

if [[ -z "${LICHESS_BOT_TOKEN:-}" ]]; then
    echo "LICHESS_BOT_TOKEN is not set. See the Lichess section in README.md."; exit 1
fi
# The lock is held until the bot ends, so that it never runs twice on the same account
exec 9>logs/lichess.lock
flock -n 9 || { echo "The bot is already running"; exit 1; }
exec "$PYTHON" "$LICHESS_BOT_DIR/lichess-bot.py" --config lichess/config.yml \
    --disable_auto_logging --logfile logs/lichess.log "$@"
