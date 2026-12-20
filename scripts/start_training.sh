#!/usr/bin/env bash
# Start (or resume) all three workers in a tmux session called "aldarion".
#   attach:  tmux attach -t aldarion      (Ctrl+B then 0/1/2 switches, Ctrl+B then D leaves)
#   stop:    scripts/stop_training.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${ALDARION_PYTHON:-$(command -v python)}"

if tmux has-session -t aldarion 2>/dev/null; then
    echo "Already running. Attach with: tmux attach -t aldarion"; exit 1
fi
"$PYTHON" -m src.run init
tmux new-session -d -s aldarion -n self "$PYTHON -m src.run self; exec bash"
tmux new-window -t aldarion -n opt "$PYTHON -m src.run opt; exec bash"
tmux new-window -t aldarion -n eval "$PYTHON -m src.run eval; exec bash"
echo "Started. Logs are in logs/, attach with: tmux attach -t aldarion"
