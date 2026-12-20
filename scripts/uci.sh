#!/usr/bin/env bash
# Aldarion as a UCI engine, for chess programs and lichess-bot. Works from any directory.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
CONDA="${CONDA_EXE:-$HOME/miniconda3/bin/conda}"      # set by conda in any shell that uses it
PYTHON="${CONDA%/bin/conda}/envs/aldarion311/bin/python"
exec "$PYTHON" -m src.uci "$@"
