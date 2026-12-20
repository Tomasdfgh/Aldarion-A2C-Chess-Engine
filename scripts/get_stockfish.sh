#!/usr/bin/env bash
# Download the official Stockfish that the progress checks play against, to engines/stockfish.
set -euo pipefail
cd "$(dirname "$0")/.."
URL=https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz
SHA256=9defc0d4e55d49c65a6d042f3e571a39fcea499ade6dbe741b53b8c65e03611f

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
curl -fL --progress-bar -o "$work/stockfish.tar.gz" "$URL"
echo "$SHA256  $work/stockfish.tar.gz" | sha256sum --check --quiet
mkdir "$work/files"
tar -xzf "$work/stockfish.tar.gz" -C "$work/files" --no-same-owner
binary=$(find "$work/files" -type f -name 'stockfish*' -perm -u+x -size +1M | head -n 1)
[ -n "$binary" ] || { echo "No Stockfish binary in the download"; exit 1; }
mkdir -p engines
install -m 755 "$binary" engines/stockfish
echo "Installed engines/stockfish"
