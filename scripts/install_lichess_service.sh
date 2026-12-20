#!/usr/bin/env bash
# Run the Lichess bot as a service, which starts at boot and restarts after a crash. Safe to
# run again. The token comes from LICHESS_BOT_TOKEN, from the last installation or a prompt, and
# is stored in ~/.config/aldarion/lichess.env, readable only by you.
set -euo pipefail
PROJECT="$(dirname "$(dirname "$(readlink -f "$0")")")"
SERVICE=aldarion-lichess
TOKEN_FILE="$HOME/.config/aldarion/lichess.env"
UNIT_DIR="$HOME/.config/systemd/user"

if ! systemctl --user is-active --quiet "$SERVICE" && pgrep -u "$(id -u)" -f "lichess-bot\.py" >/dev/null; then
    echo "The bot is already running outside the service. Stop it first with Ctrl+C."; exit 1
fi

if [[ -z "${LICHESS_BOT_TOKEN:-}" && ! -f "$TOKEN_FILE" ]]; then
    read -rsp "Lichess token (not shown): " LICHESS_BOT_TOKEN; echo
    [[ -n "$LICHESS_BOT_TOKEN" ]] || { echo "No token given"; exit 1; }
fi
if [[ -n "${LICHESS_BOT_TOKEN:-}" ]]; then
    mkdir -p "$(dirname "$TOKEN_FILE")"
    (umask 077; printf 'LICHESS_BOT_TOKEN=%s\n' "$LICHESS_BOT_TOKEN" > "$TOKEN_FILE.new")
    mv "$TOKEN_FILE.new" "$TOKEN_FILE"
fi

mkdir -p "$UNIT_DIR"
sed "s|@PROJECT@|$PROJECT|" "$PROJECT/lichess/$SERVICE.service" > "$UNIT_DIR/$SERVICE.service"
systemctl --user daemon-reload
systemctl --user enable --quiet "$SERVICE"
systemctl --user restart "$SERVICE"
if [[ "$(loginctl show-user "$(id -un)" -p Linger --value)" != yes ]]; then
    echo "To start it at boot before you log in, run once: sudo loginctl enable-linger $(id -un)"
fi
sleep 3
systemctl --user --no-pager --lines=0 status "$SERVICE"
