#!/usr/bin/env bash
# Roda um comando com as janelas do jogo numa tela virtual invisível: um KWin sem
# tela (--virtual) com Xwayland próprio. Nada aparece na sua área de trabalho.
#   ./oculto.sh .venv/bin/python -m src.remaster.run avaliar --model ... --rapido --sem-painel
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [[ -n "${MARIO_OCULTO_CMD:-}" ]]; then
    # Já dentro do KWin virtual: DISPLAY e WAYLAND_DISPLAY apontam para a tela invisível.
    eval "$MARIO_OCULTO_CMD"
    exit $?
fi
(( $# )) || { echo "uso: ./oculto.sh <comando> [args]" >&2; exit 2; }
MARIO_OCULTO_CMD="$(printf '%q ' "$@")"
export MARIO_OCULTO_CMD
exec kwin_wayland --virtual --xwayland --socket "mario-rl-$$" --width 1280 --height 1024 \
    --no-lockscreen --no-global-shortcuts --no-kactivities \
    --exit-with-session "$PWD/oculto.sh" 2>> logs/oculto.log
