#!/usr/bin/env bash
# DQN com o mesmo orçamento e paralelismo do PPO puro (3 mi decisões, 16 jogos, R0, 5 ações,
# 0–30 "Parar" no início). Espera a fila do tempo curto terminar.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
RUNS=results/runs
LOG=results/fila-tempo-curto.log
NOME=dqn-R0-s0-16jogos-3mi
say() { echo "[$(date '+%d/%m %H:%M')] $*" | tee -a "$LOG"; }

until grep -q "FILA CONCLUÍDA" "$LOG" 2>/dev/null; do sleep 60; done

if [ ! -f "$RUNS/$NOME/modelo.zip" ]; then
    say "início $NOME (3000000 decisões)"
    $PY -m src.remaster.run treinar --algo dqn --perfil estudo --acoes direita --reward R0 --seed 0 \
        --jogos 16 --threads 6 --target-update 2000 --buffer 100000 --noop-treino 30 \
        --steps 3000000 --checkpoint 50000 --rapido --sem-painel --nome $NOME > results/$NOME.log 2>&1
    say "fim $NOME (código $?)"
    pkill -f "[S]MB1R.x86_64"; sleep 3
fi
# Avaliação: ε = 0 (gulosa) e ε = 0,05 (protocolo da etapa 1), 100 episódios cada.
for eps in 0 0.05; do
    out=$RUNS/$NOME/aval100-final-eps$eps.csv
    [ -f "$out" ] && continue
    $PY -m src.remaster.run avaliar --model $RUNS/$NOME/modelo.zip --episodes 100 --noop-max 30 --epsilon $eps \
        --rapido --sem-painel --eval-output "$out" > "${out%.csv}.log" 2>&1
    say "$(awk -F, -v r="$NOME ε=$eps" 'NR>1{n++;b+=$3;d+=$2} END{printf "%s: %d/%d bandeiras, dist %.0f", r,b,n,d/n}' "$out")"
done
say "DQN CONCLUÍDO"
