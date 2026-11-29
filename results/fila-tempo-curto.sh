#!/usr/bin/env bash
# Fila do "tempo curto" (28/11/2026): ablações e sementes do PPO puro (plano-bandeira.md, seção 9).
# Roda em sequência; pula o que já terminou (modelo.zip ou avaliação existentes).
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
RUNS=results/runs
LOG=results/fila-tempo-curto.log
COMUM="--perfil mario --reward R0 --jogos 16 --threads 6 --checkpoint 50000 --rapido --sem-painel"

say() { echo "[$(date '+%d/%m %H:%M')] $*" | tee -a "$LOG"; }

avaliar100() {  # modelo pasta rótulo
    for m in gulosa sorteada; do
        out=$2/aval100-$3-$m.csv
        [ -f "$out" ] && continue
        extra=""; [ $m = gulosa ] && extra="--deterministico"
        $PY -m src.remaster.run avaliar --model "$1" --episodes 100 --noop-max 30 $extra --rapido --sem-painel \
            --eval-output "$out" > "$2/aval100-$3-$m.log" 2>&1
        say "$(awk -F, -v r="$2 $3 $m" 'NR>1{n++;b+=$3;d+=$2} END{printf "%s: %d/%d bandeiras, dist %.0f", r,b,n,d/n}' "$out")"
    done
}

treinar() {  # nome passos args...
    nome=$1; passos=$2; shift 2
    if [ -f "$RUNS/$nome/modelo.zip" ]; then say "$nome já terminou"; return; fi
    say "início $nome ($passos decisões)"
    $PY -m src.remaster.run treinar "$@" --steps "$passos" --nome "$nome" > "$RUNS/../$nome.log" 2>&1
    rc=$?; pkill -f "[S]MB1R.x86_64"; sleep 3
    say "fim $nome (código $rc)"
}

S0=$RUNS/ppo-R0-s0-mario-direita-parte2/checkpoints

# 1. Ablação da taxa: mesmo ponto de partida da parte 3, sem recozimento.
treinar ablacao-lr-fixa 800000 --model $S0/modelo_2140000_steps.zip --lr 1e-4 --ent 0.01 --seed 0 $COMUM
avaliar100 $RUNS/ablacao-lr-fixa/modelo.zip $RUNS/ablacao-lr-fixa final
# Braço com recozimento no mesmo número de decisões (2,14 mi + 800 mil = 2,94 mi): já avaliado em parte3.

# 2. Ablação do paralelismo: 2 jogos, a partir do mesmo checkpoint da parte 2 (240 mil).
treinar ablacao-2jogos 300000 --model $RUNS/ppo-R0-s0-mario-direita/checkpoints/modelo_240000_steps.zip \
    --lr 1e-4 --seed 0 --perfil mario --reward R0 --jogos 2 --threads 6 --checkpoint 50000 --rapido --sem-painel
avaliar100 $RUNS/ablacao-2jogos/modelo.zip $RUNS/ablacao-2jogos final
avaliar100 $RUNS/ppo-R0-s0-mario-direita-parte2/checkpoints/modelo_540000_steps.zip $RUNS/ablacao-2jogos ref16-540k

# 3. Sementes 1 e 2 do zero, protocolo fixo: 2 mi (lr 1e-4, ent 0,01) + 1 mi (lr 3e-5, ent 0,001).
for s in 1 2; do
    treinar ppo-R0-s$s-mario-direita 2000000 --acoes direita --seed $s $COMUM
    treinar ppo-R0-s$s-mario-direita-recozido 1000000 --model $RUNS/ppo-R0-s$s-mario-direita/modelo.zip \
        --lr 3e-5 --ent 0.001 --seed $s $COMUM
    avaliar100 $RUNS/ppo-R0-s$s-mario-direita/modelo.zip $RUNS/ppo-R0-s$s-mario-direita-recozido antes
    avaliar100 $RUNS/ppo-R0-s$s-mario-direita-recozido/modelo.zip $RUNS/ppo-R0-s$s-mario-direita-recozido final
done
say "FILA CONCLUÍDA"
