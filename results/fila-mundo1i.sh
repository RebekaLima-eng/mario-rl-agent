#!/usr/bin/env bash
# Mundo 1, fase 1-4 (02/12/2026): reforço puro, sem clonagem. O recozido do ciclo 2 fez 81/100
# (gulosa e sorteada), com o treino subindo 67 -> 76 -> 81%. Em vez de voltar a explorar 3 mi com
# entropia 0,02 (ciclo 3), continua o recozimento em blocos de 1 mi (lr 3e-5, ent 0,001) e
# avalia 100 episódios depois de cada bloco, até a gulosa chegar a 90/100.
# Uso: fila-mundo1i.sh fase modelo_inicial prefixo [args extras...]
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
RUNS=results/runs
LOG=results/fila-mundo1.log
F=$1; INICIAL=$2; P=$3; shift 3; EXTRA="$*"
COMUM="--perfil mario --reward R0 --acoes direita --jogos 8 --threads 4 --checkpoint 50000 --rapido --sem-painel --seed 0 --punir-parado $EXTRA"
AVAL_EXTRA=""; case "$EXTRA" in *--pulo-completo*) AVAL_EXTRA="--pulo-completo";; esac
say() { echo "[$(date '+%d/%m %H:%M')] $*" | tee -a "$LOG"; }
say "$F: recozimento em blocos de 1 mi ($P)"
ini=$INICIAL
for n in 1 2 3 4 5 6; do
    R=$P-r$n
    if [ ! -f $RUNS/$R/modelo.zip ]; then
        ck=$(ls -t $RUNS/$R-p*/checkpoints/modelo_*_steps.zip 2>/dev/null | head -1); [ -n "$ck" ] && ini=$ck
        say "início $R (1000000 decisões, de $(basename "$ini"))"
        $PY -m src.remaster.run treinar --fase $F --lr 3e-5 --ent 0.001 --partida-aleatoria 0.25 $COMUM \
            --model "$ini" --steps 1000000 --nome $R-p$(date +%H%M) > results/$R.log 2>&1
        rc=$?; say "fim $R (código $rc)"
        d=$(ls -td $RUNS/$R-p*/ | head -1); [ -f "$d/modelo.zip" ] || continue
        mkdir -p $RUNS/$R; cp "$d/modelo.zip" $RUNS/$R/modelo.zip
    fi
    ini=$RUNS/$R/modelo.zip
    out=$RUNS/$R/aval100-final-gulosa.csv
    [ -f $out ] || { $PY -m src.remaster.run avaliar --fase $F --model $ini --episodes 100 --noop-max 30 --deterministico $AVAL_EXTRA \
        --rapido --sem-painel --eval-output $out > $RUNS/$R/aval100-final-gulosa.log 2>&1
        say "$(awk -F, -v r="$F $R gulosa" 'NR>1{n++;b+=$3;d+=$2} END{printf "%s: %d/%d bandeiras, dist %.0f", r,b,n,d/n}' $out)"; }
    g=$(awk -F, 'NR>1{b+=$3} END{print b+0}' $out)
    if [ "$g" -ge 90 ]; then say "FASE $F RESOLVIDA ($R, gulosa $g/100)"; exit 0; fi
done
say "$F: 6 blocos de recozimento sem chegar a 90/100"
