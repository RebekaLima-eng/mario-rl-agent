#!/usr/bin/env bash
# Mundo 1 por reforço puro, sem clonagem (02/12/2026): treino em blocos até a fase estar madura.
# Antes, cada ciclo fazia 3 mi de exploração + 1 mi recozido + avaliação, mesmo quando a
# política ainda não passava da largada (a 1-3 estava em 0%): o recozimento era tempo perdido.
# Agora: blocos de 1 mi (lr 1e-4, ent 0,02, partida sorteada 0,5), cada um do último checkpoint.
# Depois de cada bloco, se a taxa de vitória saindo da largada nos episódios recentes do treino
# for >= 60%, recoze 1 mi (lr 3e-5, ent 0,001, partida 0,25) e avalia 100 episódios.
# Gulosa >= 90/100 resolve a fase; senão, volta aos blocos a partir do modelo não recozido.
# Uso: fila-mundo1h.sh fase modelo_inicial prefixo [args extras...]
# Rodar com: setsid nohup results/fila-mundo1h.sh 1-3 modelo.zip ppo-mundo1h-1-3 --pulo-completo > /dev/null 2>&1 &
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
RUNS=results/runs
LOG=results/fila-mundo1.log
F=$1; INICIAL=$2; P=$3; shift 3; EXTRA="$*"
COMUM="--perfil mario --reward R0 --acoes direita --jogos 8 --threads 4 --checkpoint 50000 --rapido --sem-painel --seed 0 --punir-parado $EXTRA"
AVAL_EXTRA=""; case "$EXTRA" in *--pulo-completo*) AVAL_EXTRA="--pulo-completo";; esac

say() { echo "[$(date '+%d/%m %H:%M')] $*" | tee -a "$LOG"; }

ultimo() {  # mais recente entre os checkpoints e modelos finais dos blocos (vazio se não houver)
    ls -t $RUNS/$P-b*/checkpoints/modelo_*_steps.zip $RUNS/$P-b*/modelo.zip 2>/dev/null | head -1
}

taxa_largada() {  # pasta -> % de vitórias saindo da largada nos últimos 150 episódios de cada jogo
    for f in "$1"/*monitor.csv; do tail -n 150 "$f"; done | grep -v '^#' |
        awk -F, '$1!="r" && ($8=="" || $8==0) {n++; b+=($5=="True")} END{printf "%d", n ? 100*b/n : 0}'
}

avaliar100() {  # modelo pasta
    for m in gulosa sorteada; do
        out=$2/aval100-final-$m.csv
        [ -f "$out" ] && [ "$(wc -l < "$out")" -ge 101 ] && continue
        extra=""; [ $m = gulosa ] && extra="--deterministico"
        $PY -m src.remaster.run avaliar --fase "$F" --model "$1" --episodes 100 --noop-max 30 $extra $AVAL_EXTRA \
            --rapido --sem-painel --eval-output "$out" > "$2/aval100-final-$m.log" 2>&1
        say "$(awk -F, -v r="$F $(basename $2) $m" 'NR>1{n++;b+=$3;d+=$2} END{printf "%s: %d/%d bandeiras, dist %.0f", r,b,n,d/n}' "$out")"
    done
}

say "$F em blocos de 1 mi ($P, extras: ${EXTRA:-nenhum})"
while true; do
    ini=$(ultimo); [ -z "$ini" ] && ini=$INICIAL
    n=$(( $(ls -d $RUNS/$P-b* 2>/dev/null | wc -l) + 1 ))
    B=$P-b$n
    say "início $B (1000000 decisões, de $(basename "$(dirname "$(dirname "$ini")")")/$(basename "$ini"))"
    $PY -m src.remaster.run treinar --fase $F --lr 1e-4 --ent 0.02 --partida-aleatoria 0.5 $COMUM \
        --model "$ini" --steps 1000000 --nome $B > results/$B.log 2>&1
    rc=$?; t=$(taxa_largada $RUNS/$B)
    say "fim $B (código $rc): vitórias saindo da largada no treino ${t}%"
    [ $rc -ne 0 ] && { sleep 60; continue; }
    if [ "$t" -ge 60 ]; then
        R=$P-rec$n
        say "início $R (recozimento, 1000000 decisões)"
        $PY -m src.remaster.run treinar --fase $F --lr 3e-5 --ent 0.001 --partida-aleatoria 0.25 $COMUM \
            --model $RUNS/$B/modelo.zip --steps 1000000 --nome $R > results/$R.log 2>&1
        say "fim $R (código $?)"
        avaliar100 $RUNS/$R/modelo.zip $RUNS/$R
        g=$(awk -F, 'NR>1{b+=$3} END{print b+0}' $RUNS/$R/aval100-final-gulosa.csv 2>/dev/null || echo 0)
        if [ "$g" -ge 90 ]; then say "FASE $F RESOLVIDA ($R, gulosa $g/100)"; break; fi
    fi
done
