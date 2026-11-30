#!/usr/bin/env bash
# Mundo 1 completo (29/11/2026): cada fase (1-2, 1-3, 1-4) é treinada a partir do melhor
# modelo da 1-1 (semente 0, models/ppo-rl-puro-bandeira.zip), com o protocolo das três
# sementes: 2 mi (lr 1e-4, entropia 0,01) + 1 mi de recozimento (lr 3e-5, entropia 0,001).
# Se a política gulosa ficar abaixo de 90/100, faz mais 2 mi recozidos e reavalia.
# Pula o que já terminou (modelo.zip ou avaliação existentes).
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
RUNS=results/runs
LOG=results/fila-mundo1.log
BASE=models/ppo-rl-puro-bandeira.zip
COMUM="--perfil mario --reward R0 --acoes direita --jogos 16 --threads 6 --checkpoint 50000 --rapido --sem-painel --seed 0"

say() { echo "[$(date '+%d/%m %H:%M')] $*" | tee -a "$LOG"; }

avaliar100() {  # fase modelo pasta rótulo
    for m in gulosa sorteada; do
        out=$3/aval100-$4-$m.csv
        [ -f "$out" ] && continue
        extra=""; [ $m = gulosa ] && extra="--deterministico"
        $PY -m src.remaster.run avaliar --fase "$1" --model "$2" --episodes 100 --noop-max 30 $extra \
            --rapido --sem-painel --eval-output "$out" > "$3/aval100-$4-$m.log" 2>&1
        pkill -f "[S]MB1R.x86_64"; sleep 2
        say "$(awk -F, -v r="$1 $4 $m" 'NR>1{n++;b+=$3;d+=$2} END{printf "%s: %d/%d bandeiras, dist %.0f", r,b,n,d/n}' "$out")"
    done
}

gulosa() {  # pasta rótulo -> bandeiras
    awk -F, 'NR>1{b+=$3} END{print b+0}' "$1/aval100-$2-gulosa.csv"
}

treinar() {  # nome passos args...
    nome=$1; passos=$2; shift 2
    if [ -f "$RUNS/$nome/modelo.zip" ]; then say "$nome já terminou"; return; fi
    say "início $nome ($passos decisões)"
    $PY -m src.remaster.run treinar "$@" --steps "$passos" --nome "$nome" > "results/$nome.log" 2>&1
    rc=$?; pkill -f "[S]MB1R.x86_64"; sleep 3
    say "fim $nome (código $rc)"
}

for fase in 1-2 1-3 1-4; do
    A=ppo-mundo1-$fase
    treinar $A 2000000 --fase $fase --model $BASE --lr 1e-4 --ent 0.01 $COMUM
    treinar $A-recozido 1000000 --fase $fase --model $RUNS/$A/modelo.zip --lr 3e-5 --ent 0.001 $COMUM
    avaliar100 $fase $RUNS/$A/modelo.zip $RUNS/$A-recozido antes
    avaliar100 $fase $RUNS/$A-recozido/modelo.zip $RUNS/$A-recozido final
    if [ "$(gulosa $RUNS/$A-recozido final)" -lt 90 ]; then
        treinar $A-extra 2000000 --fase $fase --model $RUNS/$A-recozido/modelo.zip --lr 3e-5 --ent 0.003 $COMUM
        avaliar100 $fase $RUNS/$A-extra/modelo.zip $RUNS/$A-extra final
    fi
done
say "MUNDO 1 CONCLUÍDO"
