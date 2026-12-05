#!/usr/bin/env bash
# Mundo 1, segunda rodada (30/11/2026), depois de a fila anterior ser encerrada às 13h54.
# Mudanças: --punir-parado ("Sem avanço" custa como morrer; contra a Warp Zone e o laço no
# cano da 1-2), jogo travado não derruba mais o treino, e cada fase retoma do último ponto.
# Rodar com: setsid nohup results/fila-mundo1b.sh > /dev/null 2>&1 &
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
RUNS=results/runs
LOG=results/fila-mundo1.log
BASE=models/ppo-rl-puro-bandeira.zip
COMUM="--perfil mario --reward R0 --acoes direita --jogos 16 --threads 6 --checkpoint 50000 --rapido --sem-painel --seed 0 --punir-parado"

say() { echo "[$(date '+%d/%m %H:%M')] $*" | tee -a "$LOG"; }

ultimo() {  # pasta -> checkpoint mais recente (vazio se não houver)
    ls "$1"/checkpoints/modelo_*_steps.zip 2>/dev/null | sort -V | tail -1
}

avaliar100() {  # fase modelo pasta rótulo
    for m in gulosa sorteada; do
        out=$3/aval100-$4-$m.csv
        [ -f "$out" ] && [ "$(wc -l < "$out")" -ge 101 ] && continue
        extra=""; [ $m = gulosa ] && extra="--deterministico"
        $PY -m src.remaster.run avaliar --fase "$1" --model "$2" --episodes 100 --noop-max 30 $extra \
            --rapido --sem-painel --eval-output "$out" > "$3/aval100-$4-$m.log" 2>&1
        pkill -f "[S]MB1R.x86_64"; sleep 2
        say "$(awk -F, -v r="$1 $4 $m" 'NR>1{n++;b+=$3;d+=$2} END{printf "%s: %d/%d bandeiras, dist %.0f", r,b,n,d/n}' "$out")"
    done
}

treinar() {  # nome passos modelo_inicial args...  (retoma do último checkpoint se a execução caiu)
    nome=$1; passos=$2; inicial=$3; shift 3
    if [ -f "$RUNS/$nome/modelo.zip" ]; then say "$nome já terminou"; return; fi
    parte=$nome; n=1
    while [ -d "$RUNS/$parte" ] && [ ! -f "$RUNS/$parte/modelo.zip" ] && [ -n "$(ultimo "$RUNS/$parte")" ]; do
        ck=$(ultimo "$RUNS/$parte"); primeiro=$(ls "$RUNS/$parte"/checkpoints/modelo_*_steps.zip | sort -V | head -1)
        feito=$(( $(basename "$ck" | tr -dc 0-9) - $(basename "$primeiro" | tr -dc 0-9) + 50000 ))
        passos=$(( passos - feito )); inicial=$ck; n=$((n + 1)); parte=$nome-r$n
    done
    if [ "$passos" -le 0 ]; then cp "$inicial" "$RUNS/$nome/modelo.zip"; say "$nome concluído por checkpoint"; return; fi
    say "início $parte ($passos decisões, de $(basename "$inicial"))"
    $PY -m src.remaster.run treinar "$@" --model "$inicial" --steps "$passos" --nome "$parte" > "results/$parte.log" 2>&1
    rc=$?; pkill -f "[S]MB1R.x86_64"; sleep 3
    say "fim $parte (código $rc)"
    [ $rc -eq 0 ] && [ "$parte" != "$nome" ] && mkdir -p "$RUNS/$nome" && cp "$RUNS/$parte/modelo.zip" "$RUNS/$nome/modelo.zip"
}

fase_completa() {  # fase nome_base modelo_inicial
    fase=$1; A=$2
    treinar $A 2000000 "$3" --fase $fase --lr 1e-4 --ent 0.01 $COMUM
    treinar $A-recozido 1000000 $RUNS/$A/modelo.zip --fase $fase --lr 3e-5 --ent 0.001 $COMUM
    avaliar100 $fase $RUNS/$A-recozido/modelo.zip $RUNS/$A-recozido final
}

say "início da segunda rodada do Mundo 1 (--punir-parado)"
fase_completa 1-2 ppo-mundo1b-1-2 "$(ultimo $RUNS/ppo-mundo1-1-2-extra)"
fase_completa 1-3 ppo-mundo1b-1-3 "$(ultimo $RUNS/ppo-mundo1-1-3)"
fase_completa 1-4 ppo-mundo1b-1-4 $BASE
say "MUNDO 1 CONCLUÍDO"
