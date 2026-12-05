#!/usr/bin/env bash
# Mundo 1 por reforço puro, terceira rodada (30/11/2026): as três fases em paralelo, para usar
# o PC inteiro (3 treinos × 8 jogos, 4 threads cada). Sem clonagem.
# Mudanças em relação às rodadas anteriores:
#   --punir-parado: "Sem avanço" custa como morrer (contra o laço no cano da 1-2);
#   1-2: passar do cano de saída pelo teto (Warp Zone) conta como morte (env.py);
#   entropia 0,02 na fase de exploração (o modelo herdado da 1-1 explorava pouco);
#   jogo travado corta o episódio e reabre o jogo, sem derrubar o treino.
# Ciclo por fase: 3 mi (lr 1e-4, ent 0,02) + 1 mi recozido (lr 3e-5, ent 0,001) + avaliação.
# Se a gulosa ficar abaixo de 90/100, repete o ciclo (até 3 ciclos).
# Rodar com: setsid nohup results/fila-mundo1c.sh > /dev/null 2>&1 &
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
RUNS=results/runs
LOG=results/fila-mundo1.log
BASE=models/ppo-rl-puro-bandeira.zip
COMUM="--perfil mario --reward R0 --acoes direita --jogos 8 --threads 4 --checkpoint 50000 --rapido --sem-painel --seed 0 --punir-parado"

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
        say "$(awk -F, -v r="$1 $4 $m" 'NR>1{n++;b+=$3;d+=$2} END{printf "%s: %d/%d bandeiras, dist %.0f", r,b,n,d/n}' "$out")"
    done
}

gulosa() {  # pasta rótulo -> bandeiras
    awk -F, 'NR>1{b+=$3} END{print b+0}' "$1/aval100-$2-gulosa.csv" 2>/dev/null || echo 0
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
    if [ "$passos" -le 0 ]; then mkdir -p "$RUNS/$nome"; cp "$inicial" "$RUNS/$nome/modelo.zip"; say "$nome concluído por checkpoint"; return; fi
    say "início $parte ($passos decisões, de $(basename "$inicial"))"
    $PY -m src.remaster.run treinar "$@" --model "$inicial" --steps "$passos" --nome "$parte" > "results/$parte.log" 2>&1
    rc=$?
    say "fim $parte (código $rc)"
    [ $rc -eq 0 ] && [ "$parte" != "$nome" ] && mkdir -p "$RUNS/$nome" && cp "$RUNS/$parte/modelo.zip" "$RUNS/$nome/modelo.zip"
}

fase() {  # fase modelo_inicial
    f=$1; inicial=$2
    for c in 1 2 3; do
        A=ppo-mundo1c-$f-c$c
        treinar $A 3000000 "$inicial" --fase $f --lr 1e-4 --ent 0.02 $COMUM
        treinar $A-recozido 1000000 $RUNS/$A/modelo.zip --fase $f --lr 3e-5 --ent 0.001 $COMUM
        avaliar100 $f $RUNS/$A-recozido/modelo.zip $RUNS/$A-recozido final
        if [ "$(gulosa $RUNS/$A-recozido final)" -ge 90 ]; then
            say "FASE $f RESOLVIDA (ciclo $c)"; return
        fi
        inicial=$RUNS/$A/modelo.zip  # o próximo ciclo explora a partir do modelo ainda não recozido
    done
    say "fase $f não resolvida após 3 ciclos"
}

say "início da terceira rodada do Mundo 1 (3 fases em paralelo, --punir-parado, ent 0,02)"
fase 1-2 "$(ultimo $RUNS/ppo-mundo1-1-2-extra)" &
sleep 60; fase 1-3 "$(ultimo $RUNS/ppo-mundo1-1-3)" &
sleep 60; fase 1-4 $BASE &
wait
say "MUNDO 1: FILA CONCLUÍDA"
