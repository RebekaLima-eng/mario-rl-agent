# Como continuar o treino em outro PC

Guia para levar o projeto para um PC mais potente e continuar o treino **por reforço** (PPO) do Mario até a bandeira do 1-1.

## 1. Onde o treino parou

Execução: `results/runs/ppo-R0-s0-mario-direita/`. É um PPO do zero, sem imitação, com recompensa R0, 5 ações (sem "Esquerda") e 2 jogos em paralelo. O orçamento é de 300 mil decisões.

| Medida (27/11, 14:35) | Valor |
|---|---|
| Decisões de treino | ~249 mil de 300 mil |
| Episódios | 1.338 |
| Bandeiras no treino | 32 (2,4%) |
| Distância média por 200 episódios | 1.050 → 1.065 → 1.143 → 1.176 → 1.193 → 1.337 → 1.215 px (a fase tem ~3.120 px) |
| Velocidade neste PC (i3, 2 núcleos) | ~18–22 decisões/s |

O agente melhora devagar e ainda morre muito no meio da fase. Para chegar à bandeira com frequência, ele provavelmente precisa de **1 milhão de decisões ou mais**: daí a troca de PC.

Os checkpoints ficam em `checkpoints/modelo_<decisões>_steps.zip`, um a cada 15 mil decisões. Ao final do treino, o modelo é salvo em `modelo.zip`.

> **Antes de copiar:** se o treino ainda estiver rodando, espere terminar (cerca de 15:15 de 27/11, com `modelo.zip` criado). Se copiar antes, use o checkpoint mais recente. Mesmo assim, você perde só as decisões desde o último checkpoint.

## 2. O que copiar

O jogo, a ROM e os modelos **não estão no git** (ver `.gitignore`). Leve a pasta inteira, sem a `.venv`, que é recriada no PC novo.

```bash
cd ~/Projetos/UFPE/IA
# Pacote completo, com todos os modelos para o vídeo: ~8 GB
tar -czf mario-rl-completo.tar.gz --exclude='mario-rl-agent/.venv' --exclude='mario-rl-agent/logs' mario-rl-agent

# Pacote leve, só o necessário para continuar: ~1 GB
tar -czf mario-rl-leve.tar.gz --exclude='mario-rl-agent/.venv' --exclude='mario-rl-agent/logs' \
    --exclude='mario-rl-agent/results/runs/dqn-*' --exclude='mario-rl-agent/results/runs/ppo-R*-s99*' mario-rl-agent
```

O pacote leve deixa de fora os checkpoints do DQN da etapa 1 e do piloto (~7 GB). Eles só servem para o vídeo de todas as rodadas, e podem ficar neste PC.

Obrigatório levar:

- `Jogo_base/`: o executável do Super Mario Bros. Remastered, o `.pck` e a ROM `.nes` (259 MB)
- `src/`, `configs/`, `tests/`, `oculto.sh`, os arquivos `.md`
- `results/runs/ppo-R0-s0-mario-direita/`: o treino por reforço (checkpoints, monitores e config)
- `results/demos/` e `results/runs/bc-roteiro/`: a imitação, para comparar

## 3. Preparar o PC novo

Requisitos: **Linux x86_64**, porque o jogo é o `SMB1R.x86_64`, com sessão gráfica (X11 ou Wayland com XWayland), Python 3.12 e o [uv](https://docs.astral.sh/uv/).

```bash
tar -xzf mario-rl-leve.tar.gz && cd mario-rl-agent
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --torch-backend cpu -r src/remaster/requirements.txt
.venv/bin/python -m unittest tests.test_remaster    # 24 testes devem passar
```

Use `src/remaster/requirements.txt`, e **não** o `requirements.txt` da raiz. O da raiz instala o ambiente NES (nes-py), que este projeto não usa.

Versões usadas aqui: stable-baselines3 2.9.2, gymnasium 1.4.0, torch 2.15.0 (CPU), numpy 2.5.5 e Python 3.12.14.

**GPU não ajuda muito:** o código usa `device="cpu"`, e o gargalo é o jogo, não a rede. O que acelera é ter **mais núcleos**, para rodar mais jogos em paralelo.

Se o jogo abrir pedindo a ROM, rode `./Jogo_base/SMB1R.x86_64` uma vez, escolha o arquivo `.nes` da própria pasta `Jogo_base/` e feche.

## 4. Teste rápido (5 min)

Primeiro, confira se um checkpoint antigo ainda joga igual neste PC: 5 episódios, sem painel.

```bash
.venv/bin/python -m src.remaster.run avaliar \
    --model results/runs/ppo-R0-s0-mario-direita/checkpoints/modelo_240000_steps.zip \
    --episodes 5 --rapido --sem-painel --eval-output /tmp/teste-avaliacao.csv
```

Depois, teste a retomada do treino com 2 mil decisões, numa pasta de teste:

```bash
.venv/bin/python -m src.remaster.run treinar \
    --model results/runs/ppo-R0-s0-mario-direita/checkpoints/modelo_240000_steps.zip \
    --perfil mario --reward R0 --seed 0 --jogos 2 --steps 2000 --checkpoint 1000 \
    --rapido --sem-painel --nome teste-retomada
rm -rf results/runs/teste-retomada
```

### Janelas do jogo

Cada jogo abre uma janela pequena (512×480). Num PC dedicado ao treino, isso não é problema. Para esconder as janelas:

- **KDE Plasma 6:** coloque `./oculto.sh` antes do comando. Ele roda tudo num KWin virtual, sem tela, e foi testado neste PC.
- **Outros ambientes:** `xvfb-run -a -s "-screen 0 1280x1024x24" <comando>` **não foi testado**. O Godot precisa de OpenGL, e no Xvfb ele renderiza por software, o que pode ficar lento. Teste antes com o passo acima e compare a velocidade.

**Não** mova as janelas para fora da tela: isso estraga as imagens que a rede recebe. Janelas cobertas por outras funcionam normalmente.

## 5. Escolher quantos jogos em paralelo

Cada jogo é um processo. O PPO junta as decisões de todos, então mais jogos significam mais decisões por segundo, até os núcleos acabarem. Neste PC, de 2 núcleos, o melhor foi 2 jogos.

Teste com 10 mil decisões e anote o `fps` que aparece no terminal (`grep fps <log> | tail -1`):

```bash
for n in 4 6 8; do
  .venv/bin/python -m src.remaster.run treinar \
      --model results/runs/ppo-R0-s0-mario-direita/checkpoints/modelo_240000_steps.zip \
      --perfil mario --reward R0 --seed 0 --jogos $n --threads 4 --steps 10000 \
      --rapido --sem-painel --nome teste-jogos-$n > teste-jogos-$n.log 2>&1
  grep fps teste-jogos-$n.log | tail -1
  rm -rf results/runs/teste-jogos-$n
done
```

Para começar, use metade do número de núcleos físicos (`nproc` mostra as threads). Cada jogo usa cerca de 0,5 GB de RAM, e o PPO cerca de 1 GB.

## 6. Continuar o treino

Use o modelo final (`modelo.zip`) ou o checkpoint mais recente. Troque `N` pelo número de jogos escolhido no passo 5.

```bash
nohup .venv/bin/python -m src.remaster.run treinar \
    --model results/runs/ppo-R0-s0-mario-direita/modelo.zip \
    --perfil mario --reward R0 --seed 0 --jogos N --threads 4 \
    --steps 700000 --checkpoint 25000 \
    --rapido --sem-painel --nome ppo-R0-s0-mario-direita-parte2 \
    > results/rl-puro-parte2.log 2>&1 &
```

Opções importantes:

- `--steps 700000` são decisões **a mais**: com as 300 mil daqui, dá 1 milhão no total. Os checkpoints continuam a numeração (por exemplo, `modelo_325000_steps.zip`), o que ajuda a montar o vídeo em ordem.
- `--nome ...-parte2` é **obrigatório**. Se usar o mesmo nome da primeira parte, o `monitor.csv` e o `config.json` dela são sobrescritos e o histórico se perde.
- `--perfil mario` liga os inícios aleatórios (0 a 30 decisões paradas). Sem ele, os episódios ficam iguais.
- `--reward R0` mantém a mesma recompensa. As ações (5, sem "Esquerda") e os hiperparâmetros do PPO vêm do próprio modelo.
- **Não use `--init`.** Essa opção carrega a política clonada (a imitação), e o objetivo aqui é aprender só por reforço.
- A taxa de aprendizado continua em 1e-4, porque o aquecimento de 20 mil decisões já passou.

Para interromper sem perder muito trabalho, use `kill <pid>`: você perde só as decisões desde o último checkpoint. Para retomar, rode o mesmo comando com `--model` apontando para o checkpoint mais recente e um novo `--nome` (por exemplo, `-parte3`).

## 7. Acompanhar sem abrir nada

```bash
grep -E "total_timesteps|fps" results/rl-puro-parte2.log | tail -2

.venv/bin/python - <<'EOF'
import csv, glob
rows = []
for f in glob.glob("results/runs/ppo-R0-s0-mario-direita-parte2/*monitor.csv"):
    with open(f) as fh:
        next(fh); rows += list(csv.DictReader(fh))
rows.sort(key=lambda r: float(r["t"]))
for i in range(0, len(rows), 200):
    b = rows[i:i + 200]
    print(f"episódios {i+1}-{i+len(b)}: distância {sum(float(r['distance']) for r in b)/len(b):.0f} px, "
          f"bandeiras {sum(r['win'] == 'True' for r in b)}/{len(b)}")
EOF
```

Sinais de que está aprendendo: a distância média passa de ~1.200 px para 2.000 ou mais, e as bandeiras por bloco de 200 sobem de ~3 para dezenas.

Se ficar estagnado por mais de 300 mil decisões, veja a seção 9.

## 8. Avaliar

Avalie o modelo em 30 episódios, cada um com 0 a 30 decisões paradas no início. Faça uma avaliação amostrando da política e outra gulosa (com `--deterministico`):

```bash
M=results/runs/ppo-R0-s0-mario-direita-parte2/modelo.zip
.venv/bin/python -m src.remaster.run avaliar --model $M --episodes 30 --noop-max 30 --rapido --sem-painel
.venv/bin/python -m src.remaster.run avaliar --model $M --episodes 30 --noop-max 30 --deterministico --rapido --sem-painel \
    --eval-output results/runs/ppo-R0-s0-mario-direita-parte2/avaliacao-gulosa-modelo.csv
```

Critérios (`plano-bandeira.md`):

| Nível | Critério |
|---|---|
| Mínimo | 1 bandeira em execução gulosa, do início |
| Robusto | ≥ 50% de bandeiras nos 30 episódios |
| Ideal | ≥ 90% |

Referência da imitação (clonagem de comportamento, `bc-roteiro`): 30/30 gulosa e 27/30 amostrando.

## 9. Se o reforço estagnar

Em ordem, mudando uma coisa por vez e sempre com um `--nome` novo:

1. **Mais jogos em paralelo:** mais episódios diferentes por atualização deixam o gradiente menos ruidoso.
2. **Recompensa R1**, só de progresso, sem o custo por decisão (`--reward R1`). Na etapa 1, ela teve a maior distância média com o DQN (1.060 px contra 984 da R0).
3. **Nova execução do zero com outra semente** (`--seed 1`, sem `--model`), para ver se a semente 0 caiu num mínimo ruim:

   ```bash
   .venv/bin/python -m src.remaster.run treinar --perfil mario --acoes direita --reward R0 --seed 1 \
       --jogos N --steps 1000000 --rapido --sem-painel
   ```

## 10. Trazer de volta

Copie para este PC a pasta `results/runs/ppo-R0-s0-mario-direita-parte2/` (checkpoints, `monitor.csv`, `jogo-*.monitor.csv`, `config.json`, `modelo.zip`, avaliações) e o log `results/rl-puro-parte2.log`.

Os checkpoints das duas partes juntos formam a evolução completa para o vídeo (`assistir --run <pasta>`, ver `README.md`).
