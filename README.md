# Mario RL Agent

Agente de **aprendizado por reforço profundo** que aprende a jogar *Super Mario Bros.* (NES) a partir dos pixels da tela, sem regras codificadas à mão.

Projeto Final da disciplina **Inteligência Artificial 2026.2**, Departamento de Engenharia Elétrica, Universidade Federal de Pernambuco (UFPE). Professor: Dr. Jeydson Lopes da Silva.

> **Status:** em desenvolvimento. As seções de resultados serão preenchidas conforme os experimentos forem concluídos.

---

## Sumário

1. [Motivação](#motivação)
2. [Abordagem](#abordagem)
3. [Estrutura do repositório](#estrutura-do-repositório)
4. [Instalação](#instalação)
5. [Como usar](#como-usar)
6. [Experimentos e resultados](#experimentos-e-resultados)
7. [Entregáveis da disciplina](#entregáveis-da-disciplina)
8. [Roadmap](#roadmap)
9. [Referências](#referências)
10. [Autora](#autora)

---

## Jogar e treinar no remaster Linux

A integração com Super Mario Bros. Remastered 1.1-stable abre o Mundo 1-1 ao lado da visão do agente, da política e das métricas do episódio. Execute a partir da raiz do projeto em uma sessão gráfica Linux com X11 ou XWayland e Python com suporte a Tk. O executável, o pacote de dados, as bibliotecas e a ROM local ficam em `Jogo_base/`. O lançamento cria um perfil temporário para os episódios.

Em Linux x86-64, `bash Jogo_base/instalar.sh` baixa e verifica o pacote da [release oficial 1.1-stable](https://github.com/JHDev2006/Super-Mario-Bros.-Remastered-Public/releases/tag/1.1-stable). O script usa `curl`, `unzip` e `sha256sum`. Depois, coloque sua própria ROM original de Super Mario Bros. (`.nes`) em `Jogo_base/`. O [FAQ do Remastered](https://github.com/JHDev2006/Super-Mario-Bros.-Remastered-Public/wiki/Frequently-Asked-Questions#how-can-i-dump-a-rom-of-super-mario-bros-to-play-smb1r) descreve como preparar a ROM.

```bash
# Preparar o ambiente em um novo checkout (Python 3.12, CPU)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --torch-backend cpu -r src/remaster/requirements.txt

# Jogar pelo teclado com sugestões da rede. Setas movem, Z pula e X corre.
.venv/bin/python -m src.remaster.run jogar

# Treinar e salvar a política
.venv/bin/python -m src.remaster.run treinar --steps 4096

# Assistir ao agente usando os pesos salvos
.venv/bin/python -m src.remaster.run agente --model models/ppo-remaster.zip

# Continuar treinando a partir do checkpoint
.venv/bin/python -m src.remaster.run treinar --model models/ppo-remaster.zip --steps 4096
```

O atalho `./jogar.sh` abre a partida manual e carrega `models/ppo-remaster.zip` quando esse arquivo existe. Nos comandos Python, sem `--model`, a rede começa com pesos aleatórios. No modo manual, a ação destacada é a sugestão mais provável. No treino e no modo agente, o destaque mostra a ação amostrada. O diagrama mostra neurônios selecionados e até três das conexões mais fortes por destino entre os nós visíveis. Os traços percorrem as conexões visíveis e os rótulos mostram as probabilidades das seis ações. As métricas ao lado do mapa mostram a distância atual e máxima, o retorno acumulado e o resultado do episódio anterior. As barras abaixo do jogo mostram ao vivo a probabilidade de cada uma das seis ações, com a ação escolhida destacada.

Os pesos disponíveis em `models/` incluem `ensaio.zip`, `ppo-remaster.zip` e `ppo-rl-puro-bandeira.zip` (fase 1-1). Para usar `avaliar --mundo`, coloque também os pesos das fases 1-2, 1-3 e 1-4 listados em `plano-bandeira.md` na pasta `models/`.

A cada quatro passos de física, o mod recorta os 23% superiores da imagem e envia o restante em um quadro de 84 × 84 em cinza. A rede recebe os quatro últimos quadros. O painel também mostra uma grade 16 × 15 baseada nas colisões do terreno e nas posições de Mario e dos inimigos. A borda rosa indica a região aproximada capturada pela CNN. Três convoluções da NatureCNN extraem 128 características, compartilhadas entre a política de seis ações e a estimativa de valor do PPO. A recompensa soma o novo avanço horizontal em blocos de 16 pixels, desconta 0,01 por decisão, aplica −5 por morte e +15 ao alcançar a saída. O treino reinicia no 1-1 após morte, chegada, 150 decisões sem avanço ou 1.800 decisões no episódio.

Cada neurônio aparece como um círculo, e quanto mais claro, maior a ativação da unidade. As linhas cinza mostram as três conexões mais fortes de cada destino, com espessura e brilho proporcionais ao |peso|. Em dourado aparece o caminho da decisão: a partir da ação escolhida, as conexões em que ativação × peso mais contribuem, camada por camada. O mesmo dourado marca a barra da ação escolhida. O botão Maximizar no topo, ou a tecla F11, amplia o painel e o jogo para a tela inteira.

O PPO atualiza os pesos em lotes de 64 decisões. Os CSVs em `logs/` registram o retorno, a duração, a distância em pixels e o sucesso de cada episódio concluído. Feche a janela para encerrar o modo de jogo ou pressione Ctrl+C no terminal. Os comandos abaixo para o ambiente NES descrevem uma linha de experimentos separada.

### Estudo: recompensas, DQN e PPO

O estudo do artigo (`plan.md`) compara quatro recompensas (R0 a R3, em `src/remaster/rewards.py`) com um Double DQN dueling (`src/remaster/dqn.py`) e, depois, o DQN com o PPO. Os dois usam a mesma rede: três convoluções e uma projeção de 512 unidades. A fila em `configs/estudo.toml` treina e avalia cada execução, pula as que já terminaram e grava tudo em `results/runs/<algo>-<recompensa>-s<semente>/` (`monitor.csv`, `config.json`, `checkpoints/`, `modelo.zip` e `avaliacao-modelo.csv`).

Os modelos finais disponíveis dos experimentos estão em `results/runs/<execução>/modelo.zip`. Para execuções com treino salvo em etapas, a pasta `checkpoints/` contém o arquivo com mais decisões registradas no backup.

```bash
.venv/bin/python -m src.remaster.estudo piloto --listar     # execuções e estado
.venv/bin/python -m src.remaster.estudo piloto --paralelo 2   # piloto (semente 99), 2 execuções por vez
.venv/bin/python -m src.remaster.estudo etapa1 --paralelo 2   # DQN × R0..R3, sementes 0 a 4
.venv/bin/python -m src.remaster.estudo etapa2 --recompensa R2   # PPO com a vencedora
.venv/bin/python -m src.remaster.estudo resumo              # tabela das avaliações finais
.venv/bin/python -m src.remaster.estudo etapa1 --assistir   # evolução de todas as execuções, para gravar

# Execuções avulsas
.venv/bin/python -m src.remaster.run treinar --algo dqn --reward R3 --seed 0 --steps 100000 --rapido
.venv/bin/python -m src.remaster.run avaliar --model results/runs/dqn-R3-s0/modelo.zip --reward R3
.venv/bin/python -m src.remaster.run medir --steps 400 --seed 7 --rapido   # velocidade e física, sem rede
.venv/bin/python -m src.remaster.run assistir --run dqn-R3-s0 --intervalo 2  # 1 episódio por checkpoint
```

Cada execução guarda 21 modelos em `checkpoints/`: o agente antes de aprender (`modelo_0_steps.zip`) e um a cada 5% do orçamento (`--checkpoint` muda o intervalo). Depois do treino, são cerca de 27 MB por modelo DQN e 20 MB por PPO (incluem o estado do otimizador), uns 13 GB para o estudo inteiro. Guarde uma cópia local da sequência completa de checkpoints para acompanhar a evolução do treino. A avaliação usa ação gulosa com ε = 0,05 no DQN e a ação sorteada da política no PPO. O modo `assistir` joga um episódio com cada checkpoint em ordem, em tempo real, para gravar a evolução do aprendizado. Ele anota cada episódio em `results/runs/<execução>/assistir-<data>.md`, com horário, tempo desde o início, modelo, decisões de treino, resultado e distância, para localizar cada modelo na gravação.

A fila abre o painel e usa o modo rápido por padrão (`--sem-painel` e `--tempo-real` desligam). Com `--paralelo N`, cada execução tem o próprio jogo e painel, a saída vai para `results/runs/<nome>/saida.log`, e uma execução só começa se couber na memória livre (DQN cerca de 2,5 GB, PPO cerca de 1 GB). Nesta máquina, 2 em paralelo rendem cerca de 23% a mais que 1, e 3 ou 4 não rendem mais. No modo rápido, o jogo roda com `--fixed-fps 60` e sem limite de FPS: cada quadro continua valendo 1/60 s de física, mas sem esperar o relógio. Um novo episódio recomeça o 1-1 dentro do próprio jogo, pelo mesmo caminho de `reset_values()` e `reload_level()` que o jogo usa, e só reabre o processo se esse reinício falhar. Com a mesma sequência de ações, as trajetórias em `results/medicao/` são idênticas nos modos normal e rápido, com e sem reabrir o jogo. Com o painel, ao carregar um DQN, as barras mostram softmax dos valores Q, que não é uma probabilidade de política. Os testes rodam com `.venv/bin/python -m unittest tests.test_remaster`.

## Motivação

Jogos de plataforma são um bom banco de testes para aprendizado por reforço (RL): o espaço de estados é visual e de alta dimensão, as recompensas são esparsas e atrasadas, e o agente precisa coordenar saltos, corridas e desvio de inimigos em tempo real.

Este projeto treina um agente para avançar o máximo possível nas fases de *Super Mario Bros.*, comparando algoritmos de RL e escolhas de projeto (pré-processamento, função de recompensa, hiperparâmetros) por meio de métricas objetivas.

## Abordagem

| Componente | Escolha inicial |
|---|---|
| Ambiente | [`gym-super-mario-bros`](https://github.com/Kautenja/gym-super-mario-bros) sobre [`nes-py`](https://github.com/Kautenja/nes-py) |
| Observação | Quadros em escala de cinza, redimensionados, com empilhamento de 4 quadros e *frame skip* |
| Ações | Conjunto reduzido de botões (`SIMPLE_MOVEMENT`) |
| Algoritmos | PPO e DQN (Stable-Baselines3) |
| Recompensa | Padrão do ambiente (progresso horizontal, tempo, morte), com variações a testar |
| Métricas | Recompensa média por episódio, distância máxima (`x_pos`), taxa de conclusão da fase |

As escolhas acima são o ponto de partida e podem mudar conforme os experimentos.

## Estrutura do repositório

```
mario-rl-agent/
├── README.md
├── requirements.txt
├── .gitignore
├── src/            # código: ambiente, wrappers, treino e avaliação
├── configs/        # hiperparâmetros dos experimentos
├── models/         # pesos treinados para execução local
├── results/        # curvas, tabelas e vídeos dos experimentos
├── docs/           # artigo, slides e figuras
└── notebooks/      # análises exploratórias
```

## Instalação

Requer Python 3.10 ou superior.

```bash
git clone https://github.com/RebekaLima-eng/mario-rl-agent.git
cd mario-rl-agent

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
```

> Alguns pacotes (`nes-py`) compilam código C++ e, no Windows, exigem as *Build Tools* do Visual Studio.

## Como usar

Os scripts abaixo serão adicionados em `src/` durante o desenvolvimento.

```bash
# Treinar
python src/train.py --config configs/ppo_base.yaml

# Avaliar um checkpoint
python src/evaluate.py --model models/ppo_base.zip --episodes 20

# Gravar um episódio
python src/record.py --model models/ppo_base.zip --out results/ppo_base.mp4
```

## Experimentos e resultados

*A preencher após os treinos.*

| Experimento | Algoritmo | Passos de treino | Recompensa média | `x_pos` máx. | Fase concluída |
|---|---|---|---|---|---|
| baseline | PPO | – | – | – | – |
| variação de recompensa | PPO | – | – | – | – |
| comparação | DQN | – | – | – | – |

## Entregáveis da disciplina

- [ ] Artigo no template da disciplina: Introdução, Metodologia, Resultados, Análise dos resultados, Considerações finais e Referências (ABNT)
- [ ] Vídeo de apresentação do trabalho (seminário)

## Roadmap

- [ ] Configurar ambiente e validar a execução do jogo
- [ ] Implementar wrappers de observação
- [ ] Treinar baseline com PPO
- [ ] Treinar baseline com DQN
- [ ] Testar variações de recompensa e hiperparâmetros
- [ ] Avaliar em fases não vistas no treino (generalização)
- [ ] Escrever o artigo e gravar o vídeo

## Referências

- MNIH, V. et al. Human-level control through deep reinforcement learning. *Nature*, v. 518, p. 529-533, 2015.
- SCHULMAN, J. et al. Proximal Policy Optimization Algorithms. *arXiv:1707.06347*, 2017.
- SUTTON, R. S.; BARTO, A. G. *Reinforcement Learning: An Introduction*. 2. ed. MIT Press, 2018.
- KAUTENJA. *gym-super-mario-bros*. GitHub. Disponível em: https://github.com/Kautenja/gym-super-mario-bros.
- RAFFIN, A. et al. Stable-Baselines3: Reliable Reinforcement Learning Implementations. *Journal of Machine Learning Research*, v. 22, 2021.

## Aviso sobre direitos autorais

*Super Mario Bros.* é propriedade da Nintendo. O código do agente e os pesos treinados são disponibilizados para fins educacionais. A ROM e os binários usados na execução local ficam em `Jogo_base/`.

## Autora

**Rebeka Lima**, Engenharia Elétrica, UFPE.
GitHub: [@RebekaLima-eng](https://github.com/RebekaLima-eng)
