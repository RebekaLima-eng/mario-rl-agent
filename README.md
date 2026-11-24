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
├── models/         # checkpoints treinados (não versionados)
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

*Super Mario Bros.* é propriedade da Nintendo. Este repositório contém apenas código próprio, com fins educacionais. ROMs e binários do jogo **não** são versionados.

## Autora

**Rebeka Lima**, Engenharia Elétrica, UFPE.
GitHub: [@RebekaLima-eng](https://github.com/RebekaLima-eng)
