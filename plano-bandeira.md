# Plano de treinamento: levar Mario à bandeira do 1-1

Objetivo: um agente treinado que, partindo do início do Mundo 1-1 no remaster, chegue à bandeira de forma consistente. Este plano parte do que os treinos de 26 e 27/11/2026 mostraram e prioriza o caminho mais curto até esse resultado nesta máquina (i3 com 2 núcleos, sem GPU, cerca de 15 decisões/s por jogo e 2 jogos em paralelo).

---

## 1. Onde estamos

| Fato | Fonte |
| --- | --- |
| Nas 6.872 tentativas de treino da etapa 1 (DQN, 100 mil decisões por execução), Mario chegou à bandeira **7 vezes**. A primeira foi na decisão 27.221. | `results/runs/dqn-*-s[01]-alvo2000/monitor.csv` |
| Na avaliação final (30 episódios por execução), **nenhum** agente chegou. A melhor distância média foi 1.060 px (R1, semente 0), de 3.133 px. | `avaliacao-modelo.csv` |
| As mortes se concentram em 4 pontos: **~250–300 px** (1.851 + 945 mortes), **~650 px** (901), **~1.100 px** (1.237) e **~1.350 px** (472). Na segunda metade do treino, os mesmos 4 pontos seguem como os mais comuns. | análise dos `monitor.csv` |
| Os episódios "Sem avanço" (Mario parado) ficam em ~550–700 px, provavelmente diante dos canos altos. | idem |
| **Um roteiro fixo, sem rede, termina a fase**: "Correr + pulo" em 8 de cada 10 decisões e "Direita" nas outras 2 chegam à bandeira em 416 decisões. | teste de 27/11 |
| O PPO do post de referência (lr 3e-6, 300 mil decisões) está rodando desde 06:38, com média de 650–680 px nas primeiras 5.800 decisões. Com lr 3e-6, a política muda muito devagar. | `ppo-RA-s*-artigo` |

**Diagnóstico:** a fase é fácil para uma política que corre e pula quase sempre, e o conjunto de 6 ações basta. O problema é **exploração e crédito**. Cada obstáculo exige uma sequência curta e precisa de ações, os agentes raramente passam dos 4 pontos acima, e o pouco que aprendem depois deles se perde entre milhares de mortes nos primeiros obstáculos. Mais decisões do mesmo treino ajudam pouco por hora de máquina.

---

## 2. Estratégia em 4 fases

Cada fase só começa se a anterior não tiver atingido o critério de sucesso (seção 3). As fases 1 e 2 são as que mais provavelmente resolvem o problema, e as mais baratas.

### Fase 0: conferir os modelos que já existem (cerca de 20 min, sem treino)

Os DQN chegaram à bandeira no treino perto das decisões 27 mil, 39 mil, 85 mil e 90 mil. Como o jogo é determinístico, um checkpoint salvo logo depois de uma dessas chegadas pode repetir o percurso com ação gulosa.

- Rodar cada checkpoint das 8 execuções da etapa 1 uma vez, com ação gulosa (ε = 0), sem início aleatório e no modo rápido: são 168 episódios.
- Se algum chegar à bandeira, ele já é um resultado (não robusto) e uma boa fonte de demonstrações para a fase 1.
- Implementar: `--epsilon 0 --sem-noop` no modo `avaliar`, e uma opção no `estudo.py` que avalia todos os checkpoints.

### Fase 1: demonstrações + clonagem de comportamento (cerca de 1 h)

Aprendizado supervisionado: a rede aprende a imitar pares (imagem → ação) de episódios que chegaram à bandeira.

1. **Demonstrações** (`results/demos/`):
   - do roteiro fixo, com 0 a 30 decisões "Parar" sorteadas no início, para variar a posição dos inimigos em relação a Mario (umas 20 demonstrações, ~8 mil pares);
   - de partidas suas no modo `jogar` (10 a 20 chegadas à bandeira). O mod precisa passar a enviar os botões pressionados, que o Python converte para a ação mais próxima das 6;
   - dos episódios que chegaram à bandeira na fase 0, se houver.
2. **Treino supervisionado** da mesma rede do PPO (NatureCNN, projeção de 512 unidades), por entropia cruzada entre a ação da demonstração e a política. Leva minutos em CPU.
3. **Avaliação** como na seção 3.

Por que deve funcionar: a política imitada já começa sabendo correr e pular nos pontos certos, e o jogo determinístico reduz a variedade de situações. Limitação conhecida: a clonagem erra em estados que as demonstrações não cobrem. Se Mario sair da trajetória, ele pode não se recuperar. A fase 2 corrige isso.

### Fase 2: ajuste fino por PPO a partir da clonagem (cerca de 2 h)

- PPO inicializado com os pesos da fase 1, recompensa R1 (só avanço, a melhor da etapa 1 até agora) mais um bônus de bandeira (+15) e penalidade de morte (−5).
- Hiperparâmetros usados em implementações de PPO que concluem fases de Mario: lr 1e-4, γ 0,9, GAE λ 1,0, `ent_coef` 0,01, clip 0,2, `n_steps` 512, lote 64, 10 épocas.
- **2 jogos no mesmo PPO** (`SubprocVecEnv`), um por núcleo: mais variedade de dados pelo mesmo custo das 2 execuções paralelas de hoje.
- Taxa de aprendizado menor no início (1e-5 nas primeiras 20 mil decisões), para não apagar o que a clonagem ensinou.
- Orçamento: 100 mil decisões (≈ 1 h com 2 jogos a ~30 decisões/s somadas), com checkpoints a cada 5% para o vídeo.

### Fase 3, se as anteriores não bastarem: RL com currículo (cerca de 5 h)

- **Partidas do meio da fase:** usar o checkpoint do próprio jogo (o ponto de retomada do meio do 1-1) para começar metade dos episódios adiante dos obstáculos de 250 a 1.100 px. O agente pratica a segunda metade sem precisar passar sempre pela primeira. Antes, verificar no código do jogo (`Checkpoint.passed_checkpoints`) como ativá-lo pelo mod. Alternativa: começar episódios em posições gravadas da trajetória do roteiro fixo, que se sabe que são seguras.
- PPO com os hiperparâmetros da fase 2 e 2 jogos, 500 mil decisões, com a avaliação sempre partindo do início da fase.
- Para o DQN, se for retomado: replay de n passos (n = 3) e o mesmo currículo.

---

## 3. Critério de sucesso

| Nível | Critério | Avaliação |
| --- | --- | --- |
| Mínimo | Uma partida com ação gulosa, do início, chega à bandeira | 1 episódio, ε = 0, sem início aleatório |
| Robusto | ≥ 50% dos 30 episódios chegam à bandeira | 30 episódios com 0 a 30 decisões "Parar" no início; PPO com a ação sorteada da política |
| Ideal | ≥ 90% no teste robusto | idem |

Sempre registrar também a distância média e onde terminam os episódios que não chegam (os 4 pontos da seção 1), para ver qual obstáculo cada fase resolveu.

---

## 4. Tempo e ordem

| Passo | Tempo de máquina | Tempo seu |
| --- | --- | --- |
| Decidir sobre o PPO do post, que está rodando (seção 6) | – | agora |
| Fase 0 | ~20 min | – |
| Implementação das fases 1 e 2 (gravação de demonstrações, clonagem, PPO com 2 jogos e pesos iniciais) | – | ~meio dia meu |
| Gravar demonstrações jogando | – | ~20 min |
| Fase 1 | ~15 min | – |
| Fase 2 | ~1 a 2 h | – |
| Fase 3 (se precisar) | ~5 h | – |

Na melhor hipótese, Mario chega à bandeira de forma robusta **no mesmo dia**, contra as ~18 h que restavam do estudo de recompensas.

---

## 5. Riscos

| Risco | Mitigação |
| --- | --- |
| A clonagem decora uma trajetória e falha com o início aleatório | Demonstrações com início variado e humanas; fase 2 |
| O ajuste fino do PPO apaga a clonagem nas primeiras atualizações | lr baixa no começo; comparar com o checkpoint da fase 1 e manter o melhor |
| O checkpoint do meio da fase não é acionável pelo mod | Começar em posições da trajetória do roteiro |
| As ações do jogador não batem com as 6 ações do agente | Converter para a ação mais próxima e descartar quadros ambíguos |

---

## 6. Relação com o artigo e com o que está rodando

- **PPO do post (rodando desde 06:38, término ≈ 12:10):** com lr 3e-6, é improvável que chegue à bandeira em 300 mil decisões, e ele ocupa os 2 núcleos. Recomendação: **parar agora** e liberar a máquina para as fases 0 a 2. Os checkpoints já salvos ficam para o artigo.
- **Estudo de recompensas:** as 8 execuções concluídas (2 sementes por recompensa) entram no artigo como estudo reduzido, informando que só 2 sementes foram usadas.
- **Para o artigo:** o caminho "demonstrações → clonagem → PPO" acrescenta aprendizado supervisionado ao trabalho, um tema da disciplina, e dá uma comparação natural: RL puro (etapa 1 e PPO do post) contra RL com demonstrações, em decisões até a primeira bandeira e na taxa de conclusão.
- **Vídeo:** as fases 1 e 2 também salvam 21 checkpoints cada, e o modo `assistir` funciona com elas.

---

## 7. Comandos

```bash
# Fase 0: cada checkpoint uma vez, com ação gulosa, anotado em <execução>/assistir-<data>.md
.venv/bin/python -m src.remaster.run assistir --run dqn-R0-s0-alvo2000 --rapido

# Fase 1: demonstrações (salvas em results/demos/, só as que chegam à bandeira)
.venv/bin/python -m src.remaster.run gravar --fonte roteiro --episodes 20 --rapido
.venv/bin/python -m src.remaster.run gravar --fonte humano --episodes 10      # você joga: setas, Z pula, X corre
.venv/bin/python -m src.remaster.run gravar --fonte modelo --model results/runs/.../checkpoints/modelo_N_steps.zip --episodes 5 --rapido
.venv/bin/python -m src.remaster.run clonar --nome bc-mario                 # imitação, sem abrir o jogo
.venv/bin/python -m src.remaster.run avaliar --model results/runs/bc-mario/modelo.zip --noop-max 0 --deterministico --episodes 1 --rapido
.venv/bin/python -m src.remaster.run avaliar --model results/runs/bc-mario/modelo.zip --rapido   # teste robusto

# Fase 2: PPO a partir da clonagem, 2 jogos no mesmo treino
.venv/bin/python -m src.remaster.run treinar --perfil mario --init results/runs/bc-mario/modelo.zip \
    --reward R1 --jogos 2 --steps 100000 --rapido
```

- `gravar --fonte humano` usa o modo manual: o mod envia os botões pressionados e cada quadro vira a ação mais próxima das 6. Combinações com esquerda viram "Esquerda". Pulo sem direita não existe entre as 6 ações, e esses quadros são descartados.
- `--jogos 2` roda 2 jogos no mesmo PPO, em threads, sem processo extra. O painel mostra o primeiro jogo, e os monitores ficam em `monitor.csv` e `monitor-2.csv`.
- O perfil `mario` usa lr 1e-5 nas primeiras 20 mil decisões e 1e-4 depois, para o PPO não apagar a clonagem logo nas primeiras atualizações.

---

## 8. Resultados (27/11/2026)

| Agente | Teste mínimo (1 partida gulosa, início fixo) | Teste robusto, ação mais provável (30 episódios, 0–30 "Parar" no início) | Teste robusto, ação sorteada da política |
| --- | --- | --- | --- |
| DQN da etapa 1 (197 checkpoints, fase 0) | nenhum chegou (melhor: 2.108 px) | – | – |
| **Clonagem do roteiro** (`bc-roteiro`, fase 1) | **bandeira, 416 decisões** | **30/30 (100%)** | 27/30 (90%) |
| Clonagem + PPO, 100 mil decisões (`ppo-R1-s0-mario-bc`, fase 2) | – | **30/30 (100%)** | 17/30 (57%) |

- **Objetivo atingido:** com a ação mais provável, Mario chega à bandeira em 100% dos episódios com início aleatório, tanto pela clonagem quanto pela clonagem + PPO.
- **O PPO não acrescentou nada mensurável.** Com a ação mais provável, os dois ficam em 100%. Com a ação sorteada, o ajuste fino caiu de 90% para 57%, porque a política ficou um pouco menos concentrada (entropia ~0,01 em vez de ~0) e os sorteios fora do roteiro matam Mario nos mesmos pontos de sempre (~270 px, ~556 px, ~860 px). No treino, a taxa ficou estável (77%) do começo ao fim, sem tendência de melhora.
- Uma primeira tentativa de ajuste fino com bônus de entropia 0,01 e 10 épocas desfez a clonagem: caiu para 12–43% em 17 mil decisões (`ppo-R1-s0-mario-bc-entropia/`).
- **Para o artigo:** quem resolve a fase é a imitação (aprendizado supervisionado), não o reforço. Com o orçamento desta máquina, o RL puro (DQN da etapa 1, PPO do post) não chegou à bandeira de forma confiável. O RL a partir da clonagem manteve o resultado, mas não o melhorou. É uma conclusão honesta e útil: as demonstrações resolvem o problema de exploração que o RL puro não resolveu.
- **Execução sem janelas:** `./oculto.sh <comando>` roda os jogos num KWin sem tela (`kwin_wayland --virtual`). A clonagem chegou à bandeira em 416 decisões também por esse caminho, então a imagem é a mesma.
