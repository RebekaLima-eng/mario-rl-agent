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

---

## 9. Reforço puro chega à bandeira (27–28/11/2026, PC novo)

PPO **sem imitação** (`ppo-R0-s0-mario-direita`, partes 1 a 3): recompensa R0, 5 ações (sem "Esquerda"), perfil `mario` (γ 0,9, GAE λ 1,0, `n_steps` 512 por jogo, lote 64, 10 épocas, clip 0,2), inícios aleatórios de 0 a 30 decisões "Parar".

| Parte | Decisões | Jogos em paralelo | lr / entropia | Bandeiras no treino |
| --- | --- | --- | --- | --- |
| 1 (PC antigo, i3) | 0 → 249 mil | 2 | 1e-4 / 0,01 | 2,4% |
| 2 (Ryzen 5 5500) | 240 mil → 2,14 mi | 16 | 1e-4 / 0,01 | 4% → ~76% (estabilizou) |
| 3, refinamento | 2,14 mi → | 16 | **3e-5 / 0,001** | ~83% → **~94%** |

Avaliação (início com 0 a 30 "Parar" sorteadas):

| Checkpoint | Ação mais provável | Ação sorteada |
| --- | --- | --- |
| 540 mil | 5/30 | 14/30 |
| 940 mil | 19/30 | 15/30 |
| 1,34 mi | 24/30 | 21/30 |
| 1,69 mi | 22/30 | 19/30 |
| 2,09 mi | 17/30 | 22/30 |
| 2,49 mi (parte 3) | 30/30; 100/100 | 28/30; 95/100 |
| **2,94 mi (parte 3)** | **30/30; 100/100** | **30/30; 98/100** |

- **Critério ideal (≥ 90%) atingido só por reforço.** Modelo final em `models/ppo-rl-puro-bandeira.zip` (= `parte3/checkpoints/modelo_2940000_steps.zip`). O treino foi encerrado em 28/11, com a taxa estável em ~95% no treino.
- **O que fez a diferença:** (1) 16 jogos em paralelo, ou seja, 8.192 decisões por atualização e episódios mais variados, gradiente menos ruidoso; (2) volume: ~2 milhões de decisões, que no PC antigo levariam ~30 h; (3) **recozimento** da taxa de aprendizado e da entropia quando o treino estabilizou. Com lr 1e-4 fixa, a política gulosa oscilava entre 57% e 80% de um checkpoint para outro. Com lr 3e-5 e entropia 0,001, ela passou a explorar o que já sabia (exploração × explotação).
- Falhas restantes, com ação sorteada: 2 em 100 no checkpoint de 2,94 mi (no de 2,49 mi, mortes em ~1.735 px). Antes do refinamento, a gulosa também travava na escada final (~2.900 px, "Sem avanço") e morria em ~1.372, ~1.772 e ~1.911 px.
- **Para o artigo:** isso corrige a conclusão da seção 8. Com orçamento suficiente e paralelismo, o RL puro resolve a fase. A imitação chega lá com ~8 mil pares e minutos de CPU, enquanto o RL precisa de ~3 milhões de decisões (~7 h neste PC). É a troca clássica entre eficiência de amostras e necessidade de demonstrações.
- **Velocidade no PC novo:** a coleta escala até ~16 jogos (1: 114, 6: 190, 12: 246, 16: 263, 20: 266 decisões/s). A atualização do PPO custa ~0,25 ms por amostra por época, e o treino real fica em ~117 decisões/s. Os recursos do jogo precisam estar em `~/.local/share/SMB1R/` (`baserom.nes` + `resource_packs/BaseAssets`). Sem eles, cada jogo extrai tudo de novo ao abrir e mostra o aviso de recursos corrompidos.
- `run.py treinar --model ... --lr X --ent Y` retoma com taxa de aprendizado e entropia novas. Sem `--lr`, o aquecimento do perfil `mario` (1e-5) se repetiria em cada retomada.

---

## 10. Ablações (28/11/2026)

Fila em `results/fila-tempo-curto.sh` (log em `results/fila-tempo-curto.log`). Avaliação: 100 episódios, 0 a 30 "Parar" no início.

**Recozimento × taxa fixa**, a partir do mesmo checkpoint (2,14 mi), 800 mil decisões cada:

| Braço | Ação mais provável | Ação sorteada |
| --- | --- | --- |
| lr 1e-4 / entropia 0,01 fixas (`ablacao-lr-fixa`) | 96/100 | 86/100 |
| lr 3e-5 / entropia 0,001 (`parte3`, 2,94 mi) | 100/100 | 98/100 |

O recozimento ajuda sobretudo a política sorteada (12 falhas contra 2, teste exato de Fisher bilateral p = 0,003). Com a ação mais provável, a diferença (4 contra 0) não é significativa (p = 0,12). **Correção da seção 9:** com taxa fixa, o agente também continuou melhorando. O salto de ~76% para ~95% vem em parte de mais treino, e o recozimento soma a concentração final da política.

**2 × 16 jogos**, a partir do mesmo checkpoint (240 mil), 300 mil decisões cada:

| Braço | Ação mais provável | Ação sorteada | Bandeiras no treino (últimas ~100 mil) |
| --- | --- | --- | --- |
| 2 jogos (`ablacao-2jogos`) | 17/100 | 22/100 | ~13% |
| 16 jogos (`parte2`, 540 mil) | 24/100 | 37/100 | ~42% |

Com o mesmo número de decisões, 16 jogos aprendem mais rápido (sorteada: Fisher p = 0,03; ação mais provável: p = 0,29, não significativo). A velocidade em decisões/s foi parecida (~91 contra ~117), então o ganho vem principalmente dos dados: cada atualização usa 8.192 decisões de 16 episódios diferentes, contra 1.024 de 2, e o gradiente fica menos ruidoso e menos correlacionado. Ressalva: o tamanho do lote de atualização muda junto com o número de jogos (`n_steps` 512 por jogo), então o efeito é de "16 jogos com rollout de 8.192", não só do número de jogos.

---

## 11. Três sementes do PPO e comparação com o DQN (28–29/11/2026)

Protocolo fixo para as sementes 1 e 2, do zero: 2 mi de decisões (lr 1e-4, entropia 0,01) e mais 1 mi de recozimento (lr 3e-5, entropia 0,001). Tudo com 16 jogos, R0, 5 ações e 0 a 30 "Parar" no início. Avaliação com 100 episódios.

| PPO puro | Mais provável, 2 mi | Mais provável, 3 mi | Sorteada, 2 mi | Sorteada, 3 mi |
| --- | --- | --- | --- | --- |
| Semente 0 (em partes; recozida em 2,14 mi) | — | 100 | — | 98 |
| Semente 1 | 92 | **100** | 62 | **97** |
| Semente 2 | 86 | **96** | 78 | **97** |
| **Média** | | **98,7** | | **97,3** |

- As três sementes passam do critério ideal (≥ 90%). O caminho varia muito: no treino, a semente 1 estava em ~79% aos 2 mi e a semente 2 empacou em ~42–47%. O recozimento tirou as duas do platô e todas convergiram.
- A primeira avaliação sorteada da semente 1 deu 16/100. Depois de um episódio "Sem avanço", o jogo deixou de responder e o agente ficou parado no primeiro cano em 82 episódios seguidos (`aval100-final-sorteada-travou.csv`). Refeita, deu 97/100. Correção em `env.py`: depois de dois "Sem avanço" seguidos, o jogo é reaberto em vez de reiniciado por dentro.

**DQN nas mesmas condições** (`dqn-R0-s0-16jogos-3mi`, `results/fila-dqn.sh`): Double + Dueling, 16 jogos, 3 mi decisões, replay de 100 mil, alvo a cada 2.000, ε até 0,05, R0, 5 ações, semente 0.

| | Bandeiras (100 ep.) | Mortes | Sem avanço |
| --- | --- | --- | --- |
| DQN, ε = 0 | 44 | 14 | 42 (32 em ~2.956 px, na escada final) |
| DQN, ε = 0,05 | 53 | 47 | 0 |
| PPO, semente 2 (a pior), mais provável | 96 | | |

- No treino, o DQN subiu devagar e sem parar: 2,7% (0,4 mi), 12,5% (1 mi), 24,8% (2 mi), ~31% (2,7–3 mi). Ainda não estabilizou.
- Com o mesmo orçamento, o PPO é muito melhor (96 × 44 na ação mais provável, Fisher p ≈ 6e-17; 97 × 53 sorteada, p ≈ 6e-14). O PPO **sem** recozimento, aos 2 mi, já supera o DQN aos 3 mi (86 × 44, p ≈ 5e-10).
- Falha típica do DQN guloso: chega à escada final e fica empurrando o degrau, porque os valores Q das ações quase empatam e o argmax repete a mesma ação. Com ε = 0,05, o acaso tira o agente do laço, mas mata em outros pontos.
- **Interpretação (hipótese, não testada):** o PPO aproveita melhor os 16 jogos. Cada atualização usa 8.192 decisões novas e de política atual. O DQN faz 4 passos de gradiente com lote de 32 a cada 16 decisões e aprende com experiências antigas do replay. Ressalvas: o DQN tem uma semente só, não teve recozimento e não teve seus hiperparâmetros ajustados para 16 jogos.
- Figura: `results/figuras/eficiencia-amostras.png` (gerada por `notebooks/fig_eficiencia.py`).

---

## 12. Tentativa do Mundo 1 completo (29–30/11/2026), encerrada

Ideia: treinar a 1-2, a 1-3 e a 1-4 a partir do melhor modelo da 1-1 (semente 0), com o mesmo protocolo (2 mi + 1 mi recozido). Fila em `results/fila-mundo1.sh`, log em `results/fila-mundo1.log`. **Encerrada a pedido em 30/11: o projeto fica com o 1-1.**

- **Infraestrutura (fica no código):** `--fase 1-1|1-2|1-3|1-4` escolhe a fase (variável `MARIO_RL_LEVEL` no mod). A vitória no castelo (1-4) vem do sinal `axe_touched`. O mod também envia `y` e o nome da cena. Em `env.py`, um recuo de x maior que 100 px sem morte conta como teleporte por cano e a distância continua.
- **Sem transferência direta:** o modelo da 1-1 morre logo no começo da 1-3 e da 1-4 e trava na 1-2.
- **1-2** (~3,4 mi de decisões, 0 bandeiras): no fim, metade dos episódios corre pelo teto até a Warp Zone. Ali só se entra nos canos apertando para baixo, ação que o agente não tem, então ele fica preso na parede (x ≈ 2.824). A outra metade empurra o cano de saída lateral (x ≈ 2.428) sem entrar. Quando entra, o jogo o leva a x ≈ 1.232 e reinicia o relógio. Antes da correção de teleporte, isso não dava recompensa. O treino extra parou quando um jogo ficou 90 s sem responder (`TimeoutError`).
- **1-3** (~1,5 mi, 0 bandeiras): quase todos os episódios terminam caindo perto de 700 px.
- **Próximos passos, se alguém retomar:** (1) tratar `TimeoutError` em `env.step` reabrindo o jogo em vez de derrubar o treino; (2) na 1-2, encerrar o episódio como fracasso no teto depois do cano de saída, para tirar o atalho falso; (3) dar a partida com demonstrações (clonagem) na 1-2 e na 1-3, depois reforço.

## 13. Mundo 1 completo por reforço puro (30/11–04/12/2026)

A tentativa da seção 12 foi retomada a pedido: **as quatro fases do Mundo 1 chegam ao fim por reforço puro (PPO), sem clonagem nem demonstrações.** Só mudaram o ambiente, a recompensa e o currículo de partida.

| Fase | Modelo | Gulosa (100 ep.) | Sorteada (100 ep.) |
|------|--------|------------------|--------------------|
| 1-1 | `models/ppo-rl-puro-bandeira.zip` | 100/100 (seção 9) | 98/100 |
| 1-2 | `models/ppo-rl-puro-1-2.zip` | **100/100** | 92/100 |
| 1-3 | `models/ppo-rl-puro-1-3.zip` (avaliar com `--pulo-completo`) | **100/100** | 81/100 |
| 1-4 | `models/ppo-rl-puro-1-4.zip` | **95/100** | 90/100 |

Ações: `--acoes direita` (RIGHT_ONLY, 5 ações). Recompensa R0 (avanço/16 − 0,01; −5 na morte; +15 na bandeira/machado) com `--punir-parado`. Log completo em `results/fila-mundo1.log`; filas em `results/fila-mundo1[c-i].sh`.

**O que destravou cada fase**

- **1-2:** (1) o mod ignorava a cena `UndergroundExit.tscn` (a área da bandeira depois do cano final), então o agente nunca via a bandeira; (2) subir em cima do cano de saída é beco sem saída sem a ação "esquerda" e passou a contar como morte; (3) partidas sorteadas na zona dos elevadores (2050–2450 px) e, principalmente, **partidas já em movimento** (1550–2450 px, 130–170 px/s): parado antes dos elevadores ele já vencia 85%, mas chegando correndo da largada morria.
- **1-3:** a subida da árvore alta (~600 px) exige pousar no meio da plataforma estreita antes dela. (1) "Pulo completo" (`--pulo-completo`): enquanto o Mario sobe, o botão de pulo continua apertado, senão o pulo não alcança a árvore; (2) esse pulo sempre completo impedia o pulo curto em velocidade máxima, que é o que pousa no meio da plataforma. Ficou assim: **a ação 2 (pulo sem corrida) é o pulo completo, a ação 3 (pulo+corrida) tem altura variável** (a política já usava a 3 no fim do platô e nunca a 2); (3) partidas em movimento de 220 a 2300 px; (4) entropia 0,05 por um tempo para explorar, depois de volta a 0,02.
- **1-4:** funcionou com o protocolo normal; o que faltava era recozer mais (blocos de 1 mi com lr 3e-5 e entropia 0,001: 81 → 80 → 85 → 95/100).

**Ferramentas novas (env.py / mod)**

- `--partida-aleatoria P`: currículo de partida. Uma fração das partidas começa num x sorteado (o mod procura o chão por raio e reposiciona a câmera). Parte delas cai pouco antes de mortes recentes; `SPAWN_ZONE` foca um trecho por fase; `SPAWN_AIR` dá partida já em movimento (`spawn_air` no comando de reinício). Só no treino.
- `--pulo-completo` (treino e avaliação), `--acoes-pegajosas P` (não ajudou).
- Regras de beco sem saída por fase contam como morte.

**Lições**

- **O estado de chegada importa mais que o lugar.** Partidas paradas ensinam o trecho, mas não passam para a largada; partidas com a velocidade de quem chega correndo é que transferiram (1-2 e 1-3).
- **O treino subestima a política gulosa.** Com sorteio e entropia, o treino mostrava ~50%, e a gulosa já fazia ~77% (23/30) na 1-2 e na 1-3. Recozer a partir daí levou as duas a 100/100 em um bloco. Recozer uma política ainda fraca (1-3 com 1% no treino) seria tempo perdido.
- **Medir antes de mexer.** As probabilidades da política no ponto crítico mostraram que ela nunca escolhia a ação 2 no fim do platô (0,00): bastou trocar o papel das ações de pulo para a passagem da árvore saltar de 1% para 10% e depois para 64%.
- Com o PC inteiro (24 jogos, 12 threads), ~230 mil decisões/h; com duas fases dividindo, ~180 mil cada.
