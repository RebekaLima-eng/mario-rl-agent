# Plano de treinamento: efeito do desenho da recompensa em DQN e PPO no Mundo 1-1

Este plano executa no remaster (*Super Mario Bros. Remastered*, com o mod `src/remaster/mod/`) o estudo descrito em `artigo_reward_shaping_mario.md`. Primeiro, o DQN é treinado com quatro recompensas. Depois, o DQN com a melhor delas é comparado ao PPO sob o mesmo orçamento de decisões. Nenhum treino deste plano foi executado até agora.

---

## 1. Do artigo para o remaster

O artigo foi escrito para o `gym-super-mario-bros` (NES). O projeto usa o remaster, então alguns itens mudam. Essas mudanças precisam constar na versão final do artigo (seção 9).

| Item do artigo | No remaster | Efeito no estudo |
| --- | --- | --- |
| Fase 1-1 do `gym-super-mario-bros` | Mundo 1-1 do remaster, aberto pelo mod | Trocar a referência KAUTEN (2018) pelo remaster e pelo mod |
| SIMPLE_MOVEMENT (7 ações) | 6 ações: Parar, Direita, Direita + pulo, Correr + pulo, Correr, Esquerda | Não há "só pulo". As ações com pulo são as de índices 2 e 3 |
| Cinza, 84×84, *frame skip* 4, 4 quadros | Igual. O mod também recorta os 23% superiores (HUD) | Nenhum |
| Recompensa nativa (Δx + relógio + morte) | Não existe no remaster. R0 passa a ser a recompensa do projeto (seção 3) | O custo por decisão faz o papel do relógio |
| Fim do episódio | Morte, bandeira, 150 decisões sem avanço ou 1.800 decisões | Igual para todas as execuções |
| Velocidade | 15 decisões/s em tempo real; **cerca de 48 no modo rápido** (seção 6) | O orçamento por execução é limitado (seção 6) |

---

## 2. Temas do artigo: o que fica

| Tema | Decisão | Motivo |
| --- | --- | --- |
| Double DQN + dueling | **Fica** (`src/remaster/dqn.py`) | Núcleo da parte de redes neurais e de RL baseado em valor |
| Prioritized Experience Replay | **Fora**, como o artigo já propõe | Misturaria efeitos e custa CPU |
| PPO (SB3) | **Fica** | Contraste entre métodos baseados em valor e em política |
| R0 a R3 | **Fica** (`src/remaster/rewards.py`) | Núcleo do estudo |
| Recompensa sem recorte e na mesma escala | **Fica** | Recortar em {−1, 0, +1}, como faz o MarioRL, apagaria a diferença entre as variantes |
| 5 sementes | **Fica se o orçamento permitir**. Plano B: 3 sementes | Ver seção 6 |
| Mann-Whitney + Holm em todos os pares | **Muda** para 3 comparações contra R0 | Com 5 contra 5, o menor p possível é cerca de 0,008. Com Holm em 6 pares, só uma separação perfeita fica abaixo de 0,05 |
| AG/PSO para hiperparâmetros | **Trabalho futuro** | Cada avaliação seria um treino inteiro, inviável nesta máquina |

---

## 3. Recompensas (`src/remaster/rewards.py`)

A unidade é 1 ponto por 16 px de **novo** avanço além do x máximo do episódio. Voltar e passar de novo pelo mesmo trecho não conta. Nenhuma variante usa recorte nem normalização adaptativa.

| Variante | Definição por decisão | Parâmetros |
| --- | --- | --- |
| R0 base | avanço/16 − 0,01 − 5·morte + 15·bandeira | É a recompensa que o projeto já usa |
| R1 só avanço | avanço/16 | – |
| R2 com marcos | R0 + 5 ao cruzar pela 1ª vez cada 10% da fase + 15 extra na bandeira | Fase com 3.133 px (episódio vencedor em `logs/`); 9 marcos |
| R3 armadilha | R0 + 0,5 por decisão com pulo (ações 2 e 3) | 0,5 ≈ metade do avanço por decisão correndo |

- Os bônus de R2 e R3 são **provisórios**. O piloto confere se o bônus da R3 é tentador sem dominar a recompensa (por exemplo, se ficar parado pulando rende menos que avançar). Depois disso, os valores ficam fixos.
- Testes em `tests/test_remaster.py` garantem que R0 é idêntica à recompensa antiga e que cada bônus só aparece onde deve.
- Para o artigo: Δx sobre o máximo do episódio não é *shaping* por potencial no sentido de Ng, Harada e Russell (1999), porque depende do histórico. A R3 também não é. Por isso, as duas podem mudar a política ótima, e é esse risco que a R3 mede.

---

## 4. Rede neural

### 4.1 Estrutura (igual nos dois algoritmos)

```
Entrada 4×84×84 (cinza, /255)
Conv 32 filtros 8×8, stride 4 + ReLU  → 32×20×20
Conv 64 filtros 4×4, stride 2 + ReLU  → 64×9×9
Conv 64 filtros 3×3, stride 1 + ReLU  → 64×7×7 = 3.136 valores
Densa 512 + ReLU ("Projeção")
├── PPO: 6 logits (política) e 1 valor (crítico)
└── DQN: V(s) (1 saída) e A(s,a) (6 saídas); Q = V + A − média(A)
```

### 4.2 É preciso mudar a rede que aparece na interface?

**Sim, uma única mudança: a projeção passa de 128 para 512 unidades.**

- O checkpoint atual (`models/ppo-remaster.zip`) usa `features_dim=128`, que aparece no painel como "7 de 128". O artigo especifica 512 e o DQN usa 512. Se o PPO ficasse com 128, a comparação DQN × PPO misturaria algoritmo e tamanho de rede.
- O `run.py` cria modelos novos com 512. O `ppo-remaster.zip` antigo continua abrindo com 128, porque o SB3 grava a arquitetura no arquivo. Ele serve de demonstração, mas não entra no estudo.
- O painel não precisa ser redesenhado. Ele escolhe as 7 unidades mais relevantes de cada camada e mostra "7 de 512" automaticamente. As colunas continuam Conv 3 → Projeção → Ações.
- Com o DQN, o painel funciona (`env.display_values`). A coluna Ações mostra os valores Q pelo ramo de vantagem, e as barras mostram softmax(Q), que **não é uma probabilidade de política**. Por isso, com DQN o título das barras passa a ser "Preferência das ações (softmax de Q)".
- As convoluções ficam como estão (NatureCNN), que é a rede citada pelo artigo (MNIH et al., 2015).

---

## 5. Hiperparâmetros iniciais (`src/remaster/run.py`)

| DQN | Valor |
| --- | --- |
| γ / Adam lr | 0,99 / 1e-4 |
| Replay | 50 mil transições, `optimize_memory_usage` (cerca de 1,4 GB) |
| Lote / `learning_starts` / `train_freq` | 32 / 10% do orçamento (até 10 mil) / 4 |
| Rede-alvo | cópia a cada 10 mil decisões (piloto: 2 mil × 10 mil) |
| ε | 1,0 → 0,05 nos primeiros 10% do orçamento |
| Perda / clip de gradiente | Huber / 10 |

| PPO | Valor |
| --- | --- |
| Ambientes | 1 (uma janela do jogo) |
| `n_steps` / `batch_size` / `n_epochs` | 64 / 32 / 4 (os valores atuais; piloto: 64 × 256) |
| lr / clip / `ent_coef` / γ / GAE λ | padrões do SB3: 3e-4 / 0,2 / 0 / 0,99 / 0,95 |

**Ajuste justo:** cada algoritmo testa exatamente 2 configurações no piloto (DQN: intervalo da rede-alvo; PPO: `n_steps`), com a mesma semente de piloto (99) e o mesmo orçamento. O artigo registra isso.

---

## 6. Orçamento de tempo

Medições com `run.py medir` (400 decisões com uma sequência fixa de ações, sem rede, semente 7; arquivos em `results/medicao/`):

| Configuração | Durante o jogo | Novo episódio | Média com reinícios |
| --- | --- | --- | --- |
| Tempo real, reabrindo o jogo a cada episódio (como era) | 15,0 decisões/s | 7 a 9 s | 6,4 decisões/s |
| Tempo real, reinício dentro do jogo | 15,0 decisões/s | 3,5 s | 8,7 decisões/s |
| **Modo rápido, reinício dentro do jogo, com painel** | **≈ 48 decisões/s** | **1,4 s** | **≈ 20 decisões/s** |
| Modo rápido, reinício dentro do jogo, sem painel | 46 decisões/s | 1,6 s | 18,7 decisões/s |

- **Física validada:** nas 4 configurações, as 400 posições de Mario e as 3 mortes saíram idênticas. O modo rápido e o reinício dentro do jogo não mudam o ambiente. O reinício também foi testado com Mario vivo (fim por limite de decisões).
- **Como funciona:** com `--fixed-fps 60`, cada quadro vale 1/60 s de física, sem esperar o relógio. Para um novo episódio, o mod chama `Global.reset_values()` (limpa os checkpoints da fase) e `reload_level()`, o mesmo caminho que o jogo usa após uma morte, passando pela tela "WORLD 1-1". Se isso falhar, o jogo é reaberto.
- **Painel:** praticamente não custa velocidade, então a fila abre o painel por padrão.
- **A medir no piloto:** o custo do aprendizado (passos de gradiente do DQN, atualizações do PPO). A estimativa é de 15 a 20 decisões/s em média, ou seja, 100 mil decisões em cerca de 1,5 a 2 h por execução e cerca de 40 a 50 h para as 25 execuções (20 de DQN na etapa 1 + 5 de PPO na etapa 2; o DQN da etapa 2 é reaproveitado).
- **Execuções em paralelo** (`estudo.py --paralelo N`, medido com `run.py medir`, 1 thread do PyTorch por jogo):

  | Jogos ao mesmo tempo | Decisões/s por jogo, durante o jogo | Soma |
  | --- | --- | --- |
  | 1 | 48 | 48 |
  | **2** | 29 e 30 | **59 (+23%)** |
  | 3 | 18, 18 e 19 | 55 |
  | 4 | 14, 14, 14 e 16 | 58 |

  O processador (i3-8130U) tem só 2 núcleos físicos, então o ganho do paralelo é modesto e para em 2. Com 3 ou 4, cada jogo fica mais lento e a soma não cresce. Com 4 DQN, a memória também não daria (cerca de 10 GB). A física continuou idêntica sob carga (0 diferenças em 400 decisões em cada jogo). Com o aprendizado, o ganho pode ser um pouco maior, porque um processo calcula a rede enquanto o outro joga. O piloto confirma.
- **Memória:** a fila só abre uma execução se a memória livre comportar o pico estimado dela (DQN cerca de 2,5 GB, PPO cerca de 1 GB) somado ao das que já rodam, com folga de 0,8 GB. Com cerca de 5,7 GB livres, cabem 2 DQN ou 3 a 4 PPO.
- **Recomendação:** `--paralelo 2`. Total estimado: cerca de 33 a 42 h de máquina, em vez de 40 a 52 h.
- Se o tempo não bastar, a ordem de corte é: reduzir o orçamento por execução, depois passar para 3 sementes. Nunca cortar uma variante inteira.

---

## 7. Avaliação e estatística

**Modo `avaliar`** (`run.py avaliar --model ... --reward ...`): roda episódios sem aprender e grava em `<execução>/avaliacao-modelo.csv` a distância máxima, a bandeira, a causa do fim, as decisões, a frequência de pulos e o retorno. Cada algoritmo é avaliado com a política que ele aprende: o **DQN com ação gulosa nos valores Q e ε = 0,05**, e o **PPO com a ação sorteada da própria política**. No piloto, avaliar o PPO pelo argmax deu resultados idênticos, episódio por episódio, para dois modelos diferentes. O argmax escolhia a mesma ação em todos os estados, então não refletia o que o PPO aprendeu (seção 8.1). Essa mudança precisa constar no artigo.

- O jogo é determinístico: a mesma sequência de ações produz a mesma trajetória (seção 6). Sem ε, os episódios de avaliação sairiam iguais. Por isso, cada episódio começa com 0 a 30 decisões "Parar" sorteadas (coluna `noops` do CSV).
- Avaliação final de cada execução: 30 episódios. As **curvas de aprendizado** vêm dos episódios de treino (`monitor.csv`: distância, bandeira e frequência de pulos por episódio), sem custo extra. Avaliações intermediárias de checkpoints (10 episódios cada) ficam opcionais, se sobrar tempo.
- As métricas vêm do estado do jogo, e não da recompensa de treino. Assim, elas são comparáveis entre variantes:

| Métrica | Definição fixada |
| --- | --- |
| Distância máxima média | média de `distance` na avaliação final |
| Taxa de conclusão | fração de episódios com `win` |
| Decisões até a 1ª conclusão | primeira decisão de treino em que um episódio termina na bandeira. Se nunca terminar, registrar "> orçamento" |
| Frequência de pulos | `jump_rate` médio na avaliação final (H2) |
| Desvio entre sementes | desvio-padrão da distância média por semente |

**Estatística:**
- média e IQM (média interquartil) com IC de 95% por *bootstrap* estratificado (biblioteca `rliable`, Agarwal et al., 2021);
- H1: 3 comparações (R1, R2 e R3 contra R0), Mann-Whitney com Holm. O menor p ajustado possível é 3 × 0,008 ≈ 0,024;
- H2: R3 > R0 em frequência de pulos (unilateral) e progresso de R3 ≤ R0;
- H3: DQN × PPO em distância, conclusão e desvio entre sementes;
- critério: p ajustado < 0,05. Com n = 5, exigir também ICs sem sobreposição é conservador demais;
- o piloto usa a semente 99. As sementes 0 a 4 ficam reservadas para o estudo.

---

## 8. Etapas

**Fase 0: preparação (sem treino)**
- [x] Variantes de recompensa R0 a R3 e testes
- [x] Double DQN + dueling com o mesmo tronco do PPO, e testes
- [x] Opções `--algo`, `--reward`, `--sem-painel` e modo `avaliar` no `run.py`
- [x] Painel funcionando com DQN (diagrama e barras)
- [x] *No-op* aleatório no início dos episódios de avaliação
- [x] Logs e modelos por execução em `results/runs/<algo>-<recompensa>-s<semente>/`
- [x] Checkpoints a cada 10 mil decisões
- [x] Título das barras do painel para DQN
- [x] Velocidade medida e física validada no modo rápido (seção 6)
- [x] Reinício do episódio dentro do jogo, sem reabrir o processo
- [x] Fila do estudo (`src/remaster/estudo.py` + `configs/estudo.toml`) e modo `avaliar` testado com um modelo sem treino

- [x] Execuções em paralelo com trava de memória (`--paralelo N`)
- [x] Todos os modelos guardados para o vídeo: 21 por execução (antes de aprender e a cada 5%), cerca de 13 GB no total (o modelo treinado inclui o estado do Adam: cerca de 27 MB no DQN e 20 MB no PPO), e o modo `assistir` (`estudo.py <etapa> --assistir`) mostra a evolução de cada execução e anota horário, modelo e resultado de cada episódio em `assistir-<data>.md`

**Para começar:** `.venv/bin/python -m src.remaster.estudo piloto --paralelo 2`. São 4 execuções de 20 mil decisões, em 2 rodadas de 2.

**Fase 1: piloto (semente 99), concluído em 26/11/2026, das 19:14 às 20:14**
- DQN e PPO com R0, 2 configurações cada, 20 mil decisões cada, 2 em paralelo.
- [x] Rede-alvo e `n_steps` fixados em `configs/estudo.toml` (seção 8.1).
- [ ] Conferir os bônus de R2 e R3 em episódios curtos (opcional; os valores atuais seguem como pré-registrados).
- [ ] Criar a tag git `pre-registro` depois de um commit com a configuração congelada.

### 8.1 Resultado do piloto

| Execução | Velocidade do treino | Distância no treino (20 primeiros → 20 últimos episódios) | Avaliação: distância média | Bandeira |
| --- | --- | --- | --- | --- |
| DQN, alvo a cada 10 mil | 12,2 decisões/s | 491 → 902 px | 606 px (19 de 30 parados, "Sem avanço") | 0/30 |
| **DQN, alvo a cada 2 mil** | 12,1 decisões/s | 491 → 802 px | **648 px** | 0/30 |
| PPO, `n_steps` 64 | 15,9 decisões/s | 702 → 520 px (piorou) | 284 px | 0/30 |
| **PPO, `n_steps` 256** | 17,1 decisões/s | 757 → 852 px | **677 px** | 0/30 |

Decisões, tomadas pela avaliação final:
- **DQN: rede-alvo a cada 2.000 decisões.** Teve a maior distância na avaliação, e o agente com alvo a cada 10 mil ficou parado em 19 dos 30 episódios. Num orçamento de 100 mil decisões, 10 mil dariam só 9 atualizações do alvo. O rl-zoo usa 1.000 para Atari. A diferença vem de uma semente só e é pequena, então ela é uma escolha de configuração, não um resultado.
- **PPO: `n_steps` 256.** Com 64 decisões por atualização e um só ambiente, o gradiente é muito ruidoso, e a distância no treino caiu ao longo do tempo.
- **Avaliação do PPO pela política estocástica** (ver seção 7). A avaliação gulosa antiga ficou em `avaliacao-gulosa-piloto.csv`.
- **Tempo do estudo, recalculado:** DQN com 100 mil decisões ≈ 2,3 h e PPO ≈ 1,7 h, com 2 em paralelo. Etapa 1 ≈ 23 h, etapa 2 ≈ 5 h, mais as avaliações: **cerca de 29 h**.
- Nenhum agente chegou à bandeira com 20 mil decisões, o que era esperado. O melhor episódio de treino chegou a 2.428 px (PPO, `n_steps` 256), de 3.133 px.

**Fase 2: etapa 1 (DQN × R0..R3, 20 execuções)**
- Ordem por semente (s0 de R0 a R3, depois s1, ...). Assim, se o tempo acabar, todas as variantes ficam com o mesmo número de sementes.
- A recompensa vencedora é escolhida pelo IQM da distância máxima antes de iniciar a etapa 2.

**Fase 3: etapa 2 (PPO com a vencedora, 5 execuções)**

**Fase 4: análise, artigo e vídeo**
- Notebook em `notebooks/` com as 3 figuras e as tabelas da seção 3 do artigo.
- Gravar a evolução com `estudo.py etapa1 --assistir` (e `etapa2`): 1 episódio por checkpoint, em tempo real, com o painel. O arquivo `assistir-<data>.md` de cada execução diz em que minuto da gravação aparece cada modelo. Com 21 checkpoints e episódios de 10 a 60 s, cada execução dá de 5 a 15 min de gravação. Use `--intervalo 4` (6 modelos por execução) para um vídeo mais curto.

---

## 9. Ajustes no texto do artigo

1. Seção 2.1: ambiente = remaster + mod. Registrar as 6 ações, o recorte do HUD e as regras de fim de episódio.
2. Seção 2.2: R0 = recompensa do projeto (seção 3 deste plano) e os valores dos bônus de R2 e R3.
3. Seção 2.3: replay de 50 mil, ε final 0,05, alvo definido no piloto e projeção de 512 no DQN e no PPO.
4. Seção 2.4: PPO com 1 ambiente e as 2 configurações do piloto.
5. Seção 2.5: orçamento em decisões, ε = 0,05 e *no-op* aleatório na avaliação, e a etapa 2 com 5 execuções novas.
6. Seção 2.6 e tabela 4.1: IQM com `rliable`, 3 comparações contra R0 e o critério "p ajustado < 0,05".
7. Seção 2.7: AG/PSO como trabalho futuro, por causa do custo.
8. Limitações: velocidade do ambiente, um único ambiente por execução e orçamento curto em relação aos trabalhos de referência.
9. Referências: incluir o remaster, o Stable-Baselines3 (já está) e Agarwal et al. (2021), *Deep reinforcement learning at the edge of the statistical precipice*, NeurIPS.
