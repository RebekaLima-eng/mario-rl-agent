"""Launch the game, play with policy advice, train PPO or DQN, evaluate or measure speed."""
import argparse
import csv
import json
from pathlib import Path
import re
import shutil
import time
import zipfile

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from .dqn import DoubleDuelingDQN
from .env import MarioEnv, ROOT
from .rewards import VARIANTS

ALGORITHMS = {"ppo": PPO, "dqn": DoubleDuelingDQN}
# Mesmo tronco nos dois algoritmos: NatureCNN com camada densa de 512 unidades.
FEATURES = dict(features_extractor_kwargs=dict(features_dim=512))
RUNS = ROOT / "results" / "runs"
NOOP_MAX = 30  # decisões "Parar" aleatórias no início de cada episódio de avaliação


def new_model(args, env):
    if args.algo == "ppo":
        return PPO("CnnPolicy", env, device="cpu", n_steps=getattr(args, "n_steps", 64),
                   batch_size=32, n_epochs=4, seed=args.seed, verbose=1, policy_kwargs=FEATURES)
    # Replay de 50 mil (com optimize_memory_usage, cerca de 1,4 GB). Nesse modo o SB3
    # não separa truncamento de término, então o fim por estagnação conta como término.
    return DoubleDuelingDQN(env=env, device="cpu", seed=args.seed, verbose=1,
                            learning_rate=1e-4, gamma=0.99, buffer_size=50_000,
                            # O aprendizado começa quando o ε termina de cair (10% do orçamento, até 10 mil).
                            learning_starts=min(10_000, getattr(args, "steps", 100_000) // 10),
                            batch_size=32, train_freq=4,
                            gradient_steps=1,
                            target_update_interval=getattr(args, "target_update", 10_000),
                            exploration_fraction=0.1, exploration_initial_eps=1.0,
                            exploration_final_eps=0.05, optimize_memory_usage=True,
                            replay_buffer_kwargs=dict(handle_timeout_termination=False),
                            policy_kwargs=FEATURES)


def detect_algo(path):
    """Lê no checkpoint qual algoritmo o gerou (o DQN usa a política dueling)."""
    with zipfile.ZipFile(path) as archive:
        return "dqn" if "DuelingCnnPolicy" in archive.read("data").decode("utf-8", "replace") else "ppo"


def run_name(args):
    name = f"{args.algo}-{args.reward}-s{args.seed}"
    if args.algo == "dqn" and args.target_update != 10_000:
        name += f"-alvo{args.target_update}"
    if args.algo == "ppo" and args.n_steps != 64:
        name += f"-n{args.n_steps}"
    return name


def policy_action(model, obs, algo, rng, epsilon):
    """Ação de avaliação de cada algoritmo.

    DQN: gulosa nos valores Q, com ε fixo. PPO: sorteada da própria política. No piloto,
    o argmax do PPO escolhia a mesma ação em todos os estados e dois modelos diferentes
    tiveram avaliações idênticas; a política estocástica é o que o PPO aprende.
    """
    if algo == "ppo":
        torch.manual_seed(int(rng.integers(2 ** 31)))  # sorteio reprodutível pela semente
        action, _ = model.predict(obs, deterministic=False)
        return int(action)
    action, _ = model.predict(obs, deterministic=True)
    if rng.random() < epsilon:
        return int(rng.integers(model.action_space.n))
    return int(action)


def evaluate(args, model, env, out):
    """Episódios sem aprendizado, com início aleatório (decisões Parar) e a ação de policy_action."""
    rng = np.random.default_rng(1000 + args.seed)
    print(f"Avaliação: {'política estocástica' if args.algo == 'ppo' else f'ε-gulosa (ε = {args.epsilon})'}",
          flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["episodio", "distancia", "bandeira", "resultado", "decisoes",
                         "freq_pulo", "retorno", "noops"])
        for episode in range(args.episodes):
            obs, _ = env.reset()
            noops = int(rng.integers(0, NOOP_MAX + 1))
            total, done, step = 0., False, 0
            while not done:
                if step < noops:
                    action = 0
                else:
                    action = policy_action(model, obs, args.algo, rng, args.epsilon)
                obs, reward, terminated, truncated, info = env.step(action)
                total += reward
                step += 1
                done = terminated or truncated
            writer.writerow([episode, round(info["distance"], 1), int(info["win"]), info["result"],
                             env.steps, round(info["jump_rate"], 4), round(total, 3), noops])
            handle.flush()
    print(f"Avaliação salva em {out}", flush=True)


def measure(args, env):
    """Sequência fixa de ações (sem rede): mede decisões/s e grava o x de cada decisão.

    Com a mesma --seed, o modo normal e o --rapido recebem as mesmas ações. Se a física
    for igual, as duas colunas de x coincidem.
    """
    rng = np.random.default_rng(args.seed)
    # Ações em blocos de 8 decisões, com mais peso para avançar.
    plan = np.repeat(rng.choice(6, size=args.steps // 8 + 1, p=[.05, .3, .2, .2, .2, .05]), 8)
    label = "rapido" if args.rapido else "normal"
    label += "-sem-painel" if args.sem_painel else "-painel"
    label = args.nome or label
    out = ROOT / "results" / "medicao" / f"{label}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, decisions, resets, start = [], 0, [], time.perf_counter()
    while decisions < args.steps:
        t = time.perf_counter()
        env.reset()
        resets.append(time.perf_counter() - t)
        done = False
        while not done and decisions < args.steps:
            _, _, terminated, truncated, info = env.step(int(plan[decisions]))
            rows.append((env.episode, decisions, int(plan[decisions]), round(env.x - env.start_x, 2),
                         info["result"] if (terminated or truncated) else ""))
            decisions += 1
            done = terminated or truncated
    total = time.perf_counter() - start
    with out.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["episodio", "decisao", "acao", "x", "fim"])
        writer.writerows(rows)
    boot = sum(resets)
    summary = (f"{label}: {decisions} decisões em {total:.1f} s = {decisions / total:.1f} decisões/s "
               f"({decisions / max(total - boot, 1e-9):.1f} sem contar {boot:.1f} s de abertura e reinícios)\n"
               f"abertura do jogo: {resets[0]:.1f} s; reinícios: "
               + (", ".join(f"{r:.2f}" for r in resets[1:]) or "nenhum") + " s")
    with out.with_suffix(".txt").open("w") as handle:
        handle.write(summary + "\n")
    print(summary, f"\nTrajetória em {out}", flush=True)


def checkpoint_list(run_dir):
    """Checkpoints de uma execução em ordem de decisões de treino: [(decisões, caminho)]."""
    found = []
    for path in (run_dir / "checkpoints").glob("modelo_*_steps.zip"):
        match = re.fullmatch(r"modelo_(\d+)_steps\.zip", path.name)
        if match:
            found.append((int(match.group(1)), path))
    return sorted(found)


def thousands(value):
    return f"{value:,}".replace(",", ".")


def watch(args, env, base):
    """Joga com cada checkpoint em ordem, em tempo real por padrão, para gravar a evolução.

    Cada episódio é anotado em <execução>/assistir-<data>.md com o horário e o tempo
    desde o início, para localizar cada modelo na gravação.
    """
    budget = args.steps
    shown = args.checkpoints[::args.intervalo]
    if shown[-1] != args.checkpoints[-1]:
        shown.append(args.checkpoints[-1])  # sempre termina no modelo final
    notes = args.run_dir / f"assistir-{time.strftime('%Y-%m-%d-%H%M%S')}.md"
    with notes.open("w") as handle:
        handle.write(f"# {args.nome}: evolução do treino\n\n"
                     f"Algoritmo {args.algo.upper()}, recompensa {args.reward}, orçamento de "
                     f"{thousands(budget)} decisões. Um episódio por modelo, "
                     f"{'ação sorteada da política' if args.algo == 'ppo' else 'ação gulosa'}, "
                     f"{'modo rápido' if args.rapido else 'tempo real'}.\n\n"
                     "| Horário | Tempo desde o início | Modelo | Decisões de treino | Resultado | Distância |\n"
                     "| --- | --- | --- | --- | --- | --- |\n")
    start = time.monotonic()
    rng = np.random.default_rng(args.seed)
    for index, (steps, path) in enumerate(shown, 1):
        model = ALGORITHMS[args.algo].load(path, env=env, device="cpu")
        base.policy = model.policy
        print(f"[{index}/{len(shown)}] {args.nome}: {steps} decisões de treino ({steps / budget:.0%})", flush=True)
        for _ in range(args.episodes):
            clock, elapsed = time.strftime("%H:%M:%S"), time.monotonic() - start
            obs, _ = env.reset()
            done = False
            while not done:
                action = policy_action(model, obs, args.algo, rng, 0.)
                obs, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
            print(f"    {info['result']} em {info['distance']:.0f} px", flush=True)
            with notes.open("a") as handle:
                handle.write(f"| {clock} | {int(elapsed // 60):02d}:{int(elapsed % 60):02d} | `{path.name}` | "
                             f"{thousands(steps)} ({steps / budget:.0%}) | {info['result']} | "
                             f"{info['distance']:.0f} px |\n")
    print(f"Anotações em {notes}", flush=True)


def run_session(args, base):
    if args.mode == "treinar":
        monitor = args.run_dir / "monitor.csv"
    else:
        monitor = base.log_path.with_suffix(".monitor.csv")
    env = Monitor(base, str(monitor), info_keywords=("distance", "win", "jump_rate", "result"))
    try:
        if args.mode == "medir":
            measure(args, base)
            return
        if args.mode == "assistir":
            watch(args, env, base)
            return
        algorithm = ALGORITHMS[args.algo]
        if args.model:
            model = algorithm.load(args.model, env=env, device="cpu")
        else:
            model = new_model(args, env)
        base.policy = model.policy
        if args.mode == "treinar":
            (args.run_dir / "config.json").write_text(json.dumps(
                {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                indent=2, ensure_ascii=False))
            if not args.model:  # o agente antes de aprender, para o começo do vídeo
                model.save(args.run_dir / "checkpoints" / "modelo_0_steps.zip")
            model.learn(args.steps, reset_num_timesteps=not bool(args.model),
                        callback=CheckpointCallback(args.checkpoint, str(args.run_dir / "checkpoints"),
                                                    "modelo"))
            model.save(args.output)
            print(f"Modelo salvo em {args.output}", flush=True)
        elif args.mode == "avaliar":
            evaluate(args, model, base, args.eval_output)
        else:
            obs, _ = env.reset()
            while True:
                action, _ = model.predict(obs, deterministic=base.manual)
                obs, _, done, truncated, _ = env.step(action)
                if done or truncated:
                    obs, _ = env.reset()
    except (InterruptedError, EOFError, BrokenPipeError, ConnectionResetError):
        if args.mode in ("treinar", "avaliar", "medir", "assistir") and not base.stopping.is_set():
            raise
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description="SMB1R • Mundo 1-1")
    parser.add_argument("mode", choices=["jogar", "agente", "treinar", "avaliar", "medir", "assistir"])
    parser.add_argument("--algo", choices=sorted(ALGORITHMS),
                        help="ppo ou dqn (padrão: ppo; lido do --model quando houver)")
    parser.add_argument("--reward", choices=VARIANTS, default="R0", help="variante de recompensa")
    parser.add_argument("--steps", type=int, default=4096, help="decisões de treino (ou de medição)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=Path, help="checkpoint para usar, retomar ou avaliar")
    parser.add_argument("--output", type=Path, help="destino do modelo treinado")
    parser.add_argument("--nome", help="nome da execução em results/runs/ ou da medição em results/medicao/")
    parser.add_argument("--checkpoint", type=int,
                        help="decisões entre checkpoints (padrão: 5%% do orçamento, 21 modelos por execução)")
    parser.add_argument("--run", help="assistir: execução em results/runs/ (nome ou caminho)")
    parser.add_argument("--intervalo", type=int, default=1, help="assistir: mostra 1 a cada N checkpoints")
    parser.add_argument("--target-update", type=int, default=10_000, help="DQN: decisões entre cópias da rede-alvo")
    parser.add_argument("--n-steps", type=int, default=64, help="PPO: decisões por atualização")
    parser.add_argument("--episodes", type=int, help="episódios no modo avaliar (padrão 30) ou por checkpoint no assistir (padrão 1)")
    parser.add_argument("--epsilon", type=float, default=0.05, help="ações aleatórias no modo avaliar")
    parser.add_argument("--eval-output", type=Path, help="CSV da avaliação")
    parser.add_argument("--rapido", action="store_true",
                        help="roda o jogo sem sincronia com o tempo real (validar com o modo medir)")
    parser.add_argument("--sem-painel", action="store_true", help="não abre o painel")
    parser.add_argument("--threads", type=int, default=2, help="threads do PyTorch")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps deve ser positivo")
    if args.mode == "avaliar" and not args.model:
        parser.error("o modo avaliar precisa de --model")
    args.episodes = args.episodes or (1 if args.mode == "assistir" else 30)
    if args.mode == "assistir":
        if not args.run:
            parser.error("o modo assistir precisa de --run (por exemplo, --run dqn-R0-s0)")
        run_dir = Path(args.run) if Path(args.run).is_dir() else RUNS / args.run
        args.checkpoints = checkpoint_list(run_dir)
        if not args.checkpoints:
            parser.error(f"nenhum checkpoint em {run_dir / 'checkpoints'}")
        if args.intervalo < 1:
            parser.error("--intervalo deve ser positivo")
        config = json.loads((run_dir / "config.json").read_text())
        # Mesma recompensa e algoritmo do treino, para o retorno do painel bater.
        args.reward, args.algo, args.steps = config["reward"], config["algo"], config["steps"]
        args.nome, args.run_dir = run_dir.name, run_dir
    if args.mode == "jogar" and args.sem_painel:
        parser.error("o modo jogar usa o painel")
    if args.model:
        found = detect_algo(args.model)
        if args.algo and args.algo != found:
            parser.error(f"{args.model} é um modelo {found}, não {args.algo}")
        args.algo = found
    args.algo = args.algo or "ppo"
    if args.mode == "treinar":
        args.nome = args.nome or run_name(args)
        args.run_dir = RUNS / args.nome
        if (args.run_dir / "modelo.zip").exists() and not args.model:
            parser.error(f"{args.run_dir} já tem um modelo final; use outro --nome ou apague a pasta")
        checkpoints = args.run_dir / "checkpoints"
        if checkpoints.exists() and not args.model:
            shutil.rmtree(checkpoints)  # restos de uma execução interrompida, que recomeça do zero
        checkpoints.mkdir(parents=True, exist_ok=True)
        args.output = args.output or args.run_dir / "modelo.zip"
        args.checkpoint = args.checkpoint or max(1000, args.steps // 20)
    if args.mode == "avaliar" and not args.eval_output:
        args.eval_output = args.model.parent / f"avaliacao-{args.model.stem}.csv"

    torch.set_num_threads(args.threads)
    if args.sem_painel:
        base = MarioEnv(reward=args.reward, fast=args.rapido)
        try:
            run_session(args, base)
        except KeyboardInterrupt:
            pass
        return

    try:
        from .dashboard import Dashboard, tk
    except ImportError as exc:
        parser.exit(1, f"Dependência do painel indisponível: {exc}\n")
    try:
        dashboard = Dashboard(args.mode, args.algo)
    except tk.TclError as exc:
        parser.exit(1, f"O painel precisa de uma sessão gráfica X11 ou XWayland: {exc}\n")
    base = MarioEnv(manual=args.mode == "jogar", dashboard=dashboard,
                    reward=args.reward, fast=args.rapido)
    try:
        dashboard.run(base, lambda: run_session(args, base))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
