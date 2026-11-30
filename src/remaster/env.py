"""Gymnasium adapter for SMB1R 1.1-stable (Linux, graphical session)."""
import base64
from collections import deque
import json
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import tempfile
from threading import Event
import zipfile

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.preprocessing import preprocess_obs
from stable_baselines3.common.torch_layers import NatureCNN

from . import rewards

ROOT = Path(__file__).resolve().parents[2]
GAME = ROOT / "Jogo_base"
MOD = Path(__file__).with_name("mod")


class MarioEnv(gym.Env):
    def __init__(self, manual=False, max_steps=1800, dashboard=None, reward="R0", fast=False, noop_max=0, n_actions=6, level="1-1"):
        super().__init__()
        # Início aleatório no treino: 0 a noop_max decisões "Parar" antes de o agente agir.
        self.noop_max = 0 if manual else noop_max
        if reward not in rewards.VARIANTS:
            raise ValueError(f"recompensa desconhecida: {reward}")
        self.manual = manual
        self.reward_variant = reward
        # Sem sincronia com o relógio real: um passo de física por quadro, o mais rápido possível.
        self.fast = fast and not manual
        self.dashboard = dashboard
        self.stopping = Event()
        self.max_steps = max_steps
        self.level = level
        # 6 ações, ou 5 sem "Esquerda" (as ações 0 a 4 são o RIGHT_ONLY do gym-super-mario-bros).
        self.action_space = gym.spaces.Discrete(n_actions)
        self.observation_space = gym.spaces.Box(0, 255, (4, 84, 84), np.uint8)
        self.frames = deque(maxlen=4)
        self.policy = None
        self.process = self.conn = self.reader = None
        self.episode = 0
        self.total_steps = 0
        self.last_result = None
        self.profile = tempfile.TemporaryDirectory(prefix="mario-rl-")
        mods = Path(self.profile.name) / "SMB1R/mods"
        mods.mkdir(parents=True)
        # Reuse locally generated assets only when they match this installation's ROM.
        existing = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "SMB1R"
        rom = existing / "baserom.nes"
        assets = existing / "resource_packs/BaseAssets"
        if rom.is_file() and assets.is_dir() and any(
            path.read_bytes() == rom.read_bytes() for path in GAME.glob("*.nes")
        ):
            shutil.copy2(rom, mods.parent / rom.name)
            shutil.copytree(assets, mods.parent / "resource_packs/BaseAssets")
        with zipfile.ZipFile(mods / "UFPE-MarioRL.zip", "w") as archive:
            for path in MOD.iterdir():
                if path.is_file():
                    archive.write(path, f"mods-unpacked/UFPE-MarioRL/{path.name}")
        (ROOT / "logs").mkdir(exist_ok=True)
        self.log_path = ROOT / "logs" / f"remaster-{os.getpid()}.log"

    def stop_game(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=4)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.reader:
            self.reader.close()
        if self.conn:
            self.conn.close()
        self.process = self.conn = self.reader = None

    def close(self):
        self.stop_game()
        self.profile.cleanup()

    def request_stop(self):
        self.stopping.set()
        conn = self.conn
        if conn:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def check_stop(self):
        if self.stopping.is_set():
            raise InterruptedError

    def observe(self):
        self.check_stop()
        line = self.reader.readline(30000)
        if not line:
            raise EOFError(f"Jogo encerrado. Log em {self.log_path}")
        state = json.loads(line)
        self.grid = state.pop("grid", None)
        pixels = base64.b64decode(state.pop("pixels"), validate=True)
        self.frames.append(np.frombuffer(pixels, np.uint8).reshape(84, 84))
        while len(self.frames) < 4:
            self.frames.append(self.frames[-1])
        return np.stack(self.frames), state

    def soft_reset(self):
        """Pede ao mod que recomece o 1-1 no mesmo processo. None se não der certo."""
        if not self.conn or not self.process or self.process.poll() is not None:
            return None
        try:
            payload = json.dumps(dict(reset=True)).encode()
            self.conn.sendall(struct.pack("<H", len(payload)) + payload)
            self.conn.settimeout(60)
            observation = self.observe()
        except (OSError, EOFError, ValueError) as exc:
            if isinstance(exc, InterruptedError):
                raise
            print(f"Reinício no jogo falhou ({exc!r}); reabrindo o jogo.", flush=True)
            self.frames.clear()
            return None
        self.conn.settimeout(None if self.manual else 90)
        return observation

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.check_stop()
        self.frames.clear()
        self.episode += 1
        # Dois "Sem avanço" seguidos: o jogo pode ter ficado sem responder ao pulo depois do
        # reinício interno (visto numa avaliação: 82 episódios parados no 1º cano), então reabre.
        restarted = None if getattr(self, "stall_streak", 0) >= 2 else self.soft_reset()
        if not restarted:
            self.stall_streak = 0
        if restarted:
            self.obs, info = restarted
        else:
            info = self.launch()
        self.start_x = self.best_x = info["x"]
        self.x = self.start_x
        self.clock = info.get("time", 0)
        self.episode_reward = 0.
        self.steps = self.stalled = self.jumps = 0
        self.milestone = 0
        print(f"Episódio {self.episode} | Mundo {info['stage']} | x={self.start_x:.1f}", flush=True)
        for _ in range(int(self.np_random.integers(0, self.noop_max + 1)) if self.noop_max else 0):
            _, _, terminated, truncated, info = self.step(0)
            if terminated or truncated:
                return self.reset()
        # As decisões "Parar" do início não contam para o episódio do agente.
        self.episode_reward = 0.
        self.steps = self.stalled = self.jumps = 0
        return self.obs, info

    def launch(self):
        self.stop_game()
        with socket.socket() as server, self.log_path.open("ab") as log:
            server.bind(("127.0.0.1", 0))
            server.listen(1)
            server.settimeout(1)
            env = dict(os.environ, XDG_DATA_HOME=self.profile.name,
                       MARIO_RL_PORT=str(server.getsockname()[1]),
                       MARIO_RL_MANUAL=str(int(self.manual)),
                       MARIO_RL_FAST=str(int(self.fast)), MARIO_RL_LEVEL=self.level)
            launch = [GAME / "SMB1R.x86_64"]
            if not self.manual:
                launch += ["--audio-driver", "Dummy"]
            if self.fast:
                launch += ["--fixed-fps", "60", "--disable-vsync"]
            if not self.dashboard and not self.manual:
                # Mesma resolução do painel, para a imagem da rede não mudar sem ele.
                launch += ["--resolution", "512x480"]
            if self.dashboard:
                window_id, width, height = self.dashboard.game_window
                launch += ["--display-driver", "x11", "--wid", str(window_id),
                           "--resolution", f"{width}x{height}"]
                env["MARIO_RL_EMBED_SIZE"] = f"{width},{height}"
            self.process = subprocess.Popen(launch, cwd=GAME, env=env, stdout=log, stderr=log)
            if self.dashboard:
                self.dashboard.expect_game(self.episode, self.process.pid)
            for _ in range(60):
                self.check_stop()
                try:
                    self.conn, _ = server.accept()
                    break
                except TimeoutError:
                    if self.process.poll() is not None:
                        break
            self.check_stop()
            if not self.conn:
                raise RuntimeError(f"O mod não conectou. Consulte {self.log_path}")
        self.conn.settimeout(90)
        self.reader = self.conn.makefile("rb")
        if self.dashboard:
            window_id = self.reader.readline(32)
            if not window_id:
                raise EOFError(f"Jogo encerrado. Log em {self.log_path}")
            self.dashboard.attach_game(self.episode, int(window_id))
        self.obs, info = self.observe()
        if self.manual:
            self.conn.settimeout(None)  # The player may leave the game paused.
        return info

    @torch.no_grad()
    def display_values(self):
        if self.policy is None:
            return (), None
        tensor, _ = self.policy.obs_to_tensor(self.obs)
        # DQN: a rede Q tem o próprio extrator; PPO: o extrator da política.
        dqn = hasattr(self.policy, "q_net")
        extractor = self.policy.q_net.features_extractor if dqn else self.policy.pi_features_extractor
        processed = preprocess_obs(tensor, self.policy.observation_space,
                                   normalize_images=self.policy.normalize_images)
        weights = []
        activations = []
        captions = []
        if isinstance(extractor, NatureCNN):
            convolution = extractor.cnn(processed)
            activations.append(convolution[0])
            weights.append(extractor.linear[0].weight)
            captions.append("Conv 3")
            latent = extractor.linear(convolution)
        else:
            latent = extractor(processed)

        caption = "Projeção" if isinstance(extractor, NatureCNN) else "Entrada"
        hidden = 0
        for layer in () if dqn else self.policy.mlp_extractor.policy_net:
            if isinstance(layer, torch.nn.Linear):
                activations.append(latent[0])
                weights.append(layer.weight)
                captions.append(caption)
                hidden += 1
                caption = f"Oculta {hidden}"
            latent = layer(latent)
        activations.append(latent[0])
        captions.append(caption)
        if dqn:
            # Para o DQN, as barras mostram softmax(Q): a ação de maior valor fica mais alta.
            head = self.policy.q_net.q_net
            weights.append(head.advantage.weight)
            probs = torch.softmax(head(latent), dim=-1)[0]
        else:
            weights.append(self.policy.action_net.weight)
            probs = self.policy._get_action_dist_from_latent(latent).distribution.probs[0]

        # Pick real units working backward from the six action outputs.
        selected = torch.arange(probs.numel(), device=probs.device)
        shown_activations = []
        shown_weights = []
        for values, matrix in reversed(list(zip(activations, weights))):
            outgoing = matrix[selected]
            selected = outgoing.abs().sum(dim=0).topk(min(7, values.numel())).indices.sort().values
            visible = outgoing[:, selected]
            shown_weights.append((visible / visible.abs().max().clamp_min(1e-6)).tolist())
            shown_activations.append((values[selected].abs() / values.abs().max().clamp_min(1e-6)).tolist())
        layers = [(name, values.numel()) for name, values in zip(captions, activations)]
        return probs.tolist(), (layers, shown_activations[::-1], shown_weights[::-1])

    def metrics(self):
        return dict(episode=self.episode, current=self.x - self.start_x,
                    best=self.best_x - self.start_x, reward=self.episode_reward,
                    total_steps=self.total_steps, last_result=self.last_result)

    def step(self, action):
        self.check_stop()
        if self.dashboard:
            probs, diagram = self.display_values()
            self.dashboard.publish(self.grid, int(action), probs, diagram, self.metrics())
        payload = json.dumps(dict(action=int(action))).encode()
        self.conn.sendall(struct.pack("<H", len(payload)) + payload)
        self.obs, info = self.observe()
        self.steps += 1
        self.total_steps += 1
        dx, self.x = info["x"] - self.x, info["x"]
        dtime, self.clock = info.get("time", self.clock) - self.clock, info.get("time", self.clock)
        if dx < -100 and not info["dead"]:
            # Teleporte por cano (ex.: saída lateral da 1-2 leva a uma área com x menor). Desloca a
            # origem para a distância continuar igual e o avanço voltar a contar a partir daqui.
            self.start_x -= self.best_x - self.x
            self.best_x = self.x
        progress = max(0, self.x - self.best_x)
        self.best_x += progress
        self.stalled = self.stalled + 1 if progress < 0.01 else 0
        won, died = info["win"], info["dead"]
        milestone = rewards.milestone(self.best_x - self.start_x)
        crossed, self.milestone = max(0, milestone - self.milestone), max(milestone, self.milestone)
        self.jumps += int(action) in rewards.JUMP_ACTIONS
        reward = rewards.compute(self.reward_variant, progress, won, died, action, crossed, dx, dtime)
        self.episode_reward += reward
        terminated = bool(won or died)
        truncated = not self.manual and not terminated and (self.steps >= self.max_steps or self.stalled >= 150)
        info["distance"] = self.best_x - self.start_x
        info["jump_rate"] = self.jumps / self.steps
        if terminated or truncated:
            if won:
                result = "Bandeira"
            elif died:
                result = "Morte"
            elif self.steps >= self.max_steps:
                result = "Limite de decisões"
            else:
                result = "Sem avanço"
            info["result"] = result
            self.stall_streak = getattr(self, "stall_streak", 0) + 1 if result == "Sem avanço" else 0
            self.last_result = (self.episode, result, info["distance"], self.episode_reward)
            if self.dashboard:
                self.dashboard.publish_metrics(self.metrics())
        return self.obs, reward, terminated, truncated, info
