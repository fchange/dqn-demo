import argparse
import random
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# Actions: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT
ACTION_TO_DELTA = {
    0: (-1, 0),
    1: (1, 0),
    2: (0, -1),
    3: (0, 1),
}
ACTION_NAMES = ["UP", "DOWN", "LEFT", "RIGHT"]


class SnakeEnv:
    def __init__(self, grid_size: int = 10, step_penalty: float = -0.01, observation_mode: str = "board"):
        self.grid_size = grid_size
        self.step_penalty = step_penalty
        self.observation_mode = observation_mode
        self.max_steps_without_food = grid_size * grid_size
        self.reset()

    @property
    def state_dim(self) -> int:
        if self.observation_mode == "features":
            return 12
        return 3 * self.grid_size * self.grid_size

    @property
    def state_shape(self) -> Tuple[int, ...]:
        if self.observation_mode == "features":
            return (self.state_dim,)
        return (3, self.grid_size, self.grid_size)

    def reset(self) -> np.ndarray:
        c = self.grid_size // 2
        self.snake: List[Tuple[int, int]] = [(c, c), (c, c - 1), (c, c - 2)]
        self.direction = 3  # start moving RIGHT
        self.score = 0
        self.done = False
        self.steps_without_food = 0
        self._place_food()
        return self._get_state()

    def _place_food(self):
        while True:
            food = (
                random.randint(0, self.grid_size - 1),
                random.randint(0, self.grid_size - 1),
            )
            if food not in self.snake:
                self.food = food
                return

    def _in_bounds(self, pos: Tuple[int, int]) -> bool:
        r, c = pos
        return 0 <= r < self.grid_size and 0 <= c < self.grid_size

    def _is_collision(self, pos: Tuple[int, int]) -> bool:
        return (not self._in_bounds(pos)) or (pos in self.snake)

    def _next_head(self, action: int) -> Tuple[int, int]:
        dr, dc = ACTION_TO_DELTA[action]
        hr, hc = self.snake[0]
        return hr + dr, hc + dc

    def _get_state(self) -> np.ndarray:
        if self.observation_mode == "features":
            return self._get_feature_state()
        return self._get_board_state()

    def _get_feature_state(self) -> np.ndarray:
        head_r, head_c = self.snake[0]
        food_r, food_c = self.food

        danger = []
        for a in range(4):
            nr, nc = self._next_head(a)
            danger.append(1.0 if self._is_collision((nr, nc)) else 0.0)

        direction_onehot = [1.0 if self.direction == a else 0.0 for a in range(4)]

        food_dir = [
            1.0 if food_r < head_r else 0.0,
            1.0 if food_r > head_r else 0.0,
            1.0 if food_c < head_c else 0.0,
            1.0 if food_c > head_c else 0.0,
        ]

        return np.array(danger + direction_onehot + food_dir, dtype=np.float32)

    def _get_board_state(self) -> np.ndarray:
        board = np.zeros((3, self.grid_size, self.grid_size), dtype=np.float32)

        head_r, head_c = self.snake[0]
        board[0, head_r, head_c] = 1.0

        for body_r, body_c in self.snake[1:]:
            board[1, body_r, body_c] = 1.0

        food_r, food_c = self.food
        board[2, food_r, food_c] = 1.0

        # TODO: Consider appending high-level planning features such as
        # whether the tail remains reachable after the candidate move.
        return board

    def step(self, action: int):
        if self.done:
            raise RuntimeError("Episode is done. Call reset() first.")

        self.direction = int(action)
        new_head = self._next_head(action)

        reward = self.step_penalty
        self.steps_without_food += 1

        if self._is_collision(new_head):
            self.done = True
            reward = -1.0
            return self._get_state(), reward, self.done, {"score": self.score}

        self.snake.insert(0, new_head)

        if new_head == self.food:
            reward = 1.0
            self.score += 1
            self.steps_without_food = 0
            self._place_food()
        else:
            self.snake.pop()

        if self.steps_without_food > self.max_steps_without_food:
            self.done = True
            reward = -1.0

        return self._get_state(), reward, self.done, {"score": self.score}

    def render(self):
        board = [["."] * self.grid_size for _ in range(self.grid_size)]
        for i, (r, c) in enumerate(self.snake):
            board[r][c] = "H" if i == 0 else "S"
        fr, fc = self.food
        board[fr][fc] = "F"

        print("+" + "-" * self.grid_size + "+")
        for r in range(self.grid_size):
            print("|" + "".join(board[r]) + "|")
        print("+" + "-" * self.grid_size + "+")
        print(f"score={self.score}")


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer: Deque = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class MLPDQN(nn.Module):
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, x):
        return self.net(x)


class DQN(nn.Module):
    def __init__(self, state_shape: Tuple[int, int, int], action_dim: int):
        super().__init__()
        channels, height, width = state_shape
        self.features = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        with torch.no_grad():
            sample = torch.zeros(1, channels, height, width)
            flat_dim = self.features(sample).reshape(1, -1).shape[1]
        self.head = nn.Sequential(
            nn.Linear(flat_dim, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim),
        )

    def forward(self, x):
        x = self.features(x)
        return self.head(x.reshape(x.shape[0], -1))


@dataclass
class Config:
    grid_size: int = 10
    episodes: int = 5000
    max_steps: int = 300
    gamma: float = 0.99
    lr: float = 1e-3
    batch_size: int = 64
    buffer_size: int = 50000
    min_buffer_size: int = 1500
    train_freq: int = 4
    target_update_freq: int = 200
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 25000
    step_penalty: float = -0.01
    print_every: int = 20
    save_path: str = "dqn_snake_global.pt"
    device: str = "cpu"
    observation_mode: str = "board"


def linear_epsilon(step: int, eps_start: float, eps_end: float, decay_steps: int) -> float:
    if step >= decay_steps:
        return eps_end
    ratio = step / float(decay_steps)
    return eps_start + ratio * (eps_end - eps_start)


def choose_action(model: nn.Module, state: np.ndarray, epsilon: float, device: torch.device) -> int:
    if random.random() < epsilon:
        return random.randint(0, 3)
    with torch.no_grad():
        s = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        q = model(s)
        return int(torch.argmax(q, dim=1).item())


def save_model(path: str, model: nn.Module, config: Config, state_shape: Tuple[int, ...]):
    model_type = "cnn" if config.observation_mode == "board" else "mlp"
    payload = {
        "model_state_dict": model.state_dict(),
        "model_type": model_type,
        "state_dim": int(np.prod(state_shape)),
        "state_shape": state_shape,
        "action_dim": 4,
        "config": config.__dict__,
    }
    torch.save(payload, path)


def load_model(path: str, device: torch.device):
    ckpt = torch.load(path, map_location=device)
    model_type = ckpt.get("model_type")
    if model_type is None:
        model_type = "mlp" if ckpt["state_dim"] == 12 else "cnn"

    if model_type == "cnn":
        state_shape = ckpt.get("state_shape")
        if state_shape is None:
            grid_size = ckpt["config"]["grid_size"]
            state_shape = (3, grid_size, grid_size)
        model = DQN(state_shape=tuple(state_shape), action_dim=ckpt["action_dim"]).to(device)
    else:
        model = MLPDQN(state_dim=ckpt["state_dim"], action_dim=ckpt["action_dim"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def train(cfg: Config):
    device = torch.device(cfg.device)
    train_started_at = time.perf_counter()

    env = SnakeEnv(
        grid_size=cfg.grid_size,
        step_penalty=cfg.step_penalty,
        observation_mode=cfg.observation_mode,
    )
    state_shape = env.state_shape
    action_dim = 4

    if cfg.observation_mode == "board":
        q_net = DQN(state_shape, action_dim).to(device)
        target_net = DQN(state_shape, action_dim).to(device)
    else:
        q_net = MLPDQN(env.state_dim, action_dim).to(device)
        target_net = MLPDQN(env.state_dim, action_dim).to(device)
    target_net.load_state_dict(q_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(q_net.parameters(), lr=cfg.lr)
    replay = ReplayBuffer(cfg.buffer_size)

    total_steps = 0
    best_score = -1
    recent_scores = deque(maxlen=50)

    for ep in range(1, cfg.episodes + 1):
        state = env.reset()
        ep_reward = 0.0

        for _ in range(cfg.max_steps):
            epsilon = linear_epsilon(
                total_steps,
                cfg.epsilon_start,
                cfg.epsilon_end,
                cfg.epsilon_decay_steps,
            )
            action = choose_action(q_net, state, epsilon, device)
            next_state, reward, done, info = env.step(action)

            replay.push(state, action, reward, next_state, done)
            state = next_state
            ep_reward += reward
            total_steps += 1

            if len(replay) >= cfg.min_buffer_size and total_steps % cfg.train_freq == 0:
                states, actions, rewards, next_states, dones = replay.sample(cfg.batch_size)

                states_t = torch.tensor(states, dtype=torch.float32, device=device)
                actions_t = torch.tensor(actions, dtype=torch.int64, device=device).unsqueeze(1)
                rewards_t = torch.tensor(rewards, dtype=torch.float32, device=device).unsqueeze(1)
                next_states_t = torch.tensor(next_states, dtype=torch.float32, device=device)
                dones_t = torch.tensor(dones, dtype=torch.float32, device=device).unsqueeze(1)

                q_values = q_net(states_t).gather(1, actions_t)
                with torch.no_grad():
                    next_q = target_net(next_states_t).max(dim=1, keepdim=True)[0]
                    target = rewards_t + cfg.gamma * (1.0 - dones_t) * next_q

                loss = nn.MSELoss()(q_values, target)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                if total_steps % cfg.target_update_freq == 0:
                    target_net.load_state_dict(q_net.state_dict())

            if done:
                break

        score = info["score"]
        recent_scores.append(score)

        if score > best_score:
            best_score = score
            save_model(cfg.save_path, q_net, cfg, state_shape)

        if ep % cfg.print_every == 0:
            avg50 = float(np.mean(recent_scores)) if recent_scores else 0.0
            elapsed = time.perf_counter() - train_started_at
            steps_per_sec = total_steps / elapsed if elapsed > 0 else 0.0
            print(
                f"Episode {ep:4d} | total_steps={total_steps:6d} | "
                f"eps={epsilon:.3f} | ep_reward={ep_reward:6.2f} | "
                f"score={score:2d} | avg50={avg50:.2f} | best={best_score} | "
                f"steps/s={steps_per_sec:.1f}"
            )

    save_model(cfg.save_path, q_net, cfg, state_shape)
    elapsed = time.perf_counter() - train_started_at
    steps_per_sec = total_steps / elapsed if elapsed > 0 else 0.0
    print(
        f"Training done. Model saved to: {cfg.save_path} | "
        f"elapsed={elapsed:.1f}s | total_steps={total_steps} | steps/s={steps_per_sec:.1f}"
    )


def evaluate(model_path: str, episodes: int = 5, grid_size: int = 10, render: bool = True, sleep_sec: float = 0.08):
    device = torch.device("cpu")
    model, ckpt = load_model(model_path, device)
    config = ckpt.get("config", {})
    observation_mode = config.get("observation_mode")
    if observation_mode is None:
        observation_mode = "features" if ckpt["state_dim"] == 12 else "board"

    env = SnakeEnv(grid_size=grid_size, observation_mode=observation_mode)
    scores = []

    for ep in range(1, episodes + 1):
        state = env.reset()
        done = False
        step = 0

        while not done and step < 500:
            action = choose_action(model, state, epsilon=0.0, device=device)
            state, reward, done, info = env.step(action)
            step += 1

            if render:
                print("\033[H\033[J", end="")
                print(f"Episode {ep}/{episodes}, Step {step}, Action={ACTION_NAMES[action]}, Reward={reward:+.2f}")
                env.render()
                time.sleep(sleep_sec)

        scores.append(info["score"])
        if render:
            print(f"Episode {ep} finished. score={info['score']}")
            time.sleep(0.8)

    print(f"Eval result over {episodes} episodes: mean_score={np.mean(scores):.2f}, scores={scores}")


def parse_args():
    parser = argparse.ArgumentParser(description="Minimal Snake + DQN (PyTorch)")
    sub = parser.add_subparsers(dest="mode", required=True)

    p_train = sub.add_parser("train", help="Train DQN agent")
    p_train.add_argument("--episodes", type=int, default=5000)
    p_train.add_argument("--grid-size", type=int, default=10)
    p_train.add_argument("--save-path", type=str, default="dqn_snake_global.pt")
    p_train.add_argument("--device", type=str, default="cpu")
    p_train.add_argument("--batch-size", type=int, default=64)
    p_train.add_argument("--buffer-size", type=int, default=50000)
    p_train.add_argument("--min-buffer-size", type=int, default=1500)
    p_train.add_argument("--train-freq", type=int, default=4)
    p_train.add_argument("--epsilon-decay-steps", type=int, default=25000)

    p_play = sub.add_parser("play", help="Play/evaluate trained agent")
    p_play.add_argument("--model-path", type=str, default="dqn_snake_global.pt")
    p_play.add_argument("--episodes", type=int, default=3)
    p_play.add_argument("--grid-size", type=int, default=10)
    p_play.add_argument("--sleep", type=float, default=0.08)

    return parser.parse_args()


def main():
    args = parse_args()

    if args.mode == "train":
        cfg = Config(
            episodes=args.episodes,
            grid_size=args.grid_size,
            save_path=args.save_path,
            device=args.device,
            batch_size=args.batch_size,
            buffer_size=args.buffer_size,
            min_buffer_size=args.min_buffer_size,
            train_freq=args.train_freq,
            epsilon_decay_steps=args.epsilon_decay_steps,
        )
        train(cfg)
    elif args.mode == "play":
        evaluate(
            model_path=args.model_path,
            episodes=args.episodes,
            grid_size=args.grid_size,
            render=True,
            sleep_sec=args.sleep,
        )


if __name__ == "__main__":
    main()
