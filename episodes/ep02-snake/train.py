#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ep02 貪食蛇 — DQN（Deep Q-Network：經驗回放 + 目標網路 + epsilon 衰減）
YouTube 頻道「神經網路自己玩」公開程式碼。

目標：一條蛇在 10x10 棋盤上自己學吃蘋果、避開牆和自己的身體。
網路架構 11 → 64 → 64 → 3，動作是相對方向：直行 / 左轉 / 右轉。
正式規模：訓練 2500 局。

誠實揭露：
  - 網路看到的是 11 個狀態數值，不是像素：
    三個方向的危險（直行/左/右下一格會不會死）、目前方向（one-hot 4 個）、
    食物相對位置（上/下/左/右 4 個）。
  - reward：吃到蘋果 +10、死亡 -10、每步 -0.1，
    另含距離塑形（靠近食物 +0.5、遠離 -0.5）——這是教練給的提示，不是蛇自己悟的。
  - seed 固定（20270101）並寫進輸出；最終測試換 seed 驗收。
  - 後端：優先用 PyTorch；沒有 torch 時自動退回 numpy 手寫反向傳播
    （同架構，僅供驗證流程，正式訓練建議用 torch，後端會寫進輸出）。

執行方式：
  Google Colab：上傳本檔到工作階段，cell 執行  !python train.py
    （Colab 內建 torch；或把整份程式碼貼進一個 cell，最後加一行 main()）
  本機：        python3 train.py            # 正式規模
                python3 train.py --smoke    # 小規模快速驗證（非正式成果）
  依賴：numpy；torch 建議（Colab 內建）；matplotlib 可選。

輸出（--out 目錄，預設 ep02_out）：
  metrics.csv / replay.json / champion_weights.json / learning_curve.png
  最後打包 ep02_snake_dqn_results.zip。
遊戲為原創重製：規則、美術皆自行實作，未使用任何原遊戲的素材。
"""
import argparse
import collections
import csv
import json
import os
import sys
import zipfile

import numpy as np

CONFIG = dict(
    seed=20270101,
    episodes=2500,          # 正式規模；Colab CPU/GPU 皆可，約數分鐘
    grid=10,
    max_steps=300,
    batch=64,
    buffer=20000,
    gamma=0.95,
    lr=1e-3,
    eps_start=1.0,
    eps_end=0.05,
    eps_decay=0.995,        # 每局乘一次
    target_sync=100,        # 每 N 局同步目標網路
    eval_every=250,
    out="ep02_out",
    smoke=False,
)
SMOKE = dict(episodes=60, eval_every=30, max_steps=150)

DIRS = [(0, -1), (0, 1), (-1, 0), (1, 0)]  # up down left right


class SnakeEnv:
    def __init__(self, grid, rng):
        self.grid = grid
        self.rng = rng
        self.reset()

    def reset(self):
        c = self.grid // 2
        self.snake = [(c, c), (c - 1, c), (c - 2, c)]
        self.dir = 3  # right
        self.score = 0
        self.steps = 0
        self._spawn_food()
        return self.state()

    def _spawn_food(self):
        free = [(x, y) for x in range(self.grid) for y in range(self.grid)
                if (x, y) not in self.snake]
        self.food = free[int(self.rng.integers(len(free)))] if free else None

    def _danger(self, direction):
        dx, dy = DIRS[direction]
        hx, hy = self.snake[0]
        nx, ny = hx + dx, hy + dy
        return (nx < 0 or ny < 0 or nx >= self.grid or ny >= self.grid
                or (nx, ny) in self.snake[:-1])

    def state(self):
        # 相對方向：直行 / 左轉 / 右轉 對應的絕對方向
        left = {0: 2, 2: 1, 1: 3, 3: 0}[self.dir]
        right = {0: 3, 3: 1, 1: 2, 2: 0}[self.dir]
        hx, hy = self.snake[0]
        fx, fy = self.food if self.food else (hx, hy)
        return np.array([
            self._danger(self.dir), self._danger(left), self._danger(right),
            self.dir == 0, self.dir == 1, self.dir == 2, self.dir == 3,
            fy < hy, fy > hy, fx < hx, fx > hx,
        ], dtype=np.float32)

    def step(self, action):
        """action: 0 直行 1 左轉 2 右轉"""
        left = {0: 2, 2: 1, 1: 3, 3: 0}[self.dir]
        right = {0: 3, 3: 1, 1: 2, 2: 0}[self.dir]
        self.dir = [self.dir, left, right][action]
        dx, dy = DIRS[self.dir]
        hx, hy = self.snake[0]
        new_head = (hx + dx, hy + dy)
        self.steps += 1
        old_dist = abs(hx - self.food[0]) + abs(hy - self.food[1]) if self.food else 0
        if (new_head[0] < 0 or new_head[1] < 0 or new_head[0] >= self.grid
                or new_head[1] >= self.grid or new_head in self.snake[:-1]):
            return self.state(), -10.0, True
        self.snake.insert(0, new_head)
        if new_head == self.food:
            self.score += 1
            self._spawn_food()
            return self.state(), 10.0, self.food is None
        self.snake.pop()
        new_dist = abs(new_head[0] - self.food[0]) + abs(new_head[1] - self.food[1])
        reward = -0.1 + (0.5 if new_dist < old_dist else -0.5 if new_dist > old_dist else 0.0)
        return self.state(), reward, self.steps >= 10000


# ---------------- Q 網路：torch 優先，numpy 退回 ----------------
class NumpyQ:
    backend = "numpy_fallback"

    def __init__(self, rng, lr=5e-4):
        self.lr = lr
        self.W = [rng.normal(0, np.sqrt(2 / 11), (11, 64)),
                  rng.normal(0, np.sqrt(2 / 64), (64, 64)),
                  rng.normal(0, np.sqrt(2 / 64), (64, 3))]
        self.b = [np.zeros(64), np.zeros(64), np.zeros(3)]

    def predict(self, states):
        h = np.maximum(0, states @ self.W[0] + self.b[0])
        h = np.maximum(0, h @ self.W[1] + self.b[1])
        return h @ self.W[2] + self.b[2]

    def train_batch(self, states, actions, targets):
        z1 = states @ self.W[0] + self.b[0]; h1 = np.maximum(0, z1)
        z2 = h1 @ self.W[1] + self.b[1]; h2 = np.maximum(0, z2)
        q = h2 @ self.W[2] + self.b[2]
        n = len(states)
        dq = np.zeros_like(q)
        err = q[np.arange(n), actions] - targets
        dq[np.arange(n), actions] = 2 * err / n
        gW2 = h2.T @ dq; gb2 = dq.sum(0)
        dh2 = (dq @ self.W[2].T) * (z2 > 0)
        gW1 = h1.T @ dh2; gb1 = dh2.sum(0)
        dh1 = (dh2 @ self.W[1].T) * (z1 > 0)
        gW0 = states.T @ dh1; gb0 = dh1.sum(0)
        for W, g in zip(self.W, [gW0, gW1, gW2]):
            W -= self.lr * np.clip(g, -5, 5)
        for b, g in zip(self.b, [gb0, gb1, gb2]):
            b -= self.lr * np.clip(g, -5, 5)
        return float(np.mean(err ** 2))

    def copy_from(self, other):
        self.W = [w.copy() for w in other.W]
        self.b = [b.copy() for b in other.b]

    def weights_json(self):
        return dict(W=[w.tolist() for w in self.W], b=[b.tolist() for b in self.b])


def make_q(rng, lr):
    try:
        import torch
        import torch.nn as nn

        class TorchQ:
            backend = "torch"

            def __init__(self):
                torch.manual_seed(int(rng.integers(2**31 - 1)))
                self.net = nn.Sequential(nn.Linear(11, 64), nn.ReLU(),
                                         nn.Linear(64, 64), nn.ReLU(),
                                         nn.Linear(64, 3))
                self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
                self.loss_fn = nn.MSELoss()

            def predict(self, states):
                with torch.no_grad():
                    return self.net(torch.as_tensor(states, dtype=torch.float32)).numpy()

            def train_batch(self, states, actions, targets):
                s = torch.as_tensor(states, dtype=torch.float32)
                a = torch.as_tensor(actions, dtype=torch.int64)
                t = torch.as_tensor(targets, dtype=torch.float32)
                q = self.net(s).gather(1, a.unsqueeze(1)).squeeze(1)
                loss = self.loss_fn(q, t)
                self.opt.zero_grad(); loss.backward(); self.opt.step()
                return float(loss.item())

            def copy_from(self, other):
                self.net.load_state_dict(other.net.state_dict())

            def weights_json(self):
                return {k: v.tolist() for k, v in self.net.state_dict().items()}

        return TorchQ()
    except ImportError:
        return NumpyQ(rng)


def greedy_episode(q, grid, seed, max_steps, record=False):
    env = SnakeEnv(grid, np.random.default_rng(seed))
    state = env.reset()
    frames = []
    total_reward = 0.0
    for t in range(max_steps):
        action = int(np.argmax(q.predict(state.reshape(1, -1))[0]))
        if record:
            frames.append(dict(t=t, snake=[list(p) for p in env.snake],
                               food=list(env.food) if env.food else None,
                               score=env.score, action=action))
        state, reward, done = env.step(action)
        total_reward += reward
        if done:
            break
    if record:
        frames.append(dict(t=len(frames), snake=[list(p) for p in env.snake],
                           food=list(env.food) if env.food else None,
                           score=env.score, action=None))
    return env.score, env.steps, total_reward, frames


def train(cfg):
    rng = np.random.default_rng(cfg["seed"])
    q = make_q(rng, cfg["lr"])
    target = make_q(rng, cfg["lr"])
    target.copy_from(q)
    print(f"backend={q.backend} episodes={cfg['episodes']} seed={cfg['seed']}")
    buffer = collections.deque(maxlen=cfg["buffer"])
    eps = cfg["eps_start"]
    metrics, episodes = [], []
    scores = []
    best_eval, best_weights, best_ep = -1.0, None, None
    # 訓練前先錄一局（第 0 局的笨樣子）
    s, st, r, frames = greedy_episode(q, cfg["grid"], cfg["seed"] + 777,
                                      cfg["max_steps"], record=True)
    episodes.append(dict(label="episode_0_untrained", episode=0, score=s, frames=frames))
    for ep in range(1, cfg["episodes"] + 1):
        env = SnakeEnv(cfg["grid"], np.random.default_rng(cfg["seed"] + ep))
        state = env.reset()
        total_reward, losses = 0.0, []
        for _ in range(cfg["max_steps"]):
            if rng.random() < eps:
                action = int(rng.integers(3))
            else:
                action = int(np.argmax(q.predict(state.reshape(1, -1))[0]))
            next_state, reward, done = env.step(action)
            buffer.append((state, action, reward, next_state, done))
            state = next_state
            total_reward += reward
            if len(buffer) >= cfg["batch"]:
                idx = rng.integers(0, len(buffer), size=cfg["batch"])
                batch = [buffer[i] for i in idx]
                states = np.stack([b[0] for b in batch])
                actions = np.array([b[1] for b in batch])
                rewards = np.array([b[2] for b in batch], dtype=np.float32)
                next_states = np.stack([b[3] for b in batch])
                dones = np.array([b[4] for b in batch], dtype=np.float32)
                targets = rewards + cfg["gamma"] * (1 - dones) * \
                    target.predict(next_states).max(axis=1)
                losses.append(q.train_batch(states, actions, targets))
            if done:
                break
        eps = max(cfg["eps_end"], eps * cfg["eps_decay"])
        if ep % cfg["target_sync"] == 0:
            target.copy_from(q)
        scores.append(env.score)
        metrics.append(dict(episode=ep, score=env.score, steps=env.steps,
                            total_reward=round(total_reward, 2),
                            epsilon=round(eps, 4),
                            loss=round(float(np.mean(losses)), 4) if losses else None,
                            mean_score_100=round(float(np.mean(scores[-100:])), 2)))
        if ep % 100 == 0 or ep == cfg["episodes"]:
            print(f"ep {ep:5d}  score={env.score}  mean100={np.mean(scores[-100:]):.2f}  eps={eps:.3f}")
        if ep % cfg["eval_every"] == 0 or ep == cfg["episodes"]:
            eval_scores = [greedy_episode(q, cfg["grid"], cfg["seed"] + 50000 + i,
                                          cfg["max_steps"])[0] for i in range(20)]
            mean_eval = float(np.mean(eval_scores))
            print(f"  eval@{ep}: mean_score={mean_eval:.2f} max={max(eval_scores)}")
            if mean_eval > best_eval:
                best_eval, best_ep = mean_eval, ep
                best_weights = q.weights_json()
            s, st, r, frames = greedy_episode(q, cfg["grid"], cfg["seed"] + 777,
                                              cfg["max_steps"], record=True)
            episodes.append(dict(label=f"after_episode_{ep}", episode=ep,
                                 score=s, eval_mean_score=mean_eval, frames=frames))
    # 最終測試：換 seed 20 局 greedy
    final_scores = [greedy_episode(q, cfg["grid"], cfg["seed"] + 90000 + i,
                                   cfg["max_steps"])[0] for i in range(20)]
    s, st, r, frames = greedy_episode(q, cfg["grid"], cfg["seed"] + 99999,
                                      cfg["max_steps"], record=True)
    episodes.append(dict(label="final_test_new_seed", episode=cfg["episodes"],
                         score=s, frames=frames))
    info = dict(backend=q.backend, best_eval_mean_score=best_eval,
                best_eval_episode=best_ep,
                final_test_mean_score=float(np.mean(final_scores)),
                final_test_max_score=int(max(final_scores)))
    print(f"final test (new seeds): mean={info['final_test_mean_score']:.2f} "
          f"max={info['final_test_max_score']}")
    return metrics, episodes, best_weights or q.weights_json(), info


def save_all(cfg, metrics, episodes, weights, info):
    out = cfg["out"]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(metrics[0].keys()))
        w.writeheader(); w.writerows(metrics)
    replay = dict(
        meta=dict(game="snake_original", algorithm="dqn", seed=cfg["seed"],
                  episodes=cfg["episodes"], grid=cfg["grid"], smoke=bool(cfg["smoke"]),
                  input_type="state_values_11",
                  reward="food+10 death-10 step-0.1 distance_shaping+-0.5",
                  info=info),
        metrics=metrics, episodes=episodes)
    with open(os.path.join(out, "replay.json"), "w") as f:
        json.dump(replay, f)
    with open(os.path.join(out, "champion_weights.json"), "w") as f:
        json.dump(dict(info=info, weights=weights), f)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        eps_ = [m["episode"] for m in metrics]
        plt.figure(figsize=(9, 4.5))
        plt.plot(eps_, [m["score"] for m in metrics], alpha=0.3, label="score")
        plt.plot(eps_, [m["mean_score_100"] for m in metrics], label="mean (100 eps)")
        plt.xlabel("episode"); plt.ylabel("apples eaten"); plt.legend()
        plt.title("Ep02 Snake DQN learning curve")
        plt.tight_layout()
        plt.savefig(os.path.join(out, "learning_curve.png"), dpi=150)
        plt.close()
    except Exception as e:
        with open(os.path.join(out, "learning_curve.txt"), "w") as f:
            f.write(f"matplotlib unavailable: {e}\n")
    zip_path = os.path.join(out, "ep02_snake_dqn_results.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for name in os.listdir(out):
            if name != os.path.basename(zip_path):
                z.write(os.path.join(out, name), arcname=name)
    print(f"saved -> {out}/  zip -> {zip_path}")


def main(argv=None):
    cfg = dict(CONFIG)
    if argv is not None or (len(sys.argv) > 1 and not any("kernel" in a for a in sys.argv)):
        ap = argparse.ArgumentParser()
        ap.add_argument("--smoke", action="store_true")
        ap.add_argument("--out", default=None)
        ap.add_argument("--seed", type=int, default=None)
        ap.add_argument("--episodes", type=int, default=None)
        args = ap.parse_args(argv)
        cfg["smoke"] = args.smoke
        if args.out: cfg["out"] = args.out
        if args.seed is not None: cfg["seed"] = args.seed
        if args.episodes: cfg["episodes"] = args.episodes
    if cfg["smoke"]:
        cfg.update(SMOKE)
        print("[SMOKE] 小規模驗證，不是正式訓練成果")
    metrics, episodes, weights, info = train(cfg)
    save_all(cfg, metrics, episodes, weights, info)
    print(f"done: backend={info['backend']} best_eval={info['best_eval_mean_score']:.2f} "
          f"@ep{info['best_eval_episode']} final_mean={info['final_test_mean_score']:.2f}")


if __name__ == "__main__":
    main()
