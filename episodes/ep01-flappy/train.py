#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ep01 飛鳥過管 — 遺傳演算法演化小型神經網路（NEAT-like）
YouTube 頻道「神經網路自己玩」公開程式碼。

目標：一整群鳥同時飛，每隻由一個小型神經網路（5 輸入 → 8 隱藏 → 1 輸出）
控制拍翅或不拍；死光後依 fitness 選拔、交叉、突變，演化下一代。
正式規模：族群 120、50 代。

誠實揭露：
  - 網路看到的是 5 個狀態數值，不是像素：
    鳥的高度、垂直速度、到下一根管的水平距離、與管口中心的垂直差、管口半高。
  - fitness = 存活幀數 + 過管數 * 100；沒有距離塑形獎勵。
  - 這是固定拓撲的遺傳演化（NEAT-like），不是完整 NEAT：
    網路結構不演化，只演化權重。
  - seed 固定（20270101）並寫進輸出；換 seed 結果會不同。

執行方式：
  Google Colab：上傳本檔到工作階段，cell 執行  !python train.py
    （或把整份程式碼貼進一個 cell，最後加一行 main()；
      貼上時改 CONFIG 參數即可，argparse 已做防呆）
  本機：        python3 train.py            # 正式規模
                python3 train.py --smoke    # 小規模快速驗證（非正式成果）
  依賴：numpy（matplotlib 可選，缺了會自動改用純文字摘要）。

輸出（--out 目錄，預設 ep01_out）：
  metrics.csv / replay.json / champion_weights.json / learning_curve.png
  最後打包 ep01_flappy_neat_results.zip。
遊戲為原創重製：物理、美術、名稱皆自行實作，未使用任何原遊戲的素材。
"""
import argparse
import csv
import json
import os
import sys
import zipfile

import numpy as np

# ---------------- CONFIG（貼進 Colab cell 時改這裡） ----------------
CONFIG = dict(
    seed=20270101,
    population=120,        # 正式規模；Colab CPU 約數分鐘
    generations=50,
    max_frames=3000,       # 每代上限幀數（防 champion 無限飛）
    hidden=8,
    elite=6,
    mutation_rate=0.15,
    mutation_scale=0.35,
    out="ep01_out",
    smoke=False,
)
SMOKE = dict(population=30, generations=5, max_frames=600)

# ---------------- 環境常數（原創重製，邏輯座標） ----------------
W, H = 432, 512          # 邏輯畫面寬高
BIRD_X, BIRD_R = 80, 14
GRAVITY, FLAP_VY, MAX_VY = 0.45, -8.2, 11.0
PIPE_W, PIPE_GAP, PIPE_SPEED, PIPE_SPACING = 68, 118, 3.0, 210
GROUND_H = 64


def genome_size(n_in, hidden):
    return n_in * hidden + hidden + hidden + 1


def forward(genomes, inputs, hidden):
    """genomes: (pop, G)；inputs: (pop, n_in) -> flap 機率 (pop,)"""
    n_in = inputs.shape[1]
    i = 0
    w1 = genomes[:, i:i + n_in * hidden].reshape(-1, n_in, hidden); i += n_in * hidden
    b1 = genomes[:, i:i + hidden]; i += hidden
    w2 = genomes[:, i:i + hidden]; i += hidden
    b2 = genomes[:, i]
    h = np.tanh(np.einsum("pi,pih->ph", inputs, w1) + b1)
    out = np.sum(h * w2, axis=1) + b2
    return 1.0 / (1.0 + np.exp(-out))


def run_generation(genomes, rng, max_frames, hidden, record=False, record_birds=60):
    """整個族群在同一組管子下同時飛（向量化）。
    回傳 fitness, score, frames_alive, replay_frames(or None)"""
    pop = genomes.shape[0]
    y = np.full(pop, H * 0.45)
    vy = np.zeros(pop)
    alive = np.ones(pop, dtype=bool)
    frames_alive = np.zeros(pop, dtype=int)
    score = np.zeros(pop, dtype=int)
    pipes = []  # [x, gap_center_y, passed_flag]
    next_pipe_x = W + 60
    frames = []
    t = 0
    while alive.any() and t < max_frames:
        # 生成/移動管子
        if not pipes or pipes[-1][0] <= next_pipe_x - PIPE_SPACING:
            gap_y = float(rng.uniform(130, H - GROUND_H - 130))
            pipes.append([float(next_pipe_x), gap_y, False])
        for p in pipes:
            p[0] -= PIPE_SPEED
        pipes = [p for p in pipes if p[0] > -PIPE_W - 10]
        # 下一根管
        nxt = next((p for p in pipes if p[0] + PIPE_W >= BIRD_X - BIRD_R), None)
        if nxt is None:
            dx, gap_y = 300.0, H * 0.45
        else:
            dx, gap_y = nxt[0] - BIRD_X, nxt[1]
        # 網路輸入（5 個狀態數值）
        inputs = np.stack([
            y / H,
            vy / MAX_VY,
            np.full(pop, dx / W),
            (y - gap_y) / H,
            np.full(pop, PIPE_GAP / 2 / H),
        ], axis=1)
        flap = (forward(genomes, inputs, hidden) > 0.5) & alive
        vy = np.where(flap, FLAP_VY, vy)
        vy = np.minimum(vy + GRAVITY, MAX_VY)
        y = y + vy
        # 過管計分
        for p in pipes:
            if not p[2] and p[0] + PIPE_W < BIRD_X - BIRD_R:
                p[2] = True
                score = score + alive.astype(int)
        # 碰撞
        dead = alive & ((y - BIRD_R < 0) | (y + BIRD_R > H - GROUND_H))
        for p in pipes:
            if p[0] - BIRD_R < BIRD_X < p[0] + PIPE_W + BIRD_R:
                top = p[1] - PIPE_GAP / 2
                bot = p[1] + PIPE_GAP / 2
                dead |= alive & ((y - BIRD_R < top) | (y + BIRD_R > bot))
        if record:
            idx = np.where(alive)[0][:record_birds]
            frames.append({
                "t": t,
                "birds_y": [round(float(y[i]), 1) for i in idx],
                "alive_count": int(alive.sum()),
                "pipes": [[round(p[0], 1), round(p[1], 1)] for p in pipes],
                "score": int(score.max()) if pop else 0,
            })
        alive = alive & ~dead
        frames_alive += alive.astype(int)
        t += 1
    fitness = frames_alive + score * 100
    return fitness.astype(float), score, frames_alive, (frames if record else None)


def evolve(cfg):
    rng = np.random.default_rng(cfg["seed"])
    pop, hidden, gens = cfg["population"], cfg["hidden"], cfg["generations"]
    gsize = genome_size(5, hidden)
    genomes = rng.normal(0, 1.0, size=(pop, gsize))
    key_gens = sorted({0, 1, 2, 5, 10, 20, 30, 40, gens - 1} & set(range(gens)))
    metrics, episodes = [], []
    champion, champion_info = None, None
    for gen in range(gens):
        # 每代用同 seed 序列的管子佈局，族群內公平；代與代佈局不同
        gen_rng = np.random.default_rng(cfg["seed"] + gen)
        record = gen in key_gens
        fitness, score, frames_alive, frames = run_generation(
            genomes, gen_rng, cfg["max_frames"], hidden, record=record)
        best = int(np.argmax(fitness))
        row = dict(generation=gen, best_fitness=float(fitness[best]),
                   mean_fitness=float(fitness.mean()), best_score=int(score[best]),
                   mean_score=float(score.mean()),
                   best_frames=int(frames_alive[best]),
                   alive_at_end=0)
        metrics.append(row)
        print(f"gen {gen:3d}  best_fitness={row['best_fitness']:.0f}  "
              f"best_score={row['best_score']}  mean_score={row['mean_score']:.2f}")
        if record:
            episodes.append(dict(label=f"generation_{gen}", generation=gen,
                                 best_score=row["best_score"],
                                 best_fitness=row["best_fitness"], frames=frames))
        if champion is None or fitness[best] > champion_info["fitness"]:
            champion = genomes[best].copy()
            champion_info = dict(generation=gen, fitness=float(fitness[best]),
                                 score=int(score[best]))
        if gen == gens - 1:
            break
        # 選擇 + 交叉 + 突變
        order = np.argsort(-fitness)
        new = [genomes[i].copy() for i in order[:cfg["elite"]]]
        while len(new) < pop:
            def tourney():
                cand = rng.integers(0, pop, size=4)
                return genomes[cand[np.argmax(fitness[cand])]]
            a, b = tourney(), tourney()
            mask = rng.random(gsize) < 0.5
            child = np.where(mask, a, b)
            mut = rng.random(gsize) < cfg["mutation_rate"]
            child = child + mut * rng.normal(0, cfg["mutation_scale"], size=gsize)
            new.append(child)
        genomes = np.stack(new)
    # 最終測試：champion 單獨飛，換 seed 佈局（證明不是背管子）
    test_rng = np.random.default_rng(cfg["seed"] + 99999)
    fit, sc, fr, frames = run_generation(
        champion.reshape(1, -1), test_rng, cfg["max_frames"], hidden, record=True)
    episodes.append(dict(label="final_test_new_seed", generation=champion_info["generation"],
                         best_score=int(sc[0]), best_fitness=float(fit[0]), frames=frames))
    print(f"final test (new seed): score={int(sc[0])} frames={int(fr[0])}")
    return metrics, episodes, champion, champion_info, dict(score=int(sc[0]), frames=int(fr[0]))


def save_all(cfg, metrics, episodes, champion, champion_info, final_test):
    out = cfg["out"]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(metrics[0].keys()))
        w.writeheader(); w.writerows(metrics)
    replay = dict(
        meta=dict(game="flappy_like_original", algorithm="genetic_mlp_neat_like",
                  seed=cfg["seed"], population=cfg["population"],
                  generations=cfg["generations"], smoke=bool(cfg["smoke"]),
                  input_type="state_values_5", fitness="frames_alive + score*100",
                  env=dict(W=W, H=H, bird_x=BIRD_X, bird_r=BIRD_R, pipe_w=PIPE_W,
                           pipe_gap=PIPE_GAP, ground_h=GROUND_H),
                  champion=champion_info, final_test=final_test),
        metrics=metrics, episodes=episodes)
    with open(os.path.join(out, "replay.json"), "w") as f:
        json.dump(replay, f)
    with open(os.path.join(out, "champion_weights.json"), "w") as f:
        json.dump(dict(hidden=cfg["hidden"], genome=champion.tolist(),
                       info=champion_info), f)
    # learning curve
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        gens = [m["generation"] for m in metrics]
        plt.figure(figsize=(9, 4.5))
        plt.plot(gens, [m["best_score"] for m in metrics], label="best score")
        plt.plot(gens, [m["mean_score"] for m in metrics], label="mean score")
        plt.xlabel("generation"); plt.ylabel("pipes passed"); plt.legend()
        plt.title("Ep01 Flappy-like genetic MLP learning curve")
        plt.tight_layout()
        plt.savefig(os.path.join(out, "learning_curve.png"), dpi=150)
        plt.close()
    except Exception as e:  # 缺 matplotlib 不中斷訓練成果保存
        with open(os.path.join(out, "learning_curve.txt"), "w") as f:
            f.write(f"matplotlib unavailable: {e}\n")
            for m in metrics:
                f.write(f"gen {m['generation']} best_score {m['best_score']}\n")
    zip_path = os.path.join(out, "ep01_flappy_neat_results.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for name in os.listdir(out):
            if name != os.path.basename(zip_path):
                z.write(os.path.join(out, name), arcname=name)
    print(f"saved -> {out}/  zip -> {zip_path}")
    return zip_path


def main(argv=None):
    cfg = dict(CONFIG)
    # Colab 貼 cell 時 sys.argv 含 kernel 參數，argparse 會炸；只在本機命令列解析
    if argv is not None or (len(sys.argv) > 1 and not any("kernel" in a for a in sys.argv)):
        ap = argparse.ArgumentParser()
        ap.add_argument("--smoke", action="store_true")
        ap.add_argument("--out", default=None)
        ap.add_argument("--seed", type=int, default=None)
        ap.add_argument("--generations", type=int, default=None)
        ap.add_argument("--population", type=int, default=None)
        args = ap.parse_args(argv)
        cfg["smoke"] = args.smoke
        if args.out: cfg["out"] = args.out
        if args.seed is not None: cfg["seed"] = args.seed
        if args.generations: cfg["generations"] = args.generations
        if args.population: cfg["population"] = args.population
    if cfg["smoke"]:
        cfg.update(SMOKE)
        print("[SMOKE] 小規模驗證，不是正式訓練成果")
    metrics, episodes, champion, info, final_test = evolve(cfg)
    save_all(cfg, metrics, episodes, champion, info, final_test)
    print(f"champion: gen={info['generation']} score={info['score']} "
          f"fitness={info['fitness']:.0f} | final_test score={final_test['score']}")


if __name__ == "__main__":
    main()
