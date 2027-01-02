"""Ep03 跑酷小恐龍 — 遺傳 MLP，三段式層次訓練（v2，2027-01-02 修訂）。

骨架：第一次訓練 -> 失敗 -> 為什麼 -> 改一個關鍵變數 -> 成果 -> 又卡住
-> 再改 -> 最後結果 -> 換新地圖驗收。每段真的重跑，log/replay 分開標。

v1 缺陷（本機同參數預跑發現，已作廢）：冠軍第 2 代撞幀數上限、C 段翼龍
擋不住它、族群中位數不進步。v2 修訂：
  - 環境加難：速度上限拉高、障礙更寬更高、間距拉開到可行範圍。
  - 翼龍佔據站立與跳躍多數高度，只有蹲下能過（逼它真的學蹲）。
  - 每代在兩張地圖（seed、seed+555）計分，避免背單一地圖。
  - 遺傳改突變遺傳（活下來的生下一代，小孩帶隨機變化），不用交叉。
  - 驗收跑五張沒見過的新地圖，逐張報告，不挑好看的。

三段：
  A: 輸入只有「到最近障礙的距離」。速度越快，同距離反應時間越短。
  B: 只改一個變數——輸入加上速度、障礙寬高、是否在空中、垂直速度。
  C: 加壓——速度再拉高 + 翼龍（須蹲）。先量 B 冠軍未續訓表現，
     再以 B 冠軍為種子續訓學蹲。
用法: python ep03_dino_genetic.py --pop 150 --gens 60 --seed 20270102 --out runs/ep03
"""
import argparse, json, os
import numpy as np

GRAVITY = 1.25
JUMP_V = 14.0
DINO_W, DINO_H, DUCK_H = 22, 26, 14
MAX_FRAMES = 4200

def make_obstacles(rng, n=300, allow_birds=False):
    obs, x = [], 500.0
    for _ in range(n):
        bird = allow_birds and rng.random() < 0.35
        if bird:
            w, h = 34.0, 16.0
        else:
            w = float(rng.choice([14, 20, 28, 38, 48]))
            h = float(rng.choice([26, 36, 46]))
        obs.append((x, w, h, bool(bird)))
        x += rng.uniform(380, 600)
    return obs

class Pop:
    def __init__(self, weights, stage, seed, speed0=6.0, speed_max=15.0, ramp=1800.0):
        self.W = weights
        self.stage = stage
        self.obstacles = make_obstacles(np.random.default_rng(seed),
                                        allow_birds=(stage == "C"))
        self.speed0, self.speed_max, self.ramp = speed0, speed_max, ramp

    def inputs(self, dist, ow, oh, speed, y, vy, bird):
        n = len(y)
        if self.stage == "A":
            return (dist / 400.0).reshape(n, 1)
        return np.column_stack([
            dist / 400.0, np.full(n, ow / 50.0), np.full(n, oh / 55.0),
            np.full(n, speed / 19.0), (y > 0).astype(float), vy / 15.0,
            np.full(n, 1.0 if bird else 0.0)])

    def run(self, max_frames=MAX_FRAMES, record_idx=None):
        n = len(self.W)
        y = np.zeros(n); vy = np.zeros(n); alive = np.ones(n, bool)
        duck = np.zeros(n, bool); dist_run = np.zeros(n); passed = np.zeros(n, int)
        death_frame = np.full(n, max_frames)
        replay = []
        x = 0.0; oi = 0
        W1 = np.stack([w[0] for w in self.W]); b1 = np.stack([w[1] for w in self.W])
        W2 = np.stack([w[2] for w in self.W]); b2 = np.stack([w[3] for w in self.W])
        for f in range(max_frames):
            if not alive.any():
                break
            speed = min(self.speed_max, self.speed0 + x / self.ramp)
            while oi < len(self.obstacles) and self.obstacles[oi][0] + self.obstacles[oi][1] < x:
                oi += 1
                passed[alive] += 1
            if oi >= len(self.obstacles):
                break
            ox, ow, oh, bird = self.obstacles[oi]
            X = self.inputs(np.full(n, ox - x), ow, oh, speed, y, vy, bird)
            H = np.tanh(np.einsum('ni,nij->nj', X, W1) + b1)
            out = np.einsum('nj,njk->nk', H, W2) + b2   # [jump, duck]
            grounded = y <= 0
            jump = alive & grounded & (out[:, 0] > 0.3)
            vy[jump] = JUMP_V
            duck = alive & grounded & (out[:, 1] > 0.3) & ~jump
            vy = vy - GRAVITY
            y = np.maximum(0.0, y + vy)
            vy = np.where(y == 0, np.maximum(vy, 0), vy)
            x += speed
            dist_run[alive] += speed
            if ox - x < DINO_W and ox + ow - x > 0:
                height = np.where(duck, DUCK_H, DINO_H)
                if bird:
                    # 翼龍佔據離地 17..60：站著撞、跳起多數高度也撞，蹲下才過
                    hit = alive & (y + height > 17) & (y < 60)
                else:
                    hit = alive & (y < oh - 2)
                death_frame[hit] = f
                alive[hit] = False
            if record_idx is not None and f % 2 == 0:
                replay.append({"f": f, "x": round(float(x), 1),
                               "speed": round(float(speed), 2),
                               "y": [round(float(v), 1) for v in y[:record_idx]],
                               "alive": int(alive.sum()),
                               "obs": [round(float(ox - x), 1), ow, oh, bird]})
        fitness = dist_run + passed * 50
        return fitness, passed, death_frame, replay

def init_weights(rng, pop, n_in, hidden=12, n_out=2):
    return [(rng.normal(0, 0.7, (n_in, hidden)), np.zeros(hidden),
             rng.normal(0, 0.7, (hidden, n_out)), np.zeros(n_out))
            for _ in range(pop)]

def evaluate(weights, stage, seed, speed_max, ramp):
    """兩張地圖計分（seed 與 seed+555），回傳總 fitness 與總 passed。"""
    fit = passed = None
    for sd in (seed, seed + 555):
        f, p, _, _ = Pop(weights, stage, sd, speed_max=speed_max, ramp=ramp).run()
        fit = f if fit is None else fit + f
        passed = p if passed is None else passed + p
    return fit, passed

def evolve(stage, seed, pop=150, gens=60, init=None, speed_max=16.0, ramp=1800.0,
           log=print):
    n_in = 1 if stage == "A" else 7
    rng = np.random.default_rng(seed)
    weights = init if init is not None else init_weights(rng, pop, n_in)
    history = []
    for g in range(gens):
        fit, passed = evaluate(weights, stage, seed, speed_max, ramp)
        best = int(np.argmax(fit))
        history.append({"gen": g, "best_fitness": float(fit[best]),
                        "best_passed_total": int(passed[best]),
                        "median_passed_total": float(np.median(passed))})
        if g % 5 == 0 or g == gens - 1:
            log(f"[{stage}] gen {g}: best_total={passed[best]} "
                f"median_total={np.median(passed):.0f}")
        # 菁英保留 + 錦標賽選擇 + 突變遺傳（不交叉）
        elite_idx = np.argsort(fit)[-8:]
        new = [weights[i] for i in elite_idx]
        while len(new) < pop:
            cand = rng.integers(0, pop, 3)
            parent = weights[cand[np.argmax(fit[cand])]]
            child = []
            for a in parent:
                mut = rng.random(a.shape) < 0.15
                child.append(a + mut * rng.normal(0, 0.25, a.shape))
            new.append(tuple(child))
        weights = new
    fit, passed = evaluate(weights, stage, seed, speed_max, ramp)
    best = int(np.argmax(fit))
    # 主地圖單圖成績（影片畫面用）
    _, passed_primary, _, replay = Pop(weights, stage, seed,
                                       speed_max=speed_max, ramp=ramp).run(record_idx=12)
    return weights[best], history, {
        "best_fitness_total": float(fit[best]),
        "best_passed_total": int(passed[best]),
        "best_passed_primary": int(passed_primary[best]),
        "median_passed_total": float(np.median(passed))}, replay

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", type=int, default=150)
    ap.add_argument("--gens", type=int, default=60)
    ap.add_argument("--seed", type=int, default=20270102)
    ap.add_argument("--out", default="runs/ep03")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    result = {"seed": args.seed, "pop": args.pop, "gens": args.gens,
              "version": "v2", "stages": {}}

    champA, histA, statA, repA = evolve("A", args.seed, args.pop, args.gens,
                                        speed_max=16.0)
    result["stages"]["A_distance_only"] = {**statA, "history": histA}
    champB, histB, statB, repB = evolve("B", args.seed, args.pop, args.gens,
                                        speed_max=18.0)
    result["stages"]["B_full_inputs"] = {**statB, "history": histB}

    # C 未續訓：B 冠軍直接進高速+翼龍環境（主地圖）
    fit0, passed0, _, _ = Pop([champB], "C", args.seed,
                              speed_max=19.0, ramp=1500.0).run()
    result["stages"]["C_before_retrain"] = {
        "best_fitness": float(fit0[0]), "best_passed": int(passed0[0])}
    rng = np.random.default_rng(args.seed + 7)
    initC = [tuple(c + rng.normal(0, 0.12, c.shape) for c in champB)
             for _ in range(args.pop)]
    champC, histC, statC, repC = evolve("C", args.seed, args.pop, 40, init=initC,
                                        speed_max=19.0, ramp=1500.0)
    result["stages"]["C_retrained"] = {**statC, "history": histC}

    # 驗收：五張沒見過的新地圖，逐張報告
    val = []
    for vs in (args.seed + 999, args.seed + 31337, args.seed + 777,
               args.seed + 12345, args.seed + 2027):
        fv, pv, _, _ = Pop([champC], "C", vs, speed_max=19.0, ramp=1500.0).run()
        val.append({"seed": vs, "passed": int(pv[0]), "fitness": float(fv[0])})
    result["validation_new_seeds"] = val
    for name, rep in [("A", repA), ("B", repB), ("C", repC)]:
        with open(os.path.join(args.out, f"replay_stage{name}.json"), "w") as fh:
            json.dump(rep, fh)
    np.savez(os.path.join(args.out, "champion.npz"),
             **{f"w{i}": c for i, c in enumerate(champC)})
    with open(os.path.join(args.out, "training_log.json"), "w") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=1)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "history"}
                      for k, v in result["stages"].items()}, ensure_ascii=False))
    print("validation:", val)

if __name__ == "__main__":
    main()
