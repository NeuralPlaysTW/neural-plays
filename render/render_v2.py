#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
渲染器 v2 — 把訓練 replay.json 渲染成影片畫面（1920x1080）。

規格：
  - 超取樣 SS=2：內部以 3840x2160 渲染，LANCZOS 降採樣到 1920x1080 輸出，
    邊緣抗鋸齒、細紋理不糊。最終影片 1920x1080、真 30fps 逐幀；
    Shorts 1080x1920 同理（2160x3840 內部渲染後降採樣）。
  - 紋理全部程序化生成（fbm value noise、刷紋、鱗片、羽毛、苔蘚、土層），
    原創、零外部素材、無授權疑慮。
  - 統一方向光（左上光源）：高光在左上、接觸陰影在右下、柔和投影。
  - 靜態背景/棋盤/紋理/sprite 全部快取，逐幀只畫動態元素，壓低逐幀成本。
  - HUD 玻璃擬態：投影、漸層填充、細邊框、頂部高光、學習曲線格線+平滑+面積填充。
  - UI 字體：俐方體11號 Cubic 11 像素體（OFL 1.1，見 fonts/README.md），缺字體時 fallback 系統字體。
    像素字體銳利規則：字級吸附 12 的倍數（最終解析度）、不描邊加粗；文字不跟著
    2x 超取樣降採樣，先排入佇列，finish() 降採樣後在最終 1920x1080 解析度合成。

逐幀渲染沿用：draw_flappy_frame(replay, episode_idx, frame_idx) /
draw_snake_frame(replay, episode_idx, frame_idx) 回傳 1920x1080 PIL Image。

用法：
  python3 render/render_v2.py --flappy episodes/ep01-flappy/ep01_out/replay.json \
      --snake episodes/ep02-snake/ep02_out/replay.json --outdir preview
"""
import argparse
import json
import math
import os
import random
import time
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

SS = 2                      # 超取樣倍率
OW, OH = 1920, 1080         # 輸出尺寸
W, H = OW * SS, OH * SS     # 內部渲染尺寸 3840x2160
# UI 字體（2027-01-01 用戶選定，粉圓太胖）：俐方體11號 Cubic 11 像素體
# （ACh-K 開源，SIL OFL 1.1；官方來源與授權見 fonts/README.md）。
# 11x11 點陣：字級用 12 的倍數最銳利、不描邊（描邊會糊成一團）；
# 文字排入 _TEXT_QUEUE，finish() 在最終解析度合成，避免降採樣糊掉像素。
# 尋找順序：環境變數 NEURAL_PLAYS_FONT（或舊名 _BOLD/_REG）→ 專案 fonts/ →
# 系統 Noto Sans CJK / PingFang / 微軟正黑體 fallback（公開使用者缺字體時不缺字）。
_HERE = os.path.dirname(os.path.abspath(__file__))
_FONT_CANDIDATES = [
    os.environ.get("NEURAL_PLAYS_FONT", ""),
    os.environ.get("NEURAL_PLAYS_FONT_BOLD", ""),
    os.environ.get("NEURAL_PLAYS_FONT_REG", ""),
    os.path.join(_HERE, "..", "fonts", "Cubic_11.ttf"),
    os.path.join(_HERE, "fonts", "Cubic_11.ttf"),
    os.path.join(os.getcwd(), "fonts", "Cubic_11.ttf"),
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "C:/Windows/Fonts/msjhbd.ttc",
]
UI_FONT = next((os.path.normpath(p) for p in _FONT_CANDIDATES if p and os.path.exists(p)), None)
FONT_BOLD = FONT_REG = UI_FONT   # 相容舊呼叫（branding.py）；Cubic 11 只有 Regular
_cache = {}


def S(v):
    return v * SS


def box(b):
    return tuple(v * SS for v in b)


def snap_size(size):
    """像素字體字級吸附到 12 的倍數（最終解析度），最小 24（手機可讀）。"""
    return max(24, int(round(size / 12.0)) * 12)


@lru_cache(maxsize=64)
def font(size, bold=True):
    """最終解析度字體（不乘 SS）：文字在 finish() 降採樣後合成，保持像素銳利。"""
    path = UI_FONT
    if not path:
        return ImageFont.load_default()
    size = snap_size(size)
    for idx in range(10):
        try:
            f = ImageFont.truetype(path, size, index=idx)
            if "TC" in f.getname()[0] or "TC" in f.getname()[1]:
                return f
        except Exception:
            break
    return ImageFont.truetype(path, size)


_TEXT_QUEUE = []   # (x, y, text, size, fill)；座標為最終 1920x1080 輸出座標


def queue_text(xy, text, size, fill):
    """把 UI 文字排入佇列，finish() 降採樣後以最終解析度、整數座標合成。"""
    _TEXT_QUEUE.append((int(round(xy[0])), int(round(xy[1])), text, size, fill))


def text_width(text, size):
    return ImageDraw.Draw(Image.new("RGB", (8, 8))).textlength(text, font=font(size))


def lerp(a, b, t):
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


# ---------------- 程序化紋理基礎 ----------------
def fbm(w, h, seed=0, octaves=5, base=4):
    """fbm value noise -> float32 0..1 (h,w)。"""
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), dtype=np.float32)
    amp, total, cells = 1.0, 0.0, base
    for _ in range(octaves):
        grid = (rng.random((cells + 1, cells + 1)) * 255).astype(np.uint8)
        layer = Image.fromarray(grid).resize((w, h), Image.BICUBIC)
        out += np.asarray(layer, dtype=np.float32) / 255.0 * amp
        total += amp
        amp *= 0.55
        cells *= 2
    out /= total
    lo, hi = out.min(), out.max()
    return (out - lo) / max(1e-6, hi - lo)


def vgrad_np(w, h, top, bottom, diag=0.0):
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    if diag:
        t = np.clip(t + np.linspace(0, diag, w, dtype=np.float32)[None, :], 0, 1)
    top = np.array(top, dtype=np.float32)
    bottom = np.array(bottom, dtype=np.float32)
    arr = top[None, None, :] * (1 - t[:, :, None]) + bottom[None, None, :] * t[:, :, None]
    return Image.fromarray(np.broadcast_to(arr, (h, w, 3)).astype(np.uint8).copy())


def apply_texture(img, noise, strength=0.10, tint=None):
    """把噪聲紋理乘進影像（保持色相，只動明度）。"""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    if noise.shape != arr.shape[:2]:
        noise = np.asarray(Image.fromarray((noise * 255).astype(np.uint8))
                           .resize((arr.shape[1], arr.shape[0]), Image.BICUBIC),
                           dtype=np.float32) / 255.0
    factor = 1.0 + (noise - 0.5) * 2 * strength
    arr *= factor[:, :, None]
    if tint is not None:
        arr = arr * 0.85 + np.array(tint, dtype=np.float32)[None, None, :] * 0.15
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def vignette(img, strength=0.32):
    if "vig" not in _cache or _cache["vig"].size != img.size:
        w, h = img.size
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        d = np.sqrt(((xx - w / 2) / (w * 0.72)) ** 2 + ((yy - h / 2) / (h * 0.72)) ** 2)
        alpha = np.clip((d - 0.55) * strength * 255, 0, 255).astype(np.uint8)
        black = Image.new("RGBA", (w, h), (0, 0, 0, 255))
        black.putalpha(Image.fromarray(alpha))
        _cache["vig"] = black
    out = img.convert("RGBA")
    out.alpha_composite(_cache["vig"])
    return out


def grain(img, amount=0.035, seed=3):
    rng = np.random.default_rng(seed)
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    noise = rng.normal(0, amount * 255, arr.shape[:2]).astype(np.float32)
    arr += noise[:, :, None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def soft_glow(size, color, peak=160):
    """徑向柔光 sprite。"""
    key = ("glow", size, color, peak)
    if key in _cache:
        return _cache[key]
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    d = np.sqrt((xx - size / 2) ** 2 + (yy - size / 2) ** 2) / (size / 2)
    alpha = np.clip(1 - d, 0, 1) ** 2 * peak
    img = Image.new("RGBA", (size, size), color + (255,))
    img.putalpha(Image.fromarray(alpha.astype(np.uint8)))
    _cache[key] = img
    return img


def paste_center(base, sprite, cx, cy):
    base.alpha_composite(sprite, (int(cx - sprite.width / 2), int(cy - sprite.height / 2)))


def drop_shadow(base, draw_fn, offset=(10, 14), blur=18, alpha=110):
    """在透明層畫剪影、模糊、偏移貼上，再由呼叫端畫本體。"""
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw_fn(ImageDraw.Draw(layer, "RGBA"), (0, 0, 0, alpha))
    layer = layer.filter(ImageFilter.GaussianBlur(S(blur)))
    base.alpha_composite(layer, (S(offset[0]), S(offset[1])))


# ---------------- HUD 玻璃面板與曲線 ----------------
def glass_panel(img, b, radius=26, accent=None, decor=True, motif=True):
    x0, y0, x1, y1 = box(b)
    # 投影（裁切小圖模糊，避免全幀 blur）
    m = S(48)
    sh = Image.new("RGBA", (int(x1 - x0 + m * 2), int(y1 - y0 + m * 2)), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle([m, m + S(10), sh.width - m, sh.height - m + S(10)],
                                         radius=S(radius), fill=(0, 0, 0, 120))
    img.alpha_composite(sh.filter(ImageFilter.GaussianBlur(S(16))),
                        (int(x0 - m), int(y0 - m)))
    # 漸層玻璃填充
    pw, ph = int(x1 - x0), int(y1 - y0)
    fill = vgrad_np(pw, ph, (34, 48, 62), (14, 22, 30), diag=0.08).convert("RGBA")
    fill.putalpha(Image.new("L", (pw, ph), 208))
    mask = Image.new("L", (pw, ph), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, pw - 1, ph - 1], radius=S(radius), fill=255)
    img.paste(fill, (int(x0), int(y0)), mask)
    d = ImageDraw.Draw(img, "RGBA")
    # 細邊框 + 頂部高光線
    d.rounded_rectangle([x0, y0, x1, y1], radius=S(radius),
                        outline=(255, 255, 255, 78), width=S(2))
    d.line([(x0 + S(radius), y0 + S(2)), (x1 - S(radius), y0 + S(2))],
           fill=(255, 255, 255, 110), width=S(2))
    if accent:
        d.rounded_rectangle([x0, y0 + S(18), x0 + S(7), y1 - S(18)],
                            radius=S(3), fill=accent + (255,))
    if decor and accent:
        corner_ornaments(img, b, accent, length=26)
        if motif:
            neural_motif(img, x1 - S(62), y0 + S(46), scale=0.58, color=accent, alpha=95, seed=7)


def smooth_series(series, win=5):
    if len(series) < win:
        return list(series)
    out = []
    half = win // 2
    for i in range(len(series)):
        seg = series[max(0, i - half):i + half + 1]
        out.append(sum(seg) / len(seg))
    return out


def draw_curve(img, b, series, color=(255, 209, 102), label=""):
    glass_panel(img, b, radius=22, accent=color, motif=False)
    x0, y0, x1, y1 = box(b)
    d = ImageDraw.Draw(img, "RGBA")
    if label:
        queue_text((b[0] + 26, b[1] + 20), label, 24, (242, 246, 250, 255))
    cx0, cy0 = x0 + S(30), y0 + S(70)
    cx1, cy1 = x1 - S(26), y1 - S(30)
    vmax = max(max(series), 1) if series else 1
    # 格線
    for i in range(5):
        gy = cy0 + (cy1 - cy0) * i / 4
        d.line([(cx0, gy), (cx1, gy)], fill=(255, 255, 255, 34), width=S(1))
        val = vmax * (1 - i / 4)
        queue_text((b[2] - 62, b[1] + 70 + (b[3] - b[1] - 100) * i / 4 - 11),
                   f"{val:g}", 24, (190, 204, 216, 255))
    for i in range(5):
        gx = cx0 + (cx1 - cx0) * i / 4
        d.line([(gx, cy0), (gx, cy1)], fill=(255, 255, 255, 22), width=S(1))
    if len(series) >= 2:
        sm = smooth_series(series, 5)
        def pts_of(vals):
            return [(cx0 + (cx1 - cx0) * i / (len(vals) - 1),
                     cy1 - (cy1 - cy0) * v / vmax) for i, v in enumerate(vals)]
        raw_pts, sm_pts = pts_of(series), pts_of(sm)
        # 面積填充（漸層 alpha）
        area = Image.new("RGBA", (int(cx1 - cx0), int(cy1 - cy0)), (0, 0, 0, 0))
        ImageDraw.Draw(area).polygon(
            [(px - cx0, py - cy0) for px, py in sm_pts] +
            [(cx1 - cx0, cy1 - cy0), (0, cy1 - cy0)], fill=color + (64,))
        img.alpha_composite(area, (int(cx0), int(cy0)))
        d = ImageDraw.Draw(img, "RGBA")
        d.line(raw_pts, fill=color + (90,), width=S(2), joint="curve")
        # 主線發光：先粗模糊、再實線
        gm = S(30)
        glow = Image.new("RGBA", (int(cx1 - cx0 + gm * 2), int(cy1 - cy0 + gm * 2)),
                         (0, 0, 0, 0))
        ImageDraw.Draw(glow).line([(px - cx0 + gm, py - cy0 + gm) for px, py in sm_pts],
                                  fill=color + (160,), width=S(9), joint="curve")
        img.alpha_composite(glow.filter(ImageFilter.GaussianBlur(S(7))),
                            (int(cx0 - gm), int(cy0 - gm)))
        d = ImageDraw.Draw(img, "RGBA")
        d.line(sm_pts, fill=color + (255,), width=S(4), joint="curve")
        # 里程碑標記點（四分位）
        for qi in (0.25, 0.5, 0.75):
            qx, qy = sm_pts[int(qi * (len(sm_pts) - 1))]
            d.ellipse([qx - S(5), qy - S(5), qx + S(5), qy + S(5)],
                      fill=color + (255,), outline=(255, 255, 255, 200), width=S(2))
        # 最佳值旗標
        bi = max(range(len(series)), key=lambda i: series[i])
        bx_, by_ = raw_pts[bi]
        d.line([(bx_, by_), (bx_, by_ - S(44))], fill=(255, 255, 255, 220), width=S(3))
        d.polygon([(bx_, by_ - S(44)), (bx_ + S(52), by_ - S(33)), (bx_, by_ - S(22))],
                  fill=color + (255,))
        queue_text((bx_ / SS + 8, by_ / SS - 68), f"最佳 {series[bi]:g}", 24,
                   (255, 255, 255, 255))
        ex, ey = sm_pts[-1]
        paste_center(img, soft_glow(S(56), color, 170), ex, ey)
        d = ImageDraw.Draw(img, "RGBA")
        d.ellipse([ex - S(7), ey - S(7), ex + S(7), ey + S(7)],
                  fill=(255, 255, 255, 255), outline=color + (255,), width=S(3))


def hud_texts(img, title, accent_line, lines, accent,
              progress=None, progress_label="", icon="star"):
    glass_panel(img, (44, 44, 478, 412), accent=accent)
    d = ImageDraw.Draw(img, "RGBA")
    queue_text((82, 80), title, 60, (255, 255, 255, 255))
    badge(img, 82, 146, accent_line, accent)
    for i, line in enumerate(lines):
        ly = 228 + i * 50
        if i == 0:
            score_icon(img, 104, ly + 22, icon, accent)
            d = ImageDraw.Draw(img, "RGBA")
            queue_text((140, ly + 8), line, 36, (230, 238, 245, 255))
        else:
            queue_text((82, ly + 8), line, 36, (230, 238, 245, 255))
    if progress is not None:
        progress_bar(img, (82, 372, 440, 390), progress, accent,
                     label=progress_label)


def hud_brand(img, sub, accent=(255, 209, 102)):
    glass_panel(img, (1442, 44, 1876, 200), accent=accent, motif=False)
    d = ImageDraw.Draw(img, "RGBA")
    queue_text((1478, 72), "神經網路自己玩", 48, (255, 255, 255, 255))
    queue_text((1478, 140), sub, 24, (206, 220, 232, 255))


def smoke_badge(img):
    glass_panel(img, (44, 956, 628, 1034), radius=20, accent=(255, 120, 90), motif=False)
    d = ImageDraw.Draw(img, "RGBA")
    queue_text((80, 978), "SMOKE 預覽幀 — 非正式訓練", 36, (255, 235, 228, 255))



# ---------------- UI 裝飾：頻道專屬識別（2027-01-01 用戶追加） ----------------
# 同一套 UI 語言、只換主題色：神經節點連線紋樣、角飾、徽章、進度條、
# 分數圖示、曲線旗標、章節標籤、畫面外框。裝飾不遮資訊、手機可讀。
def neural_motif(img, cx, cy, scale=1.0, color=(255, 209, 102), alpha=150, seed=7):
    """小型神經網路節點連線紋樣（3 層節點），面板角落微裝飾。"""
    rnd = random.Random(seed)
    layers = [3, 4, 2]
    nodes = []
    for li, count in enumerate(layers):
        col = []
        for i in range(count):
            nx = cx + S((li - 1) * 34 * scale)
            ny = cy + S((i - (count - 1) / 2) * 26 * scale + rnd.uniform(-3, 3))
            col.append((nx, ny))
        nodes.append(col)
    d = ImageDraw.Draw(img, "RGBA")
    for a, b in zip(nodes, nodes[1:]):
        for i, p0 in enumerate(a):
            for j in (i - 1, i):
                if 0 <= j < len(b):
                    d.line([p0, b[j]], fill=color + (int(alpha * 0.5),), width=S(2))
    for col in nodes:
        for nx, ny in col:
            r = S(6 * scale)
            d.ellipse([nx - r, ny - r, nx + r, ny + r], fill=color + (alpha,),
                      outline=(255, 255, 255, int(alpha * 0.8)), width=S(2))


def corner_ornaments(img, b, color, length=30, inset=0):
    """面板四角 L 形角飾。"""
    x0, y0, x1, y1 = box(b)
    d = ImageDraw.Draw(img, "RGBA")
    L, o = S(length), S(inset)
    for cx, cy, sx, sy in [(x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)]:
        d.line([(cx + sx * o, cy + sy * o), (cx + sx * (o + L), cy + sy * o)],
               fill=color + (235,), width=S(5))
        d.line([(cx + sx * o, cy + sy * o), (cx + sx * o, cy + sy * (o + L))],
               fill=color + (235,), width=S(5))
        r = S(5)
        d.ellipse([cx + sx * o - r, cy + sy * o - r, cx + sx * o + r, cy + sy * o + r],
                  fill=(255, 255, 255, 255), outline=color + (255,), width=S(2))


def outer_frame(img, color):
    """畫面裝飾外框：雙細線 + 四角節點，不搶遊戲畫面。"""
    d = ImageDraw.Draw(img, "RGBA")
    d.rounded_rectangle(box((16, 16, OW - 16, OH - 16)), radius=S(30),
                        outline=color + (110,), width=S(3))
    d.rounded_rectangle(box((24, 24, OW - 24, OH - 24)), radius=S(24),
                        outline=(255, 255, 255, 52), width=S(2))
    for cx, cy in [(16, 16), (OW - 16, 16), (16, OH - 16), (OW - 16, OH - 16)]:
        paste_center(img, soft_glow(S(64), color, 130), S(cx), S(cy))
        d = ImageDraw.Draw(img, "RGBA")
        r = S(8)
        d.ellipse([S(cx) - r, S(cy) - r, S(cx) + r, S(cy) + r],
                  fill=color + (255,), outline=(255, 255, 255, 230), width=S(3))


def progress_bar(img, b, frac, color, label=""):
    """圓角進度條：底槽、漸層填充、高光、端點節點。"""
    x0, y0, x1, y1 = box(b)
    d = ImageDraw.Draw(img, "RGBA")
    if label:
        queue_text((b[0], b[1] - 32), label, 24, (196, 212, 224, 255))
    d.rounded_rectangle([x0, y0, x1, y1], radius=S(9), fill=(255, 255, 255, 36),
                        outline=(255, 255, 255, 60), width=S(2))
    frac = max(0.0, min(1.0, frac))
    if frac > 0.01:
        fx = x0 + (x1 - x0) * frac
        grad = vgrad_np(max(2, int(fx - x0)), int(y1 - y0),
                        lerp(color, (255, 255, 255), 0.35), color).convert("RGBA")
        mask = Image.new("L", grad.size, 0)
        ImageDraw.Draw(mask).rounded_rectangle(
            [0, 0, grad.width - 1, grad.height - 1], radius=S(9), fill=255)
        img.paste(grad, (int(x0), int(y0)), mask)
        d = ImageDraw.Draw(img, "RGBA")
        r = S(11)
        paste_center(img, soft_glow(S(52), color, 150), fx, (y0 + y1) / 2)
        d = ImageDraw.Draw(img, "RGBA")
        d.ellipse([fx - r, (y0 + y1) / 2 - r, fx + r, (y0 + y1) / 2 + r],
                  fill=(255, 255, 255, 255), outline=color + (255,), width=S(4))


def badge(img, x, y, text, color):
    """世代/局數徽章：膠囊底 + 節點圖示 + 文字。回傳徽章寬度（輸出座標）。"""
    tw = text_width(text, 36)
    w = tw + 84
    glass_panel(img, (x, y, x + w, y + 62), radius=31, accent=None, decor=False)
    d = ImageDraw.Draw(img, "RGBA")
    d.rounded_rectangle(box((x, y, x + w, y + 62)), radius=S(31),
                        outline=color + (200,), width=S(3))
    neural_motif(img, S(x + 36), S(y + 31), scale=0.52, color=color, alpha=230, seed=9)
    queue_text((x + 62, y + 14), text, 36, color + (255,))
    return w


def score_icon(img, cx, cy, kind, color):
    """分數圖示：flappy=小管子、snake=小蘋果、star=星。"""
    d = ImageDraw.Draw(img, "RGBA")
    if kind == "apple":
        apple = apple_sprite().resize((S(54), S(54)), Image.LANCZOS)
        img.alpha_composite(apple, (int(S(cx) - S(27)), int(S(cy) - S(30))))
    elif kind == "pipe":
        d.rounded_rectangle(box((cx - 13, cy - 22, cx + 13, cy + 22)), radius=S(5),
                            fill=(84, 168, 96, 255), outline=(34, 92, 50, 255), width=S(3))
        d.rounded_rectangle(box((cx - 17, cy - 26, cx + 17, cy - 12)), radius=S(4),
                            fill=(104, 190, 112, 255), outline=(34, 92, 50, 255), width=S(3))
        d.line([(S(cx - 6), S(cy - 8)), (S(cx - 6), S(cy + 18))],
               fill=(220, 255, 228, 200), width=S(4))
    else:
        pts = []
        for i in range(10):
            ang = -math.pi / 2 + i * math.pi / 5
            rad = 22 if i % 2 == 0 else 10
            pts.append((S(cx + math.cos(ang) * rad), S(cy + math.sin(ang) * rad)))
        d.polygon(pts, fill=color + (255,), outline=(255, 255, 255, 220))


def chapter_tag(img, text, color):
    """章節小標籤：右上品牌面板下方，膠囊 + 節點。"""
    tw = text_width(text, 24)
    w = tw + 74
    x1, y0 = OW - 44, 214
    glass_panel(img, (x1 - w, y0, x1, y0 + 52), radius=26, decor=False)
    d = ImageDraw.Draw(img, "RGBA")
    d.rounded_rectangle(box((x1 - w, y0, x1, y0 + 52)), radius=S(26),
                        outline=color + (170,), width=S(2))
    neural_motif(img, S(x1 - w + 32), S(y0 + 26), scale=0.42, color=color, alpha=220, seed=11)
    queue_text((x1 - w + 54, y0 + 13), text, 24, (238, 244, 248, 255))


def finish(img):
    """降採樣到輸出尺寸 + 輕微銳化，再於最終解析度合成 UI 文字（像素銳利）。"""
    out = img.convert("RGB").resize((OW, OH), Image.LANCZOS)
    out = out.filter(ImageFilter.UnsharpMask(radius=2, percent=68, threshold=2))
    if _TEXT_QUEUE:
        d = ImageDraw.Draw(out)
        for x, y, text, size, fill in _TEXT_QUEUE:
            d.text((x, y), text, font=font(size), fill=fill[:3])
        _TEXT_QUEUE.clear()
    return out


# ---------------- Flappy：sprite 與背景 ----------------
def bird_sprite(size=640, hue_shift=0):
    """原創小鳥 sprite：徑向漸層身體、羽毛弧紋、肚子、尾羽、眼高光。"""
    key = ("bird", size, hue_shift)
    if key in _cache:
        return _cache[key]
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img, "RGBA")
    cx, cy, r = size * 0.52, size * 0.52, size * 0.34
    body = (246 - hue_shift, 186, 66)
    dark = (206 - hue_shift, 128, 34)
    # 尾羽（分層扇形 + 羽軸線）
    for i, ang in enumerate((-0.55, -0.28, 0.0, 0.28)):
        tx, ty = cx - r * 1.32, cy + r * (0.15 + ang * 0.8)
        d.polygon([(cx - r * 0.6, cy + r * 0.05), (tx, ty - r * 0.17),
                   (tx - r * 0.1, ty + r * 0.2)], fill=lerp(dark, body, i * 0.18) + (255,))
        d.line([(cx - r * 0.6, cy + r * 0.08), (tx, ty)], fill=(160, 92, 26, 200), width=5)
    # 身體徑向漸層（光源左上）
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dist = np.sqrt(((xx - (cx - r * 0.35)) / (r * 1.5)) ** 2 +
                   ((yy - (cy - r * 0.4)) / (r * 1.35)) ** 2)
    shade = np.clip(1.18 - dist * 0.55, 0.62, 1.18)
    ellipse = (((xx - cx) / r) ** 2 + ((yy - cy) / (r * 0.84)) ** 2) <= 1
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    for c in range(3):
        arr[:, :, c] = np.clip(body[c] * shade, 0, 255)
    arr[:, :, 3] = ellipse * 255
    body_img = Image.fromarray(arr, "RGBA")
    # 羽毛弧紋（clip 在身體內）
    feathers = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    fd = ImageDraw.Draw(feathers, "RGBA")
    for row in range(5):
        for col in range(6):
            fx = cx - r * 0.85 + col * r * 0.3 + (row % 2) * r * 0.15
            fy = cy - r * 0.55 + row * r * 0.27
            fd.arc([fx - r * 0.17, fy - r * 0.17, fx + r * 0.17, fy + r * 0.17],
                   start=15, end=165, fill=(176, 104, 30, 66), width=6)
            fd.arc([fx - r * 0.17, fy - r * 0.2, fx + r * 0.17, fy + r * 0.14],
                   start=15, end=165, fill=(255, 226, 150, 90), width=4)
    feathers.putalpha(Image.composite(feathers.split()[3],
                                       Image.new("L", (size, size), 0),
                                       body_img.split()[3]))
    body_img.alpha_composite(feathers)
    img.alpha_composite(body_img)
    d = ImageDraw.Draw(img, "RGBA")
    # 肚子（柔邊）
    belly = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(belly).ellipse([cx - r * 0.42, cy + r * 0.06, cx + r * 0.74, cy + r * 0.8],
                                  fill=(255, 234, 186, 235))
    img.alpha_composite(belly.filter(ImageFilter.GaussianBlur(10)))
    d = ImageDraw.Draw(img, "RGBA")
    # 頭頂羽毛
    for dx, tilt in [(-0.18, -0.1), (0.05, 0.0), (0.26, 0.1)]:
        d.ellipse([cx + r * (dx - 0.11), cy - r * 1.08, cx + r * (dx + 0.13), cy - r * 0.66],
                  fill=dark + (255,))
    # 腮紅柔邊
    cheek = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(cheek).ellipse([cx + r * 0.14, cy + r * 0.1, cx + r * 0.56, cy + r * 0.4],
                                  fill=(244, 138, 106, 130))
    img.alpha_composite(cheek.filter(ImageFilter.GaussianBlur(14)))
    d = ImageDraw.Draw(img, "RGBA")
    # 喙（上下兩片 + 高光）
    d.polygon([(cx + r * 0.76, cy - r * 0.1), (cx + r * 1.42, cy + r * 0.06),
               (cx + r * 0.76, cy + r * 0.2)], fill=(236, 110, 46, 255))
    d.line([(cx + r * 0.8, cy - r * 0.05), (cx + r * 1.34, cy + r * 0.05)],
           fill=(255, 176, 120, 220), width=6)
    d.polygon([(cx + r * 0.76, cy + r * 0.2), (cx + r * 1.2, cy + r * 0.17),
               (cx + r * 0.76, cy + r * 0.42)], fill=(198, 80, 34, 255))
    # 眼睛（虹膜漸層 + 雙高光）
    ex, ey, er = cx + r * 0.42, cy - r * 0.3, r * 0.31
    d.ellipse([ex - er, ey - er * 1.05, ex + er, ey + er * 1.05], fill=(255, 255, 255, 255))
    d.ellipse([ex - er * 0.62, ey - er * 0.62, ex + er * 0.78, ey + er * 0.62],
              fill=(58, 40, 28, 255))
    d.ellipse([ex - er * 0.34, ey - er * 0.36, ex + er * 0.5, ey + er * 0.36],
              fill=(22, 18, 16, 255))
    d.ellipse([ex + er * 0.08, ey - er * 0.42, ex + er * 0.44, ey - er * 0.06],
              fill=(255, 255, 255, 255))
    d.ellipse([ex - er * 0.3, ey + er * 0.22, ex - er * 0.08, ey + er * 0.44],
              fill=(255, 255, 255, 170))
    _cache[key] = img
    return img


def wing_sprite(size=420):
    key = ("wing", size)
    if key in _cache:
        return _cache[key]
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img, "RGBA")
    cx, cy = size * 0.72, size * 0.3
    for i in range(6):
        ang = math.radians(128 + i * 13)
        length = size * (0.62 - i * 0.045)
        tx, ty = cx + math.cos(ang) * length, cy - math.sin(ang) * length * -0.72
        ty = cy + abs(math.sin(ang)) * length * 0.72
        col = lerp((222, 146, 44), (168, 96, 28), i / 5)
        d.polygon([(cx, cy), (tx, ty - size * 0.055), (tx - size * 0.03, ty + size * 0.075)],
                  fill=col + (255,))
        d.line([(cx, cy), (tx, ty)], fill=(140, 78, 22, 190), width=5)
    d.ellipse([cx - size * 0.17, cy - size * 0.1, cx + size * 0.1, cy + size * 0.17],
              fill=(232, 162, 56, 255))
    _cache[key] = img
    return img


def draw_bird(img, cx, cy, r, flap_phase=0.0, alpha=255, hue_shift=0):
    target = int(r * 2 / 0.34)  # sprite 內身體半徑佔 0.34
    phase_q = round(math.sin(flap_phase) * 6)
    key = ("bird_rz", hue_shift, target, alpha, phase_q)
    if key not in _cache:
        bird = bird_sprite(640, hue_shift).resize((target, target), Image.LANCZOS)
        wing = wing_sprite().resize((int(target * 0.5), int(target * 0.5)), Image.LANCZOS)
        wing = wing.rotate(phase_q * 5.2, resample=Image.BICUBIC,
                           center=(wing.width * 0.72, wing.height * 0.3))
        if alpha < 255:
            for im in (bird, wing):
                im.putalpha(im.split()[3].point(lambda v: int(v * alpha / 255)))
        _cache[key] = (bird, wing)
    bird, wing = _cache[key]
    img.alpha_composite(bird, (int(cx - target * 0.52), int(cy - target * 0.52)))
    img.alpha_composite(wing, (int(cx - target * 0.46), int(cy - target * 0.30)))


def cloud_sprite(seed, w=620):
    key = ("cloud", seed, w)
    if key in _cache:
        return _cache[key]
    h = int(w * 0.42)
    rnd = random.Random(seed)
    blobs = [(rnd.uniform(0.18, 0.82) * w, rnd.uniform(0.38, 0.62) * h,
              rnd.uniform(0.16, 0.3) * w) for _ in range(9)]
    shade = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shade)
    for x, y, r in blobs:
        sd.ellipse([x - r, y - r * 0.55 + h * 0.1, x + r, y + r * 0.55 + h * 0.1],
                   fill=(168, 196, 220, 190))
    top = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    td = ImageDraw.Draw(top)
    for x, y, r in blobs:
        td.ellipse([x - r, y - r * 0.55, x + r, y + r * 0.55], fill=(255, 255, 255, 225))
    img = shade.filter(ImageFilter.GaussianBlur(26))
    img.alpha_composite(top.filter(ImageFilter.GaussianBlur(20)))
    # 邊緣羽化，避免矩形裁切邊
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    win = (np.sin(np.pi * np.clip(xx / w, 0, 1)) ** 0.7 *
           np.sin(np.pi * np.clip(yy / h, 0, 1)) ** 0.7)
    a = np.asarray(img.split()[3], dtype=np.float32) * win
    img.putalpha(Image.fromarray(a.astype(np.uint8)))
    _cache[key] = img
    return img


def pipe_texture():
    if "pipe_tex" in _cache:
        return _cache["pipe_tex"]
    w, h = 512, 1024
    base = vgrad_np(w, h, (96, 172, 104), (64, 138, 78))
    noise = fbm(w, h, seed=21, octaves=6, base=6)
    brushed = np.repeat(fbm(w, 8, seed=22, octaves=4, base=32)[:1, :], h, axis=0)
    img = apply_texture(base, noise * 0.6 + brushed * 0.4, strength=0.13)
    # 苔蘚斑塊（低頻噪聲 threshold）
    moss_n = fbm(w, h, seed=23, octaves=4, base=3)
    arr = np.asarray(img, dtype=np.float32)
    moss = np.clip((moss_n - 0.58) * 3.2, 0, 0.75)[:, :, None]
    arr = arr * (1 - moss) + np.array((44, 104, 52), dtype=np.float32)[None, None, :] * moss
    # 水平圓柱光影：左上光源，高光偏左、右側壓暗
    t = np.linspace(0, 1, w, dtype=np.float32)[None, :, None]
    cyl = 0.52 + 0.78 * np.exp(-((t - 0.3) ** 2) / 0.028) - 0.22 * np.clip(t - 0.72, 0, 1) / 0.28
    arr *= cyl
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")
    _cache["pipe_tex"] = img
    return img


def draw_pipe(img, x, y0, y1, w, cap_at_bottom):
    tex = pipe_texture()
    height = max(1, int(y1 - y0))
    bk = ("pipe_body", int(w), height)
    if bk not in _cache:
        _cache[bk] = tex.resize((int(w), height), Image.LANCZOS)
    body = _cache[bk]
    img.alpha_composite(body, (int(x), int(y0)))
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([x, y0, x + w, y1], outline=(30, 76, 42, 255), width=S(3))
    d.line([(x + S(3), y0), (x + S(3), y1)], fill=(220, 255, 225, 90), width=S(3))
    # 管口 cap：更寬、斜面高光、內側暗影、鉚釘
    cap_h, over = S(46), S(11)
    cy0 = y1 - cap_h if cap_at_bottom else y0
    cy1 = y1 if cap_at_bottom else y0 + cap_h
    ck = ("pipe_cap", int(w + over * 2), int(cap_h))
    if ck not in _cache:
        _cache[ck] = ImageEnhance.Brightness(
            tex.resize((int(w + over * 2), int(cap_h)), Image.LANCZOS)).enhance(1.1)
    cap = _cache[ck]
    img.alpha_composite(cap, (int(x - over), int(cy0)))
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([x - over, cy0, x + w + over, cy1], outline=(30, 76, 42, 255), width=S(3))
    edge_y = cy1 if cap_at_bottom else cy0
    d.line([(x - over, edge_y), (x + w + over, edge_y)],
           fill=(235, 255, 238, 200), width=S(4))
    inner_y = cy0 if cap_at_bottom else cy1
    d.line([(x - over, inner_y), (x + w + over, inner_y)],
           fill=(18, 48, 28, 190), width=S(6))
    for fx in (0.12, 0.88):
        rx = x + w * fx
        ry = (cy0 + cy1) / 2
        d.ellipse([rx - S(7), ry - S(7), rx + S(7), ry + S(7)], fill=(52, 104, 62, 255),
                  outline=(24, 62, 36, 255), width=S(2))
        d.ellipse([rx - S(3), ry - S(4), rx + S(1), ry], fill=(215, 245, 220, 220))


def flappy_background(ground_y):
    key = ("flappy_bg", int(ground_y))
    if key in _cache:
        return _cache[key].copy()
    img = vgrad_np(W, H, (88, 156, 204), (222, 240, 242), diag=0.05).convert("RGBA")
    # 太陽柔光
    paste_center(img, soft_glow(S(760), (255, 232, 160), 200), S(1645), S(150))
    d = ImageDraw.Draw(img, "RGBA")
    d.ellipse(box((1588, 92, 1702, 206)), fill=(255, 244, 196, 255))
    # 遠山（兩層視差剪影 + 霧化）
    for base_y, amp, col, seed, blur in [(760, 190, (132, 172, 196, 200), 31, 6),
                                         (850, 150, (104, 158, 150, 230), 32, 3)]:
        ridge = fbm(OW, 8, seed=seed, octaves=4, base=5)[0]
        pts = [(S(x), S(base_y - amp * ridge[x])) for x in range(0, OW, 8)]
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(layer).polygon(pts + [(W, H), (0, H)], fill=col)
        img.alpha_composite(layer.filter(ImageFilter.GaussianBlur(S(blur))))
    # 近丘（紋理 + 樹影）
    hill = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ridge = fbm(OW, 8, seed=33, octaves=4, base=4)[0]
    pts = [(S(x), S(ground_y / SS - 96 * ridge[x] - 6)) for x in range(0, OW, 8)]
    ImageDraw.Draw(hill).polygon(pts + [(W, H), (0, H)], fill=(110, 170, 116, 255))
    hill_rgb = apply_texture(hill.convert("RGB"), fbm(W // 2, H // 2, seed=34),
                             strength=0.09)
    hill_rgb.putalpha(hill.split()[3])
    img.alpha_composite(hill_rgb)
    d = ImageDraw.Draw(img, "RGBA")
    rnd = random.Random(35)
    for _ in range(46):  # 樹：樹幹 + 三層樹冠
        tx = rnd.uniform(0, OW)
        ty = ground_y / SS - 96 * ridge[min(OW - 1, int(tx))] - 4
        th = rnd.uniform(34, 74)
        d.rectangle(box((tx - 3, ty - th * 0.4, tx + 3, ty)), fill=(92, 70, 48, 255))
        for i in range(3):
            r = th * (0.34 - i * 0.07)
            cy = ty - th * (0.45 + i * 0.24)
            d.ellipse(box((tx - r, cy - r, tx + r, cy + r)),
                      fill=lerp((66, 132, 80), (96, 168, 96), i / 2) + (255,))
    # 地面：土層紋理 + 草皮 + 草葉 + 石子
    gy = ground_y / SS
    soil = vgrad_np(W, int(H - ground_y), (202, 170, 112), (150, 116, 72))
    soil = apply_texture(soil, fbm(W // 2, max(8, (H - int(ground_y)) // 2), seed=36),
                         strength=0.14)
    img.paste(soil, (0, int(ground_y)))
    d = ImageDraw.Draw(img, "RGBA")
    for i, yy in enumerate(range(int(gy) + 44, OH, 34)):  # 土層橫紋
        d.line([(0, S(yy)), (W, S(yy + (i % 3 - 1) * 6))], fill=(128, 96, 58, 90), width=S(5))
    grass = vgrad_np(W, S(34), (128, 196, 104), (88, 158, 82))
    grass = apply_texture(grass, fbm(W // 2, 40, seed=37), strength=0.12)
    img.paste(grass, (0, int(ground_y)))
    d = ImageDraw.Draw(img, "RGBA")
    d.line([(0, ground_y + S(2)), (W, ground_y + S(2))], fill=(214, 248, 188, 200), width=S(3))
    rnd = random.Random(38)
    for _ in range(420):  # 草葉
        gx = rnd.uniform(0, OW)
        gh = rnd.uniform(8, 24)
        lean = rnd.uniform(-6, 6)
        col = lerp((84, 156, 78), (150, 214, 110), rnd.random())
        d.line([(S(gx), ground_y + S(6)), (S(gx + lean), ground_y + S(6) - S(gh))],
               fill=col + (255,), width=S(3))
    for _ in range(60):  # 石子
        sx, sy, sr = rnd.uniform(0, OW), rnd.uniform(gy + 52, OH - 16), rnd.uniform(4, 13)
        d.ellipse(box((sx - sr, sy - sr * 0.6, sx + sr, sy + sr * 0.6)),
                  fill=(168, 150, 128, 255))
        d.ellipse(box((sx - sr * 0.6, sy - sr * 0.5, sx, sy - sr * 0.1)),
                  fill=(214, 200, 176, 255))
    img = grain(vignette(img, 0.18), 0.022, seed=5)
    _cache[key] = img
    return img.copy()


def draw_flappy_frame(replay, episode_idx=2, frame_idx=90):
    meta, metrics = replay["meta"], replay["metrics"]
    ep = replay["episodes"][min(episode_idx, len(replay["episodes"]) - 1)]
    frame = ep["frames"][min(frame_idx, len(ep["frames"]) - 1)]
    env = meta["env"]
    scale = 880 / env["H"]
    gx = (OW - env["W"] * scale) / 2
    gy = 100

    def X(v): return S(gx + v * scale)
    def Y(v): return S(gy + v * scale)
    ground_y = Y(env["H"] - env["ground_h"])
    img = flappy_background(ground_y).convert("RGBA")
    # 雲（視差：依 t 緩慢移動，逐幀渲染時連續）
    t = frame["t"]
    for i, (base_x, cy, cw, speed) in enumerate(
            [(240, 120, 560, 0.35), (900, 84, 700, 0.22), (1500, 170, 520, 0.45),
             (560, 230, 420, 0.55), (1780, 90, 640, 0.28)]):
        cx = (base_x - t * speed) % (OW + 700) - 350
        cloud = cloud_sprite(40 + i, cw * SS)
        img.alpha_composite(cloud, (int(S(cx) - cloud.width / 2), int(S(cy))))
    # 管子投影 + 本體
    for px, gap_y in frame["pipes"]:
        top = gap_y - env["pipe_gap"] / 2
        bot = gap_y + env["pipe_gap"] / 2
        pw = S(env["pipe_w"] * scale)
        drop_shadow(img, lambda d, c, px=px, top=top: d.rectangle(
            [X(px), 0, X(px) + pw, Y(top)], fill=c), offset=(16, 10), blur=14, alpha=70)
        draw_pipe(img, X(px), -S(10), Y(top), pw, cap_at_bottom=True)
        draw_pipe(img, X(px), Y(bot), ground_y, pw, cap_at_bottom=False)
    birds = frame["birds_y"]
    for i, by in enumerate(birds[1:40]):
        draw_bird(img, X(env["bird_x"]) + S((i % 5 - 2) * 17), Y(by), S(33),
                  flap_phase=t / 4 + i * 1.7, alpha=92, hue_shift=(i * 7) % 40)
    if birds:
        # 接觸陰影（隨高度縮放）
        hgt = max(0.0, min(1.0, (ground_y - Y(birds[0])) / S(700)))
        sw = S(58) * (1 - hgt * 0.45)
        sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ImageDraw.Draw(sh).ellipse([X(env["bird_x"]) - sw, ground_y + S(16),
                                    X(env["bird_x"]) + sw, ground_y + S(44)],
                                   fill=(52, 44, 26, int(120 * (1 - hgt * 0.6))))
        img.alpha_composite(sh.filter(ImageFilter.GaussianBlur(S(10))))
        draw_bird(img, X(env["bird_x"]), Y(birds[0]), S(46), flap_phase=t / 3.2)
    outer_frame(img, (255, 209, 102))
    hud_texts(img, "飛鳥過管", f"第 {ep['generation']} 代",
              [f"最佳分數 {frame['score']}",
               f"存活 {frame['alive_count']} / {meta['population']}"],
              (255, 209, 102),
              progress=frame["alive_count"] / max(1, meta["population"]),
              progress_label="存活比例", icon="pipe")
    hud_brand(img, "輸入：5 個狀態數值", accent=(255, 209, 102))
    chapter_tag(img, "EP01 · 演化訓練中", (255, 209, 102))
    draw_curve(img, (1442, 636, 1876, 944),
               [m["best_score"] for m in metrics], label="學習曲線：最佳過管數")
    if meta.get("smoke"):
        smoke_badge(img)
    return finish(img)


# ---------------- Snake：sprite 與棋盤 ----------------
def snake_segment_sprite(idx, total=10, size=320):
    """蛇身節 sprite：徑向漸層 + 鱗片弧紋 + 頂部高光，idx 0=頭側最亮。"""
    key = ("seg", idx, total, size)
    if key in _cache:
        return _cache[key]
    t = idx / max(1, total - 1)
    base = lerp((98, 198, 114), (40, 118, 78), t)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = cy = size / 2
    r = size * 0.48
    dist = np.sqrt(((xx - cx * 0.82) / (r * 1.45)) ** 2 + ((yy - cy * 0.8) / (r * 1.4)) ** 2)
    shade = np.clip(1.22 - dist * 0.62, 0.58, 1.22)
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    for c in range(3):
        arr[:, :, c] = np.clip(base[c] * shade, 0, 255)
    arr[:, :, 3] = (np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) <= r) * 255
    img = Image.fromarray(arr, "RGBA")
    # 鱗片：交錯弧紋，深淺兩道
    scales = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    sd = ImageDraw.Draw(scales, "RGBA")
    step = size // 5
    for row in range(6):
        for col in range(6):
            fx = col * step + (row % 2) * step // 2 - step // 4
            fy = row * step - step // 3
            sd.arc([fx, fy, fx + step, fy + step], start=10, end=170,
                   fill=(24, 88, 54, 78), width=7)
            sd.arc([fx, fy - 6, fx + step, fy + step - 6], start=10, end=170,
                   fill=(205, 255, 205, 80), width=5)
    scales.putalpha(Image.composite(scales.split()[3],
                                    Image.new("L", (size, size), 0), img.split()[3]))
    img.alpha_composite(scales)
    d = ImageDraw.Draw(img, "RGBA")
    d.ellipse([cx - r * 0.55, cy - r * 0.78, cx + r * 0.05, cy - r * 0.34],
              fill=(235, 255, 230, 78))  # 鏡面高光
    img = img.filter(ImageFilter.GaussianBlur(1.2))
    _cache[key] = img
    return img


def apple_sprite(size=360):
    key = ("apple", size)
    if key in _cache:
        return _cache[key]
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    cx, cy, r = size * 0.5, size * 0.56, size * 0.36
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dist = np.sqrt(((xx - cx * 0.8) / (r * 1.5)) ** 2 + ((yy - cy * 0.82) / (r * 1.45)) ** 2)
    shade = np.clip(1.3 - dist * 0.75, 0.5, 1.3)
    body_mask = (((xx - cx) / r) ** 2 + ((yy - cy) / (r * 0.94)) ** 2) <= 1
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    for c, v in enumerate((214, 52, 60)):
        arr[:, :, c] = np.clip(v * shade, 0, 255)
    arr[:, :, 3] = body_mask * 255
    img.alpha_composite(Image.fromarray(arr, "RGBA"))
    d = ImageDraw.Draw(img, "RGBA")
    # 果皮斑點
    rnd = random.Random(51)
    for _ in range(34):
        ang, rad = rnd.uniform(0, 6.28), rnd.uniform(0.15, 0.92)
        px, py = cx + math.cos(ang) * r * rad, cy + math.sin(ang) * r * 0.94 * rad
        d.ellipse([px - 3, py - 3, px + 3, py + 3], fill=(255, 205, 170, 58))
    # 頂部凹陷 + 果梗 + 葉（葉脈）
    d.ellipse([cx - r * 0.3, cy - r * 1.02, cx + r * 0.3, cy - r * 0.72],
              fill=(150, 34, 42, 255))
    d.line([(cx, cy - r * 0.88), (cx + r * 0.16, cy - r * 1.34)],
           fill=(104, 70, 40, 255), width=13)
    leaf = [(cx + r * 0.12, cy - r * 1.3), (cx + r * 0.78, cy - r * 1.52),
            (cx + r * 1.02, cy - r * 1.06), (cx + r * 0.42, cy - r * 0.92)]
    d.polygon(leaf, fill=(84, 172, 88, 255))
    d.line([leaf[0], leaf[2]], fill=(46, 116, 56, 255), width=6)
    for f in (0.3, 0.55, 0.8):
        px = leaf[0][0] + (leaf[2][0] - leaf[0][0]) * f
        py = leaf[0][1] + (leaf[2][1] - leaf[0][1]) * f
        d.line([(px, py), (px + r * 0.14, py - r * 0.16)], fill=(46, 116, 56, 200), width=4)
    # 鏡面高光（柔邊）
    hl = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(hl).ellipse([cx - r * 0.62, cy - r * 0.66, cx - r * 0.12, cy - r * 0.08],
                               fill=(255, 225, 215, 215))
    img.alpha_composite(hl.filter(ImageFilter.GaussianBlur(12)))
    _cache[key] = img
    return img


def snake_background(grid):
    key = ("snake_bg", grid)
    if key in _cache:
        return _cache[key].copy()
    img = vgrad_np(W, H, (26, 42, 48), (12, 20, 26), diag=0.06).convert("RGBA")
    # 柔和 bokeh 光斑（模糊大圓，不再硬邊）
    for cx, cy, r, col, peak in [(280, 170, 520, (62, 128, 104), 90),
                                 (1720, 920, 640, (52, 112, 96), 80),
                                 (1740, 150, 420, (72, 130, 110), 70),
                                 (180, 940, 460, (44, 96, 88), 66)]:
        paste_center(img, soft_glow(S(r), col, peak), S(cx), S(cy))
    # 漂浮微粒
    rnd = random.Random(52)
    dust = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dd = ImageDraw.Draw(dust)
    for _ in range(240):
        px, py, pr = rnd.uniform(0, OW), rnd.uniform(0, OH), rnd.uniform(1.2, 3.6)
        dd.ellipse(box((px - pr, py - pr, px + pr, py + pr)),
                   fill=(200, 240, 215, rnd.randint(28, 90)))
    img.alpha_composite(dust.filter(ImageFilter.GaussianBlur(S(1.6))))
    # 棋盤外框：深木/金屬質感 + 內陰影
    board, bx, by = 880, (OW - 880) / 2, 100
    cell = board / grid
    drop_shadow(img, lambda d, c: d.rounded_rectangle(
        box((bx - 30, by - 30, bx + board + 30, by + board + 30)), radius=S(40), fill=c),
        offset=(0, 18), blur=26, alpha=150)
    frame = vgrad_np(S(board + 60), S(board + 60), (52, 78, 66), (28, 48, 40), diag=0.1)
    frame = apply_texture(frame, fbm((board + 60) // 2, (board + 60) // 2, seed=53),
                          strength=0.1)
    fmask = Image.new("L", frame.size, 0)
    ImageDraw.Draw(fmask).rounded_rectangle([0, 0, frame.width - 1, frame.height - 1],
                                            radius=S(40), fill=255)
    img.paste(frame, (S(int(bx - 30)), S(int(by - 30))), fmask)
    d = ImageDraw.Draw(img, "RGBA")
    d.rounded_rectangle(box((bx - 30, by - 30, bx + board + 30, by + board + 30)),
                        radius=S(40), outline=(190, 230, 200, 90), width=S(2))
    # 格子：斜面（上亮下暗）+ 紋理噪聲
    noise = fbm(board // 2, board // 2, seed=54, octaves=6)
    for gx_ in range(grid):
        for gy_ in range(grid):
            light = (gx_ + gy_) % 2 == 0
            top = (64, 112, 82) if light else (52, 98, 72)
            bottom = (46, 88, 64) if light else (38, 78, 56)
            tile = vgrad_np(S(int(cell)) - S(4), S(int(cell)) - S(4), top, bottom, diag=0.12)
            sub = noise[int(gy_ * cell / 2):int((gy_ + 1) * cell / 2),
                        int(gx_ * cell / 2):int((gx_ + 1) * cell / 2)]
            tile = apply_texture(tile, sub, strength=0.16)
            tmask = Image.new("L", tile.size, 0)
            ImageDraw.Draw(tmask).rounded_rectangle(
                [0, 0, tile.width - 1, tile.height - 1], radius=S(12), fill=255)
            img.paste(tile, (int(S(bx + gx_ * cell) + S(2)),
                             int(S(by + gy_ * cell) + S(2))), tmask)
            d = ImageDraw.Draw(img, "RGBA")
            x0, y0 = S(bx + gx_ * cell) + S(2), S(by + gy_ * cell) + S(2)
            x1, y1 = S(bx + (gx_ + 1) * cell) - S(2), S(by + (gy_ + 1) * cell) - S(2)
            d.line([(x0 + S(10), y0 + S(2)), (x1 - S(10), y0 + S(2))],
                   fill=(220, 255, 228, 70), width=S(2))
            d.line([(x0 + S(10), y1 - S(2)), (x1 - S(10), y1 - S(2))],
                   fill=(8, 26, 18, 110), width=S(2))
    # 玻璃反光斜帶
    refl = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(refl).polygon(
        [(S(bx + 90), S(by)), (S(bx + 430), S(by)),
         (S(bx + 150), S(by + board)), (S(bx - 40), S(by + board))],
        fill=(255, 255, 255, 26))
    board_mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(board_mask).rounded_rectangle(
        box((bx, by, bx + board, by + board)), radius=S(24), fill=255)
    refl.putalpha(Image.composite(refl.split()[3], Image.new("L", (W, H), 0), board_mask))
    img.alpha_composite(refl.filter(ImageFilter.GaussianBlur(S(24))))
    img = grain(vignette(img, 0.34), 0.03, seed=6)
    _cache[key] = img
    return img.copy()


def draw_snake_frame(replay, episode_idx=-1, frame_idx=None):
    meta, metrics = replay["meta"], replay["metrics"]
    ep = replay["episodes"][episode_idx]
    if frame_idx is None:
        frame_idx = max(range(len(ep["frames"])), key=lambda i: ep["frames"][i]["score"])
    frame = ep["frames"][frame_idx]
    grid = meta["grid"]
    img = snake_background(grid).convert("RGBA")
    board, bx, by = 880, (OW - 880) / 2, 100
    cell = board / grid

    def C(gx_, gy_):
        return S(bx + (gx_ + 0.5) * cell), S(by + (gy_ + 0.5) * cell)
    # 蘋果（脈動光暈 + 接觸陰影）
    if frame["food"]:
        fx, fy = frame["food"]
        cx, cy = C(fx, fy)
        paste_center(img, soft_glow(S(210), (255, 110, 100), 110), cx, cy)
        sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ImageDraw.Draw(sh).ellipse([cx - S(cell * 0.32), cy + S(cell * 0.3),
                                    cx + S(cell * 0.32), cy + S(cell * 0.45)],
                                   fill=(0, 0, 0, 110))
        img.alpha_composite(sh.filter(ImageFilter.GaussianBlur(S(7))))
        apple = apple_sprite().resize((S(int(cell * 1.5)), S(int(cell * 1.5))),
                                      Image.LANCZOS)
        img.alpha_composite(apple, (int(cx - apple.width / 2),
                                    int(cy - apple.height * 0.56)))
    # 蛇身：沿路徑插值連續貼節 sprite（不再分離圓球）
    snake = frame["snake"]
    n = len(snake)
    if n:
        path = [C(x, y) for x, y in snake]
        # 柔和投影（整條路徑粗線模糊）
        sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ImageDraw.Draw(sh).line(path, fill=(0, 0, 0, 105), width=S(int(cell * 0.72)),
                                joint="curve")
        img.alpha_composite(sh.filter(ImageFilter.GaussianBlur(S(9))),
                            (S(5), S(11)))
        # 插值點：每 0.16 格一個節，半徑頭->尾漸縮
        points = []
        for i in range(n - 1):
            (x0, y0), (x1, y1) = path[i], path[i + 1]
            steps = 6
            for k in range(steps):
                f = k / steps
                points.append((x0 + (x1 - x0) * f, y0 + (y1 - y0) * f,
                               (i + f) / max(1, n - 1)))
        points.append((path[-1][0], path[-1][1], 1.0))
        for px, py, t in reversed(points):
            r = S(cell * (0.48 - 0.15 * t))
            idx = min(9, int(t * 10))
            seg_key = ("seg_rz", idx, int(r * 2))
            if seg_key not in _cache:
                _cache[seg_key] = snake_segment_sprite(idx).resize(
                    (int(r * 2), int(r * 2)), Image.LANCZOS)
            seg = _cache[seg_key]
            img.alpha_composite(seg, (int(px - r), int(py - r)))
        # 蛇頭：眼睛（虹膜+高光）+ 舌頭
        hx, hy = snake[0]
        cx, cy = C(hx, hy)
        nxt = snake[1] if n > 1 else (hx - 1, hy)
        dx, dy = hx - nxt[0], hy - nxt[1]
        px_, py_ = -dy, dx
        d = ImageDraw.Draw(img, "RGBA")
        for s in (-1, 1):
            ex = cx + S(dx * cell * 0.13 + px_ * s * cell * 0.2)
            ey = cy + S(dy * cell * 0.13 + py_ * s * cell * 0.2)
            er = S(cell * 0.145)
            d.ellipse([ex - er, ey - er, ex + er, ey + er], fill=(255, 255, 255, 255),
                      outline=(30, 90, 56, 160), width=S(2))
            d.ellipse([ex - er * 0.55 + S(dx * 3), ey - er * 0.55 + S(dy * 3),
                       ex + er * 0.55 + S(dx * 3), ey + er * 0.55 + S(dy * 3)],
                      fill=(52, 36, 24, 255))
            d.ellipse([ex - er * 0.3 + S(dx * 3), ey - er * 0.34 + S(dy * 3),
                       ex + er * 0.3 + S(dx * 3), ey + er * 0.26 + S(dy * 3)],
                      fill=(18, 16, 14, 255))
            d.ellipse([ex + er * 0.12, ey - er * 0.42, ex + er * 0.44, ey - er * 0.1],
                      fill=(255, 255, 255, 255))
        tx, ty = cx + S(dx * cell * 0.46), cy + S(dy * cell * 0.46)
        d.line([(tx, ty), (tx + S(dx * 28), ty + S(dy * 28))],
               fill=(230, 80, 100, 255), width=S(7))
        for s in (-1, 1):
            d.line([(tx + S(dx * 28), ty + S(dy * 28)),
                    (tx + S(dx * 48 + px_ * s * 13), ty + S(dy * 48 + py_ * s * 13))],
                   fill=(230, 80, 100, 255), width=S(6))
    outer_frame(img, (150, 230, 160))
    hud_texts(img, "貪食蛇", f"第 {ep['episode']} 局後",
              [f"分數 {frame['score']} 顆", f"蛇長 {n}"], (150, 230, 160),
              progress=ep["episode"] / max(1, len(metrics)),
              progress_label="訓練進度", icon="apple")
    hud_brand(img, "DQN · 輸入 11 個狀態數值", accent=(150, 230, 160))
    chapter_tag(img, "EP02 · DQN 訓練中", (150, 230, 160))
    draw_curve(img, (1442, 636, 1876, 944),
               [m["mean_score_100"] for m in metrics],
               color=(150, 230, 160), label="學習曲線：百局平均分數")
    if meta.get("smoke"):
        smoke_badge(img)
    return finish(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flappy", default="smoke/ep01/replay.json")
    ap.add_argument("--snake", default="smoke/ep02/replay.json")
    ap.add_argument("--outdir", default="preview")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    with open(args.flappy) as f:
        flappy = json.load(f)
    with open(args.snake) as f:
        snake = json.load(f)
    best_ep = max(range(len(snake["episodes"])),
                  key=lambda i: max(fr["score"] for fr in snake["episodes"][i]["frames"]))
    jobs = [("ep01_flappy_preview_v4.png", lambda: draw_flappy_frame(flappy)),
            ("ep02_snake_preview_v4.png",
             lambda: draw_snake_frame(snake, episode_idx=best_ep))]
    for name, fn in jobs:
        t0 = time.perf_counter()
        img = fn()
        cold = time.perf_counter() - t0
        t0 = time.perf_counter()
        fn()  # 快取暖機後逐幀成本
        warm = time.perf_counter() - t0
        path = os.path.join(args.outdir, name)
        img.save(path)
        print(f"{path} {img.size} {os.path.getsize(path)} bytes "
              f"cold={cold:.2f}s warm_frame={warm:.2f}s")


if __name__ == "__main__":
    main()
