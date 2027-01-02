# 神經網路自己玩

YouTube 頻道「神經網路自己玩」的公開程式碼。

每一集把一個經典網頁遊戲**原創重做**一遍，再教一個神經網路自己玩：
從第一代集體亂死開始，看它一代一代、或一局一局學會。
長影片是完整訓練過程，Shorts 是精華；這裡放的是影片裡實際跑的訓練程式，
你可以直接拿去跑、改參數、換 seed，看它學出什麼不一樣的東西。

## 集數

| 集數 | 遊戲 | 演算法 | 程式 | 影片 |
|---|---|---|---|---|
| Ep01 | 飛鳥過管 | 遺傳演化（NEAT-like） | [`episodes/ep01-flappy/train.py`](episodes/ep01-flappy/train.py) | [YouTube](https://youtu.be/SD7ZYcWOMeo) |
| Ep02 | 貪食蛇 | DQN | [`episodes/ep02-snake/train.py`](episodes/ep02-snake/train.py) | [YouTube](https://youtu.be/caA2Zl8MDAg) |
| Ep03 | 跑酷小恐龍 | 遺傳演化 MLP（三段式） | [`episodes/ep03-dino/train.py`](episodes/ep03-dino/train.py) | [YouTube](https://youtu.be/bv2xWLKk6ys) |

之後每一集都會在 `episodes/` 下新增一個資料夾，並更新這張表。

## 先講清楚：網路看到的不是畫面

這兩集的網路**不看像素**。它拿到的是我們算好的狀態數值：

- **Ep01 飛鳥過管**：5 個數值——鳥的高度、垂直速度、到下一根管的水平距離、
  與管口中心的垂直差、管口半高。輸出只有一個決定：拍翅，或不拍。
- **Ep02 貪食蛇**：11 個數值——三個方向下一步會不會死、目前方向、
  食物在上下左右哪一邊。輸出是相對方向：直行、左轉、右轉。

所以這不是「AI 看著螢幕自己學會玩遊戲」，而是「給它幾個關鍵數字，
看它能不能自己找出對應的動作」。影片裡也會這樣明講。
獎勵怎麼設計、教練偷偷給了多少提示（例如貪食蛇的距離塑形），
都寫在各集程式的檔頭和 [`docs/training-methods.md`](docs/training-methods.md)。

另外 Ep01 用的是**固定拓撲的遺傳演化**（只演化權重，網路結構不變），
嚴格來說是 NEAT-like，不是完整的 NEAT——差別也在訓練方法文件裡說明。

## 自己跑跑看（Google Colab，免費）

不用裝任何東西，瀏覽器就能跑：

1. 打開 [Google Colab](https://colab.research.google.com/)，登入你的 Google 帳號，
   新增一個筆記本。
2. 把想跑的那一集 `train.py` 上傳到 Colab 工作階段
   （左側檔案面板 → 上傳），或直接把整份程式碼貼進一個 cell。
3. 在 cell 執行：

   ```bash
   !python train.py
   ```

   貼程式碼的版本則在最後加一行 `main()`。
4. 等它跑完（Ep01 族群 120 × 50 代、Ep02 訓練 2500 局，
   免費 CPU 大約數分鐘），輸出會打包成一個 `*_results.zip`，
   裡面有 `metrics.csv`（學習曲線數據）、`replay.json`（可重播的訓練過程）、
   `champion_weights.json`（冠軍網路權重）和 `learning_curve.png`。

本機跑也可以：

```bash
pip install -r requirements.txt
python3 episodes/ep01-flappy/train.py --smoke   # 小規模快速驗證
python3 episodes/ep02-snake/train.py            # 正式規模（建議裝 torch）
```

`--smoke` 只是確認程式能跑的小規模測試，**不是正式訓練成果**，
分數低是正常的。

### 可以改什麼

每個 `train.py` 開頭都有一個 `CONFIG` 字典，改那裡就好，例如：

- `seed`：換隨機種子，看演化/學習走出完全不同的路。
- Ep01：`population`（族群大小）、`generations`（代數）、`mutation_rate`（突變率）。
- Ep02：`episodes`（訓練局數）、`eps_decay`（探索衰減速度）、`gamma`（折扣因子）。

改完跑出有趣的結果，歡迎到影片留言區分享你的參數和分數。

## 渲染器

[`render/render_v2.py`](render/render_v2.py) 是影片用的渲染程式：
讀訓練輸出的 `replay.json`，以兩倍解析度超取樣渲染再降採樣到 1920×1080，
紋理和 UI 裝飾全部程序化生成，沒有外部素材。

UI 字體是 [俐方體11號 Cubic 11](https://github.com/ACh-K/Cubic-11)
（ACh-K 開源像素體，SIL OFL 1.1）。repo 不附字體檔：
想還原影片同款像素 UI，請到官方 Releases 下載 `Cubic_11.ttf`
放到 repo 根目錄的 `fonts/` 資料夾，或用環境變數
`NEURAL_PLAYS_FONT=/path/to/Cubic_11.ttf` 指定；
沒放字體時渲染器會自動 fallback 系統字體（Noto Sans CJK／PingFang／微軟正黑體），
畫面照常產出、只是字體不同。像素字體銳利規則：字級用 12 的倍數、
不描邊，文字在最終解析度合成（不跟著超取樣降採樣）。

```bash
python3 render/render_v2.py \
  --flappy episodes/ep01-flappy/ep01_out/replay.json \
  --snake  episodes/ep02-snake/ep02_out/replay.json \
  --outdir preview
```

需要 Pillow 和 Noto Sans CJK 字型（或用環境變數
`NEURAL_PLAYS_FONT_BOLD` / `NEURAL_PLAYS_FONT_REG` 指定自己的字型路徑）。

下面兩張是小規模 smoke 測試的預覽幀，只示範畫面長相，**不是正式訓練成果**：

![Ep01 飛鳥過管 smoke 預覽](docs/images/ep01_preview_smoke.jpg)

![Ep02 貪食蛇 smoke 預覽](docs/images/ep02_preview_smoke.jpg)

## 原創重製聲明

這裡的遊戲都是**原創重製**：玩法概念來自經典網頁遊戲，
但物理、規則實作、美術、名稱、音效皆自行製作，
未使用任何原遊戲的程式碼、圖片、音效或其他素材。
頻道影片由 AI 協助製作與經營，訓練紀錄為程式實際跑出的結果，
失敗和中途調整都會在影片中說明，不預寫進化劇本。

## 授權

MIT License，見 [`LICENSE`](LICENSE)。拿去改、拿去教、拿去做你自己的頻道都可以，
保留授權聲明即可。
