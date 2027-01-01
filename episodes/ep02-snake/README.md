# Ep02 貪食蛇

DQN（經驗回放 + 目標網路 + epsilon 衰減）教一條蛇自己學吃蘋果。

- 網路：11 輸入 → 64 → 64 → 3 輸出（直行/左轉/右轉）
- 輸入是狀態數值，不是像素：三方向危險、目前方向、食物相對位置
- reward：吃蘋果 +10、死亡 -10、每步 -0.1，另含距離塑形 ±0.5（教練提示，明講）
- 正式規模：訓練 2500 局；seed 20270101；後端優先 PyTorch

```bash
python3 train.py           # 正式規模（建議裝 torch）
python3 train.py --smoke   # 小規模驗證，非正式成果
```

Google Colab：上傳 `train.py` 後執行 `!python train.py`（Colab 內建 torch）。
參數在 `train.py` 開頭的 `CONFIG`。方法說明見
[`../../docs/training-methods.md`](../../docs/training-methods.md)。
影片連結：待補。
