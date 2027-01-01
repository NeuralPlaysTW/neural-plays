# Ep01 飛鳥過管

遺傳演化（NEAT-like）教一群小神經網路飛過管子。

- 網路：5 輸入 → 8 隱藏 → 1 輸出（拍翅/不拍）
- 輸入是狀態數值，不是像素：鳥的高度、垂直速度、到下一根管的距離、
  與管口中心的垂直差、管口半高
- fitness = 存活幀數 + 過管數 × 100，無距離塑形
- 正式規模：族群 120、50 代；seed 20270101

```bash
python3 train.py           # 正式規模（只需要 numpy）
python3 train.py --smoke   # 小規模驗證，非正式成果
```

Google Colab：上傳 `train.py` 後執行 `!python train.py`。
參數在 `train.py` 開頭的 `CONFIG`。方法說明見
[`../../docs/training-methods.md`](../../docs/training-methods.md)。
影片連結：待補。
