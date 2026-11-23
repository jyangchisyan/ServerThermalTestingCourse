# 第五課之三：用 None 明確處理平手

## 階段一：第三種回答

現在預測可能有三種狀態：

| 值 | 意義 |
|---|---|
| `False` | 預測正常 |
| `True` | 預測異常 |
| `None` | 最近樣本的標籤衝突，無法判定 |

注意 Python 的 `if not prediction` 對 `False` 和 `None` 都會成立。處理三種結果時，應先用 `prediction is None` 判斷無法判定，避免把它當成正常。

## 階段二：集合保存不同標籤

```python
nearest_labels = set()
nearest_labels.add(False)
nearest_labels.add(False)
```

集合不會重複保存相同元素，因此這裡仍只有一個標籤。若再加入 `True`，集合才有兩個元素，代表最近樣本之間有衝突。

同距離但標籤全部相同時，仍然可以回傳該標籤。

## 階段三：浮點數比較

小數計算可能有微小誤差，因此共用模組使用標準函式庫的 `math.isclose()`：

```python
isclose(distance, nearest_distance, rel_tol=1e-9, abs_tol=1e-12)
```

`rel_tol` 是依數值大小計算的容許誤差，`abs_tol` 則提供靠近 0 時的容許誤差。這裡的容許量用來處理數值誤差，並不是模型可信度門檻。

## 階段四：整理後的演算法

`nearest_neighbor.py` 的 `predict_1nn_with_ties()` 依序做：

1. 檢查訓練集是否為空，空集合會拋出 `ValueError`。
2. 計算所有訓練樣本的距離。
3. 用 `min()` 找到真正最小距離。
4. 收集與最小距離足夠接近的標籤。
5. 標籤衝突時回傳 `(None, 最近距離)`；否則回傳一致的標籤與距離。

這個版本先找到固定的最小距離，再比較其他樣本，讓接近相等的處理不受走訪順序影響。`set.pop()` 在這裡只會用於剩下一個標籤的情況。

## 階段五：驗證反轉順序

```python
print(predict_1nn_with_ties((12.0,), samples))
print(predict_1nn_with_ties((12.0,), samples[::-1]))
```

預期輸出：

```text
(None, 12.0)
(None, 12.0)
```

完整示範可執行：

```bash
python3 improve_1nn.py
```

目前的 `evaluation.py` 仍以二元布林預測為前提。若未來評估平手版，需先另外計算無法判定筆數，再決定如何評分，不能直接把 `None` 傳入現有混淆矩陣。
