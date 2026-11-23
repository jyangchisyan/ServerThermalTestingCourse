# 第五課之二：距離平手與順序偏差

## 階段一：同樣近的兩個樣本

先只使用升溫速度一個特徵：

```python
samples = [
    ((0.0,), False),
    ((24.0,), True),
]
test_features = (12.0,)
```

`(12.0,)` 是單元素 tuple，最後的逗號不可省略。它到兩個樣本的距離都是 12.0。

## 階段二：原版為何保留先出現的樣本

原版只在這個條件成立時更新：

```python
if distance < nearest_distance:
```

第一個樣本的距離 12 小於初始無限大，所以標籤更新為 `False`。第二個距離也是 12，`12 < 12` 不成立，因此保留第一個答案。

## 階段三：反轉排列

```python
print(predict_1nn(test_features, samples))
print(predict_1nn(test_features, samples[::-1]))
```

先預測，再執行。`samples[::-1]` 會反轉樣本順序。

預期輸出：

```text
(False, 12.0)
(True, 12.0)
```

相同測試資料因訓練樣本順序不同而得到不同答案。這表示需要明確定義平手時的行為。

## 距離不是機率

距離只是目前特徵與縮放方式下的相似程度。它不能直接解讀為「異常機率」或「預測正確的機率」。最近的樣本也可能標籤錯誤，或不足以代表真實情況。

對應程式：`improve_1nn.py` 的 `demonstrate_ties()`。
