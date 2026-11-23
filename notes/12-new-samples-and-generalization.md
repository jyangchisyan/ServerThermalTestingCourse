# 第五課之一：新增樣本與未見案例

## 起點：訓練資料沒有涵蓋所有正常狀態

特徵順序固定為：

```text
(CPU 變化, 每分鐘升溫, 風扇變化)
```

原本的兩個訓練代表是正常 `(0, 0.0, 1200)` 與異常 `(0, 24.0, 0)`。新的正常案例 `(0, 0.0, 100)` 經正規化後，反而稍微接近異常代表，因此被誤報。

## 階段一：新增正常樣本

```python
new_normal = normalize_features((0, 0.0, 100))
training_samples.append((new_normal, False))
prediction, distance = predict_1nn(new_normal, training_samples)
```

先預測：這次測試案例是否已在訓練集？最近距離是多少？

預期結果：

```text
已見案例預測： False
最近距離： 0.0
```

案例和自己每個特徵都相同，所以距離是 0。這只能說明分類器找得到已存入的案例。

## 階段二：測試相近的未見案例

```python
unseen_normal = normalize_features((0, 0.0, 120))
prediction, distance = predict_1nn(unseen_normal, training_samples)
```

風扇變化改成 120 RPM，沒有放進訓練集。它到新增正常樣本的距離是：

```text
|120 / 1200 - 100 / 1200| = 20 / 1200 ≈ 0.016667
```

預期結果：

```text
未見案例預測： False
最近距離： 0.0167
```

`round(distance, 4)` 表示四捨五入到小數點後四位。這展示了初步泛化，但單一相近案例仍不足以證明模型能處理所有情境。

## 評估上的分界

一旦把原本的測試案例加入訓練集，它就變成訓練資料，不能再當作獨立測試成績。後續需要另外保留未參與調整的資料。

對應程式：`improve_1nn.py` 的 `demonstrate_new_sample()`。
