# 第六課之二：已判定正確率與邊界情況

## 階段一：跳過棄答

```python
labels = [False, True, True]
predictions = [False, True, None]
decided_count = 0
correct_count = 0
for expected, prediction in zip(labels, predictions):
    if prediction is None:
        continue
    decided_count += 1
    if prediction == expected:
        correct_count += 1
```

`zip()` 逐筆配對標籤與預測，`continue` 跳過該輪剩餘程式。

```text
覆蓋率 = 已判定 ÷ 總筆數 × 100
已判定正確率 = 答對 ÷ 已判定 × 100
```

上述案例是覆蓋率 `66.67%`、已判定正確率 `100%`。並不代表三筆全部答對。

## 階段二：加入錯誤預測

若預測改為 `[True, True, None]`，第一筆形成誤報 FP。仍有兩筆回答，但只有一筆答對：

```text
計數：(2, 1)
覆蓋率：66.67%
已判定正確率：50%
```

## 階段三：分母為零

| 情況 | 覆蓋率 | 已判定正確率 |
|---|---|---|
| 有資料，全部棄答 | `0.0` | `None` |
| 沒有資料 | `None` | `None` |
| 有回答，全部答錯 | 依已判定比例計算 | `0.0` |

`0%` 與無法計算不同。不要直接計算 `0 / 0`，否則會出現 `ZeroDivisionError`。

覆蓋率和已判定正確率應一起報告，避免只挑容易的案例回答，卻用很高的正確率掩蓋大量棄答。
