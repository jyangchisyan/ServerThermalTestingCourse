# 第六課之三：評估函式與 1-NN 整合

## 階段一：封裝計數

```python
def count_decisions(labels, predictions):
    decided_count = 0
    correct_count = 0
    for expected, prediction in zip(labels, predictions):
        if prediction is None:
            continue
        decided_count += 1
        if prediction == expected:
            correct_count += 1
    return decided_count, correct_count
```

`return` 位於迴圈外。兩個回傳值分別是已判定筆數、已判定且答對筆數。

## 階段二：安全計算百分比

```python
def evaluate_decisions(labels, predictions):
    if len(labels) != len(predictions):
        raise ValueError("標籤與預測的筆數必須相同")
    decided_count, correct_count = count_decisions(labels, predictions)
    total_count = len(predictions)
    coverage = None
    accuracy = None
    if total_count > 0:
        coverage = decided_count / total_count * 100
    if decided_count > 0:
        accuracy = correct_count / decided_count * 100
    return coverage, accuracy
```

`zip()` 會以較短的序列為準，因此需要先檢查長度，避免默默遺漏資料。直接呼叫 `count_decisions()` 時也應確保長度一致。

先預測以下案例，再執行：

| 標籤 | 預測 | 回傳 `(coverage, accuracy)` |
|---|---|---|
| `[False, True, True]` | `[True, True, None]` | 約 `(66.67, 50.0)` |
| `[False, True]` | `[None, None]` | `(0.0, None)` |
| `[]` | `[]` | `(None, None)` |

## 階段三：接住長度錯誤

```python
try:
    print(evaluate_decisions([False, True, True], [False, True]))
except ValueError as error:
    print("資料錯誤：", error)
```

輸出：

```text
資料錯誤： 標籤與預測的筆數必須相同
```

## 階段四：接回平手版 1-NN

在上述兩個函式下方加入：

```python
from nearest_neighbor import predict_1nn_with_ties

samples = [((0.0,), False), ((24.0,), True)]
test_cases = [((2.0,), False), ((22.0,), True), ((12.0,), True)]
labels = []
predictions = []
for features, label in test_cases:
    prediction, distance = predict_1nn_with_ties(features, samples)
    labels.append(label)
    predictions.append(prediction)
print("預測：", predictions)
print("評估：", evaluate_decisions(labels, predictions))
```

先自行預測，再核對輸出：

```text
預測： [False, True, None]
評估： (66.66666666666666, 100.0)
```

第三筆實際是異常，但模型棄答。它沒有納入已判定正確率，仍須另外追蹤這類事件；棄答不代表已成功抓到異常。
