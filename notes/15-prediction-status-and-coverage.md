# 第六課之一：預測狀態與判定覆蓋率

## 階段一：三種預測

| 預測 | 意義 |
|---|---|
| `False` | 正常 |
| `True` | 異常 |
| `None` | 無法判定，亦稱棄答 |

`if not prediction` 對 `False` 和 `None` 都成立，因此應先明確檢查 `None`：

```python
predictions = [False, True, None]
for prediction in predictions:
    if prediction is None:
        status = "無法判定"
    elif prediction:
        status = "異常"
    else:
        status = "正常"
    print(prediction, status)
```

先預測，再執行。輸出為：

```text
False 正常
True 異常
None 無法判定
```

## 階段二：計算覆蓋率

```python
decided_count = 0
for prediction in predictions:
    if prediction is not None:
        decided_count += 1
coverage = decided_count / len(predictions) * 100
print(round(coverage, 2))
```

三筆中有兩筆已判定，覆蓋率是 `66.67%`。`False` 是明確的正常答案，所以也算已判定。答錯同樣算已判定；覆蓋率只看是否回答，不看答對與否。
