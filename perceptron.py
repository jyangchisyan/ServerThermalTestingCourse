"""只使用 Python 標準函式庫實作最簡單的感知器（Perceptron）。

感知器的想法很像「加權計分」：
    分數 = 權重1 × 特徵1 + 權重2 × 特徵2 + 權重3 × 特徵3 + 偏差
分數大於 0 就判定異常，否則判定正常。
"""


def label_to_number(label):
    """把 True/False 標籤轉成 1/0，方便做加減運算。"""
    if type(label) is not bool:
        raise ValueError("標籤必須是 True 或 False")
    return 1 if label else 0


def perceptron_score(weights, bias, features):
    """計算加權分數：每個特徵乘上自己的權重，全部加總後再加上偏差。"""
    if len(weights) != len(features):
        raise ValueError("權重與特徵的數量必須相同")

    score = bias
    for index in range(len(features)):
        score += weights[index] * features[index]
    return score


def predict_perceptron(weights, bias, features):
    """分數大於 0 判定異常（True），否則判定正常（False）。"""
    return perceptron_score(weights, bias, features) > 0


def update_perceptron(weights, bias, features, label, learning_rate):
    """答錯時依感知器學習規則調整權重與偏差，回傳（新權重, 新偏差, 誤差）。

    誤差 = 正確答案 - 預測答案（都以 1/0 表示）
      誤差 = +1：該判異常卻判正常，分數太低 → 往上調
      誤差 = -1：該判正常卻判異常，分數太高 → 往下調
      誤差 =  0：答對，不調整
    """
    prediction = predict_perceptron(weights, bias, features)
    error = label_to_number(label) - label_to_number(prediction)

    new_weights = []
    for index in range(len(weights)):
        change = learning_rate * error * features[index]
        new_weights.append(weights[index] + change)

    new_bias = bias + learning_rate * error
    return new_weights, new_bias, error


def train_perceptron(samples, learning_rate=0.1, max_epochs=20):
    """反覆看過全部訓練樣本，直到一整輪都沒有答錯或達到輪數上限。

    回傳（權重, 偏差, 每一輪答錯筆數的清單）。
    """
    if not samples:
        raise ValueError("訓練樣本不能是空的")
    if learning_rate <= 0:
        raise ValueError("學習率必須大於 0")

    feature_count = len(samples[0][0])
    weights = [0.0] * feature_count
    bias = 0.0
    mistakes_per_epoch = []

    for epoch in range(max_epochs):
        mistakes = 0
        for features, label in samples:
            weights, bias, error = update_perceptron(
                weights,
                bias,
                features,
                label,
                learning_rate,
            )
            if error != 0:
                mistakes += 1

        mistakes_per_epoch.append(mistakes)
        if mistakes == 0:
            break

    return weights, bias, mistakes_per_epoch
