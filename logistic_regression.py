"""只使用 Python 標準函式庫實作最簡單的邏輯迴歸（Logistic Regression）。

和感知器一樣先算加權分數，但不直接切成 True/False，
而是用 sigmoid 函數把分數轉成 0～1 之間的「異常機率」。
"""

from math import exp, log

from perceptron import label_to_number, perceptron_score

# 機率不能真的是 0 或 1，否則 log(0) 會出錯。
PROBABILITY_FLOOR = 1e-12


def sigmoid(score):
    """把任意實數壓進 0～1 之間：分數越大越接近 1，分數 0 剛好是 0.5。"""
    # 分開處理正負，避免 exp() 遇到很大的數字時溢位。
    if score >= 0:
        return 1 / (1 + exp(-score))
    value = exp(score)
    return value / (1 + value)


def predict_probability(weights, bias, features):
    """回傳模型認為這筆資料是異常的機率。"""
    return sigmoid(perceptron_score(weights, bias, features))


def predict_logistic(weights, bias, features, threshold=0.5):
    """異常機率大於門檻時判定異常（True），否則判定正常（False）。"""
    return predict_probability(weights, bias, features) > threshold


def predict_with_abstain(weights, bias, features, low=0.3, high=0.7):
    """機率在 low～high 之間時不確定，回傳 None 交給人工複查。"""
    if not 0 <= low <= high <= 1:
        raise ValueError("必須滿足 0 ≤ low ≤ high ≤ 1")

    probability = predict_probability(weights, bias, features)
    if probability >= high:
        return True
    if probability <= low:
        return False
    return None


def log_loss(probability, label):
    """單筆損失：越有把握地答錯，扣分越重；完全答對時接近 0。"""
    probability = min(max(probability, PROBABILITY_FLOOR), 1 - PROBABILITY_FLOOR)
    if label_to_number(label) == 1:
        return -log(probability)
    return -log(1 - probability)


def average_loss(weights, bias, samples):
    """全部樣本的平均損失，用來觀察訓練有沒有進步。"""
    if not samples:
        raise ValueError("樣本不能是空的")

    total = 0.0
    for features, label in samples:
        probability = predict_probability(weights, bias, features)
        total += log_loss(probability, label)
    return total / len(samples)


def update_logistic(weights, bias, features, label, learning_rate):
    """依機率誤差調整權重與偏差，回傳（新權重, 新偏差, 誤差）。

    誤差 = 正確答案(1/0) - 異常機率
    和感知器的規則形狀相同，但誤差是小數：
    就算答對，只要還不夠有把握，也會小幅調整。
    """
    probability = predict_probability(weights, bias, features)
    error = label_to_number(label) - probability

    new_weights = []
    for index in range(len(weights)):
        change = learning_rate * error * features[index]
        new_weights.append(weights[index] + change)

    new_bias = bias + learning_rate * error
    return new_weights, new_bias, error


def train_logistic(samples, learning_rate=0.5, epochs=200):
    """固定訓練指定輪數，回傳（權重, 偏差, 每一輪結束時的平均損失）。

    邏輯迴歸沒有「全部答對就停」的條件，因為它永遠可以更有把握一點。
    """
    if not samples:
        raise ValueError("訓練樣本不能是空的")
    if learning_rate <= 0:
        raise ValueError("學習率必須大於 0")
    if epochs <= 0:
        raise ValueError("訓練輪數必須大於 0")

    feature_count = len(samples[0][0])
    weights = [0.0] * feature_count
    bias = 0.0
    loss_per_epoch = []

    for epoch in range(epochs):
        for features, label in samples:
            weights, bias, error = update_logistic(
                weights,
                bias,
                features,
                label,
                learning_rate,
            )
        loss_per_epoch.append(average_loss(weights, bias, samples))

    return weights, bias, loss_per_epoch
