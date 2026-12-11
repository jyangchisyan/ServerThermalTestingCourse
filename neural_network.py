"""只使用 Python 標準函式庫實作最小的神經網路：輸入層 → 一層隱藏層 → 一個輸出。

每個神經元都是一個小型邏輯迴歸：加權分數 → sigmoid。
隱藏層的神經元各自畫一條直線，輸出神經元再把這些直線的結果組合起來。

網路用字典保存：
    hidden_weights：每個隱藏神經元一組權重（清單的清單）
    hidden_biases ：每個隱藏神經元一個偏差
    output_weights：輸出神經元對每個隱藏神經元的權重
    output_bias   ：輸出神經元的偏差
"""

from random import Random

from logistic_regression import log_loss, sigmoid
from perceptron import label_to_number, perceptron_score


def create_network(input_count, hidden_count, seed=0):
    """用固定亂數種子建立權重介於 -1～1 的網路。

    權重不能全部從 0 開始：所有隱藏神經元會算出一樣的結果、收到一樣的調整，
    永遠學成同一條線。隨機的起點讓它們各自分工。
    """
    if input_count <= 0 or hidden_count <= 0:
        raise ValueError("輸入數與隱藏神經元數必須大於 0")

    random_generator = Random(seed)
    hidden_weights = []
    for _ in range(hidden_count):
        weights = [random_generator.uniform(-1, 1) for _ in range(input_count)]
        hidden_weights.append(weights)

    return {
        "hidden_weights": hidden_weights,
        "hidden_biases": [0.0] * hidden_count,
        "output_weights": [random_generator.uniform(-1, 1) for _ in range(hidden_count)],
        "output_bias": 0.0,
    }


def forward(network, features):
    """前向傳遞：回傳（隱藏層輸出清單, 異常機率）。"""
    hidden_outputs = []
    for weights, bias in zip(network["hidden_weights"], network["hidden_biases"]):
        hidden_outputs.append(sigmoid(perceptron_score(weights, bias, features)))

    output_score = perceptron_score(
        network["output_weights"],
        network["output_bias"],
        hidden_outputs,
    )
    return hidden_outputs, sigmoid(output_score)


def predict_network(network, features, threshold=0.5):
    """異常機率大於門檻時判定異常（True）。"""
    hidden_outputs, probability = forward(network, features)
    return probability > threshold


def network_loss(network, samples):
    """全部樣本的平均 log 損失。"""
    if not samples:
        raise ValueError("樣本不能是空的")

    total = 0.0
    for features, label in samples:
        hidden_outputs, probability = forward(network, features)
        total += log_loss(probability, label)
    return total / len(samples)


def train_step(network, features, label, learning_rate):
    """反向傳遞：看一筆資料並直接修改 network，回傳輸出誤差。

    1. 輸出誤差 = 正確答案 - 異常機率（和邏輯迴歸相同）
    2. 隱藏神經元的誤差 = 輸出誤差 × 輸出對它的權重 × 它目前的敏感度
       敏感度 = h × (1 - h)，h 在 0.5 附近最敏感，接近 0 或 1 時幾乎不動
    3. 每個權重都用同一個規則：權重 += 學習率 × 誤差 × 輸入
    """
    hidden_outputs, probability = forward(network, features)
    output_error = label_to_number(label) - probability

    # 必須先用「更新前」的輸出權重算出每個隱藏神經元該負的責任。
    hidden_errors = []
    for index, hidden in enumerate(hidden_outputs):
        sensitivity = hidden * (1 - hidden)
        hidden_errors.append(
            output_error * network["output_weights"][index] * sensitivity
        )

    for index, hidden in enumerate(hidden_outputs):
        network["output_weights"][index] += learning_rate * output_error * hidden
    network["output_bias"] += learning_rate * output_error

    for neuron, error in enumerate(hidden_errors):
        weights = network["hidden_weights"][neuron]
        for index in range(len(weights)):
            weights[index] += learning_rate * error * features[index]
        network["hidden_biases"][neuron] += learning_rate * error

    return output_error


def train_network(samples, hidden_count=3, learning_rate=1.0, epochs=1000, seed=0):
    """建立並訓練網路，回傳（訓練後網路, 每一輪結束時的平均損失）。"""
    if not samples:
        raise ValueError("訓練樣本不能是空的")
    if learning_rate <= 0:
        raise ValueError("學習率必須大於 0")
    if epochs <= 0:
        raise ValueError("訓練輪數必須大於 0")

    network = create_network(len(samples[0][0]), hidden_count, seed)
    loss_per_epoch = []
    for epoch in range(epochs):
        for features, label in samples:
            train_step(network, features, label, learning_rate)
        loss_per_epoch.append(network_loss(network, samples))

    return network, loss_per_epoch
