"""第九課：一條直線分不開的資料、手動組神經網路、反向傳遞訓練與未見資料。"""

from course_samples import build_mismatch_test_rows, build_mismatch_training_samples
from evaluation import build_confusion_matrix, calculate_metrics, print_summary
from logistic_regression import predict_logistic, train_logistic
from neural_network import forward, predict_network, train_network

# 地圖範圍：橫軸是升溫速度，縱軸是風扇變化（皆已正規化），每格 0.1。
RATE_STEPS = range(-2, 17)
FAN_STEPS = range(12, -3, -1)


def rounded(values):
    return [round(value, 2) for value in values]


def draw_map(title, samples, predict=None):
    """用文字畫出平面地圖。

    A／N：訓練資料中的異常／正常
    #／. ：模型在這一格判定異常／正常（沒有模型時以空白表示）
    """
    points = {}
    for (rate, fan), label in samples:
        points[(round(rate * 10), round(fan * 10))] = "A" if label else "N"

    print(f"\n{title}")
    print("風扇變化 ↑")
    for fan_step in FAN_STEPS:
        row = ""
        for rate_step in RATE_STEPS:
            if (rate_step, fan_step) in points:
                row += points[(rate_step, fan_step)]
            elif predict is None:
                row += " "
            elif predict((rate_step / 10, fan_step / 10)):
                row += "#"
            else:
                row += "."
        print(f"{fan_step / 10:>5.1f} |{row}")
    print("      +" + "-" * len(RATE_STEPS) + "→ 升溫速度")
    print(f"       {RATE_STEPS[0] / 10:.1f}" + " " * (len(RATE_STEPS) - 8) + f"{RATE_STEPS[-1] / 10:.1f}")


def build_hand_network():
    """兩個隱藏神經元各負責一種「不相稱」，輸出神經元負責「任一個成立」。"""
    return {
        "hidden_weights": [
            [10.0, -20.0],  # A：溫度升得比風扇快
            [-10.0, 10.0],  # B：風扇轉得比溫度快
        ],
        "hidden_biases": [-4.0, -4.0],
        "output_weights": [10.0, 10.0],  # A 或 B 任一個亮起就判異常
        "output_bias": -5.0,
    }


def stage_one_data(training_samples):
    """階段一：把資料畫出來，正常資料夾在兩群異常中間。"""
    print("階段一：畫出訓練資料")
    print("訓練樣本數：", len(training_samples))
    draw_map("訓練資料地圖", training_samples)


def stage_two_logistic(training_samples):
    """階段二：邏輯迴歸只能畫一條直線。"""
    print("\n階段二：邏輯迴歸")
    weights, bias, losses = train_logistic(training_samples, 0.1, 500)
    correct = 0
    for features, label in training_samples:
        if predict_logistic(weights, bias, features) == label:
            correct += 1
    print("最後平均損失：", round(losses[-1], 3))
    print(f"訓練資料答對：{correct} / {len(training_samples)}")

    def predict(features):
        return predict_logistic(weights, bias, features)

    draw_map("邏輯迴歸的判定地圖", training_samples, predict)
    return predict


def stage_three_hand_network(training_samples):
    """階段三：手動設定權重，逐層看每個神經元在做什麼。"""
    print("\n階段三：手動組合兩條直線")
    network = build_hand_network()
    examples = [
        ("風道受阻", (1.0, 0.25)),
        ("風扇暴衝", (0.0, 1.0)),
        ("正常負載", (1.14, 0.475)),
        ("待機", (0.1, 0.042)),
    ]
    for name, features in examples:
        hidden_outputs, probability = forward(network, features)
        print(f"{name}：隱藏 A={hidden_outputs[0]:.2f} B={hidden_outputs[1]:.2f} → 異常機率 {probability:.2f}")

    def predict(features):
        return predict_network(network, features)

    draw_map("手動神經網路的判定地圖", training_samples, predict)
    return predict


def stage_four_training(training_samples):
    """階段四：從隨機權重開始，用反向傳遞自己學。"""
    print("\n階段四：反向傳遞訓練（3 個隱藏神經元）")
    network, losses = train_network(
        training_samples,
        hidden_count=3,
        learning_rate=1.0,
        epochs=1000,
        seed=0,
    )
    for epoch in [1, 100, 300, 1000]:
        print(f"第 {epoch:>4} 輪平均損失：{losses[epoch - 1]:.3f}")
    print("隱藏層權重：", [rounded(weights) for weights in network["hidden_weights"]])
    print("輸出層權重：", rounded(network["output_weights"]))

    def predict(features):
        return predict_network(network, features)

    draw_map("訓練後神經網路的判定地圖", training_samples, predict)
    return predict


def stage_five_random_start(training_samples):
    """階段五：隨機起點不同，結果也可能不同。"""
    print("\n階段五：隨機起點（亂數種子 0～5）")
    for hidden_count in [2, 3]:
        results = []
        for seed in range(6):
            network, losses = train_network(
                training_samples,
                hidden_count=hidden_count,
                learning_rate=1.0,
                epochs=1000,
                seed=seed,
            )
            correct = 0
            for features, label in training_samples:
                if predict_network(network, features) == label:
                    correct += 1
            results.append(correct)
        print(f"隱藏神經元 {hidden_count} 個，各種子答對筆數：{results}")


def stage_six_unseen(models):
    """階段六：三個模型面對沒看過的資料。"""
    print("\n階段六：未見資料評估")
    rows = build_mismatch_test_rows()
    labels = [row[3] for row in rows]

    for name, index, features, label in rows:
        answers = [str(predict(features)) for model_name, predict in models]
        print(f"{name} 第 {index + 1} 段 答案：{label} 預測：{' / '.join(answers)}")
    print("（預測順序：" + "、".join(model_name for model_name, predict in models) + "）")

    for model_name, predict in models:
        print(f"\n{model_name}")
        predictions = [predict(row[2]) for row in rows]
        matrix = build_confusion_matrix(labels, predictions)
        print_summary(matrix, calculate_metrics(matrix))


def main():
    training_samples = build_mismatch_training_samples()
    stage_one_data(training_samples)
    logistic = stage_two_logistic(training_samples)
    hand = stage_three_hand_network(training_samples)
    trained = stage_four_training(training_samples)
    stage_five_random_start(training_samples)
    stage_six_unseen([
        ("邏輯迴歸", logistic),
        ("手動網路", hand),
        ("訓練網路", trained),
    ])


if __name__ == "__main__":
    main()
