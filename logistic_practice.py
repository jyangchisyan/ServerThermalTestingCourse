"""第八課：邏輯迴歸的機率輸出、損失、訓練、未見資料與信心棄答。"""

from course_samples import build_test_rows, build_training_samples
from decision_reporting import print_evaluation
from evaluation import build_confusion_matrix, calculate_metrics, print_summary
from logistic_regression import (
    log_loss,
    predict_logistic,
    predict_probability,
    predict_with_abstain,
    sigmoid,
    train_logistic,
    update_logistic,
)
from perceptron import predict_perceptron, train_perceptron, update_perceptron


def rounded(values):
    return [round(value, 3) for value in values]


def stage_one_sigmoid():
    """階段一：sigmoid 把任意分數變成 0～1 的機率。"""
    print("階段一：分數轉成機率")
    for score in [-6, -2, -1, 0, 1, 2, 6]:
        print(f"分數 {score:>3} → 異常機率 {sigmoid(score):.3f}")


def stage_two_loss():
    """階段二：損失衡量「答錯的程度」，越有把握地答錯越嚴重。"""
    print("\n階段二：損失（答案是異常）")
    for probability in [0.99, 0.9, 0.5, 0.1, 0.01]:
        loss = log_loss(probability, True)
        print(f"模型說異常機率 {probability:.2f} → 損失 {loss:.3f}")


def stage_three_compare_update():
    """階段三：答對但沒把握時，感知器不動，邏輯迴歸仍會修正。"""
    print("\n階段三：答對但沒把握")
    weights = [0.0, 1.0, 0.0]
    bias = -0.6
    features = (0.0, 0.8, 0.0)
    label = True

    probability = predict_probability(weights, bias, features)
    print("更新前異常機率：", round(probability, 3))
    print("更新前損失：", round(log_loss(probability, label), 3))

    p_weights, p_bias, p_error = update_perceptron(weights, bias, features, label, 0.5)
    print("感知器誤差：", p_error, "權重：", rounded(p_weights))

    l_weights, l_bias, l_error = update_logistic(weights, bias, features, label, 0.5)
    print("邏輯迴歸誤差：", round(l_error, 3), "權重：", rounded(l_weights))

    probability = predict_probability(l_weights, l_bias, features)
    print("更新後異常機率：", round(probability, 3))
    print("更新後損失：", round(log_loss(probability, label), 3))


def stage_four_training(training_samples):
    """階段四：固定訓練 200 輪，觀察平均損失逐漸下降。"""
    print("\n階段四：訓練與損失下降")
    weights, bias, losses = train_logistic(
        training_samples,
        learning_rate=0.5,
        epochs=200,
    )
    for epoch in [1, 10, 50, 100, 200]:
        print(f"第 {epoch:>3} 輪平均損失：{losses[epoch - 1]:.3f}")
    print("權重（CPU, 升溫速度, 風扇）：", rounded(weights))
    print("偏差：", round(bias, 3))
    return weights, bias


def stage_five_unseen(weights, bias, training_samples):
    """階段五：在未見資料上看機率，並與感知器比較。"""
    print("\n階段五：未見資料的異常機率")
    p_weights, p_bias, _ = train_perceptron(training_samples, 0.1, 20)
    labels = []
    perceptron_predictions = []
    logistic_predictions = []

    for name, index, segment, features, label in build_test_rows():
        probability = predict_probability(weights, bias, features)
        labels.append(label)
        perceptron_predictions.append(predict_perceptron(p_weights, p_bias, features))
        logistic_predictions.append(predict_logistic(weights, bias, features))
        print(f"{name} 第 {index + 1} 段 答案：{label} 異常機率：{probability:.3f}")

    print("\n感知器")
    matrix = build_confusion_matrix(labels, perceptron_predictions)
    print_summary(matrix, calculate_metrics(matrix))
    print("\n邏輯迴歸（門檻 0.5）")
    matrix = build_confusion_matrix(labels, logistic_predictions)
    print_summary(matrix, calculate_metrics(matrix))


def stage_six_confidence(training_samples):
    """階段六：訓練越久越有自信，但「有自信」不等於「答對」。"""
    print("\n階段六：信心與棄答（不確定區間 0.3～0.7）")
    test_rows = build_test_rows()
    labels = [row[4] for row in test_rows]

    for epochs in [20, 200]:
        weights, bias, losses = train_logistic(training_samples, 0.5, epochs)
        print(f"\n訓練 {epochs} 輪，訓練損失：{losses[-1]:.3f}")
        for name, index, segment, features, label in test_rows:
            if name == "風扇全速仍過熱" and index == 0:
                probability = predict_probability(weights, bias, features)
                print(f"風扇全速仍過熱 異常機率：{probability:.3f}")

        predictions = [
            predict_with_abstain(weights, bias, row[3]) for row in test_rows
        ]
        print_evaluation(f"訓練 {epochs} 輪加上棄答", labels, predictions)


def main():
    training_samples = build_training_samples()
    stage_one_sigmoid()
    stage_two_loss()
    stage_three_compare_update()
    weights, bias = stage_four_training(training_samples)
    stage_five_unseen(weights, bias, training_samples)
    stage_six_confidence(training_samples)


if __name__ == "__main__":
    main()
