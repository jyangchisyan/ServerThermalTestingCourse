"""第七課：感知器的加權計分、一次學習更新、完整訓練與未見資料評估。"""

from cooling_data import (
    BLOCKED_AIRFLOW,
    FAN_MAXED_STILL_HOT,
    HEAVY_LOAD_RAMP,
    HOT_BUT_NORMAL,
    NORMAL_FAN_CATCHUP,
    SLOW_FAN_FAILURE,
    TEMPERATURE_SPIKE,
    UNSEEN_FAN_CATCHUP,
    generate_abnormal,
    generate_normal,
)
from cooling_detectors import detect_by_window_rate
from evaluation import build_confusion_matrix, calculate_metrics, print_summary
from feature_engineering import make_segment_samples
from nearest_neighbor import normalize_features
from perceptron import (
    perceptron_score,
    predict_perceptron,
    train_perceptron,
    update_perceptron,
)


def normalized_samples(data, labels):
    """建立逐段樣本，並把特徵縮放到接近 0～1。"""
    samples = []
    for features, label in make_segment_samples(data, labels):
        samples.append((normalize_features(features), label))
    return samples


def build_training_samples():
    """訓練資料：每一段都人工標好正常（False）或異常（True）。"""
    return (
        normalized_samples(generate_normal(), [False, False])
        + normalized_samples(generate_abnormal(), [True, True])
        + normalized_samples(HOT_BUT_NORMAL, [False, False])
        + normalized_samples(BLOCKED_AIRFLOW, [True, True])
        # 溫度尖峰：上升段異常，回落段正常。
        + normalized_samples(TEMPERATURE_SPIKE, [True, False])
        + normalized_samples(NORMAL_FAN_CATCHUP, [False, False])
    )


TEST_CASES = [
    ("風扇緩慢失效", SLOW_FAN_FAILURE, [True, True]),
    ("高負載逐步升溫", HEAVY_LOAD_RAMP, [False, False]),
    ("未見的風扇追上", UNSEEN_FAN_CATCHUP, [False, False]),
    ("風扇全速仍過熱", FAN_MAXED_STILL_HOT, [True, True]),
]


def rounded(values):
    return [round(value, 3) for value in values]


def stage_one_manual_weights():
    """階段一：自己決定權重，觀察每個權重的意義。"""
    print("階段一：手動設定權重")
    catchup = normalize_features((0, 30.0, 1200))
    blocked = normalize_features((0, 30.0, 300))
    print("風扇追上特徵：", rounded(catchup))
    print("風道受阻特徵：", rounded(blocked))

    # 只看升溫速度，等同舊規則：每分鐘升溫超過 18 度就判異常。
    weights = [0.0, 1.0, 0.0]
    bias = -0.6
    print("只看溫度 → 風扇追上分數：", round(perceptron_score(weights, bias, catchup), 3))
    print("只看溫度 → 風扇追上預測：", predict_perceptron(weights, bias, catchup))

    # 風扇加速代表系統有在處理，因此給風扇負的權重。
    weights = [0.0, 1.0, -1.0]
    print("加入風扇 → 風扇追上分數：", round(perceptron_score(weights, bias, catchup), 3))
    print("加入風扇 → 風扇追上預測：", predict_perceptron(weights, bias, catchup))
    print("加入風扇 → 風道受阻分數：", round(perceptron_score(weights, bias, blocked), 3))
    print("加入風扇 → 風道受阻預測：", predict_perceptron(weights, bias, blocked))


def stage_two_single_update():
    """階段二：從全部為 0 開始，答錯一次並更新一次。"""
    print("\n階段二：一次學習更新")
    weights = [0.0, 0.0, 0.0]
    bias = 0.0
    features = normalize_features((0, 24.0, 0))
    label = True

    print("更新前分數：", perceptron_score(weights, bias, features))
    print("更新前預測：", predict_perceptron(weights, bias, features), "正確答案：", label)

    weights, bias, error = update_perceptron(weights, bias, features, label, 0.1)
    print("誤差：", error)
    print("更新後權重：", rounded(weights), "偏差：", round(bias, 3))
    print("更新後分數：", round(perceptron_score(weights, bias, features), 3))
    print("更新後預測：", predict_perceptron(weights, bias, features))


def stage_three_training(training_samples):
    """階段三：反覆看過全部訓練資料，直到一整輪都沒有答錯。"""
    print("\n階段三：完整訓練")
    print("訓練樣本數：", len(training_samples))
    weights, bias, mistakes_per_epoch = train_perceptron(
        training_samples,
        learning_rate=0.1,
        max_epochs=20,
    )
    print("每輪答錯筆數：", mistakes_per_epoch)
    print("是否收斂：", mistakes_per_epoch[-1] == 0)
    print("權重（CPU, 升溫速度, 風扇）：", rounded(weights))
    print("偏差：", round(bias, 3))
    return weights, bias


def stage_four_unseen(weights, bias):
    """階段四：用沒看過的資料，比較第四版規則與感知器。"""
    print("\n階段四：未見資料評估")
    labels = []
    rule_predictions = []
    perceptron_predictions = []

    for name, data, segment_labels in TEST_CASES:
        samples = normalized_samples(data, segment_labels)
        for index, (features, label) in enumerate(samples):
            rule = detect_by_window_rate(data[index:index + 2])
            learned = predict_perceptron(weights, bias, features)
            labels.append(label)
            rule_predictions.append(rule)
            perceptron_predictions.append(learned)
            print(f"{name} 第 {index + 1} 段 答案：{label} 規則：{rule} 感知器：{learned}")

    print("\n第四版逐段規則")
    matrix = build_confusion_matrix(labels, rule_predictions)
    print_summary(matrix, calculate_metrics(matrix))

    print("\n感知器")
    matrix = build_confusion_matrix(labels, perceptron_predictions)
    print_summary(matrix, calculate_metrics(matrix))


def main():
    stage_one_manual_weights()
    stage_two_single_update()
    weights, bias = stage_three_training(build_training_samples())
    stage_four_unseen(weights, bias)


if __name__ == "__main__":
    main()
