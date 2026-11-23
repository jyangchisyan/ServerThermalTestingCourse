"""示範平手版 1-NN、棄答評估，以及人工複查前後比較。"""

from decision_evaluation import evaluate_abnormal_decisions, evaluate_decisions
from manual_review import apply_human_decisions, build_review_cases
from nearest_neighbor import predict_1nn_with_ties


def format_percentage(value):
    if value is None:
        return "無法計算"
    return f"{value:.2f}%"


def print_evaluation(title, labels, predictions):
    print(f"\n{title}")
    print("預測：", predictions)
    coverage, accuracy = evaluate_decisions(labels, predictions)
    abnormal = evaluate_abnormal_decisions(labels, predictions)
    print("判定覆蓋率：", format_percentage(coverage))
    print("已判定資料正確率：", format_percentage(accuracy))
    print("實際異常數：", abnormal["actual_count"])
    print("成功抓到數：", abnormal["detected_count"])
    print("異常棄答數：", abnormal["abstained_count"])
    print("異常偵測率：", format_percentage(abnormal["detection_rate"]))


def main():
    samples = [((0.0,), False), ((24.0,), True)]
    test_cases = [((2.0,), False), ((22.0,), True), ((12.0,), True)]
    feature_rows = []
    labels = []
    predictions = []

    for features, label in test_cases:
        prediction, distance = predict_1nn_with_ties(features, samples)
        feature_rows.append(features)
        labels.append(label)
        predictions.append(prediction)

    print_evaluation("模型原始結果", labels, predictions)
    review_cases = build_review_cases(feature_rows, predictions)
    print("待複查資料：", review_cases)
    print("待複查筆數：", len(review_cases))

    # 模擬人工已檢查編號 2。此結果不是從正確標籤自動複製。
    human_decisions = {2: True}
    reviewed_predictions = apply_human_decisions(predictions, human_decisions)
    print("原始預測：", predictions)
    print_evaluation("人工複查後結果", labels, reviewed_predictions)


if __name__ == "__main__":
    main()
