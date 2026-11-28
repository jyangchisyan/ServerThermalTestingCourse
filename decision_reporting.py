"""以一致格式顯示模型或人工複查後的評估結果。"""

from decision_evaluation import evaluate_abnormal_decisions, evaluate_decisions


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
    print("異常漏報數：", abnormal["missed_count"])
    print("異常棄答數：", abnormal["abstained_count"])
    print("異常偵測率：", format_percentage(abnormal["detection_rate"]))
