"""評估包含 None（棄答）的預測，與二元混淆矩陣分開使用。"""


def validate_predictions(labels, predictions):
    if len(labels) != len(predictions):
        raise ValueError("標籤與預測的筆數必須相同")
    if any(type(label) is not bool for label in labels):
        raise ValueError("標籤必須是 True 或 False")
    if any(value is not None and type(value) is not bool for value in predictions):
        raise ValueError("預測必須是 True、False 或 None")


def count_decisions(labels, predictions):
    """回傳（已判定筆數, 已判定且答對筆數）。"""
    validate_predictions(labels, predictions)
    decided_count = 0
    correct_count = 0
    for expected, prediction in zip(labels, predictions):
        if prediction is None:
            continue
        decided_count += 1
        if prediction == expected:
            correct_count += 1
    return decided_count, correct_count


def optional_percentage(numerator, denominator):
    """沒有分母時回傳 None，避免把無法計算誤當成零分。"""
    if denominator == 0:
        return None
    return numerator / denominator * 100


def evaluate_decisions(labels, predictions):
    """回傳（覆蓋率, 已判定正確率），單位為百分比。"""
    decided_count, correct_count = count_decisions(labels, predictions)
    coverage = optional_percentage(decided_count, len(predictions))
    accuracy = optional_percentage(correct_count, decided_count)
    return coverage, accuracy


def evaluate_abnormal_decisions(labels, predictions):
    """異常偵測率分母包含所有異常，也包含被棄答的異常。"""
    validate_predictions(labels, predictions)
    actual_count = 0
    detected_count = 0
    missed_count = 0
    abstained_count = 0
    for expected, prediction in zip(labels, predictions):
        if expected:
            actual_count += 1
            if prediction is True:
                detected_count += 1
            elif prediction is False:
                missed_count += 1
            elif prediction is None:
                abstained_count += 1

    assert actual_count == detected_count + missed_count + abstained_count, (
        "異常筆數不一致，請檢查計數"
    )
    return {
        "actual_count": actual_count,
        "detected_count": detected_count,
        "missed_count": missed_count,
        "abstained_count": abstained_count,
        "detection_rate": optional_percentage(detected_count, actual_count),
    }
