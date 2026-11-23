"""建立棄答複查清單，並保留原始預測以供比較。"""


def build_review_cases(feature_rows, predictions):
    """複查清單只包含（編號, 特徵），不包含評估標籤。"""
    if len(feature_rows) != len(predictions):
        raise ValueError("特徵與預測的筆數必須相同")
    review_cases = []
    for index, prediction in enumerate(predictions):
        if prediction is None:
            review_cases.append((index, feature_rows[index]))
    return review_cases


def apply_human_decisions(predictions, human_decisions):
    """只允許回填棄答位置；回傳副本，原始預測不變。"""
    reviewed_predictions = predictions.copy()
    for index, decision in human_decisions.items():
        if type(index) is not int or not 0 <= index < len(predictions):
            raise ValueError("複查編號超出範圍或不是整數")
        if predictions[index] is not None:
            raise ValueError("只能回填原本無法判定的資料")
        if type(decision) is not bool:
            raise ValueError("人工判斷必須是 True 或 False")
        reviewed_predictions[index] = decision
    return reviewed_predictions
