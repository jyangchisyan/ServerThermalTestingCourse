"""示範人工誤判，以及異常的成功抓到、漏報、棄答三種結果。"""

from decision_reporting import print_evaluation
from manual_review import apply_human_decisions


def demonstrate_review_error():
    labels = [False, True, True]
    predictions = [False, True, None]
    print_evaluation("模型原始結果", labels, predictions)

    # 模擬人工把第三筆異常誤判為正常。
    human_decisions = {2: False}
    reviewed_predictions = apply_human_decisions(predictions, human_decisions)
    print_evaluation("人工誤判後結果", labels, reviewed_predictions)


def demonstrate_abnormal_outcomes():
    labels = [True, True, True]
    predictions = [True, False, None]
    print_evaluation("三筆異常的不同結果", labels, predictions)


def main():
    demonstrate_review_error()
    demonstrate_abnormal_outcomes()


if __name__ == "__main__":
    main()
