"""第七課起共用的正規化訓練樣本與未見測試情境。"""

from cooling_data import (
    BLOCKED_AIRFLOW,
    FAN_CONTROL_FAULT,
    FAN_MAXED_STILL_HOT,
    FAN_SURGE,
    HEAVY_LOAD_RAMP,
    HOT_BUT_NORMAL,
    IDLE_STEADY,
    NORMAL_FAN_CATCHUP,
    SLOW_FAN_FAILURE,
    TEMPERATURE_SPIKE,
    UNSEEN_FAN_CATCHUP,
    UNSEEN_FAN_SURGE,
    UNSEEN_LOAD_RESPONSE,
    generate_abnormal,
    generate_normal,
)
from feature_engineering import make_segment_samples
from nearest_neighbor import (
    FAN_CHANGE_SCALE,
    TEMPERATURE_RATE_SCALE,
    normalize_features,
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


# （名稱, 原始資料, 每段標籤）；訓練時不可使用。
TEST_CASES = [
    ("風扇緩慢失效", SLOW_FAN_FAILURE, [True, True]),
    ("高負載逐步升溫", HEAVY_LOAD_RAMP, [False, False]),
    ("未見的風扇追上", UNSEEN_FAN_CATCHUP, [False, False]),
    ("風扇全速仍過熱", FAN_MAXED_STILL_HOT, [True, True]),
]


def build_test_rows():
    """把測試情境展開成（名稱, 段落編號, 原始兩筆資料, 特徵, 標籤）。"""
    rows = []
    for name, data, segment_labels in TEST_CASES:
        samples = normalized_samples(data, segment_labels)
        for index, (features, label) in enumerate(samples):
            rows.append((name, index, data[index:index + 2], features, label))
    return rows


# ---- 第九課：只用兩個特徵（升溫速度, 風扇變化），方便畫在平面上 ----


def two_feature_samples(data, labels):
    """建立逐段樣本，只保留正規化後的升溫速度與風扇變化。"""
    samples = []
    for features, label in make_segment_samples(data, labels):
        cpu_change, temperature_rate, fan_change = features
        two_features = (
            temperature_rate / TEMPERATURE_RATE_SCALE,
            fan_change / FAN_CHANGE_SCALE,
        )
        samples.append((two_features, label))
    return samples


def build_mismatch_training_samples():
    """正常：風扇跟著溫度反應。異常：溫度升但風扇不動，或風扇狂轉但溫度不升。"""
    return (
        two_feature_samples(generate_normal(), [False, False])
        + two_feature_samples(HOT_BUT_NORMAL, [False, False])
        + two_feature_samples(NORMAL_FAN_CATCHUP, [False, False])
        + two_feature_samples(IDLE_STEADY, [False, False])
        + two_feature_samples(generate_abnormal(), [True, True])
        + two_feature_samples(BLOCKED_AIRFLOW, [True, True])
        + two_feature_samples(FAN_SURGE, [True, True])
        + two_feature_samples(FAN_CONTROL_FAULT, [True, True])
    )


# 訓練時不可使用。
MISMATCH_TEST_CASES = [
    ("未見的風扇暴衝", UNSEEN_FAN_SURGE, [True, True]),
    ("未見的負載反應", UNSEEN_LOAD_RESPONSE, [False, False]),
    ("風扇緩慢失效", SLOW_FAN_FAILURE, [True, True]),
    ("未見的風扇追上", UNSEEN_FAN_CATCHUP, [False, False]),
]


def build_mismatch_test_rows():
    """展開成（名稱, 段落編號, 兩個特徵, 標籤）。"""
    rows = []
    for name, data, segment_labels in MISMATCH_TEST_CASES:
        samples = two_feature_samples(data, segment_labels)
        for index, (features, label) in enumerate(samples):
            rows.append((name, index, features, label))
    return rows
