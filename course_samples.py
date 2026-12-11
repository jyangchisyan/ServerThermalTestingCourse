"""第七課起共用的正規化訓練樣本與未見測試情境。"""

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
from feature_engineering import make_segment_samples
from nearest_neighbor import normalize_features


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
