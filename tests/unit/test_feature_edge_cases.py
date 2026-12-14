"""Hand-computed edge cases for the offline feature contract (see ml/feature_pipeline.py).

Expected values are worked out by hand, so these tests document the rules, not just the code.
"""
import numpy as np
import pandas as pd
import pytest

from ml.feature_pipeline import (DEFAULT_AMOUNT_RATIO, DEFAULT_SECONDS_SINCE_LAST, FEATURES_ALL,
                                 build_feature_frame, compute_velocity_features)
from tests.unit.test_velocity_bruteforce import make_data


def frame(rows):
    """rows: (TransactionID, user_id, TransactionDT, TransactionAmt, device_id)"""
    return pd.DataFrame(rows, columns=["TransactionID", "user_id", "TransactionDT",
                                       "TransactionAmt", "device_id"])


def by_id(df, feats):
    return feats.set_index(df["TransactionID"])


def test_new_user_gets_the_documented_defaults():
    df = frame([(1, "u", 1000, 50.0, None)])
    f = compute_velocity_features(df).iloc[0]
    assert f.tx_count_5m == 0 and f.tx_count_1h == 0 and f.spend_1h == 0
    assert f.distinct_devices_24h == 0
    assert f.seconds_since_last_tx == DEFAULT_SECONDS_SINCE_LAST
    assert f.amount_vs_user_avg == DEFAULT_AMOUNT_RATIO


def test_window_is_half_open_and_same_timestamp_events_do_not_count_each_other():
    # id1 is 301 s before, id2 exactly 300 s before, id3 and id4 share the current timestamp.
    df = frame([(1, "u", 1699, 10.0, None), (2, "u", 1700, 20.0, None),
                (3, "u", 2000, 30.0, None), (4, "u", 2000, 40.0, None)])
    f = by_id(df, compute_velocity_features(df))
    for tx in (3, 4):  # identical windows: id2 is in (exactly 300 s), id1 only in the 1h window
        assert f.loc[tx, "tx_count_5m"] == 1
        assert f.loc[tx, "tx_count_1h"] == 2
        assert f.loc[tx, "spend_1h"] == 30.0
        assert f.loc[tx, "seconds_since_last_tx"] == 300  # same-timestamp event ignored
    # ...but the running average DOES include the earlier same-timestamp arrival (id3 before id4)
    assert f.loc[3, "amount_vs_user_avg"] == pytest.approx(30 / 15)   # mean(10, 20)
    assert f.loc[4, "amount_vs_user_avg"] == pytest.approx(40 / 20)   # mean(10, 20, 30)


def test_one_hour_and_24_hour_boundaries_are_inclusive_at_the_start():
    df = frame([(1, "u", 0, 10.0, "d1"), (2, "u", 3600, 20.0, "d2"), (3, "u", 86400, 30.0, "d3")])
    f = by_id(df, compute_velocity_features(df))
    assert f.loc[2, "tx_count_1h"] == 1 and f.loc[2, "spend_1h"] == 10.0   # exactly 3600 s ago: in
    assert f.loc[3, "tx_count_1h"] == 0                                    # 1h window is empty
    assert f.loc[3, "distinct_devices_24h"] == 2                           # d1 (exactly 24h ago) + d2


def test_missing_devices_are_ignored_and_repeats_count_once():
    df = frame([(1, "u", 100, 10.0, None), (2, "u", 200, 10.0, "d1"),
                (3, "u", 300, 10.0, None), (4, "u", 400, 10.0, "d1")])
    f = by_id(df, compute_velocity_features(df))
    assert list(f["distinct_devices_24h"]) == [0, 0, 1, 1]


def test_users_do_not_leak_into_each_other():
    df = frame([(1, "a", 1000, 99.0, "dx"), (2, "b", 1001, 5.0, "dy")])
    f = by_id(df, compute_velocity_features(df))
    assert f.loc[2, "tx_count_5m"] == 0 and f.loc[2, "distinct_devices_24h"] == 0
    assert f.loc[2, "amount_vs_user_avg"] == DEFAULT_AMOUNT_RATIO


def test_row_order_of_the_input_does_not_change_the_features():
    df = make_data(600, seed=3)
    shuffled = df.sample(frac=1, random_state=9)
    pd.testing.assert_frame_equal(compute_velocity_features(df),
                                  compute_velocity_features(shuffled).loc[df.index])


def test_non_default_index_is_preserved_and_duplicate_index_is_rejected():
    df = frame([(1, "u", 100, 10.0, None), (2, "u", 200, 20.0, None), (3, "u", 300, 30.0, None)])
    df.index = [10, 5, 7]
    assert list(compute_velocity_features(df).index) == [10, 5, 7]
    df.index = [0, 0, 1]
    with pytest.raises(ValueError):
        compute_velocity_features(df)


def test_build_feature_frame_adds_all_derived_columns_and_leaves_input_alone():
    df = frame([(1, "u", 7200, 12.0, None), (2, "u", 7300, 59.99, "d1")])
    for c in ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain", "addr1", "dist1", "DeviceType"]:
        df[c] = np.nan
    before = df.copy()
    out = build_feature_frame(df)
    pd.testing.assert_frame_equal(df, before)  # input untouched
    assert set(FEATURES_ALL) <= set(out.columns)
    assert out.loc[1, "amount_cents"] == pytest.approx(0.99)
    assert out.loc[0, "hour"] == 2 and out.loc[0, "is_night"] == 1
