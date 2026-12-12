"""why10_test (Test 보충 분석)의 구분 · 오차 계산 검증. 데이터 파일을 읽지 않는다."""
import numpy as np
import pandas as pd
import pytest

from src.analysis import why10_test as w


@pytest.mark.parametrize("hours, label", [
    (np.nan, w.ELAPSED_ORDER[4]),
    (-1.0, w.ELAPSED_ORDER[0]),
    (0.0, w.ELAPSED_ORDER[1]),
    (2.9, w.ELAPSED_ORDER[1]),
    (3.0, w.ELAPSED_ORDER[2]),
    (5.99, w.ELAPSED_ORDER[2]),
    (6.0, w.ELAPSED_ORDER[3]),
])
def test_elapsed_label_boundaries(hours, label):
    assert w.elapsed_label(hours) == label


def frame():
    return pd.DataFrame({
        "y_ratio": [1.0, 1.5, 2.0, 1.2],
        "pred_3": [1.2, 1.1, 1.0, 1.2],
        "pred_5": [1.1, 1.3, 1.2, 1.2],
        "prior_target_s": [600, 600, 1200, 300],
        "event_target": [1, 1, 2, 3],
    })


def test_err_min_sign_and_units():
    g = frame()
    err = w.err_min(g, "pred_3")
    # (예측 - 실제) x 평소 초 / 60. 덜 예측하면 음수
    assert err.round(6).tolist() == [2.0, -4.0, -20.0, 0.0]


def test_part_row_shares_add_up():
    bad = frame()
    parts = [bad.iloc[:2], bad.iloc[2:]]
    rows = [w.part_row(g, bad) for g in parts]
    assert sum(r["행 비율"] for r in rows) == pytest.approx(1)
    assert sum(r["오차 몫(3단계)"] for r in rows) == pytest.approx(1)
    assert sum(r["개선 몫"] for r in rows) == pytest.approx(1)
    first = rows[0]
    assert first["사건 수"] == 1
    assert first["3단계 MAE 분"] == pytest.approx(3.0)      # |2| , |-4|
    assert first["5단계 MAE 분"] == pytest.approx(1.5)      # |1| , |-2|
    assert first["3→5 변화"] == pytest.approx(1.5 / 3.0 - 1)


def test_part_row_no_total_change_gives_nan_share():
    bad = frame().assign(pred_5=lambda d: d.pred_3)
    assert np.isnan(w.part_row(bad, bad)["개선 몫"])
