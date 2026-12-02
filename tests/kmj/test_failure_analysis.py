"""[민주] 예측 실패 분석 테스트 - src/analysis/failure_analysis.py

- 오차 분 = (예측 - 실제) x 평소 통행시간 / 60, 음수면 덜 막힌다고 예측
- 큰 지연을 't에 이미 느림'과 '갑자기 막힘'으로 나누면 행과 오차 몫이 합쳐서 큰 지연과 같다
"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.analysis import failure_analysis as fa


def fake() -> pd.DataFrame:
    d = pd.DataFrame({
        "date": pd.to_datetime(["2025-02-06"] * 4), "target_hour": [8, 9, 18, 19], "horizon": 3,
        "road_id": "R001", "direction": "상행", "weather_class": "악천후", "weather_kind": "눈",
        "prior_target_s": 600.0, "y_ratio": [1.0, 1.5, 1.4, 1.1], "ratio_t0": [1.0, 1.3, 1.0, 1.0],
        f"pred_{fa.STAGE}": [1.1, 1.2, 1.0, 1.1], f"pred_{fa.BASE}": [1.0, 1.0, 1.0, 1.0],
    })
    return fa.add_errors(d)


class TestFailure(unittest.TestCase):
    def test_error_minutes_and_sign(self):
        x = fake()
        np.testing.assert_allclose(x["err"], [1.0, -3.0, -4.0, 0.0])
        np.testing.assert_allclose(x["abs_err_ratio"], [0.1, 0.3, 0.4, 0.0])

    def test_big_delay_split_adds_up(self):
        t = fa.big_delay(fake()).set_index("구분")
        self.assertEqual(t.loc["큰 지연", "행"], 2)
        self.assertEqual(t.loc["큰 지연, t에 이미 느림", "행"] + t.loc["큰 지연, 갑자기 막힘", "행"], 2)
        self.assertAlmostEqual(t.loc["큰 지연", "오차 몫"], 7 / 8)
        self.assertAlmostEqual(t.loc["큰 지연, 갑자기 막힘", "오차 몫"], 4 / 8)

    def test_by_group_compares_with_stage3(self):
        t = fa.by_group(fake(), ["target_hour"]).set_index("target_hour")
        self.assertAlmostEqual(t.loc[9, "MAE 분"], 3.0)
        self.assertAlmostEqual(t.loc[9, "3단계 MAE 분"], 5.0)
        self.assertAlmostEqual(t.loc[9, "3단계 대비 %"], -40.0)

    def test_test_mode_needs_opened_lock(self):
        from unittest import mock
        with mock.patch.object(fa, "TEST_LOCK", fa.ROOT / "logs" / "없는_파일.json"):
            with self.assertRaises(RuntimeError):
                fa.load("test")


if __name__ == "__main__":
    unittest.main()
