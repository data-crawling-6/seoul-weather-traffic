"""[민주] 팀에 넘기는 예측값 표 테스트 - src/analysis/prediction_share.py

- 지연 분 = (비율 - 1) x 평소 통행시간, 오차 = |예측 지연 - 실제 지연|
- t_hour = target_hour - horizon, 도로 이름이 붙는다
- 실제 결과 파일은 Dev 시즌뿐이고 키 중복이 없다
"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.analysis import prediction_share as ps


class TestPredictionShare(unittest.TestCase):
    def test_delay_minutes(self):
        pred = pd.DataFrame({"date": ["2024-12-02"] * 2, "target_hour": [8, 18], "horizon": [3, 1],
                             "road_id": ["R001", "R002"], "direction": ["상행", "하행"],
                             "season": "2024-25_winter", "weather_class": ["악천후", "맑음"], "weather_kind": ["눈", ""],
                             "prior_target_s": [600.0, 1200.0], "y_ratio": [1.5, 1.0],
                             "pred_5_CatBoost_예보": [1.2, 1.1]})
        names = pd.DataFrame({"road_id": ["R001", "R002"], "road_name": ["강변북로", "올림픽대로"]})
        out = ps.share_table(pred, names)
        np.testing.assert_allclose(out["actual_delay_min"], [5.0, 0.0])
        np.testing.assert_allclose(out["pred_delay_min"], [2.0, 2.0])
        np.testing.assert_allclose(out["abs_error_min"], [3.0, 2.0])
        self.assertEqual(list(out["t_hour"]), [5, 17])
        self.assertEqual(list(out["road_name"]), ["강변북로", "올림픽대로"])

    @unittest.skipUnless(ps.OUT_PATH.exists(), "결과 파일 없음")
    def test_real_file_is_dev_only(self):
        out = pd.read_parquet(ps.OUT_PATH)
        self.assertEqual(set(out["season"]), {"2024-25_winter", "2025_summer"})
        self.assertEqual(out.duplicated(["date", "target_hour", "horizon", "road_id", "direction"]).sum(), 0)
        self.assertFalse(out["road_name"].isna().any())


if __name__ == "__main__":
    unittest.main()
