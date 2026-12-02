"""[민주] 사례 검증 테스트 — src/analysis/case_check.py

- 고른 날짜 · 예측 시각 행만 쓴다
- 서울 합계와 상위 도로 순위가 맞다
- Test를 열기 전에는 --test가 holdout 표를 읽지 않는다
"""
from __future__ import annotations

import unittest
from unittest import mock

import pandas as pd

from src.analysis import case_check as c


def fake() -> pd.DataFrame:
    rows = []
    for i in range(30):
        for t, target, h in [(15, 18, 3), (17, 18, 1), (17, 20, 3), (16, 19, 3)]:
            rows.append({"date": pd.Timestamp("2024-11-27"), "t_hour": t, "target_hour": target, "horizon": h,
                         "road_id": f"R{i:03d}", "road_name": f"도로{i}", "direction": "상행", "weather_class": "악천후",
                         "prior_tt_min": 10.0, "actual_ratio": 1 + i / 100, "pred_ratio": 1 + (29 - i) / 100,
                         "actual_delay_min": i / 10, "pred_delay_min": (29 - i) / 10, "abs_error_min": abs(2 * i - 29) / 10})
    f = pd.DataFrame(rows)
    f["actual_min"] = f["prior_tt_min"] * f["actual_ratio"]
    f["pred_min"] = f["prior_tt_min"] * f["pred_ratio"]
    return f


class CaseTest(unittest.TestCase):
    def test_고른_예측_시각만(self):
        rows = c.case_rows(fake(), "2024-11-27", [15, 17])
        self.assertEqual(set(rows["t_hour"]), {15, 17})
        self.assertEqual(len(rows), 30 * 3)

    def test_서울_합계(self):
        s = c.summary(c.case_rows(fake(), "2024-11-27", [15]))
        self.assertAlmostEqual(s.loc[0, "actual_total_min"], sum(10 * (1 + i / 100) for i in range(30)))
        self.assertEqual(s.loc[0, "roads"], 30)

    def test_상위_도로_겹침(self):
        r = c.top_roads(c.case_rows(fake(), "2024-11-27", [15]), n=10)
        self.assertEqual(len(r), 10)
        self.assertEqual(int(r["in_pred_top"].sum()), 0)   # 실제와 예측 순서가 정반대

    def test_Test는_열기_전에_안_읽음(self):
        with mock.patch.object(c, "TEST_LOCK", c.ROOT / "logs" / "없는_파일.json"):
            with self.assertRaises(RuntimeError):
                c.load("test")


if __name__ == "__main__":
    unittest.main()
