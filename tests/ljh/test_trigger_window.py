"""악천후 모드 앞뒤 시간 예보 (B 보충)

- 같은 출퇴근 구간 안의 시각 예보만 본다 (18시 목표의 +2 = 20시는 보고, 20시 목표의 +1 = 21시는 안 본다)
- t 시점 뒤에 나온 예보는 쓰지 않는다
- start_catch 는 (날짜 × 구간)의 첫 정답 시각만 센다
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.analysis import trigger_window as W  # noqa: E402


def fc_row(base, fcst, pcp=0.0, sno=0.0):
    return {"base": pd.Timestamp(base), "fcst": pd.Timestamp(fcst), "pcp_max": pcp, "sno_max": sno,
            "pty_snow_regions": 0}


class TriggerWindowTest(unittest.TestCase):
    def setUp(self):
        d = pd.Timestamp("2025-02-06")
        self.g = pd.DataFrame({"datetime": [d + pd.Timedelta(hours=h) for h in (18, 19, 20)],
                               "date": d, "target_hour": [18, 19, 20], "horizon": 3, "season": "s",
                               "model_set": "dev", "truth": [True, True, False], "truth_kind": ["눈", "눈", ""],
                               "obs_precip_t": 0.0})
        self.fc = pd.DataFrame([fc_row("2025-02-06 14:00", "2025-02-06 20:00", sno=1.0),
                                fc_row("2025-02-06 17:00", "2025-02-06 19:00", pcp=5.0),   # t=15 뒤 발표 -> 못 씀
                                fc_row("2025-02-06 14:00", "2025-02-06 21:00", pcp=9.0)])  # 구간 밖

    def test_window_uses_later_hours_in_block_only(self):
        g = W.add_windows(self.g, self.fc, {3: (1.0, True)})
        self.assertEqual(g["on_W0"].tolist(), [False, False, True])
        self.assertEqual(g["on_W_after"].tolist(), [True, True, True])    # 18시는 +2, 19시는 +1 = 20시 눈 예보로 켜짐
        self.assertEqual(g["fc_on_+1"].tolist(), [False, True, False])     # 19시 목표 +1 = 20시, 20시 목표 +1 = 21시는 구간 밖
        self.assertTrue(np.isnan(W.forecast_at(g, self.fc, 0).loc[1, "pcp_max"]))  # 17시 발표는 t=16 컷오프 뒤

    def test_start_catch_first_truth_only(self):
        s = W.start_catch(self.g, np.array([False, True, True]))
        self.assertEqual(s["episodes"], 1)
        self.assertEqual(s["start_catch"], 0.0)
        s = W.start_catch(self.g, np.array([True, False, False]))
        self.assertEqual(s["start_catch"], 1.0)


if __name__ == "__main__":
    unittest.main()
