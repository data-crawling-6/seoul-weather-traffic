"""예측 + 경보 통합 평가 계산 확인 (B)

- A가 놓친 큰 지연 가운데 B가 잡은 비율, 합친 알림의 재현율 · 정밀도
- 지연 묶음의 '시작' = 같은 날 · 도로 · 방향 · 출퇴근에서 큰 지연이 처음 나온 시각
- Test 모드는 잠금 파일이 없으면 멈춘다
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.analysis import combined_eval as C  # noqa: E402

B = "b_alert_특보와 같은 경보량"


def frame():
    # 큰 지연 4칸: A가 1칸 잡음, 놓친 3칸 중 B가 2칸 잡음. 큰 지연 아닌 2칸 중 B 헛경보 1칸
    return pd.DataFrame({
        "date": pd.to_datetime(["2025-07-01"] * 6),
        "big": [True, True, True, True, False, False],
        "a_flag": [True, False, False, False, False, False],
        B: [False, True, True, False, True, False],
        "warn_alert": [True] * 6,
        "y": [1, 1, 0, 1, 0, 0],
    })


class TestSummary(unittest.TestCase):
    def test_caught_of_missed(self):
        s = C.summarize(frame(), B)
        self.assertEqual(s["A_missed_big"], 3)
        self.assertAlmostEqual(s["B_caught_of_A_missed"], 2 / 3)
        self.assertAlmostEqual(s["A_recall"], 1 / 4)
        self.assertAlmostEqual(s["A_or_B_recall"], 3 / 4)
        self.assertAlmostEqual(s["A_or_B_precision"], 3 / 4)    # 알림 4칸 중 큰 지연 3칸
        self.assertAlmostEqual(s["warning_precision"], 4 / 6)
        self.assertAlmostEqual(s["A_or_B_alerts_per_day"], 4)


class TestEpisodes(unittest.TestCase):
    def test_start_is_first_big_hour(self):
        rows = []
        for h in [1, 3]:
            for hr, big in [(18, False), (19, True), (20, True)]:
                rows.append({"date": pd.Timestamp("2025-07-01"), "target_hour": hr, "horizon": h, "road_id": "R1",
                             "direction": "상행", "season": "2025_summer", "weather_class": "악천후",
                             "block": "퇴근", "big": big, "a_flag": False,
                             B: (h == 3 and hr == 19), "warn_alert": False})
        ep = C.episodes(pd.DataFrame(rows), B)
        r = ep[(ep["범위"] == "전체") & (ep["알림"] == "B")].iloc[0]
        self.assertEqual(r["지연 묶음"], 1)                  # 19시 한 번만 시작 (20시는 이어진 것)
        self.assertAlmostEqual(r["3시간 전"], 1.0)


class TestTestLock(unittest.TestCase):
    def test_refuses_without_lock(self):
        with patch.object(C, "LOCK_PATH", Path("/nonexistent/test_opened.json")):
            with self.assertRaises(RuntimeError):
                C.load_joined("test")


if __name__ == "__main__":
    unittest.main()
