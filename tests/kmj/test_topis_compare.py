"""[민주] TOPIS 혼잡예보 vs 실제 비교 테스트 - src/analysis/topis_compare.py

작은 가짜 파일로 확인한다. 실제 data-collect 자료는 쓰지 않는다.
"""
from __future__ import annotations

import gzip
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "analysis"))

import topis_compare as tc  # noqa: E402

LINKS = pd.DataFrame({"link_id": ["a", "b", "c"], "road_id": ["R1", "R1", "R2"],
                      "road_name": ["도로1", "도로1", "도로2"], "direction": ["상행", "상행", "하행"]})


def write_rt(day: Path, stem: str, hour_end: int, rows: list[tuple]):
    day.mkdir(parents=True, exist_ok=True)
    with gzip.open(day / f"{stem}_link.csv.gz", "wt", encoding="utf-8") as f:
        f.write("link_id,road_id,road_name,direction,called_at,hour_end,code,prcs_spd,prcs_trv_time\n")
        for link_id, code, trv in rows:
            f.write(f"{link_id},R1,도로1,상행,x,{hour_end},{code},30,{trv}\n")


class TestTopisCompare(unittest.TestCase):
    def test_road_blank_when_link_missing(self):
        tt = pd.DataFrame({"date": ["d"] * 2, "hour_end": [8, 8], "link_id": ["a", "c"], "act_tt": [10.0, 30.0]})
        r = tc.road_sum(tt, LINKS, ["date", "hour_end"], "act_tt").set_index("road_id")["act_tt"]
        self.assertTrue(pd.isna(r["R1"]))     # b가 빠짐 -> 0으로 채우지 않고 빈값
        self.assertEqual(r["R2"], 30.0)

    def test_realtime_keeps_scheduled_ok_slots_only(self):
        with tempfile.TemporaryDirectory() as d:
            day = Path(d) / "2026-12-01"
            write_rt(day, "0720", 8, [("a", "INFO-000", 10), ("b", "INFO-000", 20)])
            write_rt(day, "0745", 8, [("a", "INFO-000", 30), ("b", "EXC:ParseError", "")])
            write_rt(day, "1820", 19, [("a", "INFO-000", 99)])          # gaps 에 적힌 회차
            write_rt(day, "1228", 13, [("a", "INFO-000", 99)])          # 시험 실행 회차
            gaps = pd.DataFrame({"date": ["2026-12-01"], "slot": ["18:20"], "status": ["failed"]})
            rt = tc.load_realtime(Path(d), gaps)
        self.assertEqual(sorted(rt["slot"].unique()), ["07:20", "07:45"])
        self.assertEqual(len(rt), 3)
        act = tc.actual_hourly(rt, LINKS[LINKS["road_id"] == "R1"])
        row = act.iloc[0]
        self.assertEqual(row["act_tt"], (10 + 30) / 2 + 20)            # 링크별 두 회차 평균을 더한다
        self.assertEqual(row["n_slots"], 2)

    def test_forecast_prefers_same_day(self):
        fc = pd.DataFrame({"run_date": ["2026-12-01", "2026-11-30", "2026-11-30"],
                           "date": ["2026-12-01"] * 3, "hour_end": [8, 8, 9], "lead": ["당일", "전날", "전날"],
                           "link_id": ["a"] * 3, "fc_spd": [30.0, 20.0, 25.0]})
        p = tc.pick_forecast(fc).set_index("hour_end")
        self.assertEqual(p.loc[8, "fc_spd"], 30.0)
        self.assertEqual(p.loc[9, "fc_spd"], 25.0)                   # 당일이 없으면 전날
        self.assertEqual(tc.same_as_prev_day(fc), 0.0)

    def test_forecast_travel_time_from_distance(self):
        fc = pd.DataFrame({"run_date": ["d"] * 3, "date": ["d"] * 3, "hour_end": [8] * 3, "lead": ["당일"] * 3,
                           "link_id": ["a", "b", "c"], "fc_spd": [36.0, 72.0, 0.0]})
        dist = pd.Series({"a": 1000.0, "b": 1000.0, "c": 500.0}, name="distance_m")
        f = tc.forecast_hourly(fc, LINKS, dist).set_index("road_id")["fc_tt"]
        self.assertAlmostEqual(f["R1"], 100.0 + 50.0)                 # 1km / 10m/s + 1km / 20m/s
        self.assertTrue(pd.isna(f["R2"]))                             # 속도 0은 계산하지 않음

    def test_error_sign_and_weather_unknown(self):
        act = pd.DataFrame({"date": ["2026-12-01"], "hour_end": [18], "road_id": ["R2"], "direction": ["하행"],
                            "act_tt": [720.0], "n_slots": [2]})
        fch = pd.DataFrame({"date": ["2026-12-01"], "hour_end": [18], "road_id": ["R2"], "direction": ["하행"],
                            "fc_tt": [600.0], "lead": ["당일"]})
        rows = tc.add_weather(tc.compare(act, fch, LINKS), None)
        r = rows.iloc[0]
        self.assertEqual(r["err_min"], 2.0)                           # 실제가 2분 더 걸림 -> +
        self.assertAlmostEqual(r["ratio"], 1.2)
        self.assertEqual(r["commute"], "퇴근")
        self.assertEqual(r["weather_class"], "미확인")
        s = tc.summary_table(rows)
        self.assertEqual(s.loc[s["commute"] == "전체", "slow_share"].iloc[0], 1.0)

    def test_weather_classes_from_asos(self):
        with tempfile.TemporaryDirectory() as d:
            hours = pd.date_range("2026-12-01 00:00", "2026-12-01 23:00", freq="h")
            precip = [0.0] * 24
            precip[8] = 0.5                                           # 08시 약한 비
            precip[17], precip[18] = 6.0, 7.0                         # 17 · 18시 강한 비
            pd.DataFrame({"tm": hours.strftime("%Y-%m-%d %H:%M"), "ta": 5.0, "rn": precip,
                          "ws": 1.0, "hm": 60, "dsnw": "", "hr3Fhsc": "", "vs": 2000, "dc10Tca": "",
                          "dmstMtphNo": ["01" if p else "" for p in precip]}).to_csv(Path(d) / "asos_108_202612.csv",
                                                                               index=False)
            w = tc.weather_hourly(Path(d)).set_index("datetime")["weather_class"]
        self.assertEqual(w[pd.Timestamp("2026-12-01 07:00")], "맑음")
        self.assertEqual(w[pd.Timestamp("2026-12-01 08:00")], "약한 비·눈")
        self.assertEqual(w[pd.Timestamp("2026-12-01 18:00")], "악천후")
        self.assertEqual(w[pd.Timestamp("2026-12-01 21:00")], "악천후")   # 비 그친 뒤 3시간까지
        self.assertEqual(w[pd.Timestamp("2026-12-01 22:00")], "맑음")

    def test_no_asos_means_unknown(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(tc.weather_hourly(Path(d)))


if __name__ == "__main__":
    unittest.main()
