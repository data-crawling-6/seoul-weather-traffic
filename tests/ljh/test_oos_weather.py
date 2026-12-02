"""[정희] 범위 밖 사례(2022-08-08) 날씨 표 테스트 — crawling/oos_weather.py

- 받을 목록: 8/8 · 8/9 출퇴근에 필요한 AWS 시각 · 예보 발표만, 하루치 AWS는 전날 13시부터
- ASOS 정리: Train · Dev 와 같은 열, split = oos, 호우 사건과 영향 시간이 잡힌다
- 특보 원본이 없으면 특보 열 없이 정리한다 (멈추지 않는다)
- 예보 · AWS 원본 → 서울 전체 표 (weather_seoul 과 같은 규칙, -99는 빈값)
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from crawling import kma_apihub as KA
from crawling import oos_weather as OW
from src.clean import weather as W
from src.clean import weather_seoul as WS


def fake_asos(folder: Path) -> None:
    t = pd.date_range("2022-08-01 01:00", "2022-08-10 00:00", freq="h")
    rn = pd.Series("", index=t)
    rn[pd.Timestamp("2022-08-08 18:00"):pd.Timestamp("2022-08-08 22:00")] = "40.0"   # 시간당 40mm = 호우
    df = pd.DataFrame({"tm": t.strftime("%Y-%m-%d %H:%M"), "ta": "26.0", "rn": rn.values, "ws": "2.0", "hm": "90",
                       "dsnw": "", "hr3Fhsc": "", "vs": "2000", "gndSttCd": "", "dmstMtphNo": ""})
    df.to_csv(folder / "asos_108_202208.csv", index=False, encoding="utf-8-sig")


class TestOosWeather(unittest.TestCase):
    def test_need_lists(self):
        aws = OW.need_aws()
        self.assertEqual(aws[0], pd.Timestamp("2022-08-07 13:00"))
        self.assertEqual(aws[-1], pd.Timestamp("2022-08-10 00:00"))
        fc = OW.need_fcst()
        self.assertEqual({v for _, _, v in fc}, set(KA.FCST_VARS))
        self.assertTrue(all(b < t for b, t, _ in fc))
        self.assertEqual({t.date() for _, t, _ in fc}, {d.date() for d in OW.OOS_DAYS})

    def test_weather_tables(self):
        with tempfile.TemporaryDirectory() as d:
            fake_asos(Path(d))
            hourly, ev, eps = OW.weather_tables(Path(d), Path(d) / "no_warning")
        self.assertIsNone(eps)
        self.assertEqual(list(hourly.columns), W.HOURLY_COLS)
        self.assertEqual(set(hourly["split"]), {"oos"})
        self.assertEqual(list(ev["intensity"]), ["호우"])
        h = hourly.set_index("datetime")
        self.assertEqual(h.loc["2022-08-08 19:00", "impact"], "호우")
        self.assertEqual(h.loc["2022-08-09 01:00", "impact"], "호우")    # 그친 뒤 3시간까지 영향
        self.assertEqual(h.loc["2022-08-09 02:00", "impact"], "")

    def test_apihub_tables(self):
        with tempfile.TemporaryDirectory() as d:
            aws_dir, fcst_dir = Path(d) / "aws", Path(d) / "fcst"
            aws_dir.mkdir()
            fcst_dir.mkdir()
            b, t, v = OW.need_fcst()[0]
            vals = {"서북권": 1.0, "동북권": 3.0, "동남권": -99.0, "서남권": 2.0}
            (fcst_dir / f"fcst_{b:%Y%m%d%H}_{t:%Y%m%d%H}_{v}.json").write_text(
                json.dumps({"base": str(b), "fcst": str(t), "var": v, "values": vals}), encoding="utf-8")
            t0 = OW.need_aws()[0]
            (aws_dir / f"aws_{t0:%Y%m%d%H}.txt").write_text(
                "# YYMMDDHHMI STN WD1 WS1 TA RN_DAY RN_HR1 HM\n"
                f"{t0:%Y%m%d%H%M} 108 90 2.5 25.0 10.0 3.5 80\n"
                f"{t0:%Y%m%d%H%M} 400 90 1.5 24.0 12.0 -99.0 85\n", encoding="utf-8")
            with mock.patch.object(KA, "AWS_DIR", aws_dir), mock.patch.object(KA, "FCST_DIR", fcst_dir):
                a, f = OW.apihub_tables()
        self.assertEqual(len(a), 2)
        self.assertEqual(len(f), 4)
        s = WS.fcst_seoul(f.assign(PCP=f.get("PCP"), SNO=None, PTY=None, TMP=None))
        self.assertAlmostEqual(s.loc[0, "pcp_mean"], 2.0)      # -99 는 빼고 평균
        self.assertEqual(s.loc[0, "pcp_regions"], 3)


if __name__ == "__main__":
    unittest.main()
