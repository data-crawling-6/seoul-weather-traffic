"""[민주] 범위 밖 사례(2022-08-08) 입력 변수 테스트 — src/features/oos_features.py

- 입력용 평소값은 그날 이전 날짜만 쓴다 (그날 · 그 뒤 값을 바꿔도 그대로)
- 링크가 하나라도 빠진 시각은 도로 통행시간이 빈값
- 공휴일은 평일 표본에서 뺀다
- 실제 결과: features_train_dev와 같은 열, 8/8 · 8/9만, model_set은 oos
"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.features import features as F
from src.features import oos_features as O


def fake_rh(seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for date in pd.date_range("2022-07-01", "2022-08-09"):
        for hour in [7, 8]:
            rows.append({"road_id": "R001", "direction": "상행", "date": date, "hour": hour,
                         "tt": rng.uniform(100, 200)})
    return pd.DataFrame(rows)


def fake_weather(rh: pd.DataFrame) -> pd.DataFrame:
    dt = (rh["date"] + pd.to_timedelta(rh["hour"], unit="h")).drop_duplicates()
    return pd.DataFrame({"datetime": dt, "weather_class": "맑음"})


class OosTest(unittest.TestCase):
    def test_평소값은_그날_이전만(self):
        rh = fake_rh()
        base = O.prior(rh, fake_weather(rh)).set_index(["date", "hour"])["prior_tt_s"]
        rh2 = rh.copy()
        rh2.loc[rh2["date"] >= O.OOS_DAYS[0], "tt"] = 1e6
        new = O.prior(rh2, fake_weather(rh2)).set_index(["date", "hour"])["prior_tt_s"]
        self.assertTrue(np.allclose(base.loc[O.OOS_DAYS[0]], new.loc[O.OOS_DAYS[0]]))
        self.assertEqual(sorted(base.index.get_level_values("date").unique()), O.OOS_DAYS)

    def test_맑지_않은_날은_표본에서_뺀다(self):
        rh = fake_rh()
        w = fake_weather(rh)
        w.loc[w["datetime"].dt.date == pd.Timestamp("2022-08-05").date(), "weather_class"] = "악천후"
        rh2 = rh.copy()
        rh2.loc[rh2["date"] == "2022-08-05", "tt"] = 1e6
        a = O.prior(rh, w).set_index(["date", "hour"])["prior_tt_s"]
        b = O.prior(rh2, w).set_index(["date", "hour"])["prior_tt_s"]
        pd.testing.assert_series_equal(a, b)

    def test_공휴일_빼기(self):
        d = pd.Series(pd.to_datetime(["2022-08-15", "2022-08-16", "2022-08-13"]))
        self.assertEqual(O.weekday_ok(d).tolist(), [False, True, False])

    def test_링크가_빠지면_도로_통행시간_빈값(self):
        stable = pd.read_csv(O.STABLE_LINKS, dtype={"link_id": str}, encoding="utf-8-sig")
        r1 = stable[(stable["road_id"] == "R001") & (stable["direction"] == "상행")]
        links = pd.DataFrame({"link_id": r1["link_id"], "road_id": "R001", "direction": "상행",
                              "date": pd.Timestamp("2022-08-08"), "hour": 8, "tt": 10.0})
        full = O.road_hourly(links)
        self.assertAlmostEqual(full["tt"].iloc[0], 10.0 * len(r1))
        part = O.road_hourly(links.iloc[1:])
        self.assertTrue(part["tt"].isna().all())


@unittest.skipUnless(O.OUT_PATH.exists(), "범위 밖 입력 변수 표 없음")
class OosOutputTest(unittest.TestCase):
    def test_열_날짜_세트(self):
        f = pd.read_parquet(O.OUT_PATH)
        self.assertEqual(list(f.columns), F.COLUMNS)
        self.assertEqual(sorted(pd.to_datetime(f["date"]).unique()), O.OOS_DAYS)
        self.assertEqual(set(f["model_set"].astype(str)), {"oos"})
        self.assertEqual(len(f), 180 * len(O.OOS_DAYS) * len(F.TARGET_HOURS) * len(F.HORIZONS))
        self.assertTrue((f["target_hour"] - f["t_hour"] == f["horizon"]).all())


if __name__ == "__main__":
    unittest.main()
