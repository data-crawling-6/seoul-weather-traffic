"""
범위 밖 사례 입력 변수 (A 담당) - 2022-08-08 강남 침수

노션 '분석 설계 9.1 (선택)'. 연구 기간 밖이라 학습 · Dev 선택에는 쓰지 않고, 최종 모델로 예측만 한 번 한다.
features.py와 같은 규칙으로 8/8(월) · 8/9(화) 출퇴근 행을 만든다.

- 통행시간: C 링크 표에는 2022년 여름이 없어서 TOPIS 원본(2022-07 · 08)에서 직접 만든다.
  링크 통행시간 = 거리(C 링크 표, 학습과 같은 값) / 속도. 안정 링크 1,753개만, 도로 통행시간은 링크 합,
  링크가 하나라도 빠지면 빈값 (prior_baseline.road_hourly와 같은 규칙). 속도 0 이하는 빈값
- 입력용 평소값: d-28 ~ d-1 맑은 평일 같은 시간 중앙값 (7/11 ~ 8/7). 지난 시즌(2021 여름)은 없어서
  표본이 8개 미만이면 있는 표본으로 내고 prior_replaced = True (short_window)
- 날씨 · 수위 · 특보: B data/shared/oos/ 표를 features.weather_table · water_table로 붙인다
- 예보 · AWS(5단계)는 예측할 때 prediction.add_forecast_aws로 붙인다 (final_eval.load_all과 같음)

실행
  python src/features/oos_features.py
결과
  data/shared/oos/features_oos.parquet   features_train_dev와 같은 열 (season 2022_summer, split · model_set oos)
  logs/kmj/oos/oos_features.json          링크 · 빈값 · 평소값 대체 수
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import features as F  # noqa: E402
from src.features.prior_baseline import MIN_N, rolling_prior  # noqa: E402
from src.io_utils import read_topis, read_topis_gaps  # noqa: E402

OOS_DIR = ROOT / "data" / "shared" / "oos"
OUT_PATH = OOS_DIR / "features_oos.parquet"
LOG_PATH = ROOT / "logs" / "kmj" / "oos" / "oos_features.json"
STABLE_LINKS = ROOT / "outputs" / "tables" / "stable_links_20261122_v01.csv"
OOS_DAYS = [pd.Timestamp("2022-08-08"), pd.Timestamp("2022-08-09")]
MONTHS = ["2022-07", "2022-08"]
DISTANCE_SEASON = "2023_summer"   # C 링크 표에서 거리를 가져올 시즌 (링크 거리는 시즌마다 같다)
SEASON = "2022_summer"


def link_hourly(months: list[str] = MONTHS) -> pd.DataFrame:
    """TOPIS 원본 -> 안정 링크 x 날짜 x 시간(끝 시각) 통행시간(초)"""
    stable = pd.read_csv(STABLE_LINKS, dtype={"link_id": str}, encoding="utf-8-sig")[["link_id", "road_id", "direction"]]
    dist = F._links_with_distance(DISTANCE_SEASON)[["link_id", "distance_m"]]
    parts = []
    for m in months:
        t = read_topis(m)
        t = t.assign(link_id=t["링크아이디"].astype(str), date=pd.to_datetime(t["일자"].astype(str), format="%Y%m%d"))
        hours = [c for c in t.columns if str(c).startswith("~")]
        long = t[["link_id", "date"] + hours].melt(["link_id", "date"], var_name="col", value_name="speed")
        long["hour"] = long["col"].str.extract(r"(\d+)").astype(int)[0]
        long["speed"] = pd.to_numeric(long["speed"], errors="coerce")
        parts.append(long.drop(columns="col"))
    d = pd.concat(parts, ignore_index=True)
    d = d.merge(stable, on="link_id", how="inner").merge(dist, on="link_id", how="left")
    d.loc[d["speed"] <= 0, "speed"] = np.nan
    d["tt"] = d["distance_m"] / (d["speed"] / 3.6)
    # "~24시"는 C 링크 표처럼 다음 날 0시로 적는다 (2023-04-11 0시 = 04-10 "~24시" 속도 92.08로 확인)
    midnight = d["hour"] == 24
    d.loc[midnight, "date"] = d.loc[midnight, "date"] + pd.Timedelta(days=1)
    d.loc[midnight, "hour"] = 0
    dt = d["date"] + pd.to_timedelta(d["hour"], unit="h")
    gaps = set(read_topis_gaps()["datetime"])
    d.loc[dt.isin(gaps), "tt"] = np.nan
    return d.drop(columns=["speed"])


def road_hourly(links: pd.DataFrame) -> pd.DataFrame:
    """도로 x 방향 x 날짜 x 시간 통행시간. 안정 링크가 하나라도 없거나 빈값이면 빈값"""
    stable = pd.read_csv(STABLE_LINKS, dtype={"link_id": str}, encoding="utf-8-sig")
    need = stable.groupby(["road_id", "direction"])["link_id"].nunique().rename("need")
    g = (links.groupby(["road_id", "direction", "date", "hour"])
         .agg(tt=("tt", "sum"), n_ok=("tt", "count")).reset_index().join(need, on=["road_id", "direction"]))
    g.loc[g["n_ok"] < g["need"], "tt"] = np.nan
    return g.drop(columns=["n_ok", "need"])


def weekday_ok(dates: pd.Series) -> pd.Series:
    kr = holidays.KR(years=sorted(dates.dt.year.unique()))
    return (dates.dt.weekday < 5) & ~dates.dt.date.isin(list(kr.keys()))


def prior(rh: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """입력용 평소값 (prior_baseline과 같은 28일 규칙). 지난 시즌 값이 없어 부족하면 있는 표본으로"""
    w = weather.set_index("datetime")["weather_class"]
    dt = rh["date"] + pd.to_timedelta(rh["hour"], unit="h")
    d = rh.assign(ok_day=weekday_ok(rh["date"]).to_numpy(), clear=(dt.map(w) == "맑음").to_numpy(),
                  period_scope=np.where(rh["date"].isin(OOS_DAYS), "in_period", "buffer"))
    r = rolling_prior(d, ["road_id", "direction"], "tt")
    r = r.rename(columns={"window_tt_s": "prior_tt_s"})
    r["prior_source"] = np.where(r["prior_n"] >= MIN_N, "window28", "short_window")
    r["prior_replaced"] = r["prior_source"] != "window28"
    return r


def build() -> tuple[pd.DataFrame, dict]:
    links = link_hourly()
    rh = road_hourly(links)
    weather = F.weather_table(files=[OOS_DIR / "weather_hourly_oos.csv"])
    water = F.water_table(files=[OOS_DIR / "waterlevel_hourly_oos.csv"])
    pr = prior(rh, weather)

    rh = rh[rh["date"].isin(OOS_DAYS)].merge(
        pr[["road_id", "direction", "date", "hour", "prior_tt_s", "prior_n", "prior_replaced"]],
        on=["road_id", "direction", "date", "hour"], how="left")
    rh["ratio"] = rh["tt"] / rh["prior_tt_s"]
    static = F.road_static(F._links_with_distance(DISTANCE_SEASON))
    rh = rh.merge(static[["road_id", "direction", "function_type"]], on=["road_id", "direction"], how="left")

    f = F.make_rows(rh, weather).assign(season=SEASON, split="oos", model_set="oos")
    f = f.merge(static.drop(columns=["function_type"]), on=["road_id", "direction"], how="left")
    for i, prefix in [(0, "wl_"), (1, "wl2_")]:   # features.build와 같은 수위 붙이기
        station = f["road_name"].map(lambda r: F.RIVERSIDE_STATIONS.get(r, [])).map(lambda s: s[i] if len(s) > i else None)
        w = water.rename(columns={c: prefix + c[3:] for c in water.columns if c.startswith("wl_")})
        f = f.assign(station=station).merge(w, left_on=["t_datetime", "station"], right_on=["datetime", "obsnm"],
                                            how="left").drop(columns=["datetime", "obsnm", "station"])
    f["weekday"] = f["date"].dt.weekday.astype("int8")
    f["month"] = f["date"].dt.month.astype("int8")
    f["season_kind"] = "summer"
    md = f["date"].dt.strftime("%m-%d")
    f["is_vacation_peak"] = (md >= F.VACATION_PEAK[0]) & (md <= F.VACATION_PEAK[1])

    day_links = links[links["date"].isin(OOS_DAYS)]
    missing = sorted(set(pd.read_csv(STABLE_LINKS, dtype={"link_id": str})["link_id"])
                     - set(day_links.loc[day_links["tt"].notna(), "link_id"]))
    target = f[f["horizon"] == F.HORIZONS[0]]
    summary = {
        "run_at": datetime.now(F.KST).isoformat(timespec="seconds"),
        "days": [d.strftime("%Y-%m-%d") for d in OOS_DAYS],
        "rows": int(len(f)),
        "targets": int(len(target)),
        "y_nan": int(target["y_ratio"].isna().sum()),
        "links_without_value_on_days": len(missing),
        "roads_with_missing_link": (links[links["link_id"].isin(missing)][["road_id", "direction"]]
                                    .drop_duplicates().astype(str).agg(" ".join, axis=1).tolist()),
        "prior_window": "d-28 ~ d-1 맑은 평일 (7/11 ~ 8/7)",
        "prior_replaced_targets": int(target["prior_replaced_target"].sum()),
        "weather_class_targets": target.drop_duplicates(["date", "target_hour"])
                                       .groupby("weather_class").size().astype(int).to_dict(),
    }
    return f[F.COLUMNS], summary


def main():
    f, summary = build()
    for c in ["season", "split", "model_set", "road_id", "road_name", "direction", "function_type",
              "season_kind", "precip_type", "weather_class", "weather_kind"]:
        f[c] = f[c].astype("category")
    f.to_parquet(OUT_PATH, index=False)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"저장: {OUT_PATH.relative_to(ROOT)}, {LOG_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
