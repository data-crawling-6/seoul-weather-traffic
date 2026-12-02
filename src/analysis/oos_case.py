"""
범위 밖(out-of-sample) 사례: 2022-08-08 강남 폭우 (B 담당, 노션 일정 B '사례 검증' 확장)

질문
  학습 · 평가 기간(2022-23 겨울 ~ 2026 여름)에 한 번도 없던 극단 사례에서,
  B의 정체 경보(로지스틱 회귀, 11/28 확정 기준)와 악천후 모드 발동 기준이 몇 시간 전에 울렸을까.
  모델 · 임계값은 Train · Dev 로 이미 정한 것을 그대로 쓰고, 이 사례로 다시 고르지 않는다.

입력
  data/raw/topis_speed/2022-07.csv · 2022-08.csv     TOPIS 링크 속도 (A가 받아 둔 원본)
  data/shared/oos/*_oos.csv                            B 날씨 · 특보 · 수위 · 예보 (crawling/oos_weather.py)
  data/raw/kma_warning_oos/warning_list.csv            특보 발표 원문 (타임라인 그림의 발표 시각)
  data/shared/train_dev/link_baseline_train_dev.parquet  도로 · 방향 → 링크 목록 (180개 도로 · 방향, 1,753개 링크)
  data/shared/train_dev/features_train_dev.parquet     도로 정보(차선 · 도심 비율 등)와 모델 학습용
  data/shared/train_dev/road_congestion_length_train_dev.parquet, fcst_seoul_train_dev.csv  모델 학습용

이 사례용 표를 만드는 규칙 (본 표와 같은 정의, 기간만 다름)
  링크 통행시간    거리(링크 목록 값) ÷ 속도 (속도 0 · 빈값은 빈값). ~24시는 다음날 0시
  도로 통행시간    링크 합, 링크가 하나라도 빠지면 빈값 (C v04 규칙)
  입력용 평소값    d-28 ~ d-1 맑은 평일(공휴일 제외) 같은 시간 중앙값, 8개 미만이면 있는 표본 (prior_baseline.py).
                   2022 여름은 지난 시즌 값이 없어 prev_season 대체는 없다
  정체 정답        링크 평소값(2022-07-01 ~ 08-31 맑은 평일, 요일 × 시간 중앙값, 5개 미만이면 평일 전체) 대비
                   1.5배 넘는 링크 길이가 도로 길이의 30% 이상 (link_baseline.py).
                   본 표는 시즌 전체(5/9~9/23)로 평소값을 구하지만 여기서는 받아 둔 7 · 8월만 쓴다
  24시간 정체      같은 규칙을 출퇴근 밖 시간에도 적용 (hourly_24h.py) → 그림의 '실제 정체' 선
  입력 변수        features.py 와 같은 열. 도로 정적 정보는 features_train_dev 에서 가져온다

경보 · 모드
  정체 경보   alert_model.py 의 '로지스틱 회귀'를 Train 으로 다시 학습 (같은 설정 · 같은 입력),
              임계값은 Dev 겨울에서 정한 두 운영 기준 (재현율 80% / 특보와 같은 경보량). Dev 표와 같은지 확인한다
  기준선      t 시점 호우 · 대설특보 발효 중이면 경보
  발동 기준   trigger_rule.py 에서 고른 규칙 (h = 1 · 3 모두 예보 강수 >= 1mm 또는 예보 눈 또는 지금 관측)

실행
  python src/analysis/oos_case.py
결과
  outputs/tables/ljh/oos_case/oos_alerts_20220808.csv        도로 · 방향 × 목표 시각 × h 경보 점수 · 정답 (8/8 · 8/9)
  outputs/tables/ljh/oos_case/oos_summary_20220808.csv       목표 시각별 정체 · 경보 수 · 재현율 · 정밀도
  outputs/tables/ljh/oos_case/oos_lead_time_20220808.csv     정체 시작을 몇 시간 전에 잡았나
  outputs/tables/ljh/oos_case/oos_trigger_20220808.csv       악천후 모드 발동 (목표 시각 × h)
  outputs/tables/ljh/oos_case/oos_city_hourly_20220808.csv   시간별 서울 정체 비율(24시간) · 강수 · 특보
  outputs/tables/ljh/oos_case/oos_august_clear_check.csv     같은 달 맑은 평일 헛경보 확인
  outputs/figures/ljh/oos_case/oos_timeline_20220808_v1.png  타임라인 그림
  logs/ljh/oos_case/oos_case.json
"""
from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.analysis import alert_model as AM  # noqa: E402

KST = timezone(timedelta(hours=9))
OOS = ROOT / "data" / "shared" / "oos"
TABLE_DIR = ROOT / "outputs" / "tables" / "ljh" / "oos_case"
FIG_DIR = ROOT / "outputs" / "figures" / "ljh" / "oos_case"
LOG_PATH = ROOT / "logs" / "ljh" / "oos_case" / "oos_case.json"
CASE_DAYS = ["2022-08-08", "2022-08-09"]
TARGET_HOURS = [8, 9, 18, 19, 20]
HORIZONS = [1, 3]
WINDOW_DAYS, PRIOR_MIN_N, LINK_MIN_N = 28, 8, 5
LINK_RATIO, LENGTH_RATIO = 1.5, 0.3
VACATION_PEAK = ("07-21", "08-15")
RIVERSIDE_STATIONS = {"올림픽대로": ["서울시(한강대교)"], "강변북로": ["서울시(한강대교)"],
                      "동부간선도로": ["서울시(월계2교)", "서울시(중랑교)"], "내부순환로": ["서울시(중랑교)"]}
TRIGGER = {1: (1.0, True), 3: (1.0, True)}   # logs/ljh/trigger_rule/trigger_rule.json (11/28)


# ── 1. 이 사례용 링크 · 도로 시간표 ─────────────────────────────
def load_links() -> pd.DataFrame:
    b = pd.read_parquet(ROOT / "data" / "shared" / "train_dev" / "link_baseline_train_dev.parquet",
                        columns=["season", "link_id", "road_id", "direction", "function_type", "distance_m"])
    b = b[b["season"] == "2023_summer"].drop(columns="season")
    for c in ["link_id", "road_id", "direction", "function_type"]:
        b[c] = b[c].astype(str)
    return b.drop_duplicates(["link_id", "road_id", "direction"])


def load_weather() -> pd.DataFrame:
    w = pd.read_csv(OOS / "weather_hourly_oos.csv", parse_dates=["datetime", "date"])
    return w.set_index("datetime").sort_index().asfreq("h")


def link_hourly(links: pd.DataFrame, w: pd.DataFrame) -> pd.DataFrame:
    import holidays
    hol = holidays.KR(years=[2022])
    parts = []
    for m in ["2022-07", "2022-08"]:
        t = pd.read_csv(ROOT / "data" / "raw" / "topis_speed" / f"{m}.csv", encoding="utf-8-sig", low_memory=False)
        t["link_id"] = t["링크아이디"].astype(str)
        t = t[t["link_id"].isin(set(links["link_id"]))]
        hours = [c for c in t.columns if c.endswith("시") and c.lstrip("~")[:2].isdigit()]
        long = t.melt(id_vars=["link_id", "일자", "거리"], value_vars=hours, var_name="h", value_name="speed")
        long["h"] = long["h"].str.lstrip("~").str[:2].astype(int)
        long["datetime"] = pd.to_datetime(long["일자"].astype(str), format="%Y%m%d") + pd.to_timedelta(long["h"], unit="h")
        parts.append(long.drop(columns=["일자", "h"]))
    d = pd.concat(parts, ignore_index=True)
    d = d.merge(links, on="link_id", how="inner")
    dist = pd.to_numeric(d["거리"], errors="coerce").fillna(d["distance_m"])
    spd = pd.to_numeric(d["speed"], errors="coerce")
    d["tt"] = np.where(spd > 0, dist / (spd / 3.6), np.nan)
    d = d[d["datetime"] >= "2022-07-01 01:00"][["link_id", "road_id", "direction", "datetime", "tt"]]   # 6/30 ~24시는 7월 파일에 없다
    # 7월 파일에는 빠진 링크(R003 · R004 6개)가 있다: 그 링크는 그 시간 빈값으로 둔다 (도로 시간이 빈값이 된다)
    hours = pd.DataFrame({"datetime": pd.date_range("2022-07-01 01:00", "2022-09-01 00:00", freq="h")})
    grid = links[["link_id", "road_id", "direction"]].merge(hours, how="cross")
    d = grid.merge(d.drop(columns=["road_id", "direction"]).drop_duplicates(["link_id", "datetime"]),
                   on=["link_id", "datetime"], how="left")
    d = d.merge(links, on=["link_id", "road_id", "direction"], how="left")   # 거리는 링크 목록 값 (2023 여름 중앙값)
    d["date"], d["hour"] = d["datetime"].dt.normalize(), d["datetime"].dt.hour
    d["ok_day"] = (d["date"].dt.dayofweek < 5) & ~d["date"].dt.date.isin(hol)
    lab = w.reindex(d["datetime"])
    d["clear"] = (lab["event_id"].isna() & lab["impact"].isna()).to_numpy()
    return d


def road_hourly(d: pd.DataFrame) -> pd.DataFrame:
    n_links = d.groupby(["road_id", "direction"])["link_id"].nunique().rename("link_count")
    g = (d.groupby(["road_id", "direction", "date", "hour"])
         .agg(tt=("tt", "sum"), n_obs=("tt", "count"), ok_day=("ok_day", "first"), clear=("clear", "first"))
         .reset_index().join(n_links, on=["road_id", "direction"]))
    g.loc[g["n_obs"] < g["link_count"], "tt"] = np.nan
    return g.drop(columns=["n_obs", "link_count"])


def rolling_prior(rh: pd.DataFrame, targets: pd.DatetimeIndex) -> pd.DataFrame:
    """d-28 ~ d-1 맑은 평일 같은 시간 중앙값 (prior_baseline.rolling_prior 와 같은 규칙, 2022 여름은 지난 시즌 대체 없음)."""
    s = rh[rh["ok_day"] & rh["clear"] & rh["tt"].notna()]
    out = []
    for day in targets:
        w = s[(s["date"] >= day - pd.Timedelta(days=WINDOW_DAYS)) & (s["date"] < day)]
        g = w.groupby(["road_id", "direction", "hour"])["tt"].agg(prior_tt_s="median", prior_n="size").reset_index()
        out.append(g.assign(date=day))
    p = pd.concat(out, ignore_index=True)
    p["prior_replaced"] = p["prior_n"] < PRIOR_MIN_N
    return p


def congestion(d: pd.DataFrame) -> pd.DataFrame:
    """링크 평소값(맑은 평일 요일 × 시간, 5개 미만이면 평일 전체) 대비 1.5배 넘는 길이 30% 이상 → 정체."""
    d = d.copy()
    d["weekday"] = d["date"].dt.dayofweek
    base = d[d["ok_day"] & d["clear"] & d["tt"].notna()]
    by_day = base.groupby(["link_id", "weekday", "hour"])["tt"].agg(tt_wd="median", n_wd="size").reset_index()
    by_all = base.groupby(["link_id", "hour"])["tt"].agg(tt_all="median").reset_index()
    x = d[d["ok_day"]].merge(by_day, on=["link_id", "weekday", "hour"], how="left").merge(by_all, on=["link_id", "hour"], how="left")
    x["link_base"] = np.where(x["n_wd"].fillna(0) >= LINK_MIN_N, x["tt_wd"], x["tt_all"])
    x["link_ratio"] = x["tt"] / x["link_base"]
    valid = x["link_ratio"].notna()
    x["cong_m"] = x["distance_m"].where(valid & (x["link_ratio"] > LINK_RATIO), 0.0)
    x["obs"] = valid.astype(int)
    g = (x.groupby(["road_id", "direction", "date", "hour"])
         .agg(n_links=("link_id", "size"), n_obs=("obs", "sum"), total_m=("distance_m", "sum"), cong_m=("cong_m", "sum"))
         .reset_index())
    g["congestion_length_ratio"] = g["cong_m"] / g["total_m"]
    g["is_congested"] = (g["congestion_length_ratio"] >= LENGTH_RATIO).astype("Int8").mask(g["n_obs"] < g["n_links"])
    return g


# ── 2. 입력 변수 (features.py 와 같은 열) ─────────────────────────
def weather_inputs(w: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=w.index)
    out["temp_c"] = w["temp_c"]
    out["temp_drop_3h"] = w["temp_c"].shift(3) - w["temp_c"]
    out["precip_1h"] = w["precip_mm"]
    out["precip_3h"] = w["precip_mm"].rolling(3, min_periods=1).sum()
    out["new_snow_3h_cm"] = w["new_snow_3h_cm"]
    out["snow_depth_cm"] = w["snow_depth_cm"]
    out["precip_type"] = w["precip_type"].fillna("none")
    for k in ["snow", "rain", "cold"]:
        for suf in ["", "_upcoming", "_hours"]:
            out[f"warn_{k}{suf}"] = w[f"warn_{k}{suf}"]
    out["weather_class"] = np.select([w["impact"].notna(), w["event_id"].notna()], ["악천후", "약한 비·눈"], "맑음")
    return out.reset_index()


def water_inputs() -> pd.DataFrame:
    wl = pd.read_csv(OOS / "waterlevel_hourly_oos.csv", parse_dates=["datetime"])
    wl = wl[wl["obsnm"].isin({s for v in RIVERSIDE_STATIONS.values() for s in v})]
    return wl[["datetime", "obsnm", "wl_rise_3h", "over_attwl", "over_wrnwl"]].rename(
        columns={"over_attwl": "wl_over_attention", "over_wrnwl": "wl_over_warning"}).drop_duplicates(["datetime", "obsnm"])


def build_features(rh: pd.DataFrame, prior: pd.DataFrame, cong: pd.DataFrame, w: pd.DataFrame,
                   static: pd.DataFrame, targets: pd.DatetimeIndex) -> pd.DataFrame:
    r = rh.merge(prior, on=["road_id", "direction", "date", "hour"], how="inner")
    r["ratio"] = r["tt"] / r["prior_tt_s"]
    r = r.merge(static[["road_id", "direction", "function_type"]], on=["road_id", "direction"], how="left")
    ratio = r.set_index(["road_id", "direction", "date", "hour"])["ratio"]
    city = r.groupby(["date", "hour"])["ratio"].median().rename("city_ratio_t0")
    typ = r.groupby(["function_type", "date", "hour"])["ratio"].median().rename("type_ratio_t0")
    wx = weather_inputs(w)
    tgt = r[r["hour"].isin(TARGET_HOURS) & r["date"].isin(targets)].rename(columns={"hour": "target_hour", "ratio": "y_ratio"})
    out = []
    for h in HORIZONS:
        f = tgt.assign(horizon=h, t_hour=tgt["target_hour"] - h)
        for lag in [0, 1, 2]:
            idx = pd.MultiIndex.from_arrays([f["road_id"], f["direction"], f["date"], f["t_hour"] - lag])
            f[f"ratio_t{lag}"] = ratio.reindex(idx).to_numpy()
            f[f"ratio_t{lag}_missing"] = f[f"ratio_t{lag}"].isna()
        f = f.merge(city, left_on=["date", "t_hour"], right_index=True, how="left")
        f = f.merge(typ, left_on=["function_type", "date", "t_hour"], right_index=True, how="left")
        f["t_datetime"] = f["date"] + pd.to_timedelta(f["t_hour"], unit="h")
        f["target_datetime"] = f["date"] + pd.to_timedelta(f["target_hour"], unit="h")
        f = f.merge(wx.drop(columns="weather_class"), left_on="t_datetime", right_on="datetime", how="left").drop(columns="datetime")
        f = f.merge(wx[["datetime", "weather_class"]], left_on="target_datetime", right_on="datetime", how="left").drop(columns="datetime")
        out.append(f)
    f = pd.concat(out, ignore_index=True)
    f = f.merge(static.drop(columns=["function_type"]), on=["road_id", "direction"], how="left")
    water = water_inputs()
    for i, prefix in [(0, "wl_"), (1, "wl2_")]:
        station = f["road_name"].map(lambda n: (RIVERSIDE_STATIONS.get(n, []) + [None, None])[i])
        wt = water.rename(columns={c: prefix + c[3:] for c in water.columns if c.startswith("wl_")})
        f = f.assign(station=station).merge(wt, left_on=["t_datetime", "station"], right_on=["datetime", "obsnm"],
                                            how="left").drop(columns=["datetime", "obsnm", "station"])
    f["weekday"] = f["date"].dt.weekday
    f["month"] = f["date"].dt.month
    f["season_kind"] = "summer"
    md = f["date"].dt.strftime("%m-%d")
    f["is_vacation_peak"] = (md >= VACATION_PEAK[0]) & (md <= VACATION_PEAK[1])
    c = cong.rename(columns={"hour": "target_hour"})[["road_id", "direction", "date", "target_hour", "is_congested",
                                                       "congestion_length_ratio"]]
    f = f.merge(c, on=["road_id", "direction", "date", "target_hour"], how="left")
    f["model_set"] = "oos"
    return f


def add_forecast(f: pd.DataFrame) -> pd.DataFrame:
    """alert_model.add_forecast 와 같은 규칙 (발표 + 1시간 <= t 인 가장 최근 발표), 예보 표만 oos 로."""
    fc = pd.read_csv(OOS / "fcst_seoul_oos.csv", parse_dates=["base", "fcst"])
    keys = f[["date", "target_hour", "horizon"]].drop_duplicates().copy()
    keys["fcst"] = keys["date"] + pd.to_timedelta(keys["target_hour"].astype(int), unit="h")
    keys["cutoff"] = keys["fcst"] - pd.to_timedelta(keys["horizon"].astype(int) + 1, unit="h")
    m = pd.merge_asof(keys.sort_values("cutoff"), fc.sort_values("base")[
        ["fcst", "base", "lead_h", "pcp_mean", "pcp_max", "sno_max", "tmp_min", "pty_rain_regions", "pty_snow_regions"]],
        left_on="cutoff", right_on="base", by="fcst", direction="backward")
    if (m["base"] > m["cutoff"]).any():
        raise RuntimeError("t 시점 뒤에 나온 예보가 들어갔습니다.")
    m = m.rename(columns={"pcp_mean": "fc_pcp_mean", "pcp_max": "fc_pcp_max", "sno_max": "fc_sno_max",
                          "tmp_min": "fc_tmp_min", "pty_rain_regions": "fc_rain_regions",
                          "pty_snow_regions": "fc_snow_regions", "lead_h": "fc_lead_h"})
    vals = ["fc_pcp_mean", "fc_pcp_max", "fc_sno_max", "fc_tmp_min"]
    m[vals] = m[vals].mask(m[vals] <= -90)
    m["fc_missing"] = (m["base"].isna() | m["fc_pcp_max"].isna()).astype(int)
    return f.merge(m.drop(columns=["fcst", "cutoff"]).rename(columns={"base": "fc_base"}),
                   on=["date", "target_hour", "horizon"], how="left")


# ── 3. 경보 모델 (alert_model 과 같은 설정) ───────────────────────
def fit_alert() -> tuple[dict, dict, pd.DataFrame]:
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    d = AM.prepare(AM.load_data())
    models, thr, check = {}, {}, []
    for h in HORIZONS:
        tr = d[(d["model_set"] == "train") & (d["horizon"] == h)]
        dv = d[(d["model_set"] == "dev") & (d["horizon"] == h)]
        winter, summer = AM.dev_season_masks(dv)
        pre = ColumnTransformer([("num", StandardScaler(), AM.NUMERIC),
                                 ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), AM.CATEGORICAL)])
        m = make_pipeline(pre, LogisticRegression(class_weight="balanced", max_iter=3000, C=1.0))
        m.fit(tr[AM.NUMERIC + AM.CATEGORICAL], tr["y"])
        s = m.predict_proba(dv[AM.NUMERIC + AM.CATEGORICAL])[:, 1]
        y = dv["y"].to_numpy()
        t80, _, _ = AM.threshold_rule(y[winter], s[winter])
        base_w = ((dv["warn_snow"] > 0) | (dv["warn_rain"] > 0)).to_numpy()[winter]
        budget = int(base_w.sum())
        t_budget = float(np.sort(s[winter])[::-1][max(budget, 1) - 1])
        models[h], thr[h] = m, {"재현율 80%": t80, "특보와 같은 경보량": t_budget}
        n_days = dv.loc[summer, "date"].nunique()
        for rule, t in thr[h].items():
            r = AM.evaluate("로지스틱 회귀", h, dv.loc[summer], s[summer], t, n_days)
            check.append({"horizon": h, "rule": rule, "threshold": t, "dev_summer_recall": r["recall"],
                          "dev_summer_precision": r["precision"]})
    return models, thr, pd.DataFrame(check)


def prepare_oos(f: pd.DataFrame, train_temp_median: float) -> pd.DataFrame:
    x = f.copy()
    for c in ["wl_over_attention", "wl_over_warning", "wl2_over_attention", "wl2_over_warning"]:
        x[c] = x[c].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})
    for c in ["ratio_t0", "ratio_t1", "ratio_t2", "city_ratio_t0", "type_ratio_t0"]:
        x[c] = x[c].fillna(1.0)
    for c in AM.NUMERIC:
        x[c] = pd.to_numeric(x[c].astype(float) if x[c].dtype == bool else x[c], errors="coerce")
    x["temp_c"] = x["temp_c"].fillna(train_temp_median)
    x[AM.NUMERIC] = x[AM.NUMERIC].fillna(0.0)
    for c in AM.CATEGORICAL:
        x[c] = x[c].astype(str).replace({"nan": "없음", "<NA>": "없음"})
    return x


# ── 4. 요약 ────────────────────────────────────────────────────
def lead_table(a: pd.DataFrame, col: str) -> pd.DataFrame:
    """정체 시작(같은 날 같은 출퇴근 묶음에서 처음 막힌 시각)을 3시간 전 / 1시간 전에 잡았나 (alert_model.lead_time 과 같은 정의)."""
    base = a[a["horizon"] == 1][["date", "target_hour", "road_id", "direction", "is_congested"]].copy()
    base["block"] = np.where(base["target_hour"] < 12, "출근", "퇴근")
    base = base.sort_values(["road_id", "direction", "date", "target_hour"])
    prev = base.groupby(["road_id", "direction", "date", "block"])["is_congested"].shift(1).fillna(0)
    starts = base[(base["is_congested"] == 1) & (prev == 0)][["date", "target_hour", "block", "road_id", "direction"]]
    for h in HORIZONS:
        k = a[a["horizon"] == h][["date", "target_hour", "road_id", "direction", col]].rename(columns={col: f"alert_h{h}"})
        starts = starts.merge(k, on=["date", "target_hour", "road_id", "direction"], how="left")
    starts["lead"] = np.where(starts["alert_h3"].fillna(False), "3시간 전",
                              np.where(starts["alert_h1"].fillna(False), "1시간 전", "놓침"))
    return starts


def main() -> None:
    import holidays
    t_start = datetime.now(KST)
    w = load_weather()
    links = load_links()
    d = link_hourly(links, w)
    rh = road_hourly(d)
    hol = holidays.KR(years=[2022])
    targets = pd.DatetimeIndex([x for x in pd.date_range("2022-08-01", "2022-08-31")
                                if x.dayofweek < 5 and x.date() not in hol])
    prior = rolling_prior(rh, targets)
    cong = congestion(d)
    ft = pd.read_parquet(ROOT / "data" / "shared" / "train_dev" / "features_train_dev.parquet",
                         columns=["road_id", "road_name", "direction", "function_type", "n_links", "total_distance_m",
                                  "lanes", "urban_share", "is_riverside", "temp_c", "model_set"])
    train_temp = float(ft.loc[ft["model_set"] == "train", "temp_c"].median())
    static = ft.drop(columns=["temp_c", "model_set"]).drop_duplicates(["road_id", "direction"])
    for c in ["road_id", "road_name", "direction", "function_type"]:
        static[c] = static[c].astype(str)
    f = add_forecast(build_features(rh, prior, cong, w, static, targets))
    # 정답이 빈 행(링크 속도가 빠진 시각: 경부고속도로 · 국회대로 지하차도는 7/1부터, 동부간선도로 · 강남순환로 등은 통제 시간)은
    # 평가에서 빼되, 통제된 도로에 미리 경보가 났는지는 따로 본다 (oos_closed_roads_20220808.csv)
    f = f[f["tt"].notna() | f["ratio_t0"].notna()].copy()

    models, thr, check = fit_alert()
    x = prepare_oos(f, train_temp)
    f["score"] = np.nan
    for h in HORIZONS:
        m = x["horizon"] == h
        f.loc[m, "score"] = models[h].predict_proba(x.loc[m, AM.NUMERIC + AM.CATEGORICAL])[:, 1]
    f["thr80"] = f["horizon"].map({h: thr[h]["재현율 80%"] for h in HORIZONS})
    f["thr_budget"] = f["horizon"].map({h: thr[h]["특보와 같은 경보량"] for h in HORIZONS})
    f["alert_80"] = f["score"] >= f["thr80"]
    f["alert_budget"] = f["score"] >= f["thr_budget"]
    f["alert_warn"] = (f["warn_rain"].fillna(0) > 0) | (f["warn_snow"].fillna(0) > 0)
    closed = f[f["is_congested"].isna() & f["date"].isin(pd.to_datetime(CASE_DAYS))
               & ~f["road_id"].isin(["R003", "R004"])]
    f = f[f["is_congested"].notna()].copy()
    f["y"] = f["is_congested"].astype(int)

    # 목표 시각별 요약 (사례 이틀)
    case = f[f["date"].isin(pd.to_datetime(CASE_DAYS))]
    rows = []
    for (dt, th, h), g in case.groupby(["date", "target_hour", "horizon"]):
        r = {"date": dt.strftime("%Y-%m-%d"), "target_hour": th, "horizon": h, "roads": len(g),
             "congested": int(g["y"].sum()), "mean_ratio": float(g["y_ratio"].mean()),
             "precip_t": float(g["precip_1h"].iloc[0]), "warn_rain_t": int(g["warn_rain"].iloc[0]),
             "fc_pcp_max": float(g["fc_pcp_max"].iloc[0]) if pd.notna(g["fc_pcp_max"].iloc[0]) else np.nan,
             "mean_score": float(g["score"].mean())}
        for col in ["alert_80", "alert_budget", "alert_warn"]:
            a, y = g[col].to_numpy(), g["y"].to_numpy() == 1
            r[f"{col}_n"] = int(a.sum())
            r[f"{col}_recall"] = float((a & y).sum() / max(y.sum(), 1))
            r[f"{col}_precision"] = float((a & y).sum() / max(a.sum(), 1))
        rows.append(r)
    summary = pd.DataFrame(rows)

    lead = {col: lead_table(case, col) for col in ["alert_80", "alert_budget", "alert_warn"]}
    lead_rows = []
    for col, st in lead.items():
        for scope, m in [("전체", np.ones(len(st), bool))] + [(f"{dd} {b}", ((st["date"] == dd) & (st["block"] == b)).to_numpy())
                                                            for dd in CASE_DAYS for b in ["출근", "퇴근"]]:
            vc = st.loc[m, "lead"].value_counts()
            lead_rows.append({"alert": col, "scope": scope, "starts": int(m.sum()),
                              **{k: int(vc.get(k, 0)) for k in ["3시간 전", "1시간 전", "놓침"]}})
    lead_df = pd.DataFrame(lead_rows)

    # 같은 달 다른 평일 (맑은 목표 시각): 헛경보가 얼마나 나오나
    other = f[~f["date"].isin(pd.to_datetime(CASE_DAYS))]
    clear_rows = []
    for (wc, h), g in other.groupby(["weather_class", "horizon"]):
        y = g["y"].to_numpy() == 1
        for col in ["alert_80", "alert_budget", "alert_warn"]:
            a = g[col].to_numpy()
            clear_rows.append({"weather_class": wc, "horizon": h, "alert": col, "cells": len(g),
                               "target_hours": g[["date", "target_hour"]].drop_duplicates().shape[0],
                               "alerts_per_target_hour": a.sum() / max(g[["date", "target_hour"]].drop_duplicates().shape[0], 1),
                               "recall": float((a & y).sum() / max(y.sum(), 1)),
                               "precision": float((a & y).sum() / max(a.sum(), 1)), "positives": int(y.sum())})
    clear_df = pd.DataFrame(clear_rows)

    # 악천후 모드 발동 (trigger_rule 규칙, 목표 시각 단위)
    trig = []
    for dd in CASE_DAYS:
        for th in TARGET_HOURS:
            tdt = pd.Timestamp(dd) + pd.Timedelta(hours=th)
            for h in HORIZONS:
                g = f[(f["date"] == dd) & (f["target_hour"] == th) & (f["horizon"] == h)].iloc[0]
                p, with_obs = TRIGGER[h]
                obs = float(w["precip_mm"].get(tdt - pd.Timedelta(hours=h), 0) or 0)
                fc_on = (g["fc_pcp_max"] if pd.notna(g["fc_pcp_max"]) else 0) >= p or (g["fc_sno_max"] or 0) > 0
                on = fc_on or (with_obs and obs > 0)
                trig.append({"date": dd, "target_hour": th, "horizon": h, "t": (tdt - pd.Timedelta(hours=h)).strftime("%H:%M"),
                             "forecast_base": g["fc_base"], "fc_pcp_max": g["fc_pcp_max"], "obs_precip_t": obs,
                             "mode_on": bool(on), "on_by": "예보" if fc_on else ("관측" if on else ""),
                             "falling_at_target": bool(pd.notna(w.loc[tdt, "impact"]) and w.loc[tdt, "precip_mm"] > 0)})
    trig_df = pd.DataFrame(trig)

    # 24시간 서울 정체 비율 (그림용)
    span = (cong["date"] >= "2022-08-08") & (cong["date"] <= "2022-08-09")
    city = (cong[span].assign(datetime=lambda z: z["date"] + pd.to_timedelta(z["hour"], unit="h"))
            .groupby("datetime").agg(congested_share=("is_congested", "mean"), roads=("is_congested", "count")).reset_index())
    # 같은 요일 · 시간 평소 (8월 맑은 평일): 비교선
    norm = cong[~span].assign(wd=lambda z: z["date"].dt.dayofweek).merge(
        w[["impact", "event_id"]].reset_index().assign(date=lambda z: z["datetime"].dt.normalize(), hour=lambda z: z["datetime"].dt.hour),
        on=["date", "hour"], how="left")
    norm = norm[norm["impact"].isna() & norm["event_id"].isna()].groupby("hour")["is_congested"].mean().rename("usual_share")
    city["hour"] = city["datetime"].dt.hour
    city = city.merge(norm, on="hour", how="left")
    city = city.merge(w[["precip_mm", "warn_rain", "warn_rain_upcoming"]], left_on="datetime", right_index=True, how="left")

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    keep = ["date", "target_hour", "horizon", "road_id", "road_name", "direction", "function_type", "y_ratio", "is_congested",
            "congestion_length_ratio", "ratio_t0", "precip_1h", "precip_3h", "warn_rain", "fc_pcp_max", "score",
            "alert_80", "alert_budget", "alert_warn"]
    case[keep].sort_values(["date", "target_hour", "horizon", "road_id", "direction"]).to_csv(
        TABLE_DIR / "oos_alerts_20220808.csv", index=False, encoding="utf-8-sig")
    closed[["date", "target_hour", "horizon", "road_id", "road_name", "direction", "ratio_t0", "score", "alert_80",
            "alert_budget", "alert_warn"]].sort_values(["road_id", "direction", "date", "target_hour", "horizon"]).to_csv(
        TABLE_DIR / "oos_closed_roads_20220808.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(TABLE_DIR / "oos_summary_20220808.csv", index=False, encoding="utf-8-sig")
    lead_df.to_csv(TABLE_DIR / "oos_lead_time_20220808.csv", index=False, encoding="utf-8-sig")
    trig_df.to_csv(TABLE_DIR / "oos_trigger_20220808.csv", index=False, encoding="utf-8-sig")
    city.to_csv(TABLE_DIR / "oos_city_hourly_20220808.csv", index=False, encoding="utf-8-sig")
    clear_df.to_csv(TABLE_DIR / "oos_august_clear_check.csv", index=False, encoding="utf-8-sig")
    check.to_csv(TABLE_DIR / "oos_threshold_check.csv", index=False, encoding="utf-8-sig")

    try:
        from src.analysis.oos_case_figure import draw
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        draw(city, summary, trig_df, FIG_DIR / "oos_timeline_20220808_v1.png")
    except ImportError:
        pass

    log = {"run_at": t_start.isoformat(timespec="seconds"), "thresholds": thr, "trigger": TRIGGER,
           "target_days": len(targets), "rows": int(len(f)),
           "prior_replaced_share_case": float(f.loc[f["date"].isin(pd.to_datetime(CASE_DAYS)), "prior_replaced"].mean()),
           "congested_rows_case": int(case["y"].sum()),
           "note": "정체 정답의 링크 평소값은 2022-07-01 ~ 08-31 맑은 평일로 구함 (본 표는 시즌 전체)"}
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text(json.dumps(log, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(check.round(4).to_string(index=False))
    print(summary.round(3).to_string(index=False))
    print(lead_df.to_string(index=False))
    print(trig_df.to_string(index=False))
    print(clear_df.round(3).to_string(index=False))
    print(json.dumps(log, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    warnings.simplefilter("ignore", FutureWarning)
    main()
