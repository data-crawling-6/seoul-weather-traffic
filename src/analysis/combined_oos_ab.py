"""
범위 밖 사례 2022-08-08 강남 폭우에서 A 예측과 B 경보 비교 (통합 평가 보충, B 담당)

사례 분석 본문은 src/analysis/oos_case.py (같은 날 B 사례 스레드)에 있다. 그 분석은 A 예측을 다루지 않아서,
여기서는 같은 규칙으로 표를 다시 만들고 A 5단계 예측을 붙여 "A가 놓친 정체를 B가 잡았나"만 본다.

2022 여름은 연구 시즌(2023 여름 ~)보다 앞이라 Train · Dev · Test 어디에도 없다.
모델은 이미 정한 그대로 쓰고 이 사례를 보고 고치지 않는다.
  B 경보   alert_model.py 로지스틱 회귀 (Train 학습), 임계값은 combined_eval.py 와 같은 두 기준 (Dev 겨울에서 정함)
  A 예측   prediction.py 5단계 CatBoost (Train 학습, 가중치 1배) - 비교용
  특보     t 에 호우 · 대설 특보가 발효 중이면 경보

이 사례만을 위해 만드는 표 (팀 파이프라인과 같은 규칙, 범위만 2022-07 ~ 08)
  링크 통행시간   TOPIS 원본 data/raw/topis_speed/2022-07.csv · 2022-08.csv, 링크 목록은
                  outputs/tables/stable_links_20261122_v02.csv (팀 표와 같은 1,0xx개 링크, 거리 = 원본 거리, 없으면 기준 거리)
                  통행시간 = 거리 / 속도. 도로 통행시간 = 링크 합, 링크가 하나라도 빠지면 빈값 (C v04 규칙)
  입력용 평소값   prior_baseline.py 규칙: d-28 ~ d-1 맑은 평일(공휴일 제외) 같은 시각 도로 통행시간 중앙값.
                  표본 8개 미만이면 있는 표본으로 (지난 시즌 2021 여름 표가 없어 short_window)
  입력 변수       features.py 규칙 (최근 상태 · 관측 날씨 · 수위 · 특보, 도로 속성은 2025-12 링크 속성)
                  날씨 · 수위 · 특보 · 예보 · AWS = data/shared/oos/*_oos.csv (B oos_weather.py)
  정체 정답       link_baseline.py 규칙: 링크 평소값 = 같은 링크 · 요일 · 시각 맑은 평일 중앙값
                  (2022-07 ~ 08, 칸당 5개 미만이면 같은 링크 · 시각 평일 전체), 링크 비율 > 1.5 인 링크 길이가
                  도로의 30% 이상이면 정체. 큰 지연 = 실제 비율 >= 1.3 (combined_eval.py 와 같음)
  날짜            2022-08-08(월) ~ 08-12(금) 평일 출퇴근 (8 · 9 · 18 · 19 · 20시), 8/15 광복절 앞

실행
  python src/analysis/combined_oos_ab.py
결과 (표 outputs/tables/ljh/combined/oos_ab/, 그림 outputs/figures/ljh/combined/, 기록 logs/ljh/combined_eval/)
  oos_case_rows.csv        도로 · 방향 × 날짜 × 목표 시각 × h: 실제 · A 예측 · B 점수 · 경보
  oos_case_timeline.csv    목표 시각마다 정체 · 큰 지연 도로 수와 3시간 전 · 1시간 전 경보 수
  oos_case_summary.csv     날짜 묶음(8/8 퇴근, 8/9 출근 등)별 재현율 · 정밀도 · 첫 경보 시각
  oos_ab_20220808_v1.png, oos_ab.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis import alert_model as am  # noqa: E402
from src.analysis import combined_eval as ce  # noqa: E402
from src.analysis import prediction as p  # noqa: E402
from src.analysis import final_eval as fe  # noqa: E402
from src.features import features as ft  # noqa: E402
from src.io_utils import read_topis, HOUR_COLS  # noqa: E402

KST = timezone(timedelta(hours=9))
OOS = ROOT / "data" / "shared" / "oos"
LINKS = ROOT / "outputs" / "tables" / "stable_links_20261122_v02.csv"
MONTHS = ["2022-07", "2022-08"]
CASE_DATES = pd.date_range("2022-08-08", "2022-08-12", freq="B")
PRIOR_WINDOW, PRIOR_MIN_N, LINK_MIN_N = 28, 8, 5
TABLE_DIR = ROOT / "outputs" / "tables" / "ljh" / "combined" / "oos_ab"
FIG_DIR = ROOT / "outputs" / "figures" / "ljh" / "combined"
LOG_DIR = ROOT / "logs" / "ljh" / "combined_eval"
CFG_THR = {"link": 1.5, "road": 0.3}


def weather_oos() -> pd.DataFrame:
    w = pd.read_csv(OOS / "weather_hourly_oos.csv", parse_dates=["datetime", "date"])
    return w.drop_duplicates("datetime").sort_values("datetime")


def link_hourly(links: pd.DataFrame, w: pd.DataFrame) -> pd.DataFrame:
    """링크 × 시각 통행시간 (초). datetime = 구간 끝 시각 (~08시 → 08:00, ~24시 → 다음 날 00:00)."""
    parts = []
    for month in MONTHS:
        raw = read_topis(month)
        raw["link_id"] = raw["링크아이디"].astype(str).str.strip()
        raw = raw[raw["link_id"].isin(set(links["link_id"]))]
        long = raw.melt(id_vars=["link_id", "일자", "거리"], value_vars=HOUR_COLS, var_name="lab", value_name="speed")
        he = long["lab"].str.extract(r"(\d{2})")[0].astype(int)
        day = pd.to_datetime(long["일자"].astype(str), format="%Y%m%d")
        long["datetime"] = day + pd.to_timedelta(he, unit="h")
        long["distance_m"] = pd.to_numeric(long["거리"], errors="coerce")
        long["speed"] = pd.to_numeric(long["speed"], errors="coerce")
        parts.append(long[["link_id", "datetime", "distance_m", "speed"]])
    d = pd.concat(parts, ignore_index=True).drop_duplicates(["link_id", "datetime"])
    # 격자: 모든 링크 × 모든 시각 (원본에 없는 칸도 빈값으로)
    times = pd.date_range("2022-07-01 01:00", "2022-09-01 00:00", freq="h")
    grid = pd.MultiIndex.from_product([links["link_id"], times], names=["link_id", "datetime"]).to_frame(index=False)
    g = grid.merge(d, on=["link_id", "datetime"], how="left").merge(
        links[["link_id", "road_id", "direction", "function_type", "reference_distance_m"]], on="link_id", how="left")
    g["distance_m"] = g["distance_m"].fillna(g["reference_distance_m"])
    ok = g["speed"] > 0
    g["tt"] = np.where(ok, g["distance_m"] / (g["speed"] * 1000 / 3600), np.nan)
    g["date"] = g["datetime"].dt.normalize()
    g["hour"] = g["datetime"].dt.hour
    kr = holidays.KR(years=[2022])
    g["ok_day"] = (g["date"].dt.weekday < 5) & ~g["date"].dt.date.isin(kr)
    lab = w.set_index("datetime")
    g["clear"] = (g["datetime"].map(lab["event_id"]).isna() & g["datetime"].map(lab["impact"]).isna()).to_numpy()
    return g


def road_hourly(g: pd.DataFrame) -> pd.DataFrame:
    n = g.groupby(["road_id", "direction"])["link_id"].nunique().rename("n_link")
    r = (g.groupby(["road_id", "direction", "function_type", "date", "hour"], observed=True)
         .agg(tt=("tt", "sum"), n_obs=("tt", "count"), ok_day=("ok_day", "first"), clear=("clear", "first"))
         .reset_index().join(n, on=["road_id", "direction"]))
    r.loc[r["n_obs"] < r["n_link"], "tt"] = np.nan
    return r.drop(columns=["n_obs", "n_link"])


def road_prior(r: pd.DataFrame, dates) -> pd.DataFrame:
    """prior_baseline.py 규칙: d-28 ~ d-1 맑은 평일 같은 시각 중앙값 (표본 < 8 이면 있는 표본으로)."""
    samp = r[r["ok_day"] & r["clear"] & r["tt"].notna()]
    out = []
    for d in dates:
        s = samp[(samp["date"] >= d - pd.Timedelta(days=PRIOR_WINDOW)) & (samp["date"] < d)]
        q = s.groupby(["road_id", "direction", "hour"])["tt"].agg(["median", "count"]).reset_index()
        out.append(q.assign(date=d))
    q = pd.concat(out, ignore_index=True).rename(columns={"median": "prior_tt_s", "count": "prior_n"})
    q["prior_replaced"] = q["prior_n"] < PRIOR_MIN_N
    return q


def congestion(g: pd.DataFrame, dates) -> pd.DataFrame:
    """link_baseline.py 규칙의 정체 정답 (2022-07 ~ 08 맑은 평일로 링크 평소값)."""
    base = g[g["ok_day"] & g["hour"].isin(ft.TARGET_HOURS) & g["tt"].notna()].copy()
    base["weekday"] = base["date"].dt.weekday
    clear = base[base["clear"]]
    by_wd = clear.groupby(["link_id", "weekday", "hour"])["tt"].agg(["median", "count"]).reset_index()
    by_h = base.groupby(["link_id", "hour"])["tt"].median().rename("all_med").reset_index()
    x = g[g["date"].isin(dates) & g["hour"].isin(ft.TARGET_HOURS)].copy()
    x["weekday"] = x["date"].dt.weekday
    x = x.merge(by_wd, on=["link_id", "weekday", "hour"], how="left").merge(by_h, on=["link_id", "hour"], how="left")
    x["link_base"] = np.where(x["count"].fillna(0) >= LINK_MIN_N, x["median"], x["all_med"])
    x["jam_m"] = np.where(x["tt"] / x["link_base"] > CFG_THR["link"], x["distance_m"], 0.0)
    x["miss"] = x["tt"].isna()
    c = x.groupby(["road_id", "direction", "date", "hour"]).agg(
        jam_m=("jam_m", "sum"), dist=("distance_m", "sum"), miss=("miss", "any"),
        miss_m=("distance_m", lambda v: v[x.loc[v.index, "miss"]].sum())).reset_index()
    c["jam_share"] = c["jam_m"] / c["dist"]
    c["miss_share"] = c["miss_m"] / c["dist"]
    c["is_congested"] = np.where(c["miss"], np.nan, (c["jam_share"] >= CFG_THR["road"]).astype(float))
    return c.rename(columns={"hour": "target_hour"})[["road_id", "direction", "date", "target_hour",
                                                       "jam_share", "miss_share", "is_congested"]]


def features_oos(r: pd.DataFrame, prior: pd.DataFrame, links: pd.DataFrame, w: pd.DataFrame) -> pd.DataFrame:
    """features.py 와 같은 열을 만든다 (make_rows 그대로)."""
    rh = r[r["date"].isin(CASE_DATES)].merge(prior, on=["road_id", "direction", "date", "hour"], how="left")
    rh["ratio"] = rh["tt"] / rh["prior_tt_s"]
    # make_rows 의 날씨 표 (weather_table 과 같은 계산)
    ww = w.set_index("datetime").asfreq("h")
    wt = pd.DataFrame(index=ww.index)
    wt["temp_c"] = ww["temp_c"]
    wt["temp_drop_3h"] = ww["temp_c"].shift(3) - ww["temp_c"]
    wt["precip_1h"] = ww["precip_mm"]
    wt["precip_3h"] = ww["precip_mm"].rolling(3, min_periods=1).sum()
    wt["new_snow_3h_cm"] = ww["new_snow_3h_cm"]
    wt["snow_depth_cm"] = ww["snow_depth_cm"]
    wt["precip_type"] = ww["precip_type"].fillna("none")
    for k in ["snow", "rain", "cold"]:
        for suf in ["", "_upcoming", "_hours"]:
            wt[f"warn_{k}{suf}"] = ww[f"warn_{k}{suf}"]
    wt["weather_class"] = np.select([ww["impact"].notna(), ww["event_id"].notna()], ["악천후", "약한 비·눈"], "맑음")
    label = ww["impact"].fillna(ww["event_intensity"]).fillna("")
    wt["weather_kind"] = np.where(label.str.contains("눈"), "눈", np.where(label != "", "비", ""))
    f = ft.make_rows(rh[["road_id", "direction", "function_type", "date", "hour", "tt", "prior_tt_s",
                         "prior_replaced", "ratio"]], wt.reset_index())
    static = ft.road_static(links.rename(columns={"reference_distance_m": "distance_m"})[
        ["road_id", "direction", "link_id", "distance_m"]])
    f = f.merge(static.drop(columns=["function_type"]), on=["road_id", "direction"], how="left")
    water = pd.read_csv(OOS / "waterlevel_hourly_oos.csv", parse_dates=["datetime"])
    water = water[water["obsnm"].isin({s for v in ft.RIVERSIDE_STATIONS.values() for s in v})]
    water = water[["datetime", "obsnm", "wl_rise_3h", "over_attwl", "over_wrnwl"]].rename(
        columns={"over_attwl": "wl_over_attention", "over_wrnwl": "wl_over_warning"}).drop_duplicates(["datetime", "obsnm"])
    for i, prefix in [(0, "wl_"), (1, "wl2_")]:
        st = f["road_name"].map(lambda rn: ft.RIVERSIDE_STATIONS.get(rn, [])).map(lambda s: s[i] if len(s) > i else None)
        wv = water.rename(columns={c: prefix + c[3:] for c in water.columns if c.startswith("wl_")})
        f = f.assign(station=st).merge(wv, left_on=["t_datetime", "station"], right_on=["datetime", "obsnm"],
                                       how="left").drop(columns=["datetime", "obsnm", "station"])
    f["weekday"] = f["date"].dt.weekday.astype("int8")
    f["month"] = f["date"].dt.month.astype("int8")
    f["season"], f["season_kind"], f["split"], f["model_set"] = "2022_summer", "summer", "oos", "oos"
    md = f["date"].dt.strftime("%m-%d")
    f["is_vacation_peak"] = (md >= ft.VACATION_PEAK[0]) & (md <= ft.VACATION_PEAK[1])
    for c in ["road_id", "direction", "function_type", "weather_class", "weather_kind"]:
        f[c] = f[c].astype(str)
    return f


def predict_a(f: pd.DataFrame) -> np.ndarray:
    """A 5단계 CatBoost (Train 학습, 가중치 1배)로 범위 밖 행을 예측."""
    allf = fe.load_all(include_test=False)
    fit, _ = fe.split(allf, open_test=False)
    cols = p.STAGE_COLS["5_CatBoost_예보"]
    m = p.fit_catboost(fit, p.CATBOOST_PARAMS, cols)
    t_dt = f["date"] + pd.to_timedelta(f["t_hour"], unit="h")
    tg = f["date"] + pd.to_timedelta(f["target_hour"], unit="h")
    x = p.add_forecast_aws(f, t_dt, tg, pd.read_csv(OOS / "fcst_seoul_oos.csv"), pd.read_csv(OOS / "aws_seoul_oos.csv"))
    return m.predict(p.catboost_frame(x, cols)), x


def b_alerts(f: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    d = am.prepare(am.load_data())
    models, thr = ce.fit_alert(d)
    x = f.copy()
    for c in am.FCST:     # B 운영 모델(로지스틱 회귀)은 예보를 쓰지 않는다. prepare 가 겹침 열을 만들 수 있게만 채운다
        x[c] = np.nan
    x["y"] = 0
    x["model_set"] = "train"   # prepare 의 기온 빈값 채우기용 (이 사례는 기온 빈값 없음)
    x = am.prepare(x)
    out = []
    for h in [1, 3]:
        xh = x[x["horizon"] == h]
        out.append(ce.alert_flags(models[h], thr[h], xh))
    return pd.concat(out).loc[f.index], thr


def first_alert(rows: pd.DataFrame, col: str) -> str:
    a = rows[rows[col]]
    if a.empty:
        return "없음"
    t = (a["date"] + pd.to_timedelta(a["t_hour"], unit="h")).min()
    return t.strftime("%m-%d %H시")


def figure(tl: pd.DataFrame, w: pd.DataFrame, aws: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for name in ["Malgun Gothic", "NanumGothic", "AppleGothic", "Noto Sans CJK KR", "WenQuanYi Zen Hei"]:
        if any(name == f_.name for f_ in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), gridspec_kw={"height_ratios": [1, 1.5]})

    # 위: 비 (연속 시간)
    ax = axes[0]
    t0, t1 = pd.Timestamp("2022-08-08 04:00"), pd.Timestamp("2022-08-10 00:00")
    ww = w[(w["datetime"] > t0) & (w["datetime"] <= t1)]
    ax.bar(ww["datetime"] - pd.Timedelta(minutes=30), ww["precip_mm"], width=0.035, color="#4C78A8",
           label="서울(종로) ASOS 시간 강수")
    aw = aws[(aws["datetime"] > t0) & (aws["datetime"] <= t1)]
    ax.plot(aw["datetime"] - pd.Timedelta(minutes=30), aw["rn_hr1_max"], color="#E45756", lw=1.6,
            label="서울 AWS 중 가장 많은 곳 (강남 등)")
    for d in [pd.Timestamp("2022-08-08"), pd.Timestamp("2022-08-09")]:
        for hs, he in [(7, 9), (17, 20)]:
            ax.axvspan(d + pd.Timedelta(hours=hs), d + pd.Timedelta(hours=he), color="#EEE", zorder=0)
    ax.axvline(pd.Timestamp("2022-08-08 06:00"), color="#888", ls="--", lw=1)
    ax.text(pd.Timestamp("2022-08-08 06:10"), 118, "호우특보 발표 06시\n(8/8 08시 ~ 8/10 03시 발효)", fontsize=8.5, color="#555")
    ax.set_xlim(t0, t1)
    ax.set_ylabel("mm / 시간")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m-%d %H시"))
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    ax.set_title("2022-08-08 ~ 09 서울 폭우 · 학습에 쓰지 않은 범위 밖 사례 (회색 = 출퇴근 평가 시각)", fontsize=11)

    # 아래: 출퇴근 목표 시각마다 (180개 도로 · 방향)
    ax = axes[1]
    t = tl[pd.to_datetime(tl["date"]).isin([pd.Timestamp("2022-08-08"), pd.Timestamp("2022-08-09")])].reset_index(drop=True)
    x = np.arange(len(t))
    wd = 0.17
    ax.bar(x - 2 * wd, t["congested"], wd, color="#222", label="실제 정체")
    ax.bar(x - 2 * wd, t["closed"], wd, bottom=t["congested"], color="#BBB", hatch="//", edgecolor="#888",
           label="속도 없음 50%+ (통제 의심, 정답 빈값)")
    ax.bar(x - wd, t["B_caught_congested_h3"], wd, color="#E8590C", label="B 3시간 전 경보: 정체 맞힘")
    ax.bar(x - wd, t["B_h3"] - t["B_caught_congested_h3"], wd, bottom=t["B_caught_congested_h3"], color="#FFC9A3",
           label="B 3시간 전 경보: 나머지")
    ax.bar(x, t["B_caught_congested_h1"], wd, color="#F59F00", label="B 1시간 전 경보: 정체 맞힘")
    ax.bar(x, t["B_h1"] - t["B_caught_congested_h1"], wd, bottom=t["B_caught_congested_h1"], color="#FFE8A3",
           label="B 1시간 전 경보: 나머지")
    ax.bar(x + wd, t["A_h3"], wd, color="#4C78A8", label="A 3시간 전 예측 1.3배+")
    ax.bar(x + 2 * wd, t["A_h1"], wd, color="#9ECAE9", label="A 1시간 전 예측 1.3배+")
    ax.set_xticks(x, [f"{pd.Timestamp(d):%m-%d}\n~{h:02d}시" for d, h in zip(t["date"], t["target_hour"])])
    ax.axvline(4.5, color="#CCC", lw=1)
    ax.set_ylabel("도로 · 방향 수 (180개 중)")
    ax.legend(fontsize=8, frameon=False, ncol=2, loc="upper left")
    ax.set_title("출퇴근 목표 시각별 실제 정체와 미리 울린 알림 · 특보는 이 시각 모두 180개 전부 발효 중 (8/8 08시 제외)", fontsize=10)
    for a_ in axes:
        a_.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, help="결과 폴더를 바꿀 때")
    args = ap.parse_args()
    t0 = time.time()
    table_dir = args.out or TABLE_DIR
    fig_dir = args.out or FIG_DIR
    links = pd.read_csv(LINKS, encoding="utf-8-sig", dtype={"link_id": str, "road_id": str, "direction": str})
    w = weather_oos()
    g = link_hourly(links, w)
    info = {"links": int(links["link_id"].nunique()),
            "link_missing_share_case": float(g.loc[g["date"].isin(CASE_DATES) & g["hour"].isin(ft.TARGET_HOURS), "tt"].isna().mean())}
    r = road_hourly(g)
    prior = road_prior(r, CASE_DATES)
    f = features_oos(r, prior, links, w)
    f = f.merge(congestion(g, CASE_DATES), on=["road_id", "direction", "date", "target_hour"], how="left")
    f = f.reset_index(drop=True)

    pred, xa = predict_a(f)
    f["pred_ratio"] = pred
    b, thr = b_alerts(f)
    f = f.join(b)
    f["big"] = f["y_ratio"] >= ce.BIG
    f["a_flag"] = f["pred_ratio"] >= ce.BIG
    rule = ce.RULES[0]
    f["b_alert"] = f[f"b_alert_{rule}"]
    f["prior_min"] = f["prior_target_s"] / 60
    f["actual_delay_min"] = (f["y_ratio"] - 1) * f["prior_min"]
    f["pred_delay_min"] = (f["pred_ratio"] - 1) * f["prior_min"]

    keep = ["date", "target_hour", "horizon", "t_hour", "road_id", "road_name", "direction", "function_type",
            "weather_class", "precip_1h", "precip_3h", "warn_rain", "ratio_t0", "prior_tt_s" if "prior_tt_s" in f else "prior_target_s",
            "prior_replaced_target", "y_ratio", "pred_ratio", "actual_delay_min", "pred_delay_min",
            "jam_share", "miss_share", "is_congested", "big", "a_flag", "b_score",
            *[f"b_alert_{x}" for x in ce.RULES], "warn_alert"]
    table_dir.mkdir(parents=True, exist_ok=True)
    f[keep].sort_values(["date", "target_hour", "horizon", "road_id", "direction"]).round(4).to_csv(
        table_dir / "oos_case_rows.csv", index=False, encoding="utf-8-sig")

    # 목표 시각별 타임라인
    rows = []
    for (d, hr), g_ in f.groupby(["date", "target_hour"]):
        h1, h3 = g_[g_["horizon"] == 1], g_[g_["horizon"] == 3]
        rows.append({"date": d.date(), "target_hour": hr, "target_dt": d + pd.Timedelta(hours=int(hr)),
                     "rows": len(h1), "label_missing": int(h1["is_congested"].isna().sum()),
                     "congested": int((h1["is_congested"] == 1).sum()), "big": int(h1["big"].sum()),
                     "closed": int((h1["miss_share"] >= 0.5).sum()),
                     "B_h3_closed": int((h3["b_alert"] & (h3["miss_share"] >= 0.5)).sum()),
                     "B_h3": int(h3["b_alert"].sum()), "B_h1": int(h1["b_alert"].sum()),
                     "A_h3": int(h3["a_flag"].sum()), "A_h1": int(h1["a_flag"].sum()),
                     "warn_h3": int(h3["warn_alert"].sum()), "warn_h1": int(h1["warn_alert"].sum()),
                     "B80_h3": int(h3[f"b_alert_{ce.RULES[1]}"].sum()),
                     "actual_mean_ratio": h1["y_ratio"].mean(), "A_mean_pred_h3": h3["pred_ratio"].mean(),
                     "B_caught_congested_h3": int((h3["b_alert"] & (h3["is_congested"] == 1)).sum()),
                     "B_caught_congested_h1": int((h1["b_alert"] & (h1["is_congested"] == 1)).sum())})
    tl = pd.DataFrame(rows)
    tl.round(4).to_csv(table_dir / "oos_case_timeline.csv", index=False, encoding="utf-8-sig")

    # 출퇴근 묶음별 요약
    f["block"] = np.where(f["target_hour"] < 12, "출근", "퇴근")
    sm = []
    for (d, blk), g_ in f.groupby(["date", "block"]):
        for h in [3, 1]:
            gh = g_[g_["horizon"] == h]
            pos = gh["is_congested"] == 1
            big = gh["big"]
            for name, col in [("특보", "warn_alert"), ("A 예측 1.3배+", "a_flag"), ("B 경보", "b_alert"),
                              ("A 또는 B", None), ("B 재현율 80% 기준", f"b_alert_{ce.RULES[1]}")]:
                fl = (gh["a_flag"] | gh["b_alert"]) if col is None else gh[col].astype(bool)
                sm.append({"date": d.date(), "block": blk, "horizon": h, "알림": name, "칸": len(gh),
                           "정체 칸": int(pos.sum()), "큰 지연 칸": int(big.sum()), "알림 칸": int(fl.sum()),
                           "정체 재현율": float((fl & pos).sum() / max(pos.sum(), 1)),
                           "큰 지연 재현율": float((fl & big).sum() / max(big.sum(), 1)),
                           "정밀도(정체)": float((fl & pos).sum() / max(fl.sum(), 1)),
                           "첫 알림 시각(t)": first_alert(gh.assign(_f=fl), "_f")})
    sm = pd.DataFrame(sm)
    sm.round(4).to_csv(table_dir / "oos_case_summary.csv", index=False, encoding="utf-8-sig")
    figure(tl, w, pd.read_csv(OOS / "aws_seoul_oos.csv", parse_dates=["datetime"]), fig_dir / "oos_ab_20220808_v1.png")

    info.update({"run_at": datetime.now(KST).isoformat(timespec="seconds"), "rows": len(f),
                 "prior_replaced_share": float(f["prior_replaced_target"].mean()),
                 "label_missing_share": float(f["is_congested"].isna().mean()),
                 "y_missing_share": float(f["y_ratio"].isna().mean()),
                 "fcst_rows": int(xa["fcst_pcp_max"].notna().sum()), "aws_rows": int(xa["aws_rn_hr1_max"].notna().sum()),
                 "thresholds": thr, "seconds": round(time.time() - t0, 1)})
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "oos_ab.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(tl.drop(columns=["target_dt"]).round(2).to_string(index=False))
    print(sm.round(3).to_string(index=False))
    print(json.dumps(info, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
