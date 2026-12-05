"""
B 빠진 확인 (B 담당, 12/5) - 분석 설계에 적어 두고 아직 답하지 않은 항목을 채운다

무엇을 보나
  1. Q1 강도 · 도로 유형별 비율을 학습(Train + Dev)과 Test 따로 (평일 출퇴근, 도로 · 방향 × 시간 비율)
     기존 노트북 표(comparison_q1_intensity.csv)는 학습만, Test 사본은 학습 + Test를 합친 값이라 Test만 따로 낸다.
  2. 사고 · 통제 의심 시간을 빼도 결론이 같나 (분석 설계 6.4 (2) ④)
     C의 Isolation Forest 맑은 시간 의심 후보(도로 × 날짜, 학습만)를 정답용 평소값 계산에서 빼고
     ① 평소값이 얼마나 바뀌나 ② 반복 취약 도로 목록 · Dev lift · Test lift가 바뀌나 본다.
     최소 비율은 원래 고른 값(비 1.10 · 눈 1.00) 그대로. 후보 파일에 방향 · 시간 짝이 없어,
     그 도로 · 날짜에 적힌 방향 × 시간을 모두 뺀다 (넓게 뺌).
  3. 어는비 (분석 설계 3.2): 기온 0.5도 이하 시간이 있던 비 사건(freezing_rain)과 나머지 비 사건의 평일 출퇴근 비율.
     어는비 사건 수를 먼저 센다 (사건이 없으면 비교하지 않고 그 사실만 남긴다)
  4. 가설 6.1 (3) '눈은 총량보다 강도 · 시간대 · 기온 하강폭과 더 강하게 연결된다'
     눈 사건마다 평일 출퇴근 영향 시간의 서울 평균 비율 중앙값과 총 신적설 · 최대 3시간 신적설 · 최대 3시간 기온 하강폭 ·
     의 스피어만 상관 (출퇴근에 내렸는지는 학습 사건이 모두 해당돼 뺐다). 사건 수가 적어 설명용으로만 쓴다 (판정 아님).

실행
  python src/analysis/b_gap_check.py
결과
  outputs/tables/ljh/gap_check/q1_intensity_learn_test.csv
  outputs/tables/ljh/gap_check/anomaly_baseline_change.csv · anomaly_vulnerable_compare.csv
  outputs/tables/ljh/gap_check/freezing_rain.csv
  outputs/tables/ljh/gap_check/snow_event_drivers.csv · snow_event_spearman.csv
  logs/ljh/b_gap_check/b_gap_check.json
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis import vulnerable_roads as V  # noqa: E402
from src.labels import road_baseline as RB  # noqa: E402

KST = timezone(timedelta(hours=9))
TABLE_DIR = ROOT / "outputs" / "tables" / "ljh" / "gap_check"
LOG_DIR = ROOT / "logs" / "ljh" / "b_gap_check"
H24 = ROOT / "data" / "derived" / "topis_weather"
SHARED = ROOT / "data" / "shared"
COMMUTE = [8, 9, 18, 19, 20]
ORDER = ["맑음", "약한 비·눈", "강한 비", "호우", "보통 눈", "많은 눈"]
CHOSEN_MIN_RATIO = {"rain": 1.10, "snow": 1.00}     # 원래 고른 값 (vulnerable_min_ratio_dev.csv)


def load_24h() -> pd.DataFrame:
    parts = []
    for name, sets in [("train_dev", "learn"), ("holdout", "test")]:
        h = pd.read_parquet(H24 / f"road_hourly_24h_{name}_v01.parquet")
        h["set"] = sets
        parts.append(h)
    h = pd.concat(parts, ignore_index=True)
    h["date"] = pd.to_datetime(h["date"])
    h["group"] = h["impact"].fillna(h["weather_group"])
    return h


# ---------- 1. Q1 학습 · Test 따로 ----------
def q1_learn_test(h: pd.DataFrame) -> pd.DataFrame:
    wd = h[h["daytype"].eq("평일") & h["hour"].isin(COMMUTE)]
    ev = np.where(h["impact"].notna(), h["impact_event_id"], h["event_id"])
    wd = wd.assign(ev=pd.Series(ev, index=h.index).loc[wd.index])
    t = (wd.groupby(["set", "group", "function_type"])["ratio"].agg(median="median", mean="mean", p90=lambda s: s.quantile(.9),
                                                                     rows="count").reset_index())
    n_ev = wd.groupby(["set", "group"])["ev"].nunique().rename("events").reset_index()
    t = t.merge(n_ev, on=["set", "group"])
    t["group"] = pd.Categorical(t["group"], ORDER, ordered=True)
    return t.sort_values(["set", "group", "function_type"]).reset_index(drop=True)


# ---------- 2. 사고 · 통제 의심 시간 빼기 ----------
def anomaly_keys() -> pd.DataFrame:
    f = sorted((ROOT / "outputs" / "tables" / "ysy").glob("ysy_clear_anomaly_news_match_*.csv"))[-1]
    a = pd.read_csv(f, encoding="utf-8-sig", dtype={"road_id": str})
    a = a.assign(hour=a["hours"].astype(str).str.split("|"), direction=a["directions"].str.split("|"))
    a = a.explode("hour").explode("direction")
    a["hour"] = a["hour"].astype(int)
    a["date"] = pd.to_datetime(a["date"])
    return a[["date", "road_id", "direction", "hour"]].drop_duplicates(), f.name


def vulnerable_with_baseline(base_train: pd.DataFrame, tmp: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """임시 폴더에 평소값만 바꾼 공유 표를 두고 vulnerable_roads 를 다시 돌린다."""
    for sub in ["train_dev", "holdout"]:
        (tmp / sub).mkdir(parents=True, exist_ok=True)
        for p in (SHARED / sub).glob("weather_*.csv"):
            shutil.copy(p, tmp / sub / p.name)
        shutil.copy(SHARED / sub / f"baseline_{sub}.csv", tmp / sub / f"baseline_{sub}.csv")
    base_train.to_csv(tmp / "train_dev" / "baseline_train_dev.csv", index=False, encoding="utf-8-sig")
    old_shared = V.SHARED
    V.SHARED = tmp
    try:
        e = V.event_ratios(V.load_ratios("train"))
        final = pd.concat([V.road_summary(e[e["type"] == k], CHOSEN_MIN_RATIO[k]) for k in ["snow", "rain"]],
                          ignore_index=True)
        rng = np.random.default_rng(V.SEED)
        dev_rows = []
        for k in ["snow", "rain"]:
            tr, dv = e[(e["model_set"] == "train") & (e["type"] == k)], e[(e["model_set"] == "dev") & (e["type"] == k)]
            s = V.road_summary(tr, CHOSEN_MIN_RATIO[k])
            keys = set(zip(s.loc[s["is_vulnerable"], "road_id"], s.loc[s["is_vulnerable"], "direction"]))
            hr = V.hit_rate(keys, dv)
            dev_rows.append({"type": k, "train_list": len(keys), "dev_lift": hr / V.TOP_SHARE,
                             "dev_perm_p": V.permutation_p(len(keys), dv, hr, rng)})
        test = V.check_test(final, np.random.default_rng(V.SEED))
    finally:
        V.SHARED = old_shared
    return final, pd.DataFrame(dev_rows), test


def anomaly_check() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    keys, src = anomaly_keys()
    d = RB.load_road(RB.DEFAULT_ROAD)
    d = d[d["split"] == "train"].copy()
    m = d.merge(keys.assign(_a=True), on=["date", "road_id", "direction", "hour"], how="left")["_a"].notna().to_numpy()
    clear = d["weather_group"].eq("맑음") & d["travel_time_seconds"].notna()
    n_removed = int((m & clear.to_numpy()).sum())
    d2 = d.copy()
    d2.loc[m, "travel_time_seconds"] = np.nan
    b_old = pd.read_csv(SHARED / "train_dev" / "baseline_train_dev.csv", encoding="utf-8-sig")
    b_new = RB.make_baseline(d2)
    cmp_ = b_old.merge(b_new[RB.KEYS + ["baseline_travel_time_s", "baseline_level"]], on=RB.KEYS, suffixes=("", "_new"))
    cmp_["pct"] = (cmp_["baseline_travel_time_s_new"] / cmp_["baseline_travel_time_s"] - 1) * 100
    change = pd.DataFrame([{
        "clear_rows": int(clear.sum()), "removed_clear_rows": n_removed, "removed_share": n_removed / int(clear.sum()),
        "cells": len(cmp_), "cells_changed": int((cmp_["pct"].abs() > 1e-9).sum()),
        "median_abs_pct": float(cmp_["pct"].abs().median()), "p95_abs_pct": float(cmp_["pct"].abs().quantile(.95)),
        "max_abs_pct": float(cmp_["pct"].abs().max()), "cells_over_1pct": int((cmp_["pct"].abs() > 1).sum()),
        "cells_over_5pct": int((cmp_["pct"].abs() > 5).sum())}])

    old_final = pd.read_csv(SHARED / "train_dev" / "vulnerable_roads_train_dev.csv", encoding="utf-8-sig")
    with tempfile.TemporaryDirectory() as td:
        new_base = b_old.drop(columns=["baseline_travel_time_s"]).merge(
            b_new[RB.KEYS + ["baseline_travel_time_s"]], on=RB.KEYS, how="left")
        final, dev, test = vulnerable_with_baseline(new_base, Path(td))
    rows = []
    for k in ["rain", "snow"]:
        o = old_final[(old_final["type"] == k) & old_final["is_vulnerable"]]
        n = final[(final["type"] == k) & final["is_vulnerable"]]
        ok = set(zip(o["road_id"], o["direction"]))
        nk = set(zip(n["road_id"], n["direction"]))
        name = lambda df, ks: ", ".join(f"{r.road_name}({r.direction})" for r in df.itertuples() if (r.road_id, r.direction) in ks)
        dv, ts = dev.set_index("type").loc[k], test.set_index("type").loc[k]
        rows.append({"type": k, "min_ratio": CHOSEN_MIN_RATIO[k], "n_old": len(ok), "n_new": len(nk), "same": len(ok & nk),
                     "dropped": name(o, ok - nk), "added": name(n, nk - ok),
                     "dev_lift_new": dv["dev_lift"], "dev_perm_p_new": dv["dev_perm_p"],
                     "test_lift_new": ts["lift"], "test_perm_p_new": ts["perm_p"], "repeats_new": bool(ts["repeats"])})
    return change, pd.DataFrame(rows), {"source": src, "road_days": int(keys[["date", "road_id"]].drop_duplicates().shape[0])}


# ---------- 3. 어는비 ----------
def event_table(h: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, sets in [("train_dev", "learn"), ("holdout", "test")]:
        ev = pd.read_csv(SHARED / name / f"weather_events_{name}.csv", encoding="utf-8-sig")
        ev["set"] = sets
        rows.append(ev)
    return pd.concat(rows, ignore_index=True)


def city_hours(h: pd.DataFrame) -> pd.DataFrame:
    """평일 출퇴근 서울 평균 비율 (도로 · 방향 평균, 시간마다 한 줄)."""
    wd = h[h["daytype"].eq("평일") & h["hour"].isin(COMMUTE)].copy()
    wd["ev"] = np.where(wd["impact"].notna(), wd["impact_event_id"], wd["event_id"])
    return (wd.groupby(["set", "date", "hour", "ev", "group", "snow_phase"], dropna=False)["ratio"].mean()
            .rename("ratio").reset_index())


def freezing_rain(c: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    rain = ev[ev["type"].eq("rain")][["set", "event_id", "intensity", "freezing_rain"]]
    counts = rain.groupby(["set", "freezing_rain"]).size().rename("all_events").reset_index()
    t = c.dropna(subset=["ev"]).merge(rain, left_on=["set", "ev"], right_on=["set", "event_id"], how="inner")
    out = (t.groupby(["set", "freezing_rain", "group"])
           .agg(hours=("ratio", "size"), events=("ev", "nunique"), median_ratio=("ratio", "median"))
           .reset_index())
    allr = (t.groupby(["set", "freezing_rain"]).agg(hours=("ratio", "size"), events=("ev", "nunique"),
                                                   median_ratio=("ratio", "median")).reset_index().assign(group="비 전체"))
    return counts.merge(pd.concat([allr, out], ignore_index=True), on=["set", "freezing_rain"], how="left")


# ---------- 4. 눈: 총량 vs 강도 · 시간대 · 기온 하강폭 ----------
def snow_drivers(c: pd.DataFrame, ev: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    wparts = []
    for name, sets in [("train_dev", "learn"), ("holdout", "test")]:
        w = pd.read_csv(SHARED / name / f"weather_hourly_{name}.csv", encoding="utf-8-sig",
                        usecols=["datetime", "date", "hour", "temp_c", "new_snow_3h_cm", "event_id", "snow_phase"])
        w["set"] = sets
        wparts.append(w)
    w = pd.concat(wparts, ignore_index=True)
    w["datetime"] = pd.to_datetime(w["datetime"])
    w = w.sort_values(["set", "datetime"])
    w["temp_drop_3h"] = w.groupby("set")["temp_c"].shift(3) - w["temp_c"]
    w["weekday"] = w["datetime"].dt.dayofweek < 5
    snow = ev[ev["type"].eq("snow")][["set", "event_id", "intensity", "new_snow_cm", "start", "end"]]
    rows = []
    for r in snow.itertuples():
        ww = w[(w["set"] == r.set) & (w["event_id"] == r.event_id)]
        hh = c[(c["set"] == r.set) & (c["ev"] == r.event_id)]
        if hh.empty:
            continue
        rows.append({"set": r.set, "event_id": r.event_id, "intensity": r.intensity, "start": r.start,
                     "total_new_snow_cm": r.new_snow_cm, "max_new_snow_3h_cm": ww["new_snow_3h_cm"].max(),
                     "max_temp_drop_3h": ww["temp_drop_3h"].max(),
                     "falls_in_commute": bool((ww["weekday"] & ww["hour"].isin(COMMUTE)).any()),
                     "commute_hours": len(hh), "median_city_ratio": hh["ratio"].median(),
                     "max_city_ratio": hh["ratio"].max()})
    d = pd.DataFrame(rows)
    sp = []
    for sets, g in [("learn", d[d["set"] == "learn"]), ("learn+test", d)]:
        for y in ["median_city_ratio", "max_city_ratio"]:
            for x in ["total_new_snow_cm", "max_new_snow_3h_cm", "max_temp_drop_3h"]:
                gg = g[[x, y]].dropna()
                rho, p = spearmanr(gg[x].astype(float), gg[y]) if len(gg) > 3 else (np.nan, np.nan)
                sp.append({"events": sets, "y": y, "x": x, "n": len(gg), "spearman": rho, "p": p})
    return d, pd.DataFrame(sp)


def main() -> None:
    t0 = time.perf_counter()
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    h = load_24h()

    q1 = q1_learn_test(h)
    q1.round(4).to_csv(TABLE_DIR / "q1_intensity_learn_test.csv", index=False, encoding="utf-8-sig")
    print(q1.pivot_table(index="group", columns=["set", "function_type"], values="median", observed=True).round(3), flush=True)

    change, vul, info = anomaly_check()
    change.round(4).to_csv(TABLE_DIR / "anomaly_baseline_change.csv", index=False, encoding="utf-8-sig")
    vul.round(4).to_csv(TABLE_DIR / "anomaly_vulnerable_compare.csv", index=False, encoding="utf-8-sig")
    print(change.T.round(4).to_string(), flush=True)
    print(vul.round(3).to_string(), flush=True)

    c = city_hours(h)
    ev = event_table(h)
    fr = freezing_rain(c, ev)
    fr.round(4).to_csv(TABLE_DIR / "freezing_rain.csv", index=False, encoding="utf-8-sig")
    print(fr.round(3).to_string(), flush=True)

    sd, sp = snow_drivers(c, ev)
    sd.round(4).to_csv(TABLE_DIR / "snow_event_drivers.csv", index=False, encoding="utf-8-sig")
    sp.round(4).to_csv(TABLE_DIR / "snow_event_spearman.csv", index=False, encoding="utf-8-sig")
    print(sp.round(3).to_string(), flush=True)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "b_gap_check.json").write_text(json.dumps({
        "run_at": datetime.now(KST).isoformat(timespec="seconds"), "anomaly": info,
        "min_ratio_fixed": CHOSEN_MIN_RATIO, "seconds": round(time.perf_counter() - t0, 1),
    }, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
