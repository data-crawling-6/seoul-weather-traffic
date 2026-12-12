"""
새 평가 구간: 2022년 8월 평일 출퇴근에서 A 날씨 효과 다시 재기 (B 담당, Test 뒤 추가 실험)

왜
  Test(12/5)는 한 번 열었으므로 다시 고를 수 없다. 날씨 효과가 Dev -5.6% · Test -2.8%로 달라서
  어느 쪽이 더 가까운지 손대지 않은 기간에서 한 번 더 잰다. 2022 여름은 연구 기간(2022-23 겨울 ~) 앞이라
  Train · Dev · Test 어디에도 없다.

돌리기 전에 정한 것 (결과를 보고 바꾸지 않는다)
  모델    A 최종 모델 그대로: Train + Dev로 학습한 3 · 4 · 5단계 CatBoost (final_eval.fit_all과 같은 호출,
          가중치 1배). Test 평가에 쓴 모델과 같다. 새 입력 · 설정 없음
  기간    2022-08-01 ~ 08-31 평일 (8/15 광복절 제외), 출퇴근 목표 시각 (features.py 규칙)
          8월만 쓰는 이유: TOPIS 원본이 7 · 8월뿐이라 입력용 평소값(d-28 ~ d-1)이 7월 앞쪽은 모자란다
  판정    final_eval.judge_table 그대로 (h = 3, 악천후 5단계 vs 3단계 분 MAE -10% 이하 · 맑음 +5% 이하,
          사건 단위 부트스트랩)
  보조    8/8 ~ 8/12는 사례 분석(oos_case · combined_oos_ab)에서 이미 본 날이라 빼고도 한 번 더 잰다.
          본 숫자는 8월 전체
  공유 파일 · A · C 파일은 바꾸지 않는다. 표는 data/derived/ljh/oos_summer2022/ (Git 밖)

표 만드는 규칙 (팀 파이프라인과 같고 기간만 다름)
  날씨 · 사건 · 특보  crawling/oos_weather.weather_tables (ASOS 7 · 8월 data/raw/asos_oos,
                      특보 data/raw/kma_warning_oos2022 = 2022-07-25 ~ 08-31)
  수위               data/shared/oos/waterlevel_hourly_oos.csv (8월 전체)
  예보 · AWS         data/raw/kma_fcst · kma_aws 의 8월 평일 파일 → weather_seoul 규칙
  입력 변수          src/features/oos_features.build 와 같은 단계 (기간 · 폴더만 다름, build_rows)

실행
  python crawling/kma_warning.py --start 2022-07-25 --end 2022-08-31 --raw-dir data/raw/kma_warning_oos2022 --headless
  (예보 · AWS 원본은 kma_apihub fetch_grid · fetch_aws로 8월 평일 시각을 받아 둔다)
  python src/analysis/oos_summer2022.py
  (원본을 다시 받았거나 입력이 바뀌었으면 --refit: A 예측 사본 oos2022_pred_b.parquet 를 다시 만든다.
   붙이지 않으면 있던 사본을 다시 쓴다)
결과
  outputs/tables/ljh/oos_summer2022/oos2022_judge.csv · oos2022_size.csv · oos2022_events.csv
  outputs/tables/ljh/oos_summer2022/oos2022_pred_b.parquet (Git 밖)
  logs/ljh/oos_summer2022/oos_summer2022.json
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crawling import kma_apihub as KA  # noqa: E402
from crawling import oos_weather as OW  # noqa: E402
from src.analysis import final_eval as fe  # noqa: E402
from src.analysis import prediction as p  # noqa: E402
from src.clean import weather_seoul as WS  # noqa: E402
from src.features import oos_features as O  # noqa: E402

KR = holidays.KR(years=2022)
DAYS = [d for d in pd.date_range("2022-08-01", "2022-08-31") if d.weekday() < 5 and d not in KR]
SEEN = pd.date_range("2022-08-08", "2022-08-12")      # 사례 분석에서 이미 본 날
WARN_DIR = ROOT / "data" / "raw" / "kma_warning_oos2022"
DERIVED = ROOT / "data" / "derived" / "ljh" / "oos_summer2022"
TABLE_DIR = ROOT / "outputs" / "tables" / "ljh" / "oos_summer2022"
LOG_DIR = ROOT / "logs" / "ljh" / "oos_summer2022"
STAGES = ["3_CatBoost", "4_CatBoost_날씨", "5_CatBoost_예보"]
SIZE_BINS = [-np.inf, 0.9, 1.1, 1.3, 1.6, np.inf]
SIZE_LABELS = ["0.9배 미만(평소보다 빠름)", "0.9~1.1배(평소)", "1.1~1.3배", "1.3~1.6배", "1.6배 이상"]


def weather_files() -> dict:
    """날씨 · 사건 · 특보 · 수위 · 예보 · AWS 표를 DERIVED 에 만든다"""
    DERIVED.mkdir(parents=True, exist_ok=True)
    if not (WARN_DIR / "warning_list.csv").exists():
        raise FileNotFoundError(f"특보 원본이 없습니다: {WARN_DIR.relative_to(ROOT)}")
    hourly, ev, eps = OW.weather_tables(warn_dir=WARN_DIR)
    hourly.to_csv(DERIVED / "weather_hourly_oos.csv", index=False, encoding="utf-8-sig")
    ev.to_csv(DERIVED / "weather_events_oos.csv", index=False, encoding="utf-8-sig")
    if eps is not None:
        eps.to_csv(DERIVED / "weather_warnings_oos.csv", index=False, encoding="utf-8-sig")
    shutil.copyfile(O.OOS_DIR / "waterlevel_hourly_oos.csv", DERIVED / "waterlevel_hourly_oos.csv")

    aws, rows, miss = [], [], {"aws": 0, "fcst": 0}
    for t in sorted({t for d in DAYS for t in KA.aws_times(d)}):
        path = KA.AWS_DIR / f"aws_{t:%Y%m%d%H}.txt"
        df = KA.parse_aws_text(path.read_text(encoding="utf-8")) if path.exists() else None
        if df is None:
            miss["aws"] += 1
            continue
        df = df[df["STN"].isin(KA.SEOUL_STNS)].copy()
        df.insert(0, "datetime", t)
        aws.append(df)
    for b, t, v in sorted({(b, t, v) for d in DAYS for b, t in KA.fcst_pairs(d) for v in KA.FCST_VARS}):
        path = KA.FCST_DIR / f"fcst_{b:%Y%m%d%H}_{t:%Y%m%d%H}_{v}.json"
        if not path.exists():
            miss["fcst"] += 1
            continue
        j = json.loads(path.read_text(encoding="utf-8"))
        rows += [{"base": b, "fcst": t, "lead_h": int((t - b) / pd.Timedelta(hours=1)), "region": r, "var": v,
                  "value": val} for r, val in j["values"].items()]
    pd.concat(aws, ignore_index=True).to_csv(DERIVED / "aws_hourly_oos.csv", index=False, encoding="utf-8-sig")
    f = pd.DataFrame(rows).pivot_table(index=["base", "fcst", "lead_h", "region"], columns="var", values="value",
                                       aggfunc="first").reset_index()
    f.columns.name = None
    f.to_csv(DERIVED / "fcst_oos.csv", index=False, encoding="utf-8-sig")
    # Train · Dev 와 같게 csv로 저장했다가 다시 읽어 서울 전체 표를 만든다 (oos_weather.parse_all 과 같음)
    WS.aws_seoul(pd.read_csv(DERIVED / "aws_hourly_oos.csv")).round(3).to_csv(
        DERIVED / "aws_seoul_oos.csv", index=False, encoding="utf-8-sig")
    WS.fcst_seoul(pd.read_csv(DERIVED / "fcst_oos.csv")).round(3).to_csv(
        DERIVED / "fcst_seoul_oos.csv", index=False, encoding="utf-8-sig")
    return {"missing_raw": miss, "warnings": 0 if eps is None else int(len(eps)), "events": int(len(ev))}


def build_rows() -> tuple[pd.DataFrame, dict]:
    """oos_features.build 와 같은 단계, 기간 · 날씨 폴더만 다름 (A 파일은 고치지 않으려고 옮겨 적음.
    원본의 기록 요약은 빠진 링크가 0개일 때 멈춰서 요약만 따로 만든다)"""
    F = O.F
    links = O.link_hourly()
    rh = O.road_hourly(links)
    weather = F.weather_table(files=[DERIVED / "weather_hourly_oos.csv"])
    water = F.water_table(files=[DERIVED / "waterlevel_hourly_oos.csv"])
    old = O.OOS_DAYS
    O.OOS_DAYS = DAYS                        # prior() 가 평가 날짜 표시에 쓴다
    try:
        pr = O.prior(rh, weather)
    finally:
        O.OOS_DAYS = old
    rh = rh[rh["date"].isin(DAYS)].merge(
        pr[["road_id", "direction", "date", "hour", "prior_tt_s", "prior_n", "prior_replaced"]],
        on=["road_id", "direction", "date", "hour"], how="left")
    rh["ratio"] = rh["tt"] / rh["prior_tt_s"]
    static = F.road_static(F._links_with_distance(O.DISTANCE_SEASON))
    rh = rh.merge(static[["road_id", "direction", "function_type"]], on=["road_id", "direction"], how="left")
    f = F.make_rows(rh, weather).assign(season=O.SEASON, split="oos", model_set="oos")
    f = f.merge(static.drop(columns=["function_type"]), on=["road_id", "direction"], how="left")
    for i, prefix in [(0, "wl_"), (1, "wl2_")]:
        station = f["road_name"].map(lambda r: F.RIVERSIDE_STATIONS.get(r, [])).map(lambda s: s[i] if len(s) > i else None)
        w = water.rename(columns={c: prefix + c[3:] for c in water.columns if c.startswith("wl_")})
        f = f.assign(station=station).merge(w, left_on=["t_datetime", "station"], right_on=["datetime", "obsnm"],
                                            how="left").drop(columns=["datetime", "obsnm", "station"])
    f["weekday"] = f["date"].dt.weekday.astype("int8")
    f["month"] = f["date"].dt.month.astype("int8")
    f["season_kind"] = "summer"
    md = f["date"].dt.strftime("%m-%d")
    f["is_vacation_peak"] = (md >= F.VACATION_PEAK[0]) & (md <= F.VACATION_PEAK[1])
    day_links = links[links["date"].isin(DAYS)]
    target = f[f["horizon"] == F.HORIZONS[0]]
    summary = {"rows": int(len(f)), "targets": int(len(target)), "y_nan": int(target["y_ratio"].isna().sum()),
               "links_without_value_on_days": int(len(set(links["link_id"]) - set(day_links.loc[day_links["tt"].notna(), "link_id"]))),
               "prior_replaced_targets": int(target["prior_replaced_target"].sum()),
               "weather_class_targets": target.drop_duplicates(["date", "target_hour"])
                                              .groupby("weather_class").size().astype(int).to_dict()}
    return f[F.COLUMNS], summary


def features() -> tuple[pd.DataFrame, dict]:
    f, summary = build_rows()
    f = f.loc[f[p.TARGET].notna()].reset_index(drop=True)
    for c in ["weather_class", "weather_kind", "road_id", "direction", "function_type", "season_kind"]:
        f[c] = f[c].astype(str)
    w = pd.read_csv(DERIVED / "weather_hourly_oos.csv", encoding="utf-8-sig",
                    usecols=["datetime", "precip_mm", "snow_phase", "event_id"])
    w = w.assign(datetime=pd.to_datetime(w["datetime"])).drop_duplicates("datetime").set_index("datetime")
    t_dt = pd.to_datetime(f["date"]) + pd.to_timedelta(f["t_hour"], unit="h")
    target_dt = pd.to_datetime(f["date"]) + pd.to_timedelta(f["target_hour"], unit="h")
    f = f.assign(precip_target=target_dt.map(w["precip_mm"]).to_numpy(),
                 snow_phase_target=target_dt.map(w["snow_phase"]).to_numpy(),
                 event_target=target_dt.map(w["event_id"]).to_numpy())     # final_eval.load_all 과 같음
    f = p.add_forecast_aws(f, t_dt, target_dt, pd.read_csv(DERIVED / "fcst_seoul_oos.csv"),
                           pd.read_csv(DERIVED / "aws_seoul_oos.csv"))
    summary["fcst_missing_rows"] = int(f["fcst_pcp_max"].isna().sum())
    summary["aws_missing_rows"] = int(f[p.AWS[0]].isna().sum())
    return f, summary


def predictions(refit: bool = False) -> tuple[pd.DataFrame, dict]:
    path = TABLE_DIR / "oos2022_pred_b.parquet"
    if path.exists() and not refit:
        return pd.read_parquet(path), {"reused": str(path.relative_to(ROOT))}
    ev, fsum = features()
    fit = fe.load_all(include_test=False)                 # Train + Dev (Test 평가 모델과 같음)
    secs = {}
    for stage in STAGES:
        s = time.perf_counter()
        cols = p.STAGE_COLS[stage]
        m = p.fit_catboost(fit, None, cols)
        ev[f"pred_{stage}"] = m.predict(p.catboost_frame(ev, cols))
        secs[stage] = round(time.perf_counter() - s, 1)
        print(f"  {stage} {secs[stage]}초", flush=True)
    keep = p.KEY + ["road_name", "t_hour", "weather_class", "weather_kind", "event_target", "prior_target_s",
                    "prior_replaced_target", p.TARGET, "ratio_t0"] + [f"pred_{s}" for s in STAGES]
    ev = ev[keep].copy()
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    ev.to_parquet(path, index=False)
    return ev, {"features": fsum, "fit_rows": len(fit), "eval_rows": len(ev), "seconds": secs}


def err(g: pd.DataFrame, col: str) -> pd.Series:
    return (g[col] - g[p.TARGET]).abs() * g["prior_target_s"] / 60


def size_table(ev: pd.DataFrame) -> pd.DataFrame:
    bad = ev[(ev["horizon"] == 3) & (ev["weather_class"] == p.BAD_CLASS)].copy()
    bad["구분"] = pd.cut(bad[p.TARGET], SIZE_BINS, labels=SIZE_LABELS, right=False)
    tot = (err(bad, "pred_3_CatBoost") - err(bad, "pred_5_CatBoost_예보")).sum()
    rows = []
    for k, g in bad.groupby("구분", observed=True):
        e3, e5 = err(g, "pred_3_CatBoost"), err(g, "pred_5_CatBoost_예보")
        rows.append({"구분": k, "행": len(g), "행 비율": len(g) / len(bad), "개선 몫": (e3 - e5).sum() / tot if tot else np.nan,
                     "실제 평균": g[p.TARGET].mean(), "5단계 예측 평균": g["pred_5_CatBoost_예보"].mean(),
                     "3단계 MAE 분": e3.mean(), "5단계 MAE 분": e5.mean(), "3→5 변화": e5.mean() / e3.mean() - 1})
    return pd.DataFrame(rows)


def event_table(ev: pd.DataFrame) -> pd.DataFrame:
    bad = ev[(ev["horizon"] == 3) & (ev["weather_class"] == p.BAD_CLASS)].copy()
    bad["사건"] = bad["event_target"].astype("string").fillna("day:" + pd.to_datetime(bad["date"]).dt.strftime("%Y-%m-%d"))
    e3, e5 = err(bad, "pred_3_CatBoost"), err(bad, "pred_5_CatBoost_예보")
    bad = bad.assign(e3=e3, e5=e5)
    rows = []
    for k, g in bad.groupby("사건"):
        rest = bad[bad["사건"] != k]
        rows.append({"사건": k, "날짜": ",".join(sorted(pd.to_datetime(g["date"]).dt.strftime("%m-%d").unique())),
                     "종류": g["weather_kind"].mode().iloc[0], "행": len(g), "오차 몫(3단계)": g["e3"].sum() / bad["e3"].sum(),
                     "이 사건 3→5": g["e5"].sum() / g["e3"].sum() - 1, "빼면 5 vs 3": rest["e5"].sum() / rest["e3"].sum() - 1})
    return pd.DataFrame(rows).sort_values("오차 몫(3단계)", ascending=False)


def main() -> None:
    t0 = time.perf_counter()
    info = {"run_at": datetime.now(p.KST).isoformat(timespec="seconds"),
            "days": [d.strftime("%Y-%m-%d") for d in DAYS], "fit": "train + dev (Test 평가 모델과 같음)"}
    info["weather"] = weather_files()
    ev, info["pred"] = predictions(refit="--refit" in sys.argv)
    ev["date"] = pd.to_datetime(ev["date"])
    judges = []
    for name, g in [("8월 전체", ev), ("8/8~8/12 뺌", ev[~ev["date"].isin(SEEN)])]:
        j = fe.judge_table(g).assign(범위=name)
        judges.append(j)
    judge = pd.concat(judges, ignore_index=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    judge.round(4).to_csv(TABLE_DIR / "oos2022_judge.csv", index=False, encoding="utf-8-sig")
    size = size_table(ev)
    size.round(4).to_csv(TABLE_DIR / "oos2022_size.csv", index=False, encoding="utf-8-sig")
    events = event_table(ev)
    events.round(4).to_csv(TABLE_DIR / "oos2022_events.csv", index=False, encoding="utf-8-sig")
    cols = ["범위", "stage", "bad_rows", "bad_events", "bad_mae_base", "bad_mae", "bad_change", "bad_change_lo",
            "bad_change_hi", "clear_change", "weather_effect"]
    print(judge[cols].round(3).to_string(index=False))
    print(size.round(3).to_string(index=False))
    print(events.round(3).to_string(index=False))
    info["judge"] = judge[cols].round(4).to_dict("records")
    info["seconds"] = round(time.perf_counter() - t0, 1)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "oos_summer2022.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str),
                                                  encoding="utf-8")


if __name__ == "__main__":
    main()
