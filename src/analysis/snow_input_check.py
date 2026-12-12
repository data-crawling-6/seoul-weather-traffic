"""
신적설 입력 처리 확인 E12 (B 보충 분석, Train으로 학습 · Dev로 평가. Test는 읽지 않는다 · 공식 결과 아님)

왜
  src/clean/weather.py 는 ASOS 3시간 신적설(hr3Fhsc) 빈칸을 0으로 채운다. 그런데 이 값은 0 · 3 · 6 · … · 21시에만
  기록되어, 나머지 시각은 눈이 쌓이는 중에도 0이다. 예: 2025-02-06 16시 적설 0.8cm · 17시 3.3cm인데 신적설은 18시에야 3.3.
  예측 시점 t가 기록 시각이 아니면 A 모델은 '새로 쌓인 눈 0'을 본다. 목표 미달(날씨 효과 -10%)의 데이터 원인 후보다.

무엇을 비교하나 (A의 final_eval 연습 모드와 같은 데이터 · 설정 · 판정 함수, CatBoost 800회 · 시드 0 · 가중치 1배)
  3단계   날씨 없음 (날씨 효과의 기준)
  5단계   기존 최종 입력 그대로 (재현 확인: A Dev 판정표의 h = 3 악천후 분 MAE)
  E12     5단계에서 신적설만 바꾼다
            new_snow_3h_cm → new_snow_3h_last  가장 최근 기록 시각의 3시간 신적설 (기록 시각 빈칸 = 0, 그 사이 시각은 앞 값)
            + snow_inc_1h · snow_inc_3h        적설 깊이(dsnw) 1 · 3시간 증가량 (줄어든 건 0). 매시간 기록되는 값
            + snow_report_age_h                마지막 기록 뒤 지난 시간 (0 · 1 · 2)
          모두 t 시점까지의 관측이라 예측 당시에 알 수 있는 값이다.

판정이 아니다
  Test를 연 뒤(12/5)에 만든 입력이라 공식 판정을 바꾸지 않는다. A의 기준(악천후 -10% · 맑음 +5%)으로 참고 계산만 한다.

실행
  python src/analysis/snow_input_check.py        # 모델 3개 학습, 2코어에서 수십 분
결과
  outputs/tables/ljh/snow_input/snow_input_judge.csv   A 판정표와 같은 열 (5단계 · E12 vs 3단계, 사건 부트스트랩)
  outputs/tables/ljh/snow_input/snow_input_parts.csv   시차 × 계절 × 날씨 × 큰 지연별 분 MAE
  logs/ljh/snow_input/snow_input.json                  재현 확인 · 입력 맞춤 확인 · 학습 시간
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.analysis import final_eval as fe  # noqa: E402
from src.analysis import prediction as p  # noqa: E402

KST = timezone(timedelta(hours=9))
ASOS_DIR = ROOT / "data" / "raw" / "asos"
A_JUDGE = ROOT / "outputs" / "tables" / "kmj" / "final_practice_judge.csv"
TABLE_DIR = ROOT / "outputs" / "tables" / "ljh" / "snow_input"
LOG_DIR = ROOT / "logs" / "ljh" / "snow_input"
REPORT_EVERY = 3                                   # hr3Fhsc 기록 간격 (시간)
SNOW_COLS = ["new_snow_3h_last", "snow_inc_1h", "snow_inc_3h", "snow_report_age_h"]
E12_COLS = [c for c in p.FEATURES_5 if c != "new_snow_3h_cm"] + SNOW_COLS


def snow_hourly(raw: pd.DataFrame) -> pd.DataFrame:
    """ASOS 원본(tm · dsnw · hr3Fhsc) → 시간별 신적설 입력. 시각은 weather.py 와 같이 tm 그대로"""
    d = raw.assign(datetime=pd.to_datetime(raw["tm"])).drop_duplicates("datetime").set_index("datetime").sort_index()
    d = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="h"))
    depth = pd.to_numeric(d["dsnw"], errors="coerce").fillna(0.0)          # weather.py 와 같다 (빈칸 = 쌓인 눈 없음)
    new3 = pd.to_numeric(d["hr3Fhsc"], errors="coerce")
    report = d.index.hour % REPORT_EVERY == 0
    filled_old = new3.fillna(0.0)                                          # 지금 weather.py 규칙 (맞춤 확인용)
    last = new3.where(~report, new3.fillna(0.0)).ffill(limit=REPORT_EVERY - 1)
    return pd.DataFrame({
        "new_snow_3h_old": filled_old,
        "new_snow_3h_last": last,
        "snow_inc_1h": depth.diff(1).clip(lower=0),
        "snow_inc_3h": depth.diff(3).clip(lower=0),
        "snow_report_age_h": (d.index.hour % REPORT_EVERY).astype(float),
    }, index=d.index)


def load_asos() -> pd.DataFrame:
    files = sorted(ASOS_DIR.glob("asos_108_*.csv"))
    if not files:
        raise FileNotFoundError(f"ASOS 원본이 없습니다: {ASOS_DIR.relative_to(ROOT)}")
    return pd.concat([pd.read_csv(f, usecols=["tm", "dsnw", "hr3Fhsc"]) for f in files], ignore_index=True)


def add_snow(f: pd.DataFrame, s: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """t 시점 값을 붙이고, 기존 new_snow_3h_cm 과 원본 규칙이 같은지 확인한다 (시각 맞춤 검사)"""
    t_dt = pd.to_datetime(f["date"]) + pd.to_timedelta(f["t_hour"], unit="h")
    idx = s.index.get_indexer(t_dt)
    if (idx < 0).any():
        raise ValueError(f"ASOS 원본에 없는 예측 시각 {(idx < 0).sum()}개")
    rows = s.iloc[idx].reset_index(drop=True)
    same = np.isclose(rows["new_snow_3h_old"].to_numpy(), f["new_snow_3h_cm"].to_numpy(), equal_nan=True)
    if not same.all():
        raise ValueError(f"기존 신적설 입력과 원본 규칙이 {(~same).sum()}행 다릅니다 (시각 맞춤 확인 필요)")
    out = f.copy()
    for c in SNOW_COLS:
        out[c] = rows[c].to_numpy()
    changed = out["new_snow_3h_last"].fillna(-1).ne(out["new_snow_3h_cm"])
    return out, {"rows": int(len(out)), "old_rule_matches": True,
                 "rows_new_snow_changed": int(changed.sum()),
                 "rows_snow_inc_3h_pos": int((out["snow_inc_3h"] > 0).sum())}


def parts(ev: pd.DataFrame, cols: dict[str, str]) -> pd.DataFrame:
    rows = []
    big = ev[p.TARGET] >= p.BIG_DELAY
    for h in (1, 3):
        for season in ["전체", "winter", "summer"]:
            for weather in ["전체", p.BAD_CLASS, "맑음", "악천후 · 눈", "악천후 · 큰 지연"]:
                m = ev["horizon"].eq(h)
                if season != "전체":
                    m &= ev["season_kind"].eq(season)
                if weather == "악천후 · 눈":
                    m &= ev["weather_class"].eq(p.BAD_CLASS) & ev["weather_kind"].eq("눈")
                elif weather == "악천후 · 큰 지연":
                    m &= ev["weather_class"].eq(p.BAD_CLASS) & big
                elif weather != "전체":
                    m &= ev["weather_class"].eq(weather)
                g = ev[m]
                if g.empty:
                    continue
                row = {"horizon": h, "season": season, "weather": weather, "rows": len(g)}
                for name, col in cols.items():
                    row[f"mae_{name}"] = fe.mae_min(g, col)
                row["E12_vs_5"] = row["mae_E12"] / row["mae_5단계"] - 1
                row["5_vs_3"] = row["mae_5단계"] / row["mae_3단계"] - 1
                row["E12_vs_3"] = row["mae_E12"] / row["mae_3단계"] - 1
                rows.append(row)
    return pd.DataFrame(rows)


def judge(ev: pd.DataFrame) -> pd.DataFrame:
    """A의 judge_table 과 같은 계산을 5단계 · E12에 (기준 3단계)"""
    h3 = ev.loc[ev["horizon"] == 3]
    bad, clear = h3.loc[h3["weather_class"] == p.BAD_CLASS], h3.loc[h3["weather_class"] == "맑음"]
    base, rows = "pred_3", []
    for name, col in [("5_CatBoost_예보", "pred_5"), ("E12_신적설", "pred_E12")]:
        bad_change = fe.mae_min(bad, col) / fe.mae_min(bad, base) - 1
        clear_change = fe.mae_min(clear, col) / fe.mae_min(clear, base) - 1
        lo, hi = fe.event_bootstrap(bad, base, col)
        rows.append({"stage": name, "vs": "3_CatBoost", "bad_rows": len(bad), "bad_events": bad["event_target"].nunique(),
                     "bad_mae_base": fe.mae_min(bad, base), "bad_mae": fe.mae_min(bad, col),
                     "bad_change": bad_change, "bad_change_lo": lo, "bad_change_hi": hi,
                     "clear_mae_base": fe.mae_min(clear, base), "clear_mae": fe.mae_min(clear, col),
                     "clear_change": clear_change,
                     "meets_A_goal": bool(bad_change <= fe.BAD_GOAL and clear_change <= fe.CLEAR_LIMIT)})
    lo, hi = fe.event_bootstrap(bad, "pred_5", "pred_E12")
    rows.append({"stage": "E12_신적설", "vs": "5_CatBoost_예보", "bad_rows": len(bad),
                 "bad_events": bad["event_target"].nunique(), "bad_mae_base": fe.mae_min(bad, "pred_5"),
                 "bad_mae": fe.mae_min(bad, "pred_E12"),
                 "bad_change": fe.mae_min(bad, "pred_E12") / fe.mae_min(bad, "pred_5") - 1,
                 "bad_change_lo": lo, "bad_change_hi": hi, "clear_mae_base": fe.mae_min(clear, "pred_5"),
                 "clear_mae": fe.mae_min(clear, "pred_E12"),
                 "clear_change": fe.mae_min(clear, "pred_E12") / fe.mae_min(clear, "pred_5") - 1})
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.perf_counter()
    f = fe.load_all(include_test=False)
    f, snow_info = add_snow(f, snow_hourly(load_asos()))
    fit, ev = fe.split(f, open_test=False)
    print(f"Train {len(fit):,}행 · Dev {len(ev):,}행 · 신적설 바뀐 행 {snow_info['rows_new_snow_changed']:,}", flush=True)
    seconds = {}
    for name, cols in [("3", p.FEATURES), ("5", p.FEATURES_5), ("E12", E12_COLS)]:
        s = time.perf_counter()
        model = p.fit_catboost(fit, cols=cols)
        ev[f"pred_{name}"] = model.predict(p.catboost_frame(ev, cols))
        seconds[name] = round(time.perf_counter() - s, 1)
        print(f"  {name} 학습 {seconds[name]}초", flush=True)

    judge_tab = judge(ev)
    part_tab = parts(ev, {"3단계": "pred_3", "5단계": "pred_5", "E12": "pred_E12"})
    a = pd.read_csv(A_JUDGE, encoding="utf-8-sig")
    a5 = a.loc[a["stage"] == "5_CatBoost_예보"].iloc[0]
    reproduce = {"A_bad_mae_3": float(a5["bad_mae_base"]), "A_bad_mae_5": float(a5["bad_mae"]),
                 "here_bad_mae_3": float(judge_tab.iloc[0]["bad_mae_base"]),
                 "here_bad_mae_5": float(judge_tab.iloc[0]["bad_mae"])}
    reproduce["matches"] = bool(abs(reproduce["here_bad_mae_5"] - reproduce["A_bad_mae_5"]) < 0.005
                                and abs(reproduce["here_bad_mae_3"] - reproduce["A_bad_mae_3"]) < 0.005)

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    judge_tab.to_csv(TABLE_DIR / "snow_input_judge.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    part_tab.to_csv(TABLE_DIR / "snow_input_parts.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    log = {"run_at": datetime.now(KST).isoformat(timespec="seconds"), "train_rows": int(len(fit)),
           "dev_rows": int(len(ev)), "snow_input": snow_info, "reproduce_A_dev": reproduce,
           "train_seconds": seconds, "total_seconds": round(time.perf_counter() - t0, 1),
           "note": "Test를 연 뒤 만든 입력. Dev 보충 분석이며 공식 판정을 바꾸지 않는다."}
    (LOG_DIR / "snow_input.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    print(judge_tab.to_string(index=False))
    print(json.dumps(reproduce, ensure_ascii=False))


if __name__ == "__main__":
    main()
