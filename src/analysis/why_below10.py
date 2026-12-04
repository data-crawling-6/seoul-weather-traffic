"""
10% 미달 원인 분석 + 개선 후보 (B 보충 분석) - Train으로 학습, Dev로만 평가. Test는 읽지 않는다.

A의 final_eval.py(연습 모드)와 같은 데이터 · 같은 설정 · 같은 판정 함수를 그대로 쓴다.
판정 기준(h=3, 분 MAE, 악천후 -10%, 맑음 +5%)과 평가 방식은 바꾸지 않는다.

분석
  1 직전 상태를 뺀 모델: 3/4/5단계 입력에서 RECENT(ratio_t0~t2, 도시 · 유형 비율) 제외 → 날씨 추가 효과
  2 지연 크기별: 실제 비율 구간별 MAE · 치우침 · 오차 몫 · 3→5 변화
  3 날씨 시작 뒤 경과: 목표 시각 기준, 그리고 예측 시점 t 기준 (t 이후 시작 = t에 관측으로 못 봄)
  4 사건 하나 빼기: 변화율이 사건 하나에 얼마나 흔들리나
개선 후보 (돌리기 전에 정한 4개, 모두 3단계와 5단계에 같은 설정을 줌)
  S  시드 0 · 1 · 2 (시드만 바꿨을 때 변화율이 얼마나 흔들리나) + 3개 평균 예측
  C1 경과시간 입력: 5단계 + t까지 연속 강수 시간, 최근 6 · 12시간 강수 합, 마지막 강수 뒤 시간 (t까지 값만)
  C2 손실 MAE: 판정 지표(MAE)에 맞춘 학습 (3 · 5단계 모두)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.analysis import prediction as p  # noqa: E402
from src.analysis import final_eval as fe  # noqa: E402

_orig_frame = p.catboost_frame


def _frame(x, cols=p.FEATURES):
    """직전 상태 열을 뺀 모델에서도 돌도록: 없는 표시 열은 건너뛴다 (그 외 처리는 A와 같음)"""
    out = x[cols].copy()
    for c in p.cat_cols(cols):
        out[c] = out[c].astype(str)
    for c in set(p.FLAG_COLS) & set(cols):
        out[c] = out[c].astype(int)
    for c in set(p.WATER_FLAGS) & set(cols):
        out[c] = out[c].astype("float64")
    return out


p.catboost_frame = _frame

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "outputs/tables/ljh/why10")
OUT.mkdir(parents=True, exist_ok=True)

TIMING = ["wet_run_h", "precip_6h", "precip_12h", "hours_since_wet"]


def add_timing(f: pd.DataFrame) -> pd.DataFrame:
    w = pd.read_csv(ROOT / "data/shared/train_dev/weather_hourly_train_dev.csv", encoding="utf-8-sig",
                    usecols=["datetime", "precip_mm", "snow_phase"])
    w["datetime"] = pd.to_datetime(w["datetime"])
    w = w.drop_duplicates("datetime").set_index("datetime").asfreq("h")
    wet = ((w["precip_mm"].fillna(0) > 0) | (w["snow_phase"].astype(str) == "falling")).astype(int)
    grp = (wet == 0).cumsum()
    run = wet.groupby(grp).cumsum()
    last_wet = pd.Series(np.where(wet == 1, w.index.astype("int64"), np.nan), index=w.index).ffill()
    since = ((w.index.astype("int64") - last_wet) / 3.6e12).clip(upper=72).fillna(72)
    tab = pd.DataFrame({"wet_run_h": run, "precip_6h": w["precip_mm"].fillna(0).rolling(6, min_periods=1).sum(),
                        "precip_12h": w["precip_mm"].fillna(0).rolling(12, min_periods=1).sum(),
                        "hours_since_wet": since})
    t_dt = pd.to_datetime(f["date"]) + pd.to_timedelta(f["t_hour"], unit="h")
    return f.assign(**{c: t_dt.map(tab[c]).to_numpy() for c in TIMING})


def add_elapsed(ev: pd.DataFrame) -> pd.DataFrame:
    e = pd.read_csv(ROOT / "data/shared/train_dev/weather_events_train_dev.csv", encoding="utf-8-sig")
    start = pd.to_datetime(e.set_index("event_id")["start"])
    t_dt = pd.to_datetime(ev["date"]) + pd.to_timedelta(ev["t_hour"], unit="h")
    tg = pd.to_datetime(ev["date"]) + pd.to_timedelta(ev["target_hour"], unit="h")
    st = pd.to_numeric(ev["event_target"], errors="coerce").map(start)
    return ev.assign(elapsed_target_h=((tg - st).dt.total_seconds() / 3600).to_numpy(),
                     elapsed_t_h=((t_dt - st).dt.total_seconds() / 3600).to_numpy())


def change(bad, clear, base, new):
    bc = fe.mae_min(bad, new) / fe.mae_min(bad, base) - 1
    cc = fe.mae_min(clear, new) / fe.mae_min(clear, base) - 1
    lo, hi = fe.event_bootstrap(bad, base, new)
    return {"bad_mae_base": fe.mae_min(bad, base), "bad_mae": fe.mae_min(bad, new), "bad_change": bc,
            "lo": lo, "hi": hi, "clear_mae_base": fe.mae_min(clear, base), "clear_mae": fe.mae_min(clear, new),
            "clear_change": cc, "pass": bool(bc <= fe.BAD_GOAL and cc <= fe.CLEAR_LIMIT)}


def main():
    t0 = time.perf_counter()
    f = fe.load_all(include_test=False)
    f = add_timing(f)
    fit, ev = fe.split(f, open_test=False)
    assert (ev["model_set"] == "dev").all() and not (f["model_set"] == "test").any()
    print("rows", len(fit), len(ev), flush=True)

    nolag = lambda cols: [c for c in cols if c not in p.RECENT]  # noqa: E731
    models = {
        "3": (p.FEATURES, {}), "4": (p.FEATURES_4, {}), "5": (p.FEATURES_5, {}),
        "3_nolag": (nolag(p.FEATURES), {}), "4_nolag": (nolag(p.FEATURES_4), {}), "5_nolag": (nolag(p.FEATURES_5), {}),
        "3_s1": (p.FEATURES, {"random_seed": 1}), "5_s1": (p.FEATURES_5, {"random_seed": 1}),
        "3_s2": (p.FEATURES, {"random_seed": 2}), "5_s2": (p.FEATURES_5, {"random_seed": 2}),
        "5_C1": (p.FEATURES_5 + TIMING, {}),
        "3_C2": (p.FEATURES, {"loss_function": "MAE"}), "5_C2": (p.FEATURES_5, {"loss_function": "MAE"}),
    }
    secs, imp = {}, {}
    for name, (cols, extra) in models.items():
        s = time.perf_counter()
        m = p.fit_catboost(fit, dict(p.CATBOOST_PARAMS, **extra), cols)
        ev[f"pred_{name}"] = m.predict(p.catboost_frame(ev, cols))
        secs[name] = round(time.perf_counter() - s, 1)
        if name in ("5_nolag", "5_C1"):
            imp[name] = dict(sorted(zip(cols, m.get_feature_importance().round(2).tolist()), key=lambda kv: -kv[1])[:12])
        print(name, secs[name], flush=True)
    ev["pred_3_avg"] = ev[["pred_3", "pred_3_s1", "pred_3_s2"]].mean(axis=1)
    ev["pred_5_avg"] = ev[["pred_5", "pred_5_s1", "pred_5_s2"]].mean(axis=1)
    ev["pred_1"] = p.predict_stage1(ev)
    ev = add_elapsed(ev)
    keep = p.KEY + ["t_hour", "weather_class", "weather_kind", "event_target", "prior_target_s", p.TARGET,
                    "ratio_t0", "elapsed_target_h", "elapsed_t_h"] + [c for c in ev.columns if c.startswith("pred_")]
    ev[keep].to_parquet(OUT / "dev_pred_b.parquet", index=False)

    h3 = ev.loc[ev["horizon"] == 3]
    bad, clear = h3.loc[h3["weather_class"] == p.BAD_CLASS], h3.loc[h3["weather_class"] == "맑음"]
    comps = [("공식: 4 vs 3", "3", "4"), ("공식: 5 vs 3", "3", "5"),
             ("직전상태 뺌: 4 vs 3", "3_nolag", "4_nolag"), ("직전상태 뺌: 5 vs 3", "3_nolag", "5_nolag"),
             ("직전상태가 주는 몫: 3 vs 3_nolag", "3_nolag", "3"),
             ("시드1: 5 vs 3", "3_s1", "5_s1"), ("시드2: 5 vs 3", "3_s2", "5_s2"),
             ("S 시드 3개 평균: 5 vs 3", "3_avg", "5_avg"),
             ("C1 경과시간 입력: 5+ vs 3", "3", "5_C1"),
             ("C2 MAE 손실: 5 vs 3", "3_C2", "5_C2"),
             ("참고: 1단계(직전값) vs 3", "3", "1")]
    rows = [{"비교": n, "base": b, "new": c, **change(bad, clear, f"pred_{b}", f"pred_{c}")} for n, b, c in comps]
    judge = pd.DataFrame(rows)
    judge.round(4).to_csv(OUT / "b_judge_variants.csv", index=False, encoding="utf-8-sig")
    print(judge.round(3).to_string(), flush=True)

    # 2 지연 크기별
    def mins(g, col):
        return (g[col] - g[p.TARGET]) * g["prior_target_s"] / 60
    bins = [-np.inf, 0.9, 1.1, 1.3, 1.6, np.inf]
    labels = ["0.9배 미만(평소보다 빠름)", "0.9~1.1배(평소)", "1.1~1.3배", "1.3~1.6배", "1.6배 이상"]
    rows = []
    tot5 = mins(bad, "pred_5").abs().sum()
    for lab, g in bad.groupby(pd.cut(bad[p.TARGET], bins, labels=labels), observed=True):
        e3, e5 = mins(g, "pred_3"), mins(g, "pred_5")
        rows.append({"실제 지연": lab, "행": len(g), "행 비율": len(g) / len(bad), "오차 몫(5단계)": e5.abs().sum() / tot5,
                     "실제 평균": g[p.TARGET].mean(), "5단계 예측 평균": g["pred_5"].mean(),
                     "3단계 MAE 분": e3.abs().mean(), "5단계 MAE 분": e5.abs().mean(),
                     "치우침 분(5단계)": e5.mean(), "3→5 변화": e5.abs().mean() / e3.abs().mean() - 1,
                     "과소예측 비율": (g["pred_5"] < g[p.TARGET]).mean(),
                     "t에 이미 느림(ratio_t0≥1.2) 비율": (g["ratio_t0"] >= 1.2).mean()})
    size = pd.DataFrame(rows)
    size.round(4).to_csv(OUT / "b_by_delay_size.csv", index=False, encoding="utf-8-sig")
    print(size.round(3).to_string(), flush=True)

    # 3 경과시간별
    def lab_t(x):
        if pd.isna(x):
            return "사건 번호 없음(영향 시간)"
        if x < 0:
            return "t 뒤에 시작(관측으론 못 봄)"
        return "t 기준 0~2시간" if x < 3 else ("t 기준 3~5시간" if x < 6 else "t 기준 6시간 이상")
    rows = []
    order = ["t 뒤에 시작(관측으론 못 봄)", "t 기준 0~2시간", "t 기준 3~5시간", "t 기준 6시간 이상", "사건 번호 없음(영향 시간)"]
    lab = bad["elapsed_t_h"].map(lab_t)
    for k in order:
        g = bad.loc[lab == k]
        if g.empty:
            continue
        e3, e4, e5 = mins(g, "pred_3"), mins(g, "pred_4"), mins(g, "pred_5")
        rows.append({"경과(예측 시점 t 기준)": k, "행": len(g), "사건 수": g["event_target"].nunique(),
                     "행 비율": len(g) / len(bad), "실제 평균": g[p.TARGET].mean(),
                     "3단계 MAE 분": e3.abs().mean(), "4단계 MAE 분": e4.abs().mean(), "5단계 MAE 분": e5.abs().mean(),
                     "3→4 변화": e4.abs().mean() / e3.abs().mean() - 1, "3→5 변화": e5.abs().mean() / e3.abs().mean() - 1,
                     "C1 MAE 분": mins(g, "pred_5_C1").abs().mean(),
                     "3→C1 변화": mins(g, "pred_5_C1").abs().mean() / e3.abs().mean() - 1,
                     "치우침 분(5단계)": e5.mean()})
    elapsed = pd.DataFrame(rows)
    elapsed.round(4).to_csv(OUT / "b_by_elapsed.csv", index=False, encoding="utf-8-sig")
    print(elapsed.round(3).to_string(), flush=True)

    # 4 사건 하나 빼기 (5 vs 3)
    cl = bad["event_target"].astype("string").fillna("day:" + bad["date"].astype(str))
    rows = []
    for c in cl.unique():
        g = bad.loc[cl != c]
        one = bad.loc[cl == c]
        rows.append({"사건": c, "날짜": ",".join(sorted(one["date"].astype(str).unique()))[:40],
                     "종류": one["weather_kind"].iloc[0], "행": len(one),
                     "오차 몫(3단계)": mins(one, "pred_3").abs().sum() / mins(bad, "pred_3").abs().sum(),
                     "이 사건 3→5": fe.mae_min(one, "pred_5") / fe.mae_min(one, "pred_3") - 1,
                     "빼면 5 vs 3": fe.mae_min(g, "pred_5") / fe.mae_min(g, "pred_3") - 1})
    loo = pd.DataFrame(rows).sort_values("오차 몫(3단계)", ascending=False)
    loo.round(4).to_csv(OUT / "b_leave_one_event.csv", index=False, encoding="utf-8-sig")
    print(loo.round(3).to_string(), flush=True)

    (OUT / "b_run.json").write_text(json.dumps({"seconds": secs, "total": round(time.perf_counter() - t0, 1),
                                                "importance": imp, "rows": {"fit": len(fit), "dev": len(ev)}},
                                               ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
