"""
10% 미달 원인을 Test에서도 같은 구분으로 (B 보충 분석, 12/5 Test를 연 뒤 한 번)

왜: 날씨 효과(h=3 악천후 분 MAE, 5단계 vs 3단계)가 Dev -5.6%에서 Test -2.8%로 줄었다.
    why_below10.py(Dev만)의 구분을 Test 전에 정해 두었고(보고서 why_below10_v1.md 제안 3), 같은 구분으로 한 번만 계산한다.

모델: A의 final_eval.py와 같은 함수 · 같은 설정 (CatBoost 800회, 시드 0, 가중치 1배)
  Dev  = Train으로 학습 → Dev 평가 (A 연습 모드와 같음)
  Test = Train + Dev로 학습 → Test 평가 (A --open-test와 같음)
  A의 Test 예측 저장 파일(data/derived/final/test_predictions.parquet)은 A 컴퓨터에만 있어서 다시 학습한다.
  먼저 A 숫자가 재현되는지 확인한다: 5 vs 3 변화(Dev -5.65%, Test -2.76%), Test 5단계 예측 = 팀 공유 예측 파일.
  새로 고른 모델 · 입력 · 임계값은 없다.

구분 (Test 전에 정한 것)
  지연 크기 (실제 비율 구간) · 사건 시작 뒤 경과 시간 (예측 시점 t 기준) · 눈 / 비 · 출근 / 퇴근 · 사건 하나 빼기

실행
  python src/analysis/why10_test.py            # 예측을 이미 만들었으면 다시 쓰고, 없으면 학습 (5분 안팎)
  python src/analysis/why10_test.py --refit    # 다시 학습
결과
  outputs/tables/ljh/why10_test/*.csv, 그림 outputs/figures/ljh/why10_test/why10_test_v1.png
  예측 사본 outputs/tables/ljh/why10_test/*_pred_b.parquet (깃에 안 올림)
  logs/ljh/why10_test/why10_test.json
"""
from __future__ import annotations

import argparse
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
from src.io_utils import load_processed  # noqa: E402

KST = timezone(timedelta(hours=9))
LOCK_PATH = ROOT / "logs" / "kmj" / "final" / "test_opened.json"
SHARED_TEST = ROOT / "data" / "shared" / "holdout" / "prediction_test_holdout.parquet"
A_JUDGE = {"dev": ROOT / "outputs/tables/kmj/final_practice_judge.csv", "test": ROOT / "outputs/tables/kmj/final_test_judge.csv"}
TABLE_DIR = ROOT / "outputs" / "tables" / "ljh" / "why10_test"
FIG_DIR = ROOT / "outputs" / "figures" / "ljh" / "why10_test"
LOG_DIR = ROOT / "logs" / "ljh" / "why10_test"
SET_NAME = {"dev": "Dev", "test": "Test"}
STAGES = {"3": "3_CatBoost", "5": "5_CatBoost_예보"}

SIZE_BINS = [-np.inf, 0.9, 1.1, 1.3, 1.6, np.inf]
SIZE_LABELS = ["0.9배 미만(평소보다 빠름)", "0.9~1.1배(평소)", "1.1~1.3배", "1.3~1.6배", "1.6배 이상"]
ELAPSED_ORDER = ["t 뒤에 시작(관측으론 못 봄)", "t 기준 0~2시간", "t 기준 3~5시간", "t 기준 6시간 이상", "사건 번호 없음(영향 시간)"]


def predictions(mode: str, refit: bool) -> tuple[pd.DataFrame, dict]:
    path = TABLE_DIR / f"{mode}_pred_b.parquet"
    if path.exists() and not refit:
        return pd.read_parquet(path), {"reused": str(path.relative_to(ROOT))}
    f = fe.load_all(include_test=(mode == "test"))
    fit, ev = fe.split(f, open_test=(mode == "test"))
    assert (ev["model_set"] == mode).all()
    secs = {}
    for k, stage in STAGES.items():
        s = time.perf_counter()
        cols = p.STAGE_COLS[stage]
        m = p.fit_catboost(fit, None, cols)                   # final_eval.fit_all 과 같은 호출
        ev[f"pred_{k}"] = m.predict(p.catboost_frame(ev, cols))
        secs[stage] = round(time.perf_counter() - s, 1)
        print(f"  {mode} {stage} {secs[stage]}초", flush=True)
    keep = p.KEY + ["t_hour", "season", "weather_class", "weather_kind", "event_target", "prior_target_s", p.TARGET,
                    "ratio_t0", "pred_3", "pred_5"]
    ev = ev[keep].copy()
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    ev.to_parquet(path, index=False)
    return ev, {"fit_rows": len(fit), "eval_rows": len(ev), "seconds": secs}


def add_elapsed(ev: pd.DataFrame, mode: str) -> pd.DataFrame:
    e = load_processed("weather_events", include_test=(mode == "test"))
    start = pd.to_datetime(e.drop_duplicates("event_id").set_index("event_id")["start"])
    t_dt = pd.to_datetime(ev["date"]) + pd.to_timedelta(ev["t_hour"], unit="h")
    st = pd.to_numeric(ev["event_target"], errors="coerce").map(start)
    return ev.assign(elapsed_t_h=((t_dt - st).dt.total_seconds() / 3600).to_numpy())


def elapsed_label(x: float) -> str:
    if pd.isna(x):
        return ELAPSED_ORDER[4]
    if x < 0:
        return ELAPSED_ORDER[0]
    return ELAPSED_ORDER[1] if x < 3 else (ELAPSED_ORDER[2] if x < 6 else ELAPSED_ORDER[3])


def err_min(g: pd.DataFrame, col: str) -> pd.Series:
    return (g[col] - g[p.TARGET]) * g["prior_target_s"] / 60


def part_row(g: pd.DataFrame, bad: pd.DataFrame) -> dict:
    """한 구분의 행 비율 · 개선 몫 · 3→5 변화"""
    e3, e5 = err_min(g, "pred_3").abs(), err_min(g, "pred_5").abs()
    t3, t5 = err_min(bad, "pred_3").abs().sum(), err_min(bad, "pred_5").abs().sum()
    return {"행": len(g), "사건 수": g["event_target"].nunique(), "행 비율": len(g) / len(bad),
            "오차 몫(3단계)": e3.sum() / t3,
            "개선 몫": (e3.sum() - e5.sum()) / (t3 - t5) if t3 != t5 else np.nan,   # 전체 개선(분 합) 중 이 구분 몫
            "실제 평균": g[p.TARGET].mean(), "5단계 예측 평균": g["pred_5"].mean(),
            "3단계 MAE 분": e3.mean(), "5단계 MAE 분": e5.mean(), "3→5 변화": e5.mean() / e3.mean() - 1,
            "치우침 분(5단계)": err_min(g, "pred_5").mean()}


def breakdowns(ev: pd.DataFrame, mode: str) -> dict[str, pd.DataFrame]:
    h3 = ev[ev["horizon"] == 3]
    bad = h3[h3["weather_class"] == p.BAD_CLASS].copy()
    clear = h3[h3["weather_class"] == "맑음"]
    name = SET_NAME[mode]
    lo, hi = fe.event_bootstrap(bad, "pred_3", "pred_5")
    judge = pd.DataFrame([{"set": name, "악천후 행": len(bad), "악천후 사건": bad["event_target"].nunique(),
                           "악천후 날짜": bad["date"].nunique(),
                           "3단계 MAE 분": fe.mae_min(bad, "pred_3"), "5단계 MAE 분": fe.mae_min(bad, "pred_5"),
                           "악천후 변화": fe.mae_min(bad, "pred_5") / fe.mae_min(bad, "pred_3") - 1, "lo": lo, "hi": hi,
                           "맑음 변화": fe.mae_min(clear, "pred_5") / fe.mae_min(clear, "pred_3") - 1}])
    out = {"judge": judge}
    bad["size"] = pd.cut(bad[p.TARGET], SIZE_BINS, labels=SIZE_LABELS)
    bad["elapsed"] = bad["elapsed_t_h"].map(elapsed_label)
    bad["block"] = np.where(bad["target_hour"] < 12, "출근", "퇴근")
    for key, col, order in [("size", "size", SIZE_LABELS), ("elapsed", "elapsed", ELAPSED_ORDER),
                            ("kind", "weather_kind", ["눈", "비"]), ("block", "block", ["출근", "퇴근"]),
                            ("season", "season", sorted(bad["season"].unique()))]:
        rows = [{"set": name, "구분": k, **part_row(bad[bad[col].astype(str) == k], bad)}
                for k in order if (bad[col].astype(str) == k).any()]
        out[key] = pd.DataFrame(rows)
    cl = bad["event_target"].astype("string").fillna("day:" + bad["date"].astype(str))
    rows = []
    for c in cl.unique():
        one, rest = bad[cl == c], bad[cl != c]
        rows.append({"set": name, "사건": c, "날짜": ",".join(sorted(one["date"].astype(str).unique()))[:40],
                     "종류": one["weather_kind"].iloc[0], "행": len(one),
                     "오차 몫(3단계)": err_min(one, "pred_3").abs().sum() / err_min(bad, "pred_3").abs().sum(),
                     "이 사건 3→5": fe.mae_min(one, "pred_5") / fe.mae_min(one, "pred_3") - 1,
                     "빼면 5 vs 3": fe.mae_min(rest, "pred_5") / fe.mae_min(rest, "pred_3") - 1})
    out["loo"] = pd.DataFrame(rows).sort_values("오차 몫(3단계)", ascending=False)
    return out


def reproduce(ev: pd.DataFrame, mode: str, judge: pd.DataFrame) -> dict:
    a = pd.read_csv(A_JUDGE[mode], encoding="utf-8-sig")
    a_change = float(a.loc[a["stage"] == STAGES["5"], "bad_change"].iloc[0])
    info = {"A_bad_change": a_change, "B_bad_change": round(float(judge["악천후 변화"].iloc[0]), 4)}
    if mode == "test":
        s = pd.read_parquet(SHARED_TEST, columns=p.KEY + ["pred_ratio"])
        s["date"] = pd.to_datetime(s["date"])
        e = ev.assign(date=pd.to_datetime(ev["date"]))
        for col in ["road_id", "direction"]:
            s[col], e[col] = s[col].astype(str), e[col].astype(str)
        s["target_hour"], e["target_hour"] = s["target_hour"].astype(int), e["target_hour"].astype(int)
        m = e.merge(s, on=p.KEY, how="inner", validate="one_to_one")
        info.update({"shared_rows_matched": len(m), "shared_max_abs_diff": float((m["pred_5"] - m["pred_ratio"]).abs().max())})
    info["reproduced"] = abs(info["A_bad_change"] - info["B_bad_change"]) < 0.002 and info.get("shared_max_abs_diff", 0) < 1e-3
    return info


def figure(tabs: dict[str, pd.DataFrame], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for name in ["Malgun Gothic", "AppleGothic", "NanumGothic"]:
        if any(name in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False
    colors = {"Dev": "#9c9c9c", "Test": "#257de0"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, key, title in [(axes[0], "size", "실제 지연 크기별"), (axes[1], "elapsed", "사건 시작 뒤 경과 (예측 시점 t 기준)")]:
        d = tabs[key]
        cats = list(dict.fromkeys(d["구분"]))
        x = np.arange(len(cats))
        for i, s in enumerate(["Dev", "Test"]):
            g = d[d["set"] == s].set_index("구분").reindex(cats)
            ax.bar(x + (i - 0.5) * 0.38, g["3→5 변화"] * 100, 0.38, color=colors[s], label=s)
            for xi, (v, share) in enumerate(zip(g["3→5 변화"], g["행 비율"])):
                if pd.notna(v):
                    ax.text(xi + (i - 0.5) * 0.38, v * 100 + (0.6 if v >= 0 else -0.6), f"{share:.0%}", ha="center",
                            va="bottom" if v >= 0 else "top", fontsize=7.5, color="#666666")
        ax.axhline(0, color="#191919", lw=0.8)
        ax.axhline(-10, color="#dc3c3d", lw=0.8, ls="--")
        ax.set_xticks(x, [c.replace("(", "\n(") for c in cats], fontsize=8)
        ax.set_ylabel("5단계 vs 3단계 분 MAE 변화 (%)")
        ax.set_title(title, loc="left", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    j = tabs["judge"].set_index("set")
    fig.suptitle(f"날씨 효과(h=3 악천후): Dev {j.loc['Dev', '악천후 변화']:+.1%} → Test {j.loc['Test', '악천후 변화']:+.1%}. "
                 "막대 위 숫자 = 그 구간 행 비율", x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.005, "모델 · 설정은 A final_eval 그대로 (Dev: Train 학습, Test: Train+Dev 학습). 빨간 점선 = 목표 -10%.",
             fontsize=7.5, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refit", action="store_true", help="저장된 예측이 있어도 다시 학습")
    args = ap.parse_args()
    if not LOCK_PATH.exists():
        raise RuntimeError("Test가 아직 열리지 않았습니다 (logs/kmj/final/test_opened.json 없음).")
    t0 = time.perf_counter()
    tabs: dict[str, list] = {}
    log = {"run_at": datetime.now(KST).isoformat(timespec="seconds"), "catboost_params": p.CATBOOST_PARAMS}
    for mode in ["dev", "test"]:        # dev 먼저 (test 는 Test 시즌까지 읽는다)
        ev, info = predictions(mode, args.refit)
        ev = add_elapsed(ev, mode)
        b = breakdowns(ev, mode)
        info["reproduce"] = reproduce(ev, mode, b["judge"])
        print(mode, info["reproduce"], flush=True)
        log[mode] = info
        for k, v in b.items():
            tabs.setdefault(k, []).append(v)
    tabs = {k: pd.concat(v, ignore_index=True) for k, v in tabs.items()}
    for k, v in tabs.items():
        v.round(4).to_csv(TABLE_DIR / f"why10_test_{k}.csv", index=False, encoding="utf-8-sig")
        print(f"== {k}\n{v.round(3).to_string(index=False)}", flush=True)
    figure(tabs, FIG_DIR / "why10_test_v1.png")
    log["seconds"] = round(time.perf_counter() - t0, 1)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "why10_test.json").write_text(json.dumps(log, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
