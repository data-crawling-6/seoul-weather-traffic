"""
평균 오차와 큰 지연 포착을 한 표로 (B 보충 분석, Dev 새 계산 + 이미 만든 Test · 2022-08 표 모으기 · 공식 결과 아님)

왜
  A의 목표는 '악천후 평균 MAE 10% 감소'였고 Test에서 -2.8%로 미달했다. 그런데 서비스 목표는 '큰 정체를 미리 알리기'다.
  평균 MAE는 빨라진 시간 · 작은 오차에 크게 좌우되어, 날씨 입력이 큰 지연을 더 잡는지는 따로 봐야 한다.
  goal_gap_plan_v1.md 남은 방안 4번 (평균 MAE와 함께 큰 지연 포착률 · 분위수 오차).

① Dev 새 계산 (A final_eval 연습 모드와 같은 데이터 · 모델: Train 학습, Dev 평가, CatBoost 가중치 1배)
  단계: 0 평소값 · 1 직전 상태 · 3 CatBoost(날씨 없음) · 5 CatBoost(날씨 + 예보 · AWS, 최종)
  지표 (h = 1 · 3, 날씨 전체 · 악천후 · 맑음)
    mae_min          평균 절대 오차 (분)
    p90_err_min      절대 오차 90번째 백분위 (분). 큰 오차 쪽
    big_recall       실제 1.3배 이상 지연 가운데 예측도 1.3배 이상인 비율 (A만으로 큰 지연을 잡는 비율)
    big_precision    예측 1.3배 이상 가운데 실제도 1.3배 이상인 비율
    big_under_min    실제 1.3배 이상 지연에서 덜 예측한 분 평균 (실제 - 예측, 분)
  기준은 돌리기 전에 정함: 5단계가 3단계보다 big_recall 이 높고 big_under_min 이 작으면
  '평균 MAE로는 작게 보여도 큰 지연 쪽에서는 날씨 입력이 돕는다'로 적는다. 아니면 '큰 지연 쪽에서도 차이 없음'.

② 이미 만든 표 모으기 (새로 계산하지 않음)
  Test   outputs/tables/kmj/final_test_judge.csv (A 평균 MAE 변화) · outputs/tables/ljh/combined/combined_test_summary.csv
         (같은 경보량에서 A만 · A+B · 특보의 큰 지연 포착률, 악천후)
  2022-08 outputs/tables/ljh/oos_summer2022/oos2022_judge.csv · oos2022_alert_summary.csv (E0 · E1)

실행
  python src/analysis/metric_review.py      # 모델 4개 학습, 수 분
결과
  outputs/tables/ljh/metric_review/metric_review_dev.csv    ① 단계 × h × 날씨 지표
  outputs/tables/ljh/metric_review/metric_review_all.csv    ② 평균 오차와 큰 지연 포착을 한 표로 (Dev · Test · 2022-08)
  logs/ljh/metric_review/metric_review.json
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
TABLE_DIR = ROOT / "outputs" / "tables" / "ljh" / "metric_review"
LOG_PATH = ROOT / "logs" / "ljh" / "metric_review" / "metric_review.json"
A_DEV_JUDGE = ROOT / "outputs" / "tables" / "kmj" / "final_practice_judge.csv"
A_TEST_JUDGE = ROOT / "outputs" / "tables" / "kmj" / "final_test_judge.csv"
COMBINED = ROOT / "outputs" / "tables" / "ljh" / "combined"
OOS = ROOT / "outputs" / "tables" / "ljh" / "oos_summer2022"
STAGES = {"0_평소값": "pred_0_평소값", "1_직전상태": "pred_1_직전상태", "3_CatBoost": "pred_3_CatBoost",
          "5_CatBoost_예보": "pred_5_CatBoost_예보"}


def metrics(g: pd.DataFrame, col: str) -> dict:
    err = (g[col] - g[p.TARGET]).abs() * g["prior_target_s"] / 60
    big = g[p.TARGET] >= p.BIG_DELAY
    pred_big = g[col] >= p.BIG_DELAY
    under = ((g.loc[big, p.TARGET] - g.loc[big, col]) * g.loc[big, "prior_target_s"] / 60)
    return {"mae_min": float(err.mean()), "p90_err_min": float(err.quantile(0.9)),
            "big_rows": int(big.sum()), "big_recall": float((big & pred_big).sum() / max(big.sum(), 1)),
            "big_precision": float((big & pred_big).sum() / max(pred_big.sum(), 1)),
            "big_under_min": float(under.mean()) if len(under) else np.nan}


def dev_table(ev: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for h in (1, 3):
        for weather in ["전체", p.BAD_CLASS, "맑음"]:
            g = ev[ev["horizon"].eq(h) & (ev["weather_class"].eq(weather) if weather != "전체" else True)]
            for stage, col in STAGES.items():
                rows.append({"horizon": h, "weather": weather, "stage": stage, "rows": len(g), **metrics(g, col)})
    return pd.DataFrame(rows)


def verdict(dev: pd.DataFrame) -> dict:
    out = {}
    for h in (1, 3):
        s = dev[(dev["horizon"] == h) & (dev["weather"] == p.BAD_CLASS)].set_index("stage")
        a, b = s.loc["3_CatBoost"], s.loc["5_CatBoost_예보"]
        helps = bool(b["big_recall"] > a["big_recall"] and b["big_under_min"] < a["big_under_min"])
        out[f"h{h}"] = {"mae_change": float(b["mae_min"] / a["mae_min"] - 1),
                        "p90_change": float(b["p90_err_min"] / a["p90_err_min"] - 1),
                        "big_recall_3": float(a["big_recall"]), "big_recall_5": float(b["big_recall"]),
                        "big_under_3": float(a["big_under_min"]), "big_under_5": float(b["big_under_min"]),
                        "verdict": "큰 지연 쪽에서는 날씨 입력이 돕는다" if helps else "큰 지연 쪽에서도 차이 없음"}
    return out


def collect(dev: pd.DataFrame) -> pd.DataFrame:
    """평균 오차(A 5단계 vs 3단계)와 큰 지연 포착(같은 경보량)을 범위마다 한 줄로."""
    rows = []
    for name, judge, comb in [("Dev (2024-25 겨울 · 2025 여름)", A_DEV_JUDGE, COMBINED / "combined_dev_summary.csv"),
                              ("Test (2025-26 겨울 · 2026 여름, 공식)", A_TEST_JUDGE, COMBINED / "combined_test_summary.csv")]:
        j = pd.read_csv(judge, encoding="utf-8-sig").set_index("stage").loc["5_CatBoost_예보"]
        c = pd.read_csv(comb, encoding="utf-8-sig")
        c = c[(c["rule"] == "특보와 같은 경보량") & (c["scope_season"] == "전체 시즌") & (c["scope_weather"] == "악천후")]
        for _, r in c.iterrows():
            rows.append({"범위": name, "시차": f"{int(r['horizon'])}시간 전",
                         "A 평균 MAE 변화 (5 vs 3단계, 3시간 전)": float(j["bad_change"]),
                         "A 평균 MAE 95% 구간": f"[{j['bad_change_lo']:+.3f}, {j['bad_change_hi']:+.3f}]",
                         "큰 지연 수": int(r["big_rows"]), "A만 포착률": float(r["A_recall"]),
                         "A+B 포착률": float(r["A_or_B_recall"]), "같은 양 특보 포착률": float(r["warning_recall"]),
                         "비교": "A만 · A+B · 특보 (같은 경보량)"})
    if (OOS / "oos2022_judge.csv").exists():
        j = pd.read_csv(OOS / "oos2022_judge.csv", encoding="utf-8-sig")
        j = j[(j["stage"] == "5_CatBoost_예보") & (j["범위"] == "8월 전체")].iloc[0]
        a = pd.read_csv(OOS / "oos2022_alert_summary.csv", encoding="utf-8-sig")
        a = a[a["범위"].str.contains("8월 평일 전체") & (a["날씨"] == "악천후")]
        for _, r in a.iterrows():
            rows.append({"범위": "2022-08 평일 (연구 기간 밖 추가 검증)", "시차": r["시차"],
                         "A 평균 MAE 변화 (5 vs 3단계, 3시간 전)": float(j["bad_change"]),
                         "A 평균 MAE 95% 구간": f"[{j['bad_change_lo']:+.3f}, {j['bad_change_hi']:+.3f}]",
                         "큰 지연 수": int(r["실제 큰 지연 수"]), "A만 포착률": np.nan,
                         "A+B 포착률": float(r["E1 포착률"]), "같은 양 특보 포착률": np.nan,
                         "E0 포착률": float(r["E0 포착률"]), "비교": "A+B 안에서 E0 vs E1 (같은 경보 수)"})
    out = pd.DataFrame(rows)
    # Dev 새 계산: A 혼자 1.3배 이상이라고 예측해서 잡은 비율 (3단계 vs 5단계)
    for h in (1, 3):
        s = dev[(dev["horizon"] == h) & (dev["weather"] == p.BAD_CLASS)].set_index("stage")
        m = (out["범위"].str.startswith("Dev")) & (out["시차"] == f"{h}시간 전")
        out.loc[m, "Dev A 예측 1.3배 이상 포착 3단계"] = float(s.loc["3_CatBoost", "big_recall"])
        out.loc[m, "Dev A 예측 1.3배 이상 포착 5단계"] = float(s.loc["5_CatBoost_예보", "big_recall"])
        out.loc[m, "Dev 오차 90% 3단계(분)"] = float(s.loc["3_CatBoost", "p90_err_min"])
        out.loc[m, "Dev 오차 90% 5단계(분)"] = float(s.loc["5_CatBoost_예보", "p90_err_min"])
    return out


def main() -> None:
    t0 = time.perf_counter()
    f = fe.load_all(include_test=False)
    fit, ev = fe.split(f, open_test=False)
    print(f"Train {len(fit):,}행 · Dev {len(ev):,}행", flush=True)
    ev, seconds = fe.predict_all(fit, ev)
    dev = dev_table(ev)
    # 재현 확인: A Dev 판정표의 h = 3 악천후 MAE (3 · 5단계)
    a = pd.read_csv(A_DEV_JUDGE, encoding="utf-8-sig").set_index("stage").loc["5_CatBoost_예보"]
    s = dev[(dev["horizon"] == 3) & (dev["weather"] == p.BAD_CLASS)].set_index("stage")
    reproduce = {"A_bad_mae_3": float(a["bad_mae_base"]), "A_bad_mae_5": float(a["bad_mae"]),
                 "here_bad_mae_3": float(s.loc["3_CatBoost", "mae_min"]),
                 "here_bad_mae_5": float(s.loc["5_CatBoost_예보", "mae_min"])}
    reproduce["matches"] = bool(abs(reproduce["here_bad_mae_3"] - reproduce["A_bad_mae_3"]) < 0.005
                                and abs(reproduce["here_bad_mae_5"] - reproduce["A_bad_mae_5"]) < 0.005)
    allt = collect(dev)
    ver = verdict(dev)

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    dev.to_csv(TABLE_DIR / "metric_review_dev.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    allt.to_csv(TABLE_DIR / "metric_review_all.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    log = {"run_at": datetime.now(KST).isoformat(timespec="seconds"), "train_rows": int(len(fit)), "dev_rows": int(len(ev)),
           "reproduce_A_dev": reproduce, "verdict": ver, "train_seconds": seconds,
           "total_seconds": round(time.perf_counter() - t0, 1),
           "note": "Test 이후 보충 분석. Dev만 새로 계산하고 Test · 2022-08은 이미 만든 표를 모은다. 공식 결과를 바꾸지 않는다."}
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(dev.round(3).to_string(index=False))
    print(allt.round(3).T.to_string())
    print(json.dumps({"reproduce": reproduce, "verdict": ver}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
