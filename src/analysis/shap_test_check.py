"""
SHAP Test 확인 (B 담당) - SHAP 해석 초안 v1(Dev)의 날씨 변수 방향이 Test에서도 유지되나

질문
  초안 v1은 Dev 모델(Train 학습, Dev 계산)로 '적설 · 특보 경과 시간은 빠르게, 비 예보 · AWS 강수는 느리게'를 말했다.
  Test를 연 뒤 같은 최종 모델(5단계 CatBoost, 가중치 1배)을 Train + Dev로 다시 학습하고(final_eval.py --open-test 와 같음),
  Test 시즌 행에서 같은 방식으로 SHAP을 계산해 순위 · 방향 · 일관성을 Dev 값과 나란히 둔다.
  새로 고르는 값은 없다. 해석은 Test를 연 뒤 확인용(탐색)이다.

방식 (shap_values.py 와 같다)
  h = 3 행만, 계절(겨울, 여름) x (악천후만, 전체 무작위 20,000행)
  일관성 = 평균 SHAP / 평균 |SHAP| (초안과 같은 정의). |일관성| >= 0.6 이면 방향을 말한다.

실행
  python src/analysis/shap_test_check.py          # Test를 연 뒤에만 (logs/kmj/final/test_opened.json)
결과
  outputs/tables/ljh/shap/shap_test_summary.csv     구분 x 변수: 평균 |SHAP|, 평균 SHAP, 순위 (Test)
  outputs/tables/ljh/shap/shap_dev_vs_test.csv      초안 날씨 변수: Dev 대 Test 순위 · 평균 SHAP · 일관성 · 방향 유지
  logs/ljh/shap_test_check/shap_test.json
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis import final_eval as fe  # noqa: E402
from src.analysis import prediction as p  # noqa: E402
from src.analysis import shap_values as sv  # noqa: E402

LOCK_PATH = ROOT / "logs" / "kmj" / "final" / "test_opened.json"
DEV_SUMMARY = ROOT / "outputs" / "tables" / "kmj" / "shap_summary.csv"
TABLE_DIR = ROOT / "outputs" / "tables" / "ljh" / "shap"
LOG_DIR = ROOT / "logs" / "ljh" / "shap_test_check"
CONSISTENT = 0.6

# 초안 v1 표에 나온 날씨 변수 (계절별)
DRAFT_VARS = {
    "winter x 악천후": ["snow_depth_cm", "warn_snow_hours", "temp_c", "precip_3h", "new_snow_3h_cm",
                      "fcst_pty_snow_regions", "aws_hm_mean"],
    "summer x 악천후": ["fcst_pty_rain_regions", "precip_3h", "aws_rn_hr1_max", "aws_rn_hr1_mean",
                      "aws_hm_mean", "warn_rain_hours"],
}


def direction(c: float) -> str:
    if not np.isfinite(c) or abs(c) < CONSISTENT:
        return "섞임"
    return "느리게" if c > 0 else "빠르게"


def compare(dev: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group, feats in DRAFT_VARS.items():
        for feat in feats:
            r = {"group": group, "feature": feat}
            for name, s in [("dev", dev), ("test", test)]:
                hit = s.loc[(s["group"] == group) & (s["feature"] == feat)]
                if hit.empty:
                    r.update({f"{name}_rank": np.nan, f"{name}_mean_abs": np.nan, f"{name}_mean": np.nan,
                              f"{name}_consistency": np.nan, f"{name}_n_rows": np.nan})
                    continue
                h = hit.iloc[0]
                r.update({f"{name}_rank": int(h["rank"]), f"{name}_mean_abs": h["mean_abs"], f"{name}_mean": h["mean"],
                          f"{name}_consistency": h["mean"] / h["mean_abs"] if h["mean_abs"] > 0 else np.nan,
                          f"{name}_n_rows": int(h["n_rows"])})
            r["dev_direction"] = direction(r["dev_consistency"])
            r["test_direction"] = direction(r["test_consistency"])
            r["same_direction"] = (np.sign(r["dev_mean"]) == np.sign(r["test_mean"])) if np.isfinite(r["test_mean"]) else False
            rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    if not LOCK_PATH.exists():
        raise RuntimeError("Test가 아직 열리지 않았습니다 (logs/kmj/final/test_opened.json 없음).")
    t0 = time.perf_counter()
    f = fe.load_all(include_test=True)
    fit, ev = fe.split(f, open_test=True)            # Train + Dev 학습, Test 계산
    cols = p.STAGE_COLS[sv.FINAL_STAGE]
    model = p.fit_catboost(fit, None, cols)          # 가중치 1배, CATBOOST_PARAMS 그대로
    fit_sec = round(time.perf_counter() - t0, 1)

    groups = sv.groups_of(ev)
    summary = sv.summarize({name: sv.shap_matrix(model, g, cols) for name, g in groups.items()})
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    summary.round(5).to_csv(TABLE_DIR / "shap_test_summary.csv", index=False, encoding="utf-8-sig")

    dev = pd.read_csv(DEV_SUMMARY, encoding="utf-8-sig")
    comp = compare(dev, summary)
    comp.round(4).to_csv(TABLE_DIR / "shap_dev_vs_test.csv", index=False, encoding="utf-8-sig")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "shap_test.json").write_text(json.dumps({
        "run_at": datetime.now(p.KST).isoformat(timespec="seconds"),
        "model": sv.FINAL_STAGE, "fit_sets": ["train", "dev"], "fit_rows": len(fit),
        "shap_seasons": sorted(ev["season"].astype(str).unique()),
        "catboost_params": p.CATBOOST_PARAMS, "weight": 1,
        "groups": {k: len(v) for k, v in groups.items()},
        "same_direction": int(comp["same_direction"].sum()), "draft_vars": len(comp),
        "seconds": {"fit": fit_sec, "total": round(time.perf_counter() - t0, 1)},
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    show = comp[["group", "feature", "dev_rank", "test_rank", "dev_mean", "test_mean",
                 "dev_consistency", "test_consistency", "dev_direction", "test_direction", "same_direction"]]
    print(show.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
