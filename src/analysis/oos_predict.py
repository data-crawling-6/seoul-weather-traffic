"""
범위 밖 사례 예측 (A 담당) - 2022-08-08 강남 침수, 최종 모델로 한 번만

노션 '분석 설계 9.1 (선택)'. 학습에 쓰지 않은 날을 예측만 하고, 얼마나 · 왜 못 맞혔는지 실패 분석으로 쓴다.
모델은 final_eval.py --open-test와 같이 Train + Dev로 다시 학습한 0~5단계 (가중치 1배). Test 폴더는 읽지 않는다.
한 번 돌리면 logs/kmj/oos/oos_predicted.json이 남고, 이 파일이 있으면 다시 돌지 않는다 (결과를 보고 고치지 않으려고).

실행 (최종 모델이 정해진 뒤 한 번)
  python src/features/oos_features.py     # 먼저 (data/shared/oos/features_oos.parquet)
  python src/analysis/oos_predict.py
결과
  outputs/tables/kmj/oos_predictions.csv   도로 x 방향 x 날짜 x 목표 시각 x h 실제 · 단계별 예측
  outputs/tables/kmj/oos_metrics.csv       단계별 MAE (prediction.evaluate 형식)
  logs/kmj/oos/oos_predicted.json          실행 시각, 행 수, 걸린 시간 (잠금)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis import final_eval as fe  # noqa: E402
from src.analysis import prediction as p  # noqa: E402
from src.features import oos_features as O  # noqa: E402

LOCK_PATH = ROOT / "logs" / "kmj" / "oos" / "oos_predicted.json"
PRED_PATH = ROOT / "outputs" / "tables" / "kmj" / "oos_predictions.csv"
METRICS_PATH = ROOT / "outputs" / "tables" / "kmj" / "oos_metrics.csv"


def load_oos() -> pd.DataFrame:
    f = pd.read_parquet(O.OUT_PATH)
    for c in ["weather_class", "weather_kind", "road_id", "direction", "function_type", "season_kind"]:
        f[c] = f[c].astype(str)
    t_dt = pd.to_datetime(f["date"]) + pd.to_timedelta(f["t_hour"], unit="h")
    target_dt = pd.to_datetime(f["date"]) + pd.to_timedelta(f["target_hour"], unit="h")
    return p.add_forecast_aws(f, t_dt, target_dt,
                              pd.read_csv(O.OOS_DIR / "fcst_seoul_oos.csv"),
                              pd.read_csv(O.OOS_DIR / "aws_seoul_oos.csv"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, help="시험용: CatBoost 반복 수를 줄이고 결과 · 잠금 파일은 쓰지 않는다")
    args = ap.parse_args()
    if LOCK_PATH.exists() and not args.iterations:
        raise RuntimeError(f"이미 예측했습니다 ({LOCK_PATH.relative_to(ROOT)}). 다시 돌리지 않습니다.")

    started = time.perf_counter()
    oos = load_oos()
    fit = fe.load_all(include_test=False)          # Train + Dev만 (Test 폴더는 열지 않음)
    params = dict(p.CATBOOST_PARAMS, iterations=args.iterations) if args.iterations else None
    models, seconds = fe.fit_all(fit, params)
    pred = fe.predict_with(models, oos)
    ev = pred.loc[pred[p.TARGET].notna()]
    if args.iterations:   # 시험 실행은 오차 숫자를 보여 주지 않는다 (결과를 보고 고치지 않으려고)
        pred_cols = [f"pred_{s}" for s in fe.STAGES]
        print(f"시험 실행: 행 {len(pred)} · 정답 있는 행 {len(ev)} · 예측 빈값 {int(pred[pred_cols].isna().sum().sum())}. 저장하지 않았습니다.")
        return
    metrics = p.evaluate(ev, fe.STAGES)
    view = metrics.query("group_type == '전체'")[["stage", "horizon", "n_rows", "mae_min", "mae_ratio", "mean_y", "mean_pred"]]
    print(view.round(3).to_string(index=False))

    keep = p.KEY + ["road_name", "t_hour", "weather_class", "weather_kind", "prior_target_s", "prior_replaced_target",
                    p.TARGET, "precip_1h", "warn_rain"] + [f"pred_{s}" for s in fe.STAGES]
    PRED_PATH.parent.mkdir(parents=True, exist_ok=True)
    pred[keep].round(4).to_csv(PRED_PATH, index=False, encoding="utf-8-sig")
    metrics.round(4).to_csv(METRICS_PATH, index=False, encoding="utf-8-sig")
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOCK_PATH.write_text(json.dumps({
        "predicted_at": datetime.now(p.KST).isoformat(timespec="seconds"),
        "fit": "train + dev", "days": [d.strftime("%Y-%m-%d") for d in O.OOS_DAYS],
        "rows": int(len(pred)), "rows_with_target": int(len(ev)),
        "seconds": {**seconds, "total": round(time.perf_counter() - started, 1)},
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장: {PRED_PATH.relative_to(ROOT)}, {METRICS_PATH.relative_to(ROOT)}, {LOCK_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
