"""
팀에 넘기는 도로별 예측값 표 (A -> C 사례 비교와 지도, B 해석)

prediction.py가 만든 Dev 행별 예측(data/derived/prediction/dev_predictions.parquet)에서
최종 후보 모델(5단계 CatBoost, 가중치 1배)만 골라 읽기 쉬운 열로 바꾼다.
모델은 Train으로만 학습했고 값은 Dev 시즌(2024-25 겨울, 2025 여름)뿐이다. Test는 열지 않았다.

열
  date, target_hour       예측하는 시각 (target_hour = 8이면 07~08시 평균)
  horizon, t_hour         몇 시간 전에 예측했나, 예측한 시각 (t_hour = target_hour - horizon)
  road_id, road_name, direction
  season, weather_class, weather_kind   평가 구분 (입력에는 쓰지 않음)
  prior_tt_min            입력용 평소 통행시간 (그날 이전 28일 맑은 평일 중앙값, 분)
  actual_ratio, pred_ratio      실제, 예측 통행시간 / 평소 통행시간
  actual_delay_min, pred_delay_min   평소보다 몇 분 더 걸리나 (음수면 더 빠름)
  abs_error_min           |예측 - 실제| (분)

실행
  python src/analysis/prediction.py        # 먼저 (dev_predictions.parquet 만들기)
  python src/analysis/prediction_share.py
  python src/analysis/prediction_share.py --test   # Test를 연 뒤 (final_eval.py --open-test 결과로 사례 검증용 표)
결과
  data/shared/train_dev/prediction_dev_train_dev.parquet
  data/shared/holdout/prediction_test_holdout.parquet   (--test: Train + Dev로 학습한 Test 예측, 열은 같음)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis import prediction as p  # noqa: E402
from src.io_utils import load_processed  # noqa: E402

FINAL_STAGE = "5_CatBoost_예보"
OUT_PATH = ROOT / "data" / "shared" / "train_dev" / "prediction_dev_train_dev.parquet"
TEST_PRED_PATH = ROOT / "data" / "derived" / "final" / "test_predictions.parquet"   # final_eval.py --open-test 결과
TEST_OUT_PATH = ROOT / "data" / "shared" / "holdout" / "prediction_test_holdout.parquet"
SEASONS = {"dev": {"2024-25_winter", "2025_summer"}, "test": {"2025-26_winter", "2026_summer"}}


def share_table(pred: pd.DataFrame, names: pd.DataFrame, stage: str = FINAL_STAGE) -> pd.DataFrame:
    prior_min = pred["prior_target_s"] / 60
    out = pd.DataFrame({
        "date": pd.to_datetime(pred["date"]),
        "target_hour": pred["target_hour"],
        "horizon": pred["horizon"],
        "t_hour": pred["target_hour"] - pred["horizon"],
        "road_id": pred["road_id"].astype(str),
        "direction": pred["direction"].astype(str),
        "season": pred["season"].astype(str),
        "weather_class": pred["weather_class"].astype(str),
        "weather_kind": pred["weather_kind"].astype(str),
        "prior_tt_min": prior_min,
        "actual_ratio": pred[p.TARGET],
        "pred_ratio": pred[f"pred_{stage}"],
    })
    out["actual_delay_min"] = (out["actual_ratio"] - 1) * prior_min
    out["pred_delay_min"] = (out["pred_ratio"] - 1) * prior_min
    out["abs_error_min"] = (out["pred_delay_min"] - out["actual_delay_min"]).abs()
    out = out.merge(names, on="road_id", how="left")
    cols = ["date", "target_hour", "horizon", "t_hour", "road_id", "road_name", "direction", "season",
            "weather_class", "weather_kind", "prior_tt_min", "actual_ratio", "pred_ratio",
            "actual_delay_min", "pred_delay_min", "abs_error_min"]
    return out[cols].sort_values(["date", "target_hour", "horizon", "road_id", "direction"]).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="Test 예측(final_eval.py --open-test 결과)으로 만든다")
    args = ap.parse_args()
    which = "test" if args.test else "dev"
    src, out_path = (TEST_PRED_PATH, TEST_OUT_PATH) if args.test else (p.PRED_PATH, OUT_PATH)
    if not src.exists():
        raise FileNotFoundError(f"{src.relative_to(ROOT)} 가 없습니다."
                                + (" 먼저 final_eval.py --open-test 를 실행하세요." if args.test else ""))
    pred = pd.read_parquet(src)
    if not set(pred["season"].astype(str)) <= SEASONS[which]:
        raise RuntimeError(f"{which} 시즌이 아닌 행이 있습니다.")
    names = load_processed("features", columns=["road_id", "road_name", "season"])   # 도로 이름은 Train · Dev 표에서
    names = names[["road_id", "road_name"]].astype(str).drop_duplicates("road_id")
    out = share_table(pred, names)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.round(4).to_parquet(out_path, index=False)
    print(f"{len(out):,}행 저장: {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
