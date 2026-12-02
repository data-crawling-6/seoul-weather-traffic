"""
범위 밖 사례(2022-08-08) 실패 분석 (A 담당) - oos_predict.py가 저장한 예측만 읽는다 (모델은 다시 돌리지 않음)

h = 3에서 3단계(날씨 없음)와 5단계(최종 모델)를 시각별 · 도로별 · 실제 지연 크기별로 비교한다.
오차 = (예측 - 실제) x 입력용 평소 통행시간 / 60 (분). 치우침이 양수면 실제보다 막힌다고 예측.

실행
  python src/analysis/oos_failure.py
결과
  outputs/tables/kmj/oos_by_hour.csv   날짜 x 목표 시각: 실제 · 예측 평균 비율, MAE 분, 서울 ASOS 1시간 강수
  outputs/tables/kmj/oos_by_size.csv   실제 비율 구간(빠름 < 1, 1 ~ 1.3, 1.3 이상)별 MAE · 치우침
  outputs/tables/kmj/oos_by_road.csv   도로 x 방향: 5단계가 3단계보다 더 틀린 순서
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.oos_predict import PRED_PATH  # noqa: E402

TABLES = ROOT / "outputs" / "tables" / "kmj"
BASE, FINAL = "3_CatBoost", "5_CatBoost_예보"


def load() -> pd.DataFrame:
    d = pd.read_csv(PRED_PATH)
    d = d[d["y_ratio"].notna() & (d["horizon"] == 3)].copy()
    for s, k in [(BASE, "3"), (FINAL, "5")]:
        d[f"err{k}"] = (d[f"pred_{s}"] - d["y_ratio"]) * d["prior_target_s"] / 60
    return d


def summarize(g) -> pd.DataFrame:
    return pd.DataFrame({
        "행": g.size(),
        "실제 평균": g["y_ratio"].mean(),
        "3단계 예측 평균": g[f"pred_{BASE}"].mean(),
        "5단계 예측 평균": g[f"pred_{FINAL}"].mean(),
        "3단계 MAE 분": g["err3"].apply(lambda s: s.abs().mean()),
        "5단계 MAE 분": g["err5"].apply(lambda s: s.abs().mean()),
        "5단계 치우침 분": g["err5"].mean(),
    })


def main():
    d = load()
    by_hour = summarize(d.groupby(["date", "target_hour"])).join(
        d.groupby(["date", "target_hour"])["precip_1h"].first().rename("t 시점 강수 mm")).reset_index()
    size = pd.cut(d["y_ratio"], [-np.inf, 1.0, 1.3, np.inf], right=False, labels=["빠름 (< 1)", "1 ~ 1.3", "1.3 이상"])
    by_size = summarize(d.groupby(size, observed=True)).rename_axis("실제 비율").reset_index()
    by_road = summarize(d.groupby(["road_name", "direction"])).reset_index()
    by_road["5단계 - 3단계 MAE"] = by_road["5단계 MAE 분"] - by_road["3단계 MAE 분"]
    by_road = by_road.sort_values("5단계 - 3단계 MAE", ascending=False)

    TABLES.mkdir(parents=True, exist_ok=True)
    for name, t in [("oos_by_hour", by_hour), ("oos_by_size", by_size), ("oos_by_road", by_road)]:
        t.round(4).to_csv(TABLES / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(by_hour.round(3).to_string(index=False))
    print(by_size.round(3).to_string(index=False))
    print(by_road.head(8).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
