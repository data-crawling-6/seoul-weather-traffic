"""
사례 검증 (A 담당) - 큰 사건 하루를 '그 시각에 예측했다면' 기준으로 본다

노션 '분석 설계 10.1'. 도로별 예측 공유 표(prediction_share.py, 5단계 CatBoost)에서 사건 날의 출퇴근 행만 골라
예측 시각(t)별로 실제 · 예측 통행시간(분)을 비교한다.

사례 (모델은 h = 1 · 3, 목표 시각 8 · 9 · 18 · 19 · 20시만 있다)
  Test 2025-12-04(목) 폭설 퇴근: 15시 기준(-> 18시) · 17시 기준(-> 18 · 20시). 노션 10.1 그대로
  Test 2026-07-14(화) 호우 퇴근 · 07-15(수) 출근: 노션 10.1의 14시 · 04시 기준은 3시간 뒤가 17 · 07시라 목표 시각이 아니다.
       같은 방식으로 15 · 17시(-> 18 · 20시), 05 · 06시(-> 08 · 09시)로 본다 (12/2 A 제안, Test 열기 전에 노션 10.1 수정)
  연습 Dev 2024-11-27(수) 폭설 퇴근 · 11-28(목) 출근: 같은 시각으로 코드를 미리 확인한다

  --test는 Test를 연 뒤(logs/kmj/final/test_opened.json이 있을 때)만 holdout 표를 읽는다.

실행
  python src/analysis/case_check.py            # 연습 (Dev)
  python src/analysis/case_check.py --test     # Test를 연 뒤
결과 (mode = practice / test)
  outputs/tables/kmj/case_{mode}_summary.csv   사례 x 예측 시각 x 목표 시각: 서울 합계 실제 · 예측 분, MAE 분, 비율 평균
  outputs/tables/kmj/case_{mode}_roads.csv     사례 x 목표 시각: 실제 지연 상위 20 도로 · 방향과 예측 지연 순위 (C 사례 비교용)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEV_TABLE = ROOT / "data" / "shared" / "train_dev" / "prediction_dev_train_dev.parquet"
TEST_TABLE = ROOT / "data" / "shared" / "holdout" / "prediction_test_holdout.parquet"
TEST_LOCK = ROOT / "logs" / "kmj" / "final" / "test_opened.json"
OUT_DIR = ROOT / "outputs" / "tables" / "kmj"
TOP_N = 20

# (사례 이름, 날짜, 예측 시각 t 목록)
CASES = {
    "practice": [
        ("2024-11-27 폭설 퇴근", "2024-11-27", [15, 17]),
        ("2024-11-28 폭설 다음 날 출근", "2024-11-28", [5, 6]),
    ],
    "test": [
        ("2025-12-04 폭설 퇴근", "2025-12-04", [15, 17]),
        ("2026-07-14 호우 퇴근", "2026-07-14", [15, 17]),
        ("2026-07-15 호우 다음 날 출근", "2026-07-15", [5, 6]),
    ],
}


def load(mode: str) -> pd.DataFrame:
    if mode == "test":
        if not TEST_LOCK.exists():
            raise RuntimeError("Test를 아직 열지 않았습니다. final_eval.py --open-test 뒤에 실행하세요.")
        path = TEST_TABLE
    else:
        path = DEV_TABLE
    f = pd.read_parquet(path)
    f["date"] = pd.to_datetime(f["date"])
    f["actual_min"] = f["prior_tt_min"] * f["actual_ratio"]
    f["pred_min"] = f["prior_tt_min"] * f["pred_ratio"]
    return f


def case_rows(f: pd.DataFrame, date: str, t_hours: list[int]) -> pd.DataFrame:
    return f.loc[(f["date"] == pd.Timestamp(date)) & f["t_hour"].isin(t_hours)]


def summary(rows: pd.DataFrame) -> pd.DataFrame:
    ok = rows.loc[rows["actual_ratio"].notna()]
    g = ok.groupby(["t_hour", "target_hour", "horizon"])
    out = g.agg(roads=("road_id", "size"), actual_total_min=("actual_min", "sum"), pred_total_min=("pred_min", "sum"),
                prior_total_min=("prior_tt_min", "sum"), mae_min=("abs_error_min", "mean"),
                actual_ratio_mean=("actual_ratio", "mean"), pred_ratio_mean=("pred_ratio", "mean"),
                weather_class=("weather_class", "first")).reset_index()
    out["total_error_pct"] = 100 * (out["pred_total_min"] / out["actual_total_min"] - 1)
    return out


def top_roads(rows: pd.DataFrame, n: int = TOP_N) -> pd.DataFrame:
    """목표 시각마다 실제 지연(분) 상위 n개와, 같은 시각 예측 지연 순위. 예측 상위 n개에 든 수를 함께 본다"""
    out = []
    for (t, target, h), g in rows.loc[rows["actual_ratio"].notna()].groupby(["t_hour", "target_hour", "horizon"]):
        g = g.assign(actual_rank=g["actual_delay_min"].rank(ascending=False, method="first").astype(int),
                     pred_rank=g["pred_delay_min"].rank(ascending=False, method="first").astype(int))
        top = g.loc[g["actual_rank"] <= n].sort_values("actual_rank")
        out.append(top.assign(in_pred_top=top["pred_rank"] <= n)[
            ["t_hour", "target_hour", "horizon", "road_name", "direction", "actual_rank", "pred_rank", "in_pred_top",
             "actual_delay_min", "pred_delay_min", "actual_ratio", "pred_ratio"]])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="Test를 연 뒤 Test 사례를 본다")
    mode = "test" if ap.parse_args().test else "practice"
    f = load(mode)
    sums, roads = [], []
    for name, date, t_hours in CASES[mode]:
        rows = case_rows(f, date, t_hours)
        if rows.empty:
            print(f"[{name}] 행이 없습니다")
            continue
        sums.append(summary(rows).assign(case=name))
        roads.append(top_roads(rows).assign(case=name))
    s = pd.concat(sums, ignore_index=True)
    r = pd.concat(roads, ignore_index=True)
    s = s[["case"] + [c for c in s.columns if c != "case"]]
    r = r[["case"] + [c for c in r.columns if c != "case"]]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    s.round(3).to_csv(OUT_DIR / f"case_{mode}_summary.csv", index=False, encoding="utf-8-sig")
    r.round(3).to_csv(OUT_DIR / f"case_{mode}_roads.csv", index=False, encoding="utf-8-sig")
    print(s.round(2).to_string(index=False))
    hit = r.groupby(["case", "t_hour", "target_hour", "horizon"])["in_pred_top"].sum().rename(f"실제 상위 {TOP_N} 중 예측 상위 {TOP_N}")
    print(hit.to_string())
    print(f"저장: outputs/tables/kmj/case_{mode}_summary.csv, case_{mode}_roads.csv")


if __name__ == "__main__":
    main()
