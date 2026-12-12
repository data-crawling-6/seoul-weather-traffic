"""
새 기간(2022-08 평일)에서 경보 E0 · E1 비교 (B 보충 분석, Test를 연 뒤 · 공식 결과 아님)

왜
  E1(큰 지연 전용 분류기)은 12/8 Dev에서 고른 방안이라 Dev 성적만으로는 '다른 날에도 되나'를 알 수 없다.
  2022년 여름은 연구 기간(2022-23 겨울 ~) 앞이라 Train · Dev · Test 어디에도 없는 기간이다.

돌리기 전에 정한 것 (이 기간 결과를 보고 바꾸지 않는다)
  E0  기존 A ∪ B: A 예측(5단계, oos_summer2022.py 의 Train + Dev 모델) >= 1.3 이거나
      B 로지스틱(alert_model 설정, Train 학습) 점수 >= '특보와 같은 경보량' 임계값(logs/ljh/combined_eval/combined_dev.json)
  E1  delay_local.scores(dedicated=True) 그대로 (CatBoost 300회 · 깊이 6 · 시드 0 · Balanced, Train 학습).
      날짜 · 목표 시각 · 시차마다 E0 경보 수를 고정하고, A 경보는 유지한 채 남은 자리만 E1 점수 순으로 (delay_local.allocate)
  평가 악천후 · 전체 시간의 큰 지연(실제 1.3배 이상) 포착률 · 정밀도 · 헛경보.
      본 숫자는 8월 전체, 보조로 사례 분석(oos_case)에서 이미 본 8/8 ~ 8/12를 뺀 값
  B 입력 표는 oos_case.prepare_oos 와 같은 규칙 (빈값 채우기 · 범주 문자열)

실행 (oos_summer2022.py 를 먼저 돌려 A 예측 사본이 있어야 한다)
  python src/analysis/oos_summer2022.py
  python src/analysis/oos_summer2022_alert.py
결과
  outputs/tables/ljh/oos_summer2022/oos2022_alert.csv     시차 × 범위 × 날씨 × 방식별 경보 성적
  logs/ljh/oos_summer2022/oos_summer2022_alert.json
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.analysis import alert_model as AM  # noqa: E402
from src.analysis import delay_local as dl  # noqa: E402
from src.analysis import delay_validation as val  # noqa: E402
from src.analysis import oos_case as OC  # noqa: E402
from src.analysis import oos_summer2022 as OS  # noqa: E402
from src.analysis import prediction as p  # noqa: E402

A_COL = "pred_5_CatBoost_예보"
RULE = "특보와 같은 경보량"


def a_predictions() -> pd.DataFrame:
    path = OS.TABLE_DIR / "oos2022_pred_b.parquet"
    if not path.exists():
        raise FileNotFoundError(f"A 예측 사본이 없습니다 ({path.relative_to(ROOT)}). oos_summer2022.py 를 먼저 실행하세요.")
    a = pd.read_parquet(path, columns=p.KEY + [A_COL])
    a["date"] = pd.to_datetime(a["date"])
    return a


def frame(f: pd.DataFrame, a: pd.DataFrame, temp_median: float) -> pd.DataFrame:
    """B 입력 + A 예측을 같은 키로 붙인다 (키가 한쪽에만 있으면 멈춘다)"""
    f = f.assign(date=pd.to_datetime(f["date"]))
    for c in ["road_id", "direction"]:
        f[c], a[c] = f[c].astype(str), a[c].astype(str)
    j = f.merge(a, on=p.KEY, how="inner", validate="one_to_one")
    if len(j) != len(f) or len(j) != len(a):
        raise ValueError(f"B 입력 {len(f):,}행 · A 예측 {len(a):,}행 · 맞은 키 {len(j):,}행")
    return OC.prepare_oos(j, temp_median)


def compare(x: pd.DataFrame, threshold: float) -> pd.DataFrame:
    d = x.copy()
    d["a_flag"] = d[A_COL] >= p.BIG_DELAY
    d["baseline"] = d["a_flag"] | (d["E0"] >= threshold)
    d["no_budget"] = ~d.groupby(dl.TIME, observed=True)["baseline"].transform("any")
    d["alert_E1"] = dl.allocate(d, "E1")
    budget = d.groupby(dl.TIME, observed=True)["baseline"].sum()
    if not d.groupby(dl.TIME, observed=True)["alert_E1"].sum().equals(budget) or (d["a_flag"] & ~d["alert_E1"]).any():
        raise ValueError("경보 수 또는 A 경보가 바뀌었습니다.")
    rows = []
    for scope, part in [("8월 전체", d), ("8/8~8/12 뺌", d[~d["date"].isin(OS.SEEN)])]:
        for weather, sub in [("전체", part), *part.groupby("weather_class", observed=True)]:
            for method, col in [("A만", "a_flag"), ("E0 (A ∪ B)", "baseline"), ("E1 (A + 전용 분류기)", "alert_E1")]:
                rows.append(dict(horizon=int(d["horizon"].iloc[0]), scope=scope, weather=weather, method=method,
                                 **val.alert_stats(sub.assign(alert=sub[col]))))
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.perf_counter()
    f, fsum = OS.features()
    a = a_predictions()
    b = AM.prepare(AM.load_data())
    dl.check_split(b)
    temp_median = float(b.loc[b["model_set"] == "train", "temp_c"].median())
    x_all = frame(f, a, temp_median)
    thresholds = json.loads((ROOT / "logs/ljh/combined_eval/combined_dev.json").read_text(encoding="utf-8"))["thresholds"]
    results, info = [], {"run_at": datetime.now(p.KST).isoformat(timespec="seconds"), "features": fsum,
                         "rows": int(len(x_all)), "thresholds": {}}
    for h in (1, 3):
        tr = b.loc[(b["horizon"] == h) & (b["model_set"] == "train")]
        x = x_all.loc[x_all["horizon"] == h].copy()
        for arm, dedicated in [("E0", False), ("E1", True)]:
            print(h, arm, len(tr), len(x), flush=True)
            x[arm] = dl.scores(tr, x, [], dedicated)
        thr = float(thresholds[str(h)][RULE])
        info["thresholds"][h] = thr
        results.append(compare(x, thr))
    out = pd.concat(results, ignore_index=True)
    OS.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    OS.LOG_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(OS.TABLE_DIR / "oos2022_alert.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    info["seconds"] = round(time.perf_counter() - t0, 1)
    info["note"] = "Test를 연 뒤 보충 분석. 모델 · 임계값은 Train · Dev에서 정한 그대로, 이 기간으로 다시 고르지 않음"
    (OS.LOG_DIR / "oos_summer2022_alert.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str),
                                                          encoding="utf-8")
    show = out[out["weather"].isin(["전체", p.BAD_CLASS])]
    print(show[["horizon", "scope", "weather", "method", "big", "alerts", "hits", "recall", "precision",
                "false_per_day"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
