"""
예측 실패 분석 (A 담당) - Dev, 그리고 Test를 연 뒤 한 번 (--test)

노션 '분석 설계 (5) 분석 -> 모델 -> 평가 -> 다시 분석'. 최종 후보(5단계 CatBoost, 가중치 1배)가
Dev 악천후 h = 3에서 어디서, 왜 크게 틀렸는지 본다. 입력은 prediction.py가 저장한 Dev 행별 예측.

보는 것
  1 큰 지연: 실제 1.3배 이상인 행이 오차에서 차지하는 몫, 예측 시점(t)에 이미 느렸나(ratio_t0 >= 1.2) 아니면 갑자기 막혔나
  2 시각별: 목표 시각마다 MAE와 치우침(예측 - 실제, 음수면 덜 막힌다고 예측)
  3 도로별: 분 단위 MAE(긴 도로가 커짐)와 비율 MAE(길이 영향 뺌)를 같이
  4 날짜별: 하루 단위로 가장 크게 틀린 날
  5 가장 크게 틀린 날의 시각별 실제와 예측 (그림)

실행
  python src/analysis/prediction.py         # 먼저 (dev_predictions.parquet)
  python src/analysis/failure_analysis.py
  python src/analysis/failure_analysis.py --test    # final_eval.py --open-test 뒤 (Test 예측, 결과 이름에 _test)
결과 (--test면 파일 이름 끝에 _test)
  outputs/tables/kmj/failure_big_delay.csv  outputs/tables/kmj/failure_by_hour.csv
  outputs/tables/kmj/failure_by_road.csv    outputs/tables/kmj/failure_by_day.csv
  outputs/figures/kmj/failure_worst_day.png
  logs/kmj/failure/failure_analysis.json
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis import prediction as p  # noqa: E402
from src.io_utils import load_processed  # noqa: E402

STAGE = "5_CatBoost_예보"
BASE = "3_CatBoost"
BIG = 1.3
ALREADY_SLOW = 1.2
TABLES = ROOT / "outputs" / "tables" / "kmj"
FIG_PATH = ROOT / "outputs" / "figures" / "kmj" / "failure_worst_day.png"
LOG_PATH = ROOT / "logs" / "kmj" / "failure" / "failure_analysis.json"
TEST_PRED = ROOT / "data" / "derived" / "final" / "test_predictions.parquet"
TEST_LOCK = ROOT / "logs" / "kmj" / "final" / "test_opened.json"
KEY = ["date", "target_hour", "horizon", "road_id", "direction"]


def load(mode: str = "dev") -> pd.DataFrame:
    """mode = dev: Train 학습 Dev 예측. test: final_eval.py --open-test의 Train + Dev 학습 Test 예측 (연 뒤에만)"""
    if mode == "test":
        if not TEST_LOCK.exists():
            raise RuntimeError("Test를 아직 열지 않았습니다. final_eval.py --open-test 뒤에 실행하세요.")
        d = pd.read_parquet(TEST_PRED)
        seasons = {"2025-26_winter", "2026_summer"}
    else:
        d = pd.read_parquet(p.PRED_PATH)
        seasons = {"2024-25_winter", "2025_summer"}
    if not set(d["season"].astype(str)) <= seasons:
        raise RuntimeError(f"{mode} 시즌이 아닌 행이 있습니다.")
    f = load_processed("features", columns=KEY + ["road_name", "function_type", "ratio_t0", "season"],
                       include_test=(mode == "test"))
    f = f.loc[f["model_set"] == mode, KEY + ["road_name", "function_type", "ratio_t0"]]
    for x in (d, f):
        x["date"] = pd.to_datetime(x["date"])
        for c in ["road_id", "direction"]:
            x[c] = x[c].astype(str)
    return add_errors(d.merge(f, on=KEY, how="left"))


def add_errors(x: pd.DataFrame) -> pd.DataFrame:
    x = x.copy()
    for s in (STAGE, BASE):
        x[f"err_{s}"] = (x[f"pred_{s}"] - x[p.TARGET]) * x["prior_target_s"] / 60
    x["err"] = x[f"err_{STAGE}"]
    x["abs_err"] = x["err"].abs()
    x["abs_err_ratio"] = (x[f"pred_{STAGE}"] - x[p.TARGET]).abs()
    return x


def big_delay(bad: pd.DataFrame) -> pd.DataFrame:
    big = bad[p.TARGET] >= BIG
    slow = bad["ratio_t0"] >= ALREADY_SLOW
    rows = [{"구분": "악천후 전체", "행": len(bad), "행 비율": 1.0, "오차 몫": 1.0,
             "실제 평균": bad[p.TARGET].mean(), "예측 평균": bad[f"pred_{STAGE}"].mean(), "MAE 분": bad["abs_err"].mean()}]
    for name, sel in [("큰 지연", big), ("큰 지연, t에 이미 느림", big & slow), ("큰 지연, 갑자기 막힘", big & ~slow)]:
        g = bad.loc[sel]
        rows.append({"구분": name, "행": len(g), "행 비율": len(g) / len(bad), "오차 몫": g["abs_err"].sum() / bad["abs_err"].sum(),
                     "실제 평균": g[p.TARGET].mean(), "예측 평균": g[f"pred_{STAGE}"].mean(), "MAE 분": g["abs_err"].mean()})
    return pd.DataFrame(rows)


def by_group(bad: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    g = bad.groupby(keys, observed=True)
    out = pd.DataFrame({
        "행": g.size(),
        "MAE 분": g["abs_err"].mean(),
        "MAE 비율": g["abs_err_ratio"].mean(),
        "치우침 분": g["err"].mean(),
        "실제 평균": g[p.TARGET].mean(),
        "예측 평균": g[f"pred_{STAGE}"].mean(),
        "3단계 MAE 분": g[f"err_{BASE}"].apply(lambda s: s.abs().mean()),
    })
    out["3단계 대비 %"] = (out["MAE 분"] / out["3단계 MAE 분"] - 1) * 100
    return out.reset_index()


def plot_day(x: pd.DataFrame, day: pd.Timestamp, path: Path, label: str = "Dev") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    g = x.loc[x["date"] == day]
    fig, ax = plt.subplots(figsize=(8, 4))
    hours = sorted(g["target_hour"].unique())
    pos = {h: i for i, h in enumerate(hours)}   # 출근과 퇴근 사이 낮 시간은 비워 두고 선을 끊는다
    series = [("실제", g.loc[g["horizon"] == 3].groupby("target_hour")[p.TARGET].mean(), "o-", "black")]
    for h, style, color in [(1, "s--", "tab:blue"), (3, "^--", "tab:orange")]:
        series.append((f"예측 ({h}시간 전)", g.loc[g["horizon"] == h].groupby("target_hour")[f"pred_{STAGE}"].mean(), style, color))
    for label, s, style, color in series:
        for i, part in enumerate([s[s.index <= 12], s[s.index > 12]]):
            ax.plot([pos[h] for h in part.index], part.values, style, color=color, label=label if i == 0 else None)
    ax.axhline(1.0, color="gray", lw=0.8)
    ax.set_xticks(range(len(hours)), [str(h) for h in hours])
    ax.set_xlabel("목표 시각 (8 = 07~08시)")
    ax.set_ylabel("통행시간 / 평소 (180개 도로, 방향 평균)")
    ax.set_title(f"{day:%Y-%m-%d} 가장 크게 틀린 날 ({label}, 5단계)")
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="Test를 연 뒤 Test 예측으로 같은 분석 (결과 이름에 _test)")
    mode = "test" if ap.parse_args().test else "dev"
    suffix = "_test" if mode == "test" else ""
    x = load(mode)
    h3 = x.loc[x["horizon"] == 3]
    bad = h3.loc[h3["weather_class"] == p.BAD_CLASS]

    tables = {
        "failure_big_delay": big_delay(bad),
        "failure_by_hour": by_group(bad, ["target_hour"]),
        "failure_by_road": by_group(bad, ["road_name", "direction", "function_type"]).sort_values("MAE 분", ascending=False),
        "failure_by_day": by_group(bad, ["date", "weather_kind"]).sort_values("MAE 분", ascending=False),
    }
    TABLES.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        t.round(4).to_csv(TABLES / f"{name}{suffix}.csv", index=False, encoding="utf-8-sig")

    worst = tables["failure_by_day"].iloc[0]
    plot_day(x, pd.Timestamp(worst["date"]), FIG_PATH.with_name(f"{FIG_PATH.stem}{suffix}.png"), mode.capitalize())

    bias = h3.groupby("weather_class", observed=True)["err"].mean().round(3).to_dict()
    log_path = LOG_PATH.with_name(f"{LOG_PATH.stem}{suffix}.json")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps({
        "run_at": datetime.now(p.KST).isoformat(timespec="seconds"),
        "mode": mode,
        "stage": STAGE, "base": BASE, "horizon": 3, "bad_rows": len(bad),
        "big": BIG, "already_slow": ALREADY_SLOW,
        "bias_min_by_weather": bias,
        "worst_day": {"date": str(pd.Timestamp(worst["date"]).date()), "kind": worst["weather_kind"],
                      "mae_min": round(float(worst["MAE 분"]), 3)},
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(tables["failure_big_delay"].round(3).to_string(index=False))
    print(tables["failure_by_hour"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
