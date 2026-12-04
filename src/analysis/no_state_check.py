"""
설명용 분석: 직전 교통 상태를 빼면 날씨 효과가 얼마나 되나 (A 담당, Test 연 뒤 탐색)

판정이 아니다. 노션 10.3 판정(4단계 대 3단계, 직전 상태 포함)은 그대로 두고,
"날씨 효과가 작게 나온 이유는 직전 교통 상태가 날씨 영향을 이미 담고 있어서"인지 숫자로 확인한다 (12/5 팀 논의).
Test를 본 뒤에 만든 분석이라 결과는 '탐색'으로만 쓴다.

입력 (직전 상태 = t, t-1, t-2 비율, 빈값 표시, 서울 전체와 같은 유형 도로 비율을 모두 뺌)
  날씨 없음   (1) 도로 (2) 시간
  +날씨       + (4) 관측 날씨, 한강 수위 (5) 특보
  +예보       + (6) 예보, 구별 AWS
본 모델(직전 상태 포함) 3, 4, 5단계와 같은 행, 같은 CatBoost 설정, 가중치 1배로 비교한다.

평가 두 가지
  dev   Train으로 학습, Dev 평가
  test  Train + Dev로 학습, Test 평가 (logs/kmj/final/test_opened.json이 있을 때만)

실행
  python src/analysis/no_state_check.py
결과
  outputs/tables/kmj/no_state_check.csv   평가 x 입력 묶음 x 단계: 악천후, 맑음, 전체 MAE(h = 3), 날씨 없음 대비 변화
  logs/kmj/final/no_state_check.json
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

from src.analysis import final_eval as fe  # noqa: E402
from src.analysis import prediction as p  # noqa: E402

NO_STATE = p.ROAD + p.TIME
SETS = {
    "직전 상태 포함": {"날씨 없음": p.FEATURES, "+날씨": p.FEATURES_4, "+예보": p.FEATURES_5},
    "직전 상태 뺌": {"날씨 없음": NO_STATE,
                 "+날씨": NO_STATE + p.WEATHER + p.WATER + p.WARN,
                 "+예보": NO_STATE + p.WEATHER + p.WATER + p.WARN + p.FCST + p.AWS},
}
OUT_PATH = ROOT / "outputs" / "tables" / "kmj" / "no_state_check.csv"
LOG_PATH = ROOT / "logs" / "kmj" / "final" / "no_state_check.json"


def summarize(ev: pd.DataFrame, cols: dict[str, str]) -> list[dict]:
    h3 = ev.loc[ev["horizon"] == 3]
    parts = {"악천후": h3.loc[h3["weather_class"] == p.BAD_CLASS], "맑음": h3.loc[h3["weather_class"] == "맑음"], "전체": h3}
    rows = []
    for name, col in cols.items():
        row = {"단계": name}
        for part, g in parts.items():
            row[f"{part} MAE"] = fe.mae_min(g, col)
        rows.append(row)
    base = rows[0]
    for r in rows:
        for part in parts:
            r[f"{part} 변화 %"] = (r[f"{part} MAE"] / base[f"{part} MAE"] - 1) * 100
    lo, hi = fe.event_bootstrap(parts["악천후"], cols["날씨 없음"], cols["+예보"])
    rows[-1]["악천후 변화 구간"] = f"[{lo * 100:.1f}%, {hi * 100:.1f}%]"
    return rows


def run(mode: str, f: pd.DataFrame) -> list[dict]:
    fit, ev = fe.split(f, open_test=(mode == "test"))
    out = []
    for group, stages in SETS.items():
        cols = {}
        for name, feats in stages.items():
            s = time.perf_counter()
            model = p.fit_catboost(fit, None, feats)
            col = f"pred_{group}_{name}"
            ev[col] = model.predict(p.catboost_frame(ev, feats))
            cols[name] = col
            print(f"  {mode} {group} {name} {time.perf_counter() - s:.0f}초", flush=True)
        out += [{"평가": mode, "입력": group, **r} for r in summarize(ev, cols)]
    return out


def main():
    if not fe.LOCK_PATH.exists():
        raise RuntimeError("Test를 연 뒤에 쓰는 설명용 분석입니다.")
    t0 = time.perf_counter()
    rows = run("dev", fe.load_all(include_test=False))
    rows += run("test", fe.load_all(include_test=True))
    out = pd.DataFrame(rows)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.round(4).to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text(json.dumps({
        "run_at": datetime.now(p.KST).isoformat(timespec="seconds"),
        "note": "Test를 연 뒤 만든 설명용 탐색 분석. 판정(10.3)은 바꾸지 않는다",
        "no_state_features": NO_STATE, "horizon": 3, "weight": 1,
        "seconds": round(time.perf_counter() - t0, 1),
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
