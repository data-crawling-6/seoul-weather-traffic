"""
B Test 확인 (B 담당, 12/5 Test를 연 뒤 한 번) - 미리 정한 B 판정을 Test 시즌에서 확인

무엇을 보나 (모두 Train + Dev에서 정한 목록 · 규칙 · 임계값 그대로. Test로 다시 고르지 않는다)
  1. 반복 취약 도로 (분석 설계 10.2 (3))
     학습 3년 목록(data/shared/train_dev/vulnerable_roads_train_dev.csv)이 Test 시즌 사건에서 상위 20%에 드는 비율.
     lift = 적중률 / 20%, 순열 p. lift >= 2 이고 p < 0.05 면 '반복된다' (vulnerable_roads.check_test)
  2. 악천후 모드 발동 기준 (결과 4.3)
     trigger_rule.py 로 고른 규칙(logs/ljh/trigger_rule/trigger_rule.json)을 Test 평일 출퇴근 목표 시각에 적용.
     재현율 · 정밀도 · 시즌당 켜진 시간 · 헛켜짐, 눈 · 비 따로. Train · Dev 값과 나란히
  3. 모드 조합 규칙 (분석 설계 9.2 (1)의 제안, Test 전에 정한 규칙)
     모드가 켜진 시간엔 '재현율 80%', 꺼진 시간엔 '특보와 같은 경보량' 임계값으로 B 경보.
     Dev와 Test 전체 칸에서 두 단일 기준 · 특보와 비교. 정답은 B 정답(도로 정체)과 큰 지연(실제 1.3배 이상, A 표).
     사례 날(12/4 · 7/14)에서 좋아 보여 전체로 넓혀 본 것이라 '확인용'으로만 적는다.

실행
  python src/analysis/b_test_check.py          # Test를 연 뒤에만 (logs/kmj/final/test_opened.json)
결과
  outputs/tables/ljh/test_open/vulnerable_test_check.csv
  outputs/tables/ljh/test_open/trigger_rule_test.csv
  outputs/tables/ljh/test_open/mode_combo_dev_test.csv
  logs/ljh/b_test_check/b_test_check.json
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

from src.analysis import case_timeline as ct  # noqa: E402
from src.analysis import combined_eval as ce  # noqa: E402
from src.analysis import trigger_rule as tr  # noqa: E402
from src.analysis import vulnerable_roads as V  # noqa: E402
from src.io_utils import load_processed  # noqa: E402

KST = timezone(timedelta(hours=9))
LOCK_PATH = ROOT / "logs" / "kmj" / "final" / "test_opened.json"
TABLE_DIR = ROOT / "outputs" / "tables" / "ljh" / "test_open"
LOG_DIR = ROOT / "logs" / "ljh" / "b_test_check"
VULN_PATH = ROOT / "data" / "shared" / "train_dev" / "vulnerable_roads_train_dev.csv"
RULES = ["특보와 같은 경보량", "재현율 80%", "모드 조합", "특보"]


def vulnerable_check() -> pd.DataFrame:
    final = pd.read_csv(VULN_PATH, encoding="utf-8-sig")
    return V.check_test(final)


def trigger_check() -> pd.DataFrame:
    tr.load_processed = lambda name, **kw: load_processed(name, include_test=True, **kw)
    g = tr.add_forecast(tr.target_grid())
    chosen = json.loads((ROOT / "logs" / "ljh" / "trigger_rule" / "trigger_rule.json").read_text(encoding="utf-8"))["chosen"]
    rows = []
    for h in tr.HORIZONS:
        c = chosen[str(h)]
        for ms in ["train", "dev", "test"]:
            part = g[(g["horizon"] == h) & (g["model_set"] == ms)]
            on = tr.rule_on(part, c["pcp_mm"], c["with_observation"])
            rows.append({"horizon": h, "model_set": ms, "rule": f"예보 강수 >= {c['pcp_mm']}mm 또는 예보 눈"
                         + (" 또는 지금 관측" if c["with_observation"] else ""), "truth_hours": int(part["truth"].sum()),
                         **tr.score(part, on)})
            rows.append({"horizon": h, "model_set": ms, "rule": "기준선: 특보 발효 중",
                         "truth_hours": int(part["truth"].sum()), **tr.score(part, part["warn_t"].to_numpy())})
    return pd.DataFrame(rows)


def rate(flag: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    tp = (flag & y).sum()
    return tp / max(y.sum(), 1), tp / max(flag.sum(), 1)


def mode_combo(mode: str) -> pd.DataFrame:
    b, _ = ce.alert_scores(mode)
    b["date"] = pd.to_datetime(b["date"])
    b["target_hour"] = b["target_hour"].astype(int)
    m = ct.mode_hours(mode)
    b = b.merge(m[["date", "target_hour", "horizon", "mode_on", "truth"]], on=["date", "target_hour", "horizon"],
                how="left", validate="many_to_one")
    b["mode_on"] = b["mode_on"].fillna(False).astype(bool)
    b["b_alert_모드 조합"] = np.where(b["mode_on"], b["b_alert_재현율 80%"], b["b_alert_특보와 같은 경보량"])
    b["b_alert_특보"] = b["warn_alert"]
    a = pd.read_parquet(ce.A_PRED[mode], columns=ce.KEY + ["actual_ratio", "pred_ratio", "weather_class"])
    a["date"] = pd.to_datetime(a["date"])
    a["target_hour"] = a["target_hour"].astype(int)
    for col in ["road_id", "direction"]:
        a[col], b[col] = a[col].astype(str), b[col].astype(str)
    j = b.merge(a, on=ce.KEY, how="inner", validate="one_to_one")
    j["big"] = j["actual_ratio"] >= ce.BIG
    j["a_flag"] = j["pred_ratio"] >= ce.BIG
    rows = []
    for h in [1, 3]:
        jh = j[j["horizon"] == h]
        for scope, g in [("전체", jh), ("악천후", jh[jh["weather_class"].eq("악천후")]),
                         ("모드 켜짐", jh[jh["mode_on"]])]:
            n_days = g["date"].nunique()
            y, big, af = g["y"].to_numpy().astype(bool), g["big"].to_numpy(), g["a_flag"].to_numpy()
            for rule in RULES:
                f = g[f"b_alert_{rule}"].to_numpy().astype(bool)
                rc, pc = rate(f, y)
                rb, pb = rate(f, big)
                rab, pab = rate(f | af, big)
                rows.append({"mode": mode, "horizon": h, "scope": scope, "rule": rule, "rows": len(g), "days": n_days,
                             "alerts_per_day": f.sum() / max(n_days, 1),
                             "recall_congested": rc, "precision_congested": pc,
                             "recall_big": rb, "precision_big": pb,
                             "A_or_B_recall_big": rab, "A_or_B_precision_big": pab,
                             "A_or_B_alerts_per_day": (f | af).sum() / max(n_days, 1)})
    return pd.DataFrame(rows)


def main() -> None:
    if not LOCK_PATH.exists():
        raise RuntimeError("Test가 아직 열리지 않았습니다 (logs/kmj/final/test_opened.json 없음).")
    t0 = time.perf_counter()
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    vul = vulnerable_check()
    vul.round(4).to_csv(TABLE_DIR / "vulnerable_test_check.csv", index=False, encoding="utf-8-sig")
    print(vul.round(3).to_string(index=False), flush=True)

    combo = pd.concat([mode_combo("dev"), mode_combo("test")], ignore_index=True)   # dev 먼저 (test 는 읽기 함수를 바꾼다)
    combo.round(4).to_csv(TABLE_DIR / "mode_combo_dev_test.csv", index=False, encoding="utf-8-sig")
    show = combo[combo["scope"].isin(["전체", "악천후"])][["mode", "horizon", "scope", "rule", "alerts_per_day",
                                                       "recall_congested", "precision_congested", "recall_big",
                                                       "A_or_B_recall_big", "A_or_B_precision_big"]]
    print(show.round(3).to_string(index=False), flush=True)

    trig = trigger_check()
    trig.round(4).to_csv(TABLE_DIR / "trigger_rule_test.csv", index=False, encoding="utf-8-sig")
    print(trig[["horizon", "model_set", "rule", "truth_hours", "recall", "precision", "on_hours_per_season",
                "false_on_per_season", "recall_눈", "recall_비"]].round(3).to_string(index=False))

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "b_test_check.json").write_text(json.dumps({
        "run_at": datetime.now(KST).isoformat(timespec="seconds"),
        "vulnerable_repeats": {r["type"]: bool(r["repeats"]) for _, r in vul.iterrows()},
        "seconds": round(time.perf_counter() - t0, 1),
    }, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
