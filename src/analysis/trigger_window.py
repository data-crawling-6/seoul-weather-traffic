"""
악천후 모드: 앞뒤 시간 예보도 보기 (B 보충 분석, Train · Dev · 2022-08만. Test는 읽지 않는다 · 공식 결과 아님)

왜
  지금 악천후 모드(trigger_rule.py)는 목표 시각 한 칸의 예보만 본다. 2025-02-06 15시에는 19 · 20시 눈 예보가 있었는데
  18시 모드가 켜지지 않았다 (README 알려진 한계). 같은 출퇴근 구간의 앞뒤 시각 예보도 보면 비 · 눈이 막 시작하는 시간을
  더 잡는지, 대신 헛켜짐이 얼마나 느는지 본다. goal_gap_plan_v1.md 남은 방안 3번.

규칙 (모두 t 시점에 알 수 있던 것만)
  기본 규칙은 trigger_rule.json 에서 고른 것 그대로: 예보 강수(권역 최대) >= 1mm 또는 예보 눈, 또는 t 시점 관측 강수.
  예보는 목표 시각마다 '발표 + 1시간 <= t' 인 가장 최근 발표 (trigger_rule.add_forecast 와 같은 규칙).
  창(window)은 같은 출퇴근 구간(출근 8 · 9시, 퇴근 18 · 19 · 20시) 안의 다른 목표 시각 예보도 보는 것.
  예보는 출퇴근 목표 시각만 받아 두었으므로 구간 밖(7 · 10 · 17 · 21시)은 볼 수 없다.
    W0     목표 시각만 (지금 규칙)
    W_after 목표 시각 + 뒤 1 · 2시간 (곧 올 비 · 눈)
    W_both  목표 시각 ± 1 · 2시간 (그친 직후도 켜 둠)
  어느 한 칸이라도 기본 규칙을 넘으면 켠다.

정답 · 지표 (trigger_rule.py 와 같은 정답: 목표 시각에 악천후가 내리는 중)
  recall · precision · 시즌당 켜진 시간 · 헛켜짐
  start_catch: (날짜 × 출퇴근 구간)마다 정답이 처음 나온 목표 시각에 모드가 켜져 있었나. 시작을 잡는지가 이 분석의 핵심.

고르는 기준 (돌리기 전에 정함)
  Train 에서 W_after · W_both 가운데 start_catch 가 W0 보다 높고 precision 하락이 5%p 이내인 것 중 start_catch 가 가장 높은 창
  (같으면 켜진 시간이 적은 쪽). 없으면 W0 유지. h = 1 · 3 따로.
  Dev 와 2022-08 평일(8/15 제외)에서 같은 조건(start_catch 가 W0 이상, precision 하락 5%p 이내)을 넘으면 '제안'으로 적는다.
  공식 결과(Test)는 바꾸지 않는다. 사례 2025-02-06 은 표로 따로 남긴다.

실행
  python src/analysis/trigger_window.py
결과
  outputs/tables/ljh/trigger_window/trigger_window_scores.csv   창 × h × 세트(train · dev · aug2022) 성능
  outputs/tables/ljh/trigger_window/trigger_window_choice.csv   h 마다 고른 창과 Dev · 2022-08 확인
  outputs/tables/ljh/trigger_window/trigger_window_case.csv     2025-02-06 · 2022-08-08 목표 시각별 켜짐
  logs/ljh/trigger_window/trigger_window.json
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.analysis import trigger_rule as TR  # noqa: E402
from src.io_utils import load_processed  # noqa: E402

KST = timezone(timedelta(hours=9))
TABLE_DIR = ROOT / "outputs" / "tables" / "ljh" / "trigger_window"
LOG_PATH = ROOT / "logs" / "ljh" / "trigger_window" / "trigger_window.json"
OOS_DIR = ROOT / "data" / "derived" / "ljh" / "oos_summer2022"
BLOCKS = {8: "morning", 9: "morning", 18: "evening", 19: "evening", 20: "evening"}
WINDOWS = {"W0": [0], "W_after": [0, 1, 2], "W_both": [-2, -1, 0, 1, 2]}
MAX_PRECISION_DROP = 0.05
CASE_DAYS = ["2025-02-06", "2022-08-08"]
FC_COLS = ["pcp_max", "sno_max", "pty_snow_regions"]


def chosen_rule() -> dict[int, tuple[float, bool]]:
    log = json.loads((ROOT / "logs" / "ljh" / "trigger_rule" / "trigger_rule.json").read_text(encoding="utf-8"))
    return {int(h): (float(v["pcp_mm"]), bool(v["with_observation"])) for h, v in log["chosen"].items()}


def grid_from_weather(w: pd.DataFrame, days: set | None = None) -> pd.DataFrame:
    """trigger_rule.target_grid 와 같은 정답 · t 시점 관측을 날씨 표 하나로 (2022-08 용)."""
    import holidays
    w = w.copy()
    w["datetime"] = pd.to_datetime(w["datetime"])
    w = w.set_index("datetime").sort_index()
    hol = holidays.KR(years=range(2021, 2027))
    tgt = w[w["hour"].isin(TR.TARGET_HOURS)].copy()
    tgt = tgt[(tgt.index.dayofweek < 5) & ~pd.Index(tgt.index.date).isin(hol)]
    if days is not None:
        tgt = tgt[pd.Index(tgt.index.normalize()).isin(days)]
    snow = tgt["snow_phase"].eq("falling")
    rain = tgt["impact"].notna() & tgt["snow_phase"].isna() & tgt["event_id"].notna()
    out = pd.DataFrame({"datetime": tgt.index, "date": tgt.index.normalize(), "target_hour": tgt["hour"].to_numpy(),
                        "season": tgt["season"].to_numpy(), "model_set": "aug2022",
                        "truth": (snow | rain).to_numpy(), "truth_kind": np.where(snow, "눈", np.where(rain, "비", "")),
                        "impact": tgt["impact"].to_numpy()})
    rows = []
    for h in TR.HORIZONS:
        o = out.copy()
        o["horizon"] = h
        t = o["datetime"] - pd.to_timedelta(h, unit="h")
        o["obs_precip_t"] = w["precip_mm"].reindex(t).to_numpy()
        rows.append(o)
    return pd.concat(rows, ignore_index=True)


def forecast_at(g: pd.DataFrame, fc: pd.DataFrame, offset: int) -> pd.DataFrame:
    """목표 시각 + offset 시각을 예보한 발표 가운데 발표 + 1시간 <= t 인 가장 최근 것. 같은 구간 밖이면 빈값."""
    fc = fc.copy()
    fc["base"], fc["fcst"] = pd.to_datetime(fc["base"]), pd.to_datetime(fc["fcst"])
    x = g[["datetime", "horizon", "target_hour"]].copy()
    x["row"] = np.arange(len(x))
    x["fcst_dt"] = x["datetime"] + pd.Timedelta(hours=int(offset))
    x["cutoff"] = x["datetime"] - pd.to_timedelta(x["horizon"] + 1, unit="h")
    same_block = (x["target_hour"] + offset).map(BLOCKS).eq(x["target_hour"].map(BLOCKS))
    m = pd.merge_asof(x.sort_values("cutoff"), fc.sort_values("base")[["fcst", "base"] + FC_COLS],
                      left_on="cutoff", right_on="base", left_by="fcst_dt", right_by="fcst", direction="backward")
    if (m["base"] > m["cutoff"]).any():
        raise RuntimeError("t 시점 뒤에 나온 예보가 들어갔습니다.")
    m = m.sort_values("row").reset_index(drop=True)
    m.loc[~same_block.to_numpy(), FC_COLS + ["base"]] = np.nan
    return m[FC_COLS + ["base"]]


def forecast_on(f: pd.DataFrame, p: float) -> np.ndarray:
    """trigger_rule.rule_on 의 예보 부분과 같다 (관측 빼고)."""
    rain = f["pcp_max"].fillna(0) >= p
    snow = (f["sno_max"].fillna(0) > 0) | (f["pty_snow_regions"].fillna(0) >= 1)
    return (rain | snow).to_numpy()


def add_windows(g: pd.DataFrame, fc: pd.DataFrame, rule: dict[int, tuple[float, bool]]) -> pd.DataFrame:
    g = g.sort_values(["horizon", "datetime"]).reset_index(drop=True)
    offsets = sorted({o for v in WINDOWS.values() for o in v})
    on_by = {}
    p_row = g["horizon"].map(lambda h: rule[h][0]).to_numpy()
    for o in offsets:
        f = forecast_at(g, fc, o)
        on = np.zeros(len(g), dtype=bool)
        for p in np.unique(p_row):
            sel = p_row == p
            on[sel] = forecast_on(f[sel], p)
        on_by[o] = on
        g[f"fc_on_{o:+d}"] = on
    obs = g["obs_precip_t"].fillna(0).gt(0).to_numpy() & g["horizon"].map(lambda h: rule[h][1]).to_numpy()
    for name, offs in WINDOWS.items():
        g[f"on_{name}"] = np.logical_or.reduce([on_by[o] for o in offs]) | obs
    return g


def start_catch(g: pd.DataFrame, on: np.ndarray) -> dict:
    """(날짜 × 출퇴근 구간)마다 정답이 처음 나온 목표 시각에 켜져 있었나."""
    x = g.assign(on=on, block=g["target_hour"].map(BLOCKS))
    first = x[x["truth"]].sort_values("target_hour").groupby(["date", "block"]).head(1)
    out = {"episodes": int(len(first)), "start_catch": float(first["on"].mean()) if len(first) else np.nan}
    for kind in ["눈", "비"]:
        k = first[first["truth_kind"] == kind]
        out[f"start_catch_{kind}"] = float(k["on"].mean()) if len(k) else np.nan
        out[f"episodes_{kind}"] = int(len(k))
    return out


def score_all(g: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (h, ms), part in g.groupby(["horizon", "model_set"]):
        for name in WINDOWS:
            on = part[f"on_{name}"].to_numpy()
            rows.append({"window": name, "horizon": h, "model_set": ms, **TR.score(part, on), **start_catch(part, on)})
    return pd.DataFrame(rows)


def choose(scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for h in TR.HORIZONS:
        s = scores[scores["horizon"] == h].set_index(["model_set", "window"])
        base = s.loc[("train", "W0")]
        ok = []
        for name in ["W_after", "W_both"]:
            r = s.loc[("train", name)]
            if r["start_catch"] > base["start_catch"] and base["precision"] - r["precision"] <= MAX_PRECISION_DROP:
                ok.append((r["start_catch"], -r["on_hours_per_season"], name))
        pick = max(ok)[2] if ok else "W0"
        row = {"horizon": h, "chosen_on_train": pick}
        for ms in ["train", "dev", "aug2022"]:
            if (ms, pick) not in s.index:
                continue
            b, r = s.loc[(ms, "W0")], s.loc[(ms, pick)]
            row.update({f"{ms}_start_catch_W0": b["start_catch"], f"{ms}_start_catch": r["start_catch"],
                        f"{ms}_recall_W0": b["recall"], f"{ms}_recall": r["recall"],
                        f"{ms}_precision_W0": b["precision"], f"{ms}_precision": r["precision"],
                        f"{ms}_false_on_W0": int(b["fp"]), f"{ms}_false_on": int(r["fp"])})
            if ms != "train":
                row[f"{ms}_holds"] = bool(pick != "W0" and r["start_catch"] >= b["start_catch"]
                                          and b["precision"] - r["precision"] <= MAX_PRECISION_DROP)
        rows.append(row)
    return pd.DataFrame(rows)


def load_aug2022() -> tuple[pd.DataFrame, pd.DataFrame]:
    w = pd.read_csv(OOS_DIR / "weather_hourly_oos.csv", encoding="utf-8-sig")
    days = set(pd.date_range("2022-08-01", "2022-08-31"))
    return grid_from_weather(w, days), pd.read_csv(OOS_DIR / "fcst_seoul_oos.csv", encoding="utf-8-sig")


def main() -> None:
    rule = chosen_rule()
    g = TR.target_grid()
    g = g[g["model_set"].isin(["train", "dev"])]
    g = add_windows(g, load_processed("fcst_seoul"), rule)
    parts = [g]
    if (OOS_DIR / "fcst_seoul_oos.csv").exists():
        og, ofc = load_aug2022()
        parts.append(add_windows(og, ofc, rule))
    allg = pd.concat(parts, ignore_index=True)

    # 기존 규칙 재현 확인: W0 = trigger_hours_train_dev.csv 의 mode_on
    old = pd.read_csv(TR.OUT_PATH, encoding="utf-8-sig", parse_dates=["date"])
    chk = g[["date", "target_hour", "horizon", "on_W0"]].merge(old[["date", "target_hour", "horizon", "mode_on"]],
                                                                 on=["date", "target_hour", "horizon"], how="inner")
    reproduce = {"rows": int(len(chk)), "same": int((chk["on_W0"] == chk["mode_on"]).sum())}
    reproduce["matches"] = reproduce["rows"] > 0 and reproduce["rows"] == reproduce["same"]

    scores = score_all(allg)
    choice = choose(scores)
    case = allg[allg["date"].isin(pd.to_datetime(CASE_DAYS))][
        ["date", "target_hour", "horizon", "model_set", "truth", "truth_kind", "obs_precip_t"]
        + [c for c in allg.columns if c.startswith("fc_on_") or c.startswith("on_")]].sort_values(
        ["date", "horizon", "target_hour"])

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    scores.to_csv(TABLE_DIR / "trigger_window_scores.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    choice.to_csv(TABLE_DIR / "trigger_window_choice.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    case.to_csv(TABLE_DIR / "trigger_window_case.csv", index=False, encoding="utf-8-sig")
    log = {"run_at": datetime.now(KST).isoformat(timespec="seconds"), "rule": {h: list(v) for h, v in rule.items()},
           "windows": WINDOWS, "max_precision_drop": MAX_PRECISION_DROP, "reproduce_W0": reproduce,
           "rows": {ms: int((allg["model_set"] == ms).sum()) for ms in allg["model_set"].unique()},
           "choice": choice.to_dict(orient="records"),
           "note": "Test 이후 보충 분석 (Train · Dev · 2022-08). 공식 결과를 바꾸지 않는다."}
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text(json.dumps(log, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    pd.set_option("display.width", 250)
    cols = ["window", "horizon", "model_set", "recall", "precision", "fp", "on_hours_per_season", "episodes",
            "start_catch", "start_catch_눈", "start_catch_비"]
    print(scores[cols].round(3).to_string(index=False))
    print(choice.round(3).T.to_string())
    print(json.dumps(reproduce, ensure_ascii=False))


if __name__ == "__main__":
    main()
