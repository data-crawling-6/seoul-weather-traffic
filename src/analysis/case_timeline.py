"""
사례 타임라인 (B 담당) - 큰 사건 하루를 '무엇이 언제 울렸나' 한 장으로 (노션 '분석 설계 10.1' 미리 알렸나)

질문
  비 · 눈이 시작되고, 특보가 나오고, 악천후 모드가 켜지고, 정체 경보가 울리고, 실제로 막히기까지
  각각 몇 시에 일어났나. 실제 정체 시작 몇 시간 전에 경보가 나갔고, 특보보다 빨랐나.
  A 예측(몇 분 더 걸리나)도 같은 목표 시각에 나란히 둔다.

모델 · 기준 (전부 이미 정한 그대로. 이 사례로 다시 고르지 않는다)
  악천후 모드   trigger_rule.py 의 규칙 (예보 강수 1mm 이상 또는 눈 예보 또는 지금 관측, 발표 + 1시간 <= t)
  정체 경보     combined_eval.py 와 같은 B 로지스틱 회귀 (Train 학습), 임계값은 Dev 겨울에서 정한 기준
                  특보와 같은 경보량 (발표 기준) / 재현율 80% /
                  모드 조합: 모드가 켜진 시간엔 재현율 80%, 꺼진 시간엔 특보와 같은 경보량 (9.2 (1)의 제안, 사례로 확인)
  특보 기준선   t 시점 서울 대설 · 호우특보 발효 중
  A 예측        prediction_share.py 표 (5단계 CatBoost), case_check.py 와 같은 행. A 알림 = 예측 1.3배 이상

사례 (모델은 h = 1 · 3, 목표 시각 8 · 9 · 18 · 19 · 20시만 있다. 판단 시각 t = 목표 시각 - h)
  연습 Dev   2024-11-27(수) 폭설 퇴근 · 11-28(목) 출근 (Test 와 같은 코드 · 같은 그림을 미리 확인)
  Test       2025-12-04(목) 폭설 퇴근 · 12-05(금) 출근, 2026-07-14(화) 호우 퇴근 · 07-15(수) 출근
  A 사례 기준 시각(노션 10.1, 12/2 변경): 퇴근 15 · 17시, 출근 05 · 06시. 그림에 굵게 표시한다.

정의 (돌리기 전에 정함)
  실제 정체      road_congestion_length 의 is_congested (평소 2/3 속도 미만 링크가 도로 길이 30% 이상)
  정체 시작      같은 날 · 도로 · 방향 · 출근(8 · 9시) / 퇴근(18 ~ 20시) 안에서 처음 정체인 목표 시각
                 (그 앞 목표 시각은 정체 아님. 첫 목표 시각(8시 · 18시)에 이미 정체면 그 시각을 시작으로 본다)
  미리 알림      그 목표 시각을 h = 3 (3시간 전) 또는 h = 1 (1시간 전) 판단에서 경보했나
  특보와 비교    특보 발표 시각, 발효 시각과 정체 시작 시각의 차이

모드
  기본     연습 (Dev). holdout 폴더는 읽지 않는다.
  --test   팀이 Test 를 연 뒤(logs/kmj/final/test_opened.json, prediction_test_holdout.parquet)만.

실행
  python src/analysis/case_timeline.py
  python src/analysis/case_timeline.py --test        # Test 를 연 뒤에만
결과 ({mode} = practice / test)
  outputs/tables/ljh/case_timeline/case_{mode}_hourly.csv   사례 x 목표 시각 x h: 모드 · 특보 · 경보 수(기준별) · 실제 정체 수 · 재현율 · A 합계 분
  outputs/tables/ljh/case_timeline/case_{mode}_starts.csv   정체 시작 도로 · 방향마다 3시간 전 / 1시간 전 경보 · 모드 · 특보 · A 알림
  outputs/tables/ljh/case_timeline/case_{mode}_events.csv   사례별 주요 시각 (비 · 눈 시작, 특보 발표 · 발효, 첫 모드, 첫 경보, 첫 정체, 수위 주의 초과)
  outputs/figures/ljh/case_timeline/case_{mode}_{날짜}_v1.png  사례 한 장
  logs/ljh/case_timeline/case_{mode}.json
"""
from __future__ import annotations

import argparse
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

from src.analysis import combined_eval as ce  # noqa: E402
from src.analysis import trigger_rule as tr  # noqa: E402
from src.io_utils import load_processed  # noqa: E402

KST = timezone(timedelta(hours=9))
LOCK_PATH = ROOT / "logs" / "kmj" / "final" / "test_opened.json"
TABLE_DIR = ROOT / "outputs" / "tables" / "ljh" / "case_timeline"
FIG_DIR = ROOT / "outputs" / "figures" / "ljh" / "case_timeline"
LOG_DIR = ROOT / "logs" / "ljh" / "case_timeline"
BIG = ce.BIG
RULES = ["특보와 같은 경보량", "재현율 80%", "모드 조합"]
MAIN_RULE = "특보와 같은 경보량"
RIVER_STATIONS = ["서울시(한강대교)", "서울시(월계2교)", "서울시(중랑교)"]   # 하천변 도로 입력과 같은 관측소

# 사례: 이름, 그림 범위(실제 시각), 퇴근 날, 다음 날 출근, A 사례 기준 시각
CASES = {
    "practice": [
        {"name": "2024-11-27 폭설", "key": "20241127", "kind": "snow",
         "start": "2024-11-26 21:00", "end": "2024-11-28 12:00",
         "pm_day": "2024-11-27", "am_day": "2024-11-28", "case_t": {"pm": [15, 17], "am": [5, 6]}},
    ],
    "test": [
        {"name": "2025-12-04 폭설", "key": "20251204", "kind": "snow",
         "start": "2025-12-04 09:00", "end": "2025-12-05 12:00",
         "pm_day": "2025-12-04", "am_day": "2025-12-05", "case_t": {"pm": [15, 17], "am": [5, 6]}},
        {"name": "2026-07-14 호우", "key": "20260714", "kind": "rain",
         "start": "2026-07-14 09:00", "end": "2026-07-15 12:00",
         "pm_day": "2026-07-14", "am_day": "2026-07-15", "case_t": {"pm": [15, 17], "am": [5, 6]}},
    ],
}


def _check_mode(mode: str) -> None:
    if mode == "test" and not LOCK_PATH.exists():
        raise RuntimeError("Test가 아직 열리지 않았습니다 (logs/kmj/final/test_opened.json 없음). 연습 모드로 돌리세요.")


def _load(name: str, mode: str) -> pd.DataFrame:
    return load_processed(name, include_test=(mode == "test"))


# ── 1. 모드 · 경보 · 정체 · A 예측을 목표 시각 x h 칸으로 ──────────────────
def mode_hours(mode: str) -> pd.DataFrame:
    """trigger_rule.py 와 같은 규칙으로 목표 시각 x h 의 악천후 모드. 고른 값은 logs/ljh/trigger_rule 의 것."""
    if mode == "test":
        tr.load_processed = lambda name, **kw: load_processed(name, include_test=True, **kw)
    g = tr.add_forecast(tr.target_grid())
    chosen = json.loads((ROOT / "logs" / "ljh" / "trigger_rule" / "trigger_rule.json").read_text(encoding="utf-8"))["chosen"]
    on = np.zeros(len(g), bool)
    for h in tr.HORIZONS:
        c = chosen[str(h)]
        m = (g["horizon"] == h).to_numpy()
        on[m] = tr.rule_on(g[m], c["pcp_mm"], c["with_observation"])
    g["mode_on"] = on
    g["date"] = pd.to_datetime(g["date"])
    g["target_hour"] = g["target_hour"].astype(int)
    return g[["date", "target_hour", "horizon", "mode_on", "warn_t", "obs_precip_t", "pcp_max", "sno_max",
              "pty_rain_regions", "pty_snow_regions", "fc_missing", "truth"]]


def cells(mode: str, days: list[str]) -> pd.DataFrame:
    """사례 날의 도로 · 방향 x 목표 시각 x h: 실제 정체(y) · B 점수와 경보 · 특보 · 모드 · A 예측."""
    b, thr = ce.alert_scores(mode)                       # 이미 model_set == mode 행만
    b["date"] = pd.to_datetime(b["date"])
    b["target_hour"] = b["target_hour"].astype(int)
    b = b[b["date"].isin(pd.to_datetime(days))].copy()
    m = mode_hours(mode)
    b = b.merge(m, on=["date", "target_hour", "horizon"], how="left", validate="many_to_one")
    b["b_alert_모드 조합"] = np.where(b["mode_on"].fillna(False), b["b_alert_재현율 80%"], b["b_alert_특보와 같은 경보량"])
    a = pd.read_parquet(ce.A_PRED[mode])
    a["date"] = pd.to_datetime(a["date"])
    a = a[a["date"].isin(pd.to_datetime(days))]
    for col in ["road_id", "direction"]:
        a[col] = a[col].astype(str)
    a["target_hour"] = a["target_hour"].astype(int)
    keep = ["date", "target_hour", "horizon", "road_id", "direction", "road_name", "weather_class", "prior_tt_min",
            "actual_ratio", "pred_ratio", "actual_delay_min", "pred_delay_min"]
    j = b.merge(a[keep], on=ce.KEY, how="left", validate="one_to_one")
    j["t_hour"] = j["target_hour"] - j["horizon"]
    j["a_flag"] = j["pred_ratio"] >= BIG
    j["block"] = np.where(j["target_hour"] < 12, "출근", "퇴근")
    return j, thr


def hourly_table(j: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (d, th, h), g in j.groupby(["date", "target_hour", "horizon"]):
        y = g["y"].to_numpy() == 1
        r = {"date": d.date(), "target_hour": th, "horizon": h, "t_hour": th - h, "roads": len(g),
             "mode_on": bool(g["mode_on"].iloc[0]), "warning_in_effect_t": bool(g["warn_t"].iloc[0]),
             "fcst_pcp_max": g["pcp_max"].iloc[0], "fcst_sno_max": g["sno_max"].iloc[0],
             "obs_precip_t": g["obs_precip_t"].iloc[0], "congested": int(y.sum()),
             "warning_alerts": int(g["warn_alert"].sum()), "warning_hit": int((g["warn_alert"] & y).sum())}
        for rule in RULES:
            f = g[f"b_alert_{rule}"].to_numpy()
            r[f"alerts_{rule}"] = int(f.sum())
            r[f"hit_{rule}"] = int((f & y).sum())
            r[f"recall_{rule}"] = (f & y).sum() / y.sum() if y.any() else np.nan
        ok = g["actual_ratio"].notna()
        r.update({"a_roads": int(ok.sum()), "a_prior_total_min": g.loc[ok, "prior_tt_min"].sum(),
                  "a_actual_total_min": (g.loc[ok, "prior_tt_min"] * g.loc[ok, "actual_ratio"]).sum(),
                  "a_pred_total_min": (g.loc[ok, "prior_tt_min"] * g.loc[ok, "pred_ratio"]).sum(),
                  "a_actual_ratio_mean": g.loc[ok, "actual_ratio"].mean(), "a_pred_ratio_mean": g.loc[ok, "pred_ratio"].mean(),
                  "a_big_actual": int((g["actual_ratio"] >= BIG).sum()), "a_flags": int(g["a_flag"].sum()),
                  "a_mae_min": (g.loc[ok, "actual_delay_min"] - g.loc[ok, "pred_delay_min"]).abs().mean()})
        rows.append(r)
    return pd.DataFrame(rows)


def congestion_starts(j: pd.DataFrame) -> pd.DataFrame:
    """정체 시작 도로 · 방향 · 목표 시각마다 3시간 전 / 1시간 전에 무엇이 울렸나."""
    h1 = j[j["horizon"] == 1].sort_values(["road_id", "direction", "date", "target_hour"])
    prev = h1.groupby(["road_id", "direction", "date", "block"])["y"].shift(1).fillna(0).astype(int)
    st = h1[(h1["y"] == 1) & (prev == 0)][["date", "target_hour", "block", "road_id", "direction", "road_name"]]
    k = j.set_index(["date", "target_hour", "road_id", "direction", "horizon"])
    out = st.copy()
    for h in [3, 1]:
        idx = pd.MultiIndex.from_arrays([st["date"], st["target_hour"], st["road_id"], st["direction"],
                                         np.full(len(st), h)])
        sub = k.reindex(idx)
        for rule in RULES:
            out[f"{rule}_{h}h"] = sub[f"b_alert_{rule}"].fillna(False).to_numpy().astype(bool)
        out[f"특보_{h}h"] = sub["warn_alert"].fillna(False).to_numpy().astype(bool)
        out[f"모드_{h}h"] = sub["mode_on"].fillna(False).to_numpy().astype(bool)
        out[f"A_{h}h"] = sub["a_flag"].fillna(False).to_numpy().astype(bool)
    for name in RULES + ["특보", "모드", "A"]:
        out[f"{name}_lead"] = np.select([out[f"{name}_3h"], out[f"{name}_1h"]], ["3시간 전", "1시간 전"], "놓침")
    return out.reset_index(drop=True)


# ── 2. 날씨 · 특보 · 수위 (실제 시각) ─────────────────────────────────
def weather_window(mode: str, start: str, end: str) -> pd.DataFrame:
    w = _load("weather_hourly", mode)
    w["datetime"] = pd.to_datetime(w["datetime"])
    w = w[(w["datetime"] > pd.Timestamp(start)) & (w["datetime"] <= pd.Timestamp(end))].copy()
    return w[["datetime", "temp_c", "precip_mm", "new_snow_3h_cm", "snow_depth_cm", "precip_type", "event_id",
              "impact", "snow_phase", "warn_snow", "warn_rain"]].reset_index(drop=True)


def warnings_window(mode: str, start: str, end: str) -> pd.DataFrame:
    ww = _load("weather_warnings", mode)
    for col in ["effective_start", "end", "issued_at"]:
        ww[col] = pd.to_datetime(ww[col])
    ww = ww[ww["kind"].isin(["snow", "rain"])]
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    return ww[(ww["end"] > s) & (ww["issued_at"] < e)].sort_values("issued_at").reset_index(drop=True)


def water_window(mode: str, start: str, end: str) -> pd.DataFrame:
    try:
        wl = _load("waterlevel_hourly", mode)
    except FileNotFoundError:
        return pd.DataFrame(columns=["datetime", "obsnm", "over_attwl", "over_wrnwl", "wl_rise_3h"])
    wl["datetime"] = pd.to_datetime(wl["datetime"])
    wl = wl[wl["obsnm"].isin(RIVER_STATIONS) & (wl["datetime"] > pd.Timestamp(start)) & (wl["datetime"] <= pd.Timestamp(end))]
    return wl[["datetime", "obsnm", "wl_last", "wl_rise_3h", "over_attwl", "over_wrnwl"]].reset_index(drop=True)


def key_events(case: dict, w: pd.DataFrame, ww: pd.DataFrame, wl: pd.DataFrame, hourly: pd.DataFrame) -> pd.DataFrame:
    """사례 주요 시각. 시간 자료는 구간 끝 시각(18시 = 17 ~ 18시)."""
    ev = []
    wet = w[w["precip_mm"].fillna(0) > 0]
    if len(wet):
        ev.append(("비 · 눈 관측 시작 (그림 범위 안 첫 강수 시간)", wet["datetime"].iloc[0]))
    heavy = w[w["impact"].notna() & (w["snow_phase"].eq("falling") | w["precip_type"].eq("rain"))]
    if len(heavy):
        ev.append(("악천후 영향 시간 시작 (impact)", heavy["datetime"].iloc[0]))
    for _, r in ww.iterrows():
        kind = "대설" if r["kind"] == "snow" else "호우"
        level = "경보" if r["max_level"] >= 2 else "주의보"
        ev.append((f"{kind}특보 발표 (최고 {level})", r["issued_at"]))
        ev.append((f"{kind}특보 발효", r["effective_start"]))
        ev.append((f"{kind}특보 해제", r["end"]))
    if len(wl):
        over = wl[wl["over_attwl"].fillna(False).astype(bool)]
        if len(over):
            ev.append((f"한강 · 중랑천 수위 관심 초과 ({over['obsnm'].iloc[0]})", over["datetime"].iloc[0]))
    hh = hourly.copy()
    hh["t_dt"] = pd.to_datetime(hh["date"]) + pd.to_timedelta(hh["t_hour"], unit="h")
    hh["target_dt"] = pd.to_datetime(hh["date"]) + pd.to_timedelta(hh["target_hour"], unit="h")
    on = hh[hh["mode_on"]].sort_values("t_dt")
    if len(on):
        r = on.iloc[0]
        ev.append((f"악천후 모드 처음 켜짐 (판단 시각, {int(r['target_hour'])}시 목표 · {int(r['horizon'])}시간 전)", r["t_dt"]))
    al = hh[hh[f"alerts_{MAIN_RULE}"] > 0].sort_values("t_dt")
    if len(al):
        r = al.iloc[0]
        ev.append((f"정체 경보 처음 ({MAIN_RULE}, 판단 시각, {int(r['target_hour'])}시 목표)", r["t_dt"]))
    cg = hh[(hh["horizon"] == 1) & (hh["congested"] > 0)].sort_values("target_dt")
    if len(cg):
        ev.append(("실제 정체 처음 (출퇴근 목표 시각)", cg["target_dt"].iloc[0]))
    out = pd.DataFrame(ev, columns=["event", "time"]).sort_values("time").reset_index(drop=True)
    return out.assign(case=case["name"])


# ── 3. 그림 ─────────────────────────────────────────────────────────
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
RAIN, SNOW, CONG = "#257de0", "#7ab8f5", "#f47230"
WARN_ADV, WARN_WARN = "#fbb315", "#dc3c3d"
MODE, ALERT, APRED = "#6a4ce2", "#00a888", "#4C78A8"


def _font(plt) -> None:
    from matplotlib import font_manager
    for name in ["Malgun Gothic", "NanumGothic", "AppleGothic", "Noto Sans CJK KR", "WenQuanYi Zen Hei"]:
        if any(name == f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


def _style(ax) -> None:
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def draw(case: dict, w: pd.DataFrame, ww: pd.DataFrame, wl: pd.DataFrame, hourly: pd.DataFrame, mode: str,
         path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    _font(plt)
    T0, T1 = pd.Timestamp(case["start"]), pd.Timestamp(case["end"])
    hh = hourly.copy()
    hh["t_dt"] = pd.to_datetime(hh["date"]) + pd.to_timedelta(hh["t_hour"], unit="h")
    hh["target_dt"] = pd.to_datetime(hh["date"]) + pd.to_timedelta(hh["target_hour"], unit="h")
    case_t = {pd.Timestamp(case["pm_day"]) + pd.Timedelta(hours=t) for t in case["case_t"]["pm"]} | \
             {pd.Timestamp(case["am_day"]) + pd.Timedelta(hours=t) for t in case["case_t"]["am"]}

    fig, axes = plt.subplots(4, 1, figsize=(13, 10.5), sharex=True,
                             gridspec_kw={"height_ratios": [1.0, 1.35, 1.15, 1.05], "hspace": 0.45})
    fig.patch.set_facecolor("white")
    mid = w["datetime"] - pd.Timedelta(minutes=30)

    # 1) 비 · 눈
    ax = axes[0]
    is_snow = w["precip_type"].eq("snow").to_numpy()
    ax.bar(mid[~is_snow], w.loc[~is_snow, "precip_mm"], width=pd.Timedelta(minutes=50), color=RAIN, label="비 (mm)")
    ax.bar(mid[is_snow], w.loc[is_snow, "precip_mm"], width=pd.Timedelta(minutes=50), color=SNOW, label="눈 (강수량 mm)")
    ymax = max(float(w["precip_mm"].max() or 0), 1.0) * 1.35
    ax.set_ylim(0, ymax)
    if case["kind"] == "snow":
        ax2 = ax.twinx()
        ax2.plot(w["datetime"], w["snow_depth_cm"], color=INK2, linewidth=1.6, linestyle=(0, (3, 2)), label="쌓인 눈 (cm)")
        ax2.set_ylim(0, max(float(w["snow_depth_cm"].max() or 0), 1.0) * 1.3)
        ax2.tick_params(colors=INK2, labelsize=8, length=0)
        for s in ["top", "right", "left", "bottom"]:
            ax2.spines[s].set_visible(False)
        ax2.set_ylabel("쌓인 눈 (cm)", color=INK2, fontsize=8)
        ax2.legend(loc="upper right", frameon=False, fontsize=8, labelcolor=INK2)
    ax.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=INK2, ncol=2)
    ax.set_ylabel("시간 강수 (mm)", color=INK2, fontsize=9)
    total = w["precip_mm"].sum()
    ax.set_title(f"① 비 · 눈: 서울 ASOS 시간 강수 (그림 범위 합 {total:.1f}mm)", loc="left", fontsize=11, color=INK)
    _style(ax)

    # 2) 무엇이 언제 울렸나 (판단 시각 기준)
    ax = axes[1]
    lanes = {"기상청 특보 (서울)": 3, "악천후 모드 (3시간 전 판단)": 2, "악천후 모드 (1시간 전 판단)": 1,
             f"정체 경보 (3시간 전, {MAIN_RULE})": 0}
    y = lanes["기상청 특보 (서울)"]
    for _, r in ww.iterrows():
        lo, hi = max(r["effective_start"], T0), min(r["end"], T1)
        if hi > lo:
            ax.barh(y, hi - lo, left=lo, height=0.42, color=WARN_WARN if r["max_level"] >= 2 else WARN_ADV)
            kind = "대설" if r["kind"] == "snow" else "호우"
            ax.text(lo + pd.Timedelta(minutes=20), y, f"{kind}{'경보' if r['max_level'] >= 2 else '주의보'} 발효 "
                    f"{r['effective_start']:%d일 %H:%M}", va="center", fontsize=8.5, color=INK)
        if T0 <= r["issued_at"] <= T1:
            ax.plot([r["issued_at"]], [y + 0.32], marker="v", markersize=8, color=INK)
            ax.text(r["issued_at"], y + 0.48, f"발표 {r['issued_at']:%H:%M}", ha="center", fontsize=8, color=INK)
    if ww.empty:
        ax.text(T0 + pd.Timedelta(minutes=30), y, "그림 범위 안 서울 대설 · 호우특보 없음", va="center", fontsize=8.5, color=INK2)
    for h, lane in [(3, "악천후 모드 (3시간 전 판단)"), (1, "악천후 모드 (1시간 전 판단)")]:
        g = hh[(hh["horizon"] == h) & hh["t_dt"].between(T0, T1)]
        ax.scatter(g.loc[g["mode_on"], "t_dt"], [lanes[lane]] * int(g["mode_on"].sum()), marker="s", s=60, color=MODE, zorder=3)
        ax.scatter(g.loc[~g["mode_on"], "t_dt"], [lanes[lane]] * int((~g["mode_on"]).sum()), marker="s", s=60,
                   facecolors="white", edgecolors=MODE, zorder=3)
    g3 = hh[(hh["horizon"] == 3) & hh["t_dt"].between(T0, T1)].copy()
    ax.scatter(g3["t_dt"], [0] * len(g3), s=25 + g3[f"alerts_{MAIN_RULE}"] * 3, color=ALERT, alpha=0.85, zorder=3,
               edgecolors="white", linewidths=1.2)
    for _, r in g3.iterrows():
        ax.text(r["t_dt"], -0.38, f"{int(r[f'alerts_{MAIN_RULE}'])}", ha="center", va="top", fontsize=8, color=INK)
    for t in case_t:
        if T0 <= t <= T1:
            ax.axvline(t, color=INK, linewidth=0.8, linestyle=":", zorder=1)
    for day, hours in [(case["pm_day"], case["case_t"]["pm"]), (case["am_day"], case["case_t"]["am"])]:
        ts = [pd.Timestamp(day) + pd.Timedelta(hours=h) for h in hours]
        x = ts[0] + (ts[-1] - ts[0]) / 2
        if T0 <= x <= T1:
            ax.text(x, 3.85, "A 사례 " + " · ".join(f"{h:02d}" for h in hours) + "시", ha="center", fontsize=8.5, color=INK)
    ax.set_yticks(list(lanes.values()), list(lanes.keys()), fontsize=9, color=INK)
    ax.set_ylim(-0.95, 4.1)
    ax.set_title("② 무엇이 언제 울렸나 (가로 = 판단한 시각 t. ■ 켜짐 □ 꺼짐, 초록 점 숫자 = 3시간 뒤 목표 시각에 경보 낸 도로 · 방향 수)",
                 loc="left", fontsize=10.5, color=INK)
    _style(ax)
    ax.grid(False)

    # 3) 실제 정체 vs 경보 (목표 시각 기준)
    ax = axes[2]
    for d, (a, b) in [(case["am_day"], (7, 9)), (case["pm_day"], (17, 20))]:
        lo, hi = pd.Timestamp(d) + pd.Timedelta(hours=a), pd.Timestamp(d) + pd.Timedelta(hours=b)
        ax.axvspan(max(lo, T0), min(hi, T1), color="#f2f2f2", zorder=0)
    g1 = hh[(hh["horizon"] == 1) & hh["target_dt"].between(T0, T1)]
    g3t = hh[(hh["horizon"] == 3) & hh["target_dt"].between(T0, T1)]
    width = pd.Timedelta(minutes=16)
    ax.bar(g1["target_dt"] - pd.Timedelta(minutes=30) - width, g1["congested"], width=width, color=CONG, label="실제 정체 도로 · 방향")
    ax.bar(g3t["target_dt"] - pd.Timedelta(minutes=30), g3t[f"hit_{MAIN_RULE}"], width=width, color=ALERT,
           label="그중 3시간 전 경보")
    ax.bar(g1["target_dt"] - pd.Timedelta(minutes=30) + width, g1[f"hit_{MAIN_RULE}"], width=width, color=ALERT, alpha=0.5,
           label="그중 1시간 전 경보")
    ax.scatter(g1["target_dt"] - pd.Timedelta(minutes=30), g1["warning_hit"], marker="_", s=260, color=WARN_WARN, zorder=4,
               label="특보 기준선 (1시간 전)이 잡은 수")
    for _, r in g1.iterrows():
        ax.text(r["target_dt"] - pd.Timedelta(minutes=30), r["congested"] + 0.6, f"{int(r['congested'])}", ha="center",
                fontsize=8.5, color=INK)
    ax.set_ylim(0, max(float(g1["congested"].max() if len(g1) else 0), 4) * 1.35)
    ax.set_ylabel("도로 · 방향 수 (180개 중)", color=INK2, fontsize=9)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), frameon=False, fontsize=8, labelcolor=INK2, ncol=2)
    ax.set_title(f"③ 실제 정체와 미리 알림\n(가로 = 목표 시각, 회색 = 출퇴근. 경보: {MAIN_RULE})", loc="left",
                 fontsize=11, color=INK)
    _style(ax)

    # 4) A 예측 vs 실제 (서울 합계 평소 대비)
    ax = axes[3]
    for d, (a, b) in [(case["am_day"], (7, 9)), (case["pm_day"], (17, 20))]:
        lo, hi = pd.Timestamp(d) + pd.Timedelta(hours=a), pd.Timestamp(d) + pd.Timedelta(hours=b)
        ax.axvspan(max(lo, T0), min(hi, T1), color="#f2f2f2", zorder=0)
    for h, marker, dx in [(3, "s", -12), (1, "o", 12)]:
        g = hh[(hh["horizon"] == h) & hh["target_dt"].between(T0, T1)]
        x = g["target_dt"] - pd.Timedelta(minutes=30) + pd.Timedelta(minutes=dx)
        act = 100 * (g["a_actual_total_min"] / g["a_prior_total_min"] - 1)
        pred = 100 * (g["a_pred_total_min"] / g["a_prior_total_min"] - 1)
        if h == 3:
            ax.scatter(x, act, marker="D", s=55, color=CONG, zorder=4, label="실제")
        ax.scatter(x, pred, marker=marker, s=45, color=APRED, alpha=1.0 if h == 3 else 0.55, zorder=4,
                   label=f"A 예측 ({h}시간 전)")
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_ylabel("서울 합계 통행시간\n평소 대비 (%)", color=INK2, fontsize=9)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), frameon=False, fontsize=8, labelcolor=INK2, ncol=3)
    ax.set_title("④ A 예측: 180개 도로 · 방향 통행시간 합이\n평소(입력용)보다 몇 % 더 걸렸나", loc="left", fontsize=11, color=INK)
    _style(ax)
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 3)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d일 %H시"))
    ax.set_xlim(T0, T1)

    label = "Dev 연습" if mode == "practice" else "Test"
    fig.suptitle(f"{case['name']}: 비 · 눈, 특보, 악천후 모드, 정체 경보, 실제 정체를 한 장에 ({label})",
                 x=0.01, ha="left", fontsize=14, color=INK, fontweight="bold")
    fig.text(0.01, 0.005, "모델 · 임계값 · 발동 기준은 Train · Dev 에서 정한 그대로 (이 사례로 다시 고르지 않음). "
             "정체 = 평소 2/3 속도 미만 링크가 도로 길이 30% 이상. 모델은 1 · 3시간 뒤 출퇴근 목표 시각(8 · 9, 18 · 19 · 20시)만 본다. "
             "시간 자료는 구간 끝 시각(18시 = 17 ~ 18시). 자료: TOPIS · 기상청 ASOS · 특보 · 단기예보",
             fontsize=7.3, color=INK2, wrap=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ── 4. 실행 ─────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="Test 를 연 뒤 Test 사례를 본다")
    ap.add_argument("--out", type=Path, help="결과 폴더를 바꿀 때")
    args = ap.parse_args()
    mode = "test" if args.test else "practice"
    _check_mode(mode)
    t0 = time.time()
    table_dir, fig_dir = args.out or TABLE_DIR, args.out or FIG_DIR
    days = sorted({c[k] for c in CASES[mode] for k in ("pm_day", "am_day")})
    j, thr = cells("dev" if mode == "practice" else "test", days)

    hourly = hourly_table(j)
    starts = congestion_starts(j)
    hs, ss, es = [], [], []
    for case in CASES[mode]:
        sel_days = pd.to_datetime([case["pm_day"], case["am_day"]]).date
        hc = hourly[hourly["date"].isin(sel_days)]
        # 퇴근 날 출근 · 출근 날 퇴근은 사례 밖이라 뺀다
        hc = hc[((hc["date"] == pd.Timestamp(case["pm_day"]).date()) & (hc["target_hour"] > 12)) |
                ((hc["date"] == pd.Timestamp(case["am_day"]).date()) & (hc["target_hour"] < 12))]
        sc = starts[((starts["date"] == pd.Timestamp(case["pm_day"])) & (starts["block"] == "퇴근")) |
                    ((starts["date"] == pd.Timestamp(case["am_day"])) & (starts["block"] == "출근"))]
        w = weather_window(mode, case["start"], case["end"])
        ww = warnings_window(mode, case["start"], case["end"])
        wl = water_window(mode, case["start"], case["end"]) if case["kind"] == "rain" else water_window(mode, "2000-01-01", "2000-01-01")
        es.append(key_events(case, w, ww, wl, hc))
        hs.append(hc.assign(case=case["name"]))
        ss.append(sc.assign(case=case["name"]))
        draw(case, w, ww, wl, hc, mode, fig_dir / f"case_{mode}_{case['key']}_v1.png")

    hourly_all = pd.concat(hs, ignore_index=True)
    starts_all = pd.concat(ss, ignore_index=True)
    events_all = pd.concat(es, ignore_index=True)
    for df in (hourly_all, starts_all, events_all):
        df.insert(0, "case", df.pop("case"))
    table_dir.mkdir(parents=True, exist_ok=True)
    hourly_all.round(4).to_csv(table_dir / f"case_{mode}_hourly.csv", index=False, encoding="utf-8-sig")
    starts_all.to_csv(table_dir / f"case_{mode}_starts.csv", index=False, encoding="utf-8-sig")
    events_all.to_csv(table_dir / f"case_{mode}_events.csv", index=False, encoding="utf-8-sig")

    lead = (starts_all.melt(id_vars=["case", "block"], value_vars=[f"{n}_lead" for n in RULES + ["특보", "모드", "A"]],
                            var_name="알림", value_name="미리 알림")
            .assign(알림=lambda d: d["알림"].str.replace("_lead", "", regex=False))
            .groupby(["case", "block", "알림", "미리 알림"]).size().unstack(fill_value=0))
    log = {"run_at": datetime.now(KST).isoformat(timespec="seconds"), "mode": mode, "days": days,
           "thresholds": {str(h): v for h, v in thr.items()}, "cells": len(j),
           "a_matched": int(j["actual_ratio"].notna().sum()), "starts": len(starts_all),
           "seconds": round(time.time() - t0, 1)}
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / f"case_{mode}.json").write_text(json.dumps(log, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(events_all.to_string(index=False))
    cols = ["case", "date", "target_hour", "horizon", "t_hour", "mode_on", "warning_in_effect_t", "congested",
            "warning_hit", f"alerts_{MAIN_RULE}", f"hit_{MAIN_RULE}", "alerts_모드 조합", "hit_모드 조합",
            "a_actual_ratio_mean", "a_pred_ratio_mean", "a_mae_min"]
    print(hourly_all[cols].round(3).to_string(index=False))
    print(lead.to_string())
    print(json.dumps(log, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
