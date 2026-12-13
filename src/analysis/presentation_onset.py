"""
발표 전 보완 4 · 5 (B 담당, 12/13, 공식 결과는 바꾸지 않음): 비 · 눈이 시작되면 어느 도로가 얼마나 빨리 느려지나

  4. 반복 취약 도로(비 9 · 눈 8) vs 나머지 도로의 사건 시작 전후 곡선 (학습 · Test 따로, 사건 부트스트랩 95% 띠)
     + 비 취약 도로 9개 각각의 곡선
  5. 사건마다 '시작 → 지연 정점' 시차 · 정점 크기 · 시간당 오르는 속도 · 처음 +5%를 넘는 시각

정의
  - 비율 = 그 시각 도로 · 방향 통행시간 / 같은 시즌 · 요일 · 시각 평소값 (road_hourly_24h). 평일 시각만 쓴다
  - 사건 = 강한 비 · 호우 · 보통 눈 · 많은 눈 (weather_events, Test 시즌 포함). k = 사건 시작부터 지난 시간
  - 정점 = 시작 뒤 0~8시간 중 비율이 가장 큰 시각 (평일 시각이 6개 이상 있는 사건만)
  - 취약 목록은 Train · Dev로만 정한 data/shared/train_dev/vulnerable_roads_train_dev.csv 그대로

실행
  python src/analysis/presentation_onset.py
결과
  outputs/figures/ljh/presentation/onset_vulnerable_vs_rest.png · onset_rain_roads.png
  outputs/tables/ljh/presentation/onset_curves.csv · onset_peak_events.csv · onset_peak_summary.csv
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.io_utils import add_model_set, load_processed
from src.analysis import hourly_24h as H

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "xtick.color": "#666666", "ytick.color": "#666666", "font.size": 11})
BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#999999", "#191919", "#666666"
FIG = ROOT / "outputs" / "figures" / "ljh" / "presentation"
TAB = ROOT / "outputs" / "tables" / "ljh" / "presentation"
FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
K = range(-3, 13)
PEAK_K = range(0, 9)
N_BOOT = 2000
rng = np.random.default_rng(0)


def load():
    h = pd.concat([pd.read_parquet(H.out_path("train_dev")), pd.read_parquet(H.out_path("holdout"))], ignore_index=True)
    h = add_model_set(h, include_test=True)
    h = h[h["daytype"].eq("평일") & h["ratio"].notna()].copy()
    h["dt"] = pd.to_datetime(h["date"]) + pd.to_timedelta(h["hour"], unit="h")
    vul = pd.read_csv(ROOT / "data/shared/train_dev/vulnerable_roads_train_dev.csv", encoding="utf-8-sig")
    vul = vul[vul["is_vulnerable"]]
    ev = load_processed("weather_events", include_test=True)
    ev = ev[ev["intensity"].isin(["강한 비", "호우", "보통 눈", "많은 눈"])].copy()
    ev["start"] = pd.to_datetime(ev["start"])
    ev["set"] = np.where(ev["model_set"].eq("test"), "test", "learn")
    ev["kind"] = np.where(ev["type"].eq("snow"), "눈", "비")
    ev["uid"] = ev["set"] + "_" + ev["event_id"].astype(str)
    return h, vul, ev


def event_rows(h, vul, ev):
    """사건 × k × 도로 묶음(취약 · 나머지 · 도로별)의 평균 비율"""
    keys = {(t, r, d) for t, r, d in vul[["type", "road_id", "direction"]].itertuples(index=False)}
    names = vul.set_index(["road_id", "direction"])["road_name"].to_dict()
    by_dt = {dt: g for dt, g in h.groupby("dt")}
    rows = []
    for e in ev.itertuples(index=False):
        typ = "snow" if e.kind == "눈" else "rain"
        for k in K:
            g = by_dt.get(e.start + pd.Timedelta(hours=k))
            if g is None:
                continue
            in_list = np.array([(typ, r, d) in keys for r, d in zip(g["road_id"], g["direction"])])
            base = dict(set=e.set, kind=e.kind, uid=e.uid, intensity=e.intensity, start=e.start, k=k)
            rows.append({**base, "group": "취약 목록", "ratio": g.loc[in_list, "ratio"].mean()})
            rows.append({**base, "group": "나머지 도로", "ratio": g.loc[~in_list, "ratio"].mean()})
            for r, d, v in g.loc[in_list, ["road_id", "direction", "ratio"]].itertuples(index=False):
                rows.append({**base, "group": f"{names[(r, d)]} ({d})", "ratio": v})
    return pd.DataFrame(rows).dropna(subset=["ratio"])


def boot_curve(g):
    piv = g.pivot_table(index="uid", columns="k", values="ratio")
    mat = piv.to_numpy()
    med = np.nanmedian(mat, axis=0)
    b = np.empty((N_BOOT, mat.shape[1]))
    for i in range(N_BOOT):
        with np.errstate(all="ignore"):
            b[i] = np.nanmedian(mat[rng.integers(0, len(mat), len(mat))], axis=0)
    lo, hi = np.nanpercentile(b, [2.5, 97.5], axis=0)
    return pd.DataFrame({"k": piv.columns, "median": med, "lo": lo, "hi": hi, "n_events": (~np.isnan(mat)).sum(axis=0)})


def curves_table(r):
    out = []
    for (st, kind, grp), g in r.groupby(["set", "kind", "group"]):
        out.append(boot_curve(g).assign(set=st, kind=kind, group=grp, events=g["uid"].nunique()))
    return pd.concat(out, ignore_index=True)


def fig_vulnerable_vs_rest(c):
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.4), sharex=True)
    for i, kind in enumerate(["비", "눈"]):
        for j, (st, st_name) in enumerate([("learn", "학습 (Train + Dev)"), ("test", "Test")]):
            ax = axes[i, j]
            for grp, col in [("취약 목록", ORANGE), ("나머지 도로", BLUE)]:
                s = c[(c["set"] == st) & (c["kind"] == kind) & (c["group"] == grp) & (c["n_events"] >= 3)]
                if s.empty:
                    continue
                few = s["events"].iloc[0] < 8
                if not few:
                    ax.fill_between(s["k"], (s["lo"] - 1) * 100, (s["hi"] - 1) * 100, color=col, alpha=.15, lw=0)
                ax.plot(s["k"], (s["median"] - 1) * 100, color=col, lw=2, marker="o", ms=5, ls="--" if few else "-",
                        markeredgecolor="white", label=f"{grp} (사건 {s['events'].iloc[0]}개" + (", 구간 생략)" if few else ")"))
            ax.axvline(0, color=GRAY, ls="--", lw=1); ax.axhline(0, color=INK2, lw=.8)
            ax.set_title(f"{kind} · {st_name}", loc="left", fontsize=12, color=INK)
            ax.grid(color="#eeeeee"); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=9, loc="upper right")
            if i == 1:
                ax.set_xlabel("사건 시작부터 지난 시간 (시간)")
            if j == 0:
                ax.set_ylabel("평소보다 느린 정도 (%)")
    axes[0, 0].set_ylim(-4, 20); axes[0, 1].set_ylim(-4, 20)
    axes[1, 0].set_ylim(-10, 55); axes[1, 1].set_ylim(-10, 55)
    for ax in axes.flat:
        ax.set_xticks(range(-2, 13, 2))
    fig.suptitle("반복 취약 도로는 비가 시작되면 나머지 도로보다 빨리, 크게 느려진다 (평일)", x=0.01, ha="left", fontsize=14, color=INK)
    fig.text(0.01, -0.05, "선 = 사건마다 그 시각 도로 묶음 평균 비율의 중앙값, 띠 = 사건 부트스트랩 95% 구간(2,000번). 취약 목록은 비 9 · 눈 8개 도로 · 방향(Train · Dev로 정함), "
             "나머지는 180개 중 그 밖. 사건 3개 미만 시각은 뺌. Test 눈은 사건 5개라 점선.\n"
             "학습 쪽은 목록을 같은 사건으로 골랐으니 차이가 커 보이는 게 당연하다. 목록과 상관없는 근거는 Test 쪽이다.", fontsize=8.5, color=INK2)
    fig.tight_layout()
    fig.savefig(FIG / "onset_vulnerable_vs_rest.png", dpi=200, bbox_inches="tight")


def fig_rain_roads(c):
    rest = c[(c["kind"] == "비") & (c["group"] == "나머지 도로")]
    roads = (c[(c["kind"] == "비") & (c["set"] == "learn") & ~c["group"].isin(["취약 목록", "나머지 도로"]) & c["k"].between(1, 4)]
             .groupby("group")["median"].mean().sort_values(ascending=False).index.tolist())
    fig, axes = plt.subplots(3, 3, figsize=(13, 9), sharex=True, sharey=True)
    for ax, road in zip(axes.flat, roads):
        for st, col, ls, lab in [("learn", ORANGE, "-", "학습"), ("test", ORANGE, "--", "Test")]:
            s = c[(c["kind"] == "비") & (c["set"] == st) & (c["group"] == road) & (c["n_events"] >= 3)]
            ax.plot(s["k"], (s["median"] - 1) * 100, color=col, lw=2 if st == "learn" else 1.6, ls=ls,
                    alpha=1 if st == "learn" else .8, label=f"{lab} ({s['events'].iloc[0]}개 사건)" if len(s) else lab)
        r0 = rest[rest["set"] == "learn"]
        ax.plot(r0["k"], (r0["median"] - 1) * 100, color=GRAY, lw=1.4, label="나머지 도로 (학습)")
        ax.axvline(0, color=GRAY, ls=":", lw=1); ax.axhline(0, color=INK2, lw=.6)
        ax.set_title(road, loc="left", fontsize=11, color=INK); ax.grid(color="#f0f0f0"); ax.set_axisbelow(True)
        ax.set_ylim(-10, 30); ax.set_xticks(range(-2, 13, 2))
    axes[0, 0].legend(frameon=False, fontsize=8.5, loc="upper left")
    for ax in axes[-1]:
        ax.set_xlabel("비 시작부터 지난 시간")
    for ax in axes[:, 0]:
        ax.set_ylabel("평소보다 느린 정도 (%)")
    fig.suptitle("비 반복 취약 도로 9개: 비가 시작되면 각 도로는 얼마나 빨리 느려지나 (평일, 사건 중앙값)", x=0.01, ha="left", fontsize=14, color=INK)
    fig.text(0.01, -0.01, "학습 1~4시간 평균 지연이 큰 순서. 회색 = 나머지 171개 도로 · 방향. 도로 하나에 사건 몇 개라 선이 흔들린다(구간은 그리지 않음).",
             fontsize=8.5, color=INK2)
    fig.tight_layout()
    fig.savefig(FIG / "onset_rain_roads.png", dpi=200, bbox_inches="tight")


def peak_table(r):
    rows = []
    for (st, kind, uid, grp), g in r[r["group"].isin(["취약 목록", "나머지 도로"])].groupby(["set", "kind", "uid", "group"]):
        s = g.set_index("k")["ratio"]
        w = s.reindex(PEAK_K).dropna()
        if len(w) < 6:
            continue
        r0 = s.get(0, np.nan)
        kp = int(w.idxmax())
        over = w[w >= 1.05]
        rows.append(dict(set=st, kind=kind, uid=uid, group=grp, intensity=g["intensity"].iloc[0], start=g["start"].iloc[0],
                         ratio_k0=r0, peak_k=kp, peak_ratio=w.max(),
                         rise_pp_per_h=(w.max() - r0) * 100 / kp if kp > 0 and pd.notna(r0) else np.nan,
                         first_over_5pct_k=int(over.index.min()) if len(over) else np.nan))
    ev = pd.DataFrame(rows)
    summ = (ev.groupby(["kind", "set", "group"])
            .agg(events=("uid", "nunique"), peak_k_median=("peak_k", "median"),
                 peak_k_q25=("peak_k", lambda x: x.quantile(.25)), peak_k_q75=("peak_k", lambda x: x.quantile(.75)),
                 peak_pct_median=("peak_ratio", lambda x: (x.median() - 1) * 100),
                 rise_pp_per_h_median=("rise_pp_per_h", "median"),
                 share_over_5pct=("first_over_5pct_k", lambda x: x.notna().mean()),
                 first_over_5pct_k_median=("first_over_5pct_k", "median"))
            .reset_index())
    return ev, summ


def main():
    h, vul, ev = load()
    r = event_rows(h, vul, ev)
    c = curves_table(r)
    c.to_csv(TAB / "onset_curves.csv", index=False, encoding="utf-8-sig")
    fig_vulnerable_vs_rest(c)
    fig_rain_roads(c)
    pe, ps = peak_table(r)
    pe.to_csv(TAB / "onset_peak_events.csv", index=False, encoding="utf-8-sig")
    ps.to_csv(TAB / "onset_peak_summary.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    print(ps.round(2).to_string())
    v = c[c["group"].isin(["취약 목록", "나머지 도로"]) & c["k"].isin([0, 1, 2, 3, 4, 6])]
    print(v.pivot_table(index=["kind", "set", "group"], columns="k", values="median").sub(1).mul(100).round(1).to_string())


if __name__ == "__main__":
    main()
