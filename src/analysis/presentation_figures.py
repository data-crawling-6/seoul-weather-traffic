"""
발표용 그림 3개 (B 담당, 12/13 발표 전 보완, 공식 결과는 바꾸지 않음)

  1. q2_vulnerable_repeat.png       반복 취약 도로(비 9 · 눈 8)가 Train · Dev · Test 사건마다 상위 20%에 든 비율
  2. q1_intensity_by_road_type.png  평일 출퇴근 강도 × 도로 유형: 통행시간 비율 중앙값과 90번째 백분위
  3. event_onset_curve_ci.png       비 · 눈 시작 · 그침 전후 서울 평균 비율, 사건 부트스트랩 95% 띠 (학습 · Test 따로)

Test 표는 12/5에 연 것을 읽기만 한다. 3번은 Test 사건까지 넣은 첫 사건 곡선이다
(기존 test_open/comparison/comparison_event_curve.png 는 사건 목록을 학습 기간에서만 읽었다).

실행
  python src/analysis/presentation_figures.py
결과
  outputs/figures/ljh/presentation/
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
from src.analysis import hourly_24h as H, vulnerable_roads as V

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666", "font.size": 11})
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#999999", "#191919", "#666666"
OUT = ROOT / "outputs" / "figures" / "ljh" / "presentation"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)


# ---------- 1. 반복 취약 도로: Train · Dev · Test 사건 중 상위 20%에 든 비율 ----------
def fig_vulnerable():
    final = pd.read_csv(ROOT / "data/shared/train_dev/vulnerable_roads_train_dev.csv", encoding="utf-8-sig")
    final = final[final["is_vulnerable"]]
    e_learn = pd.read_csv(ROOT / "outputs/tables/ljh/vulnerable/vulnerable_event_ratios_train_dev.csv", encoding="utf-8-sig")
    e_test = V.event_ratios(V.load_ratios("eval"))
    e_test["model_set"] = "test"
    e = pd.concat([e_learn, e_test], ignore_index=True)
    lift = pd.read_csv(ROOT / "outputs/tables/ljh/test_open/vulnerable_test_check.csv", encoding="utf-8-sig").set_index("type")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [9, 8]})
    for ax, typ, name in zip(axes, ["rain", "snow"], ["비", "눈"]):
        lst = final[final["type"] == typ].copy()
        lst["label"] = lst["road_name"] + " (" + lst["direction"] + ")"
        rows = []
        for ms in ["train", "dev", "test"]:
            part = e[(e["type"] == typ) & (e["model_set"] == ms)]
            n_ev = part["event_id"].nunique()
            hits = part[part["top20"].astype(bool)].groupby(["road_id", "direction"])["event_id"].nunique()
            for _, r in lst.iterrows():
                rows.append({"label": r["label"], "set": ms, "n_ev": n_ev,
                             "share": hits.get((r["road_id"], r["direction"]), 0) / n_ev if n_ev else np.nan})
        d = pd.DataFrame(rows)
        order = d[d["set"] == "test"].sort_values("share")["label"].tolist()
        y = {lab: i for i, lab in enumerate(order)}
        ax.axvline(0.2, color=GRAY, ls="--", lw=1)
        ax.text(0.21, -0.75, "우연이면 20%", color=INK2, fontsize=9, va="center")
        for lab in order:
            v = d[d["label"] == lab]["share"]
            ax.plot([v.min(), v.max()], [y[lab]] * 2, color="#dddddd", lw=2, zorder=1)
        for ms, c, off, lab_ms in [("train", BLUE, -0.18, "Train"), ("dev", ORANGE, 0, "Dev"), ("test", AQUA, 0.18, "Test")]:
            s = d[d["set"] == ms]
            n_ev = int(s["n_ev"].iloc[0])
            ax.scatter(s["share"], [y[l] + off for l in s["label"]], s=60, color=c, edgecolor="white", lw=1.5,
                       zorder=3, label=f"{lab_ms} (사건 {n_ev}개)")
        ax.set_yticks(range(len(order))); ax.set_yticklabels(order); ax.set_ylim(-1.1, len(order) - 0.5)
        ax.set_xlim(0, 1.02); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.grid(axis="x", color="#eeeeee"); ax.set_axisbelow(True)
        ax.set_xlabel("그 도로가 사건마다 느려진 정도 상위 20%에 든 비율")
        L = lift.loc[typ]
        ax.set_title(f"{name}: 학습으로 고른 {len(order)}개 도로 · 방향\nTest 적중 {L['test_hit_rate']:.0%} = 우연의 {L['lift']:.1f}배 (순열 p {L['perm_p']:.4f})",
                     loc="left", fontsize=12, color=INK)
        ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.suptitle("반복 취약 도로는 Test(2025~26 겨울 · 2026 여름)에서도 다시 상위에 들었다", x=0.01, ha="left", fontsize=14, color=INK)
    fig.text(0.01, -0.02, "비는 비가 오는 시간, 눈은 눈이 내리는 시간의 통행시간 비율(평소 대비)로 사건마다 180개 도로 · 방향 순위를 매김. "
             "목록은 Train · Dev로만 정함. 근거: vulnerable_roads_train_dev.csv · test_open/vulnerable_test_check.csv",
             fontsize=8.5, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "q2_vulnerable_repeat.png", dpi=200, bbox_inches="tight")
    return d


# ---------- 2. 강도 × 도로 유형: 중앙값과 상위 10% ----------
def fig_intensity():
    q = pd.read_csv(ROOT / "outputs/tables/ljh/gap_check/q1_intensity_learn_test.csv", encoding="utf-8-sig")
    groups = ["맑음", "약한 비·눈", "강한 비", "호우", "보통 눈", "많은 눈"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, ft in zip(axes, ["도시고속도로", "주간선도로"]):
        x = np.arange(len(groups)); w = 0.36
        for i, (st, c, lab) in enumerate([("learn", BLUE, "학습 (Train + Dev)"), ("test", ORANGE, "Test")]):
            s = q[(q["set"] == st) & (q["function_type"] == ft)].set_index("group").reindex(groups)
            xs = x + (i - 0.5) * (w + 0.04)
            ax.bar(xs, (s["median"] - 1) * 100, width=w, color=c, label=f"{lab} 중앙값", zorder=2)
            ax.scatter(xs, (s["p90"] - 1) * 100, marker="_", s=260, lw=2.5, color=c, zorder=3)
            ax.vlines(xs, (s["median"] - 1) * 100, (s["p90"] - 1) * 100, color=c, lw=1, alpha=.5, zorder=1)
            for xx, (gname, r) in zip(xs, s.iterrows()):
                if gname != "맑음":
                    ax.text(xx, -7, f"{int(r['events'])}", ha="center", fontsize=8, color=INK2)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks(x); ax.set_xticklabels(groups)
        ax.text(-0.45, -7, "사건 수", fontsize=8, color=INK2, ha="right")
        ax.set_ylim(-10, 110 if ft == "도시고속도로" else 55); ax.set_yticks([t for t in ax.get_yticks() if t >= 0])
        ax.set_title(ft, loc="left", fontsize=12, color=INK)
        ax.grid(axis="y", color="#eeeeee"); ax.set_axisbelow(True)
    axes[0].set_ylabel("평소보다 느려진 정도 (%)"); axes[1].set_ylabel("평소보다 느려진 정도 (%)")
    axes[0].scatter([], [], marker="_", s=200, color=INK2, label="가로줄: 상위 10% (느린 쪽)")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("평일 출퇴근: 보통은 몇 % 느려지는 데 그치지만, 느린 10%는 도시고속도로에서 크게 벌어진다",
                 x=0.01, ha="left", fontsize=14, color=INK)
    fig.text(0.01, -0.02, "막대 = 도로 · 방향 × 시간의 통행시간 비율 중앙값 - 1, 가로줄 = 90번째 백분위. 강도 순서는 일관되지 않다(호우 < 강한 비). "
             "Test 호우 1개 · 많은 눈 2개 사건이라 크게 해석하지 않는다. 근거: outputs/tables/ljh/gap_check/q1_intensity_learn_test.csv",
             fontsize=8.5, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "q1_intensity_by_road_type.png", dpi=200, bbox_inches="tight")
    return q


# ---------- 3. 사건 시작 · 그침 전후 곡선 + 사건 부트스트랩 95% 띠 ----------
def city_series():
    parts = [pd.read_parquet(H.out_path("train_dev")), pd.read_parquet(H.out_path("holdout"))]
    h = add_model_set(pd.concat(parts, ignore_index=True), include_test=True)
    h["day2"] = np.where(h["daytype"].eq("평일"), "평일", "주말")
    c = (h.groupby(["model_set", "date", "hour", "day2"], dropna=False)["ratio"].mean().reset_index().dropna(subset=["ratio"]))
    c["dt"] = pd.to_datetime(c["date"]) + pd.to_timedelta(c["hour"], unit="h")
    c = c.drop_duplicates("dt")
    return c


def fig_event_curve(n_boot=2000):
    c = city_series()
    cs = c.set_index("dt")["ratio"]
    wd = set(c.loc[c["day2"].eq("평일"), "dt"])
    ev = load_processed("weather_events", include_test=True)
    ev = ev[ev["intensity"].isin(["강한 비", "호우", "보통 눈", "많은 눈"])].copy()
    ev["start"] = pd.to_datetime(ev["start"]); ev["end"] = pd.to_datetime(ev["end"])
    ev["set"] = np.where(ev["model_set"].eq("test"), "test", "learn")
    ev["uid"] = ev["set"] + "_" + ev["event_id"].astype(str)
    rows = []
    for _, e in ev.iterrows():
        for ref, col in [("start", "시작"), ("end", "그침")]:
            for k in range(-3, 13):
                t = e[ref] + pd.Timedelta(hours=k)
                if t in wd and t in cs.index:
                    rows.append({"set": e["set"], "uid": e["uid"], "kind": "눈" if e["type"] == "snow" else "비",
                                 "ref": col, "k": k, "ratio": cs[t]})
    cur = pd.DataFrame(rows)

    def band(g):
        piv = g.pivot_table(index="uid", columns="k", values="ratio")
        mat = piv.to_numpy()
        med = np.nanmedian(mat, axis=0)
        boots = np.empty((n_boot, mat.shape[1]))
        for b in range(n_boot):
            idx = rng.integers(0, len(mat), len(mat))
            with np.errstate(all="ignore"):
                boots[b] = np.nanmedian(mat[idx], axis=0)
        lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
        n = (~np.isnan(mat)).sum(axis=0)
        return pd.DataFrame({"k": piv.columns, "med": med, "lo": lo, "hi": hi, "n": n})

    summ = []
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.4), sharex=True, sharey=True)
    for i, (st, st_name) in enumerate([("learn", "학습 (Train + Dev)"), ("test", "Test")]):
        for j, ref in enumerate(["시작", "그침"]):
            ax = axes[i, j]
            for kind, col in [("비", BLUE), ("눈", ORANGE)]:
                g = cur[(cur["set"] == st) & (cur["ref"] == ref) & (cur["kind"] == kind)]
                if g.empty:
                    continue
                b = band(g); n_ev = g["uid"].nunique()
                b = b[b["n"] >= 3]
                few = n_ev < 8
                if not few:
                    ax.fill_between(b["k"], (b["lo"] - 1) * 100, (b["hi"] - 1) * 100, color=col, alpha=.15, lw=0)
                ax.plot(b["k"], (b["med"] - 1) * 100, color=col, lw=2, marker="o", ms=5, ls="--" if few else "-",
                        markeredgecolor="white", label=f"{kind} (사건 {n_ev}개" + (", 적어서 구간 생략)" if few else ")"))
                summ.append(b.assign(set=st, ref=ref, kind=kind, n_events=n_ev))
            ax.axvline(0, color=GRAY, ls="--", lw=1); ax.axhline(0, color=INK2, lw=.8); ax.set_ylim(-15, 25)
            ax.set_title(f"{st_name} · 사건 {ref} 전후", loc="left", fontsize=12, color=INK)
            ax.grid(color="#eeeeee"); ax.set_axisbelow(True)
            ax.legend(frameon=False, fontsize=9, loc="upper right")
            if i == 1:
                ax.set_xlabel(f"{ref}부터 지난 시간 (시간)")
            if j == 0:
                ax.set_ylabel("서울 평균 통행시간\n평소보다 느린 정도 (%)")
    fig.suptitle("눈 · 비가 시작되면 1시간 안에 느려지기 시작해 2~4시간 뒤 가장 느리다 (평일)",
                 x=0.01, ha="left", fontsize=14, color=INK)
    fig.text(0.01, -0.02, "선 = 사건별 그 시각 서울 평균 비율의 중앙값, 띠 = 사건을 다시 뽑은 부트스트랩 95% 구간(2,000번). 강한 비 · 호우 · 보통 눈 · 많은 눈 사건, "
             "평일 시각만, 사건 3개 미만인 시각은 뺌. Test 눈은 사건 5개(점선)라 구간을 그리지 않음. 서울 평균이라 도로별 급증은 묽어진다.",
             fontsize=8.5, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "event_onset_curve_ci.png", dpi=200, bbox_inches="tight")
    return pd.concat(summ, ignore_index=True)


# ---------- 4. 평일 24시간 히트맵 (발표용: 좁은 색 범위 · 출퇴근 표시 · 사건 수) ----------
def fig_heatmap(vmax=0.06):
    parts = [pd.read_parquet(H.out_path("train_dev")), pd.read_parquet(H.out_path("holdout"))]
    h = add_model_set(pd.concat(parts, ignore_index=True), include_test=True)
    h = h[h["daytype"].eq("평일")].copy()
    h["group"] = h["impact"].fillna(h["weather_group"])
    eid = h["event_id"].fillna(h["impact_event_id"])
    h["ev"] = np.where(eid.notna(), np.where(h["model_set"].eq("test"), "t", "l") + "_" + eid.astype("Int64").astype(str), None)
    city = (h.groupby(["model_set", "date", "hour", "group"], dropna=False)["ratio"].mean().reset_index().dropna(subset=["ratio"]))
    groups = ["맑음", "약한 비·눈", "강한 비", "호우", "보통 눈", "많은 눈"]
    tab = city.pivot_table(index="group", columns="hour", values="ratio", aggfunc="median").reindex(groups)
    n_ev = h.dropna(subset=["ev"]).groupby("group")["ev"].nunique().reindex(groups)
    n_hr = city.groupby("group").size().reindex(groups)
    few = n_ev.fillna(99) < 10

    fig, ax = plt.subplots(figsize=(13, 4.6))
    vals = (tab.to_numpy() - 1) * 100
    im = ax.imshow(vals, aspect="auto", cmap="RdBu_r", vmin=-vmax * 100, vmax=vmax * 100)
    for i, g in enumerate(groups):
        if few[g]:
            ax.add_patch(plt.Rectangle((-0.5, i - 0.5), 24, 1, facecolor="white", alpha=.55, lw=0, zorder=2))
            ax.add_patch(plt.Rectangle((-0.5, i - 0.5), 24, 1, fill=False, hatch="/", edgecolor="#c8c8c8", lw=0, zorder=2))
        for j in range(24):
            v = vals[i, j]
            if abs(v) >= vmax * 100 * 0.6:
                ax.text(j, i, f"{v:+.0f}", ha="center", va="center", fontsize=7.5, zorder=3,
                        color=INK if few[g] or abs(v) < vmax * 100 * 0.85 else "white")
    for a, b in [(8, 9), (18, 20)]:
        ax.add_patch(plt.Rectangle((a - 0.5, -0.5), b - a + 1, len(groups), fill=False, edgecolor=INK, lw=1.8, zorder=4))
        ax.text((a + b) / 2, -0.75, "출근" if a == 8 else "퇴근", ha="center", va="bottom", fontsize=10, color=INK)
    ax.set_xticks(range(24)); ax.set_xticklabels([f"{x}" for x in tab.columns], fontsize=9)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([f"{g}  (사건 {int(n_ev[g])}개)" if pd.notna(n_ev[g]) else f"{g}  (시간 {int(n_hr[g]):,})" for g in groups])
    ax.set_xlabel("시각 (끝 시각 기준: 8 = 07~08시)")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=.85, pad=.015)
    cb.set_label("평소보다 느린 정도 (%)"); cb.outline.set_visible(False)
    cb.set_ticks([-6, -3, 0, 3, 6]); cb.set_ticklabels(["-6 이하", "-3", "0", "+3", "+6 이상"])
    fig.suptitle("평일 비는 출근 끝(9 · 10시)과 저녁(19~21시)에 가장 느려진다. 눈 퇴근은 오히려 빨라진다",
                 x=0.01, ha="left", fontsize=14, color=INK, y=1.04)
    fig.text(0.01, -0.06, "칸 = 그 시각 서울 평균 통행시간 비율(180개 도로 · 방향)의 중앙값 - 1. 학습(Train · Dev)과 Test 평일을 합침. "
             "색은 ±6%에서 끝 색으로 묶었고 ±4% 넘는 칸에 숫자. 흐린 빗금 = 사건 10개 미만(값이 흔들림).\n눈 퇴근이 빠른 것은 눈 예보에 일찍 퇴근 · 운행을 줄인 영향으로 보이나 교통량 자료가 없어 확인 못 함. 근거: road_hourly_24h_*_v01",
             fontsize=8.5, color=INK2)
    fig.savefig(OUT / "heatmap_weekday_24h.png", dpi=200, bbox_inches="tight")
    return tab, n_ev


if __name__ == "__main__":
    if "--only-heatmap" in sys.argv:
        t, n = fig_heatmap()
        print(n); print(((t - 1) * 100).round(1).to_string())
        sys.exit()
    fig_heatmap()
    d1 = fig_vulnerable()
    print(d1.pivot_table(index="label", columns="set", values="share").round(2))
    fig_intensity()
    s3 = fig_event_curve()
    pd.set_option("display.width", 200)
    print(s3[s3["k"].isin([0, 1, 2, 3, 4, 6])].round(3).to_string())
