"""
2022-08-08 강남 폭우 타임라인 그림 (B, oos_case.py 에서 부른다)

세 칸, 가로축은 8/8 00시 ~ 8/9 12시 (실제 시각).
  위    서울 ASOS 시간 강수 (막대는 그 1시간 구간에 그린다: '18시' = 17~18시)
  가운데 무엇이 언제 울렸나: 기상청 호우특보(서울) · 악천후 모드(발동 기준, 3시간 전 판단) · 정체 경보(3시간 전, 재현율 80% 기준)
  아래  실제 정체: 서울 180개 도로 · 방향 중 정체 비율 (8월 맑은 평일 같은 시간 평균과 비교)
특보 시각은 data/raw/kma_warning_oos/warning_detail.csv 에서 서울이 들어간 발표만 읽어 적었다 (8/8: 06:00 주의보 발표 · 08:00 발효,
12:50 서남 · 동남권 경보, 16:40 서북 · 동북권 경보, 8/10 해제).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
RAIN, CONG, USUAL = "#257de0", "#f47230", "#9c9c9c"
WARN_ADV, WARN_WARN = "#fbb315", "#dc3c3d"
MODE, ALERT = "#6a4ce2", "#00a888"
T0, T1 = pd.Timestamp("2022-08-08 00:00"), pd.Timestamp("2022-08-09 12:00")
# 서울이 들어간 호우특보 (warning_detail.csv)
ADVISORY_ISSUED = pd.Timestamp("2022-08-08 06:00")
ADVISORY_START = pd.Timestamp("2022-08-08 08:00")
WARNING_SE = pd.Timestamp("2022-08-08 12:50")    # 서남권 · 동남권(강남)
WARNING_ALL = pd.Timestamp("2022-08-08 16:40")   # 서북권 · 동북권까지


def _font() -> None:
    for name in ["NanumGothic", "Malgun Gothic", "AppleGothic", "Noto Sans CJK KR"]:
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


def draw(city: pd.DataFrame, summary: pd.DataFrame, trig: pd.DataFrame, path: Path) -> None:
    _font()
    c = city.copy()
    c["datetime"] = pd.to_datetime(c["datetime"])
    c = c[(c["datetime"] > T0) & (c["datetime"] <= T1)]
    mid = c["datetime"] - pd.Timedelta(minutes=30)          # 구간 가운데
    fig, axes = plt.subplots(3, 1, figsize=(13, 8.2), sharex=True,
                             gridspec_kw={"height_ratios": [1.1, 1.25, 1.35], "hspace": 0.28})
    fig.patch.set_facecolor("white")

    # 위: 강수
    ax = axes[0]
    ax.bar(mid, c["precip_mm"], width=pd.Timedelta(minutes=50), color=RAIN)
    for t, v in zip(mid, c["precip_mm"]):
        if v >= 20:
            ax.text(t, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_ylabel("시간 강수 (mm)", color=INK2, fontsize=9)
    ax.set_ylim(0, 38)
    ax.set_title("비: 서울 ASOS 시간 강수 (8/8 하루 128.8mm)", loc="left", fontsize=11, color=INK)
    _style(ax)

    # 가운데: 무엇이 언제 울렸나
    ax = axes[1]
    lanes = {"기상청 호우특보 (서울)": 2, "악천후 모드 (발동 기준, 3시간 전)": 1, "정체 경보 (3시간 전, 재현율 80%)": 0}
    y = lanes["기상청 호우특보 (서울)"]
    ax.barh(y, ADVISORY_ISSUED - ADVISORY_START, left=ADVISORY_START, height=0)   # 축 범위용
    ax.barh(y, WARNING_SE - ADVISORY_START, left=ADVISORY_START, height=0.42, color=WARN_ADV)
    ax.barh(y, T1 - WARNING_SE, left=WARNING_SE, height=0.42, color=WARN_WARN)
    ax.plot([ADVISORY_ISSUED], [y], marker="v", markersize=9, color=INK)
    ax.text(ADVISORY_ISSUED, y + 0.32, "06:00 주의보 발표", ha="center", fontsize=8.5, color=INK)
    ax.text(ADVISORY_START + pd.Timedelta(minutes=20), y, "주의보", va="center", fontsize=8.5, color="#0b0b0b")
    ax.text(WARNING_SE + pd.Timedelta(minutes=20), y, "경보 12:50 강남 등 동남·서남권 → 16:40 서울 전역",
            va="center", fontsize=8.5, color="white")
    h3 = trig[trig["horizon"] == 3].copy()
    h3["t_dt"] = pd.to_datetime(h3["date"]) + pd.to_timedelta(h3["target_hour"] - 3, unit="h")
    on = h3[h3["mode_on"] & (h3["t_dt"] <= T1)]
    ax.scatter(on["t_dt"], [lanes["악천후 모드 (발동 기준, 3시간 전)"]] * len(on), marker="s", s=70, color=MODE, zorder=3)
    s3 = summary[summary["horizon"] == 3].copy()
    s3["t_dt"] = pd.to_datetime(s3["date"]) + pd.to_timedelta(s3["target_hour"] - 3, unit="h")
    s3 = s3[s3["t_dt"] <= T1]
    ax.scatter(s3["t_dt"], [0] * len(s3), s=20 + s3["alert_80_n"] * 2.2, color=ALERT, alpha=0.85, zorder=3,
               edgecolors="white", linewidths=1.5)
    # 출근 · 퇴근 묶음마다 글자 하나 (점끼리 1시간 간격이라 따로 쓰면 겹친다)
    s3["block"] = s3["date"].astype(str) + (s3["target_hour"] < 12).map({True: "a", False: "p"})
    for _, g in s3.groupby("block"):
        x = g["t_dt"].mean()
        hours = "·".join(f"{h}" for h in g["target_hour"])
        ax.text(x, 1 + 0.3, f"→ {hours}시 목표", ha="center", fontsize=8, color=INK2)
        ax.text(x, -0.42, "경보 " + " · ".join(str(int(v)) for v in g["alert_80_n"]) + "곳\n실제 정체 "
                + " · ".join(str(int(v)) for v in g["congested"]) + "곳", ha="center", va="top", fontsize=8, color=INK)
    ax.set_yticks(list(lanes.values()), list(lanes.keys()), fontsize=9, color=INK)
    ax.set_ylim(-1.35, 2.6)
    ax.set_title("경보: 언제 울렸나 (점 = 판단한 시각, 정체 경보 숫자 = 경보 낸 도로·방향 수 / 그 목표 시각 실제 정체 수)",
                 loc="left", fontsize=11, color=INK)
    _style(ax)
    ax.grid(False)

    # 아래: 실제 정체
    ax = axes[2]
    for d in ["2022-08-08", "2022-08-09"]:
        for a, b in [(7, 9), (17, 20)]:
            lo, hi = pd.Timestamp(d) + pd.Timedelta(hours=a), pd.Timestamp(d) + pd.Timedelta(hours=b)
            if lo < T1:
                ax.axvspan(lo, min(hi, T1), color="#f2f2f2", zorder=0)
    ax.plot(mid, c["usual_share"] * 100, color=USUAL, linewidth=2, linestyle=(0, (3, 2)), label="8월 맑은 평일 같은 시간")
    ax.plot(mid, c["congested_share"] * 100, color=CONG, linewidth=2, marker="o", markersize=4, label="8/8~9 실제")
    pk = c.loc[c["congested_share"].idxmax()]
    ax.annotate(f"{pk['datetime'].hour}시 {pk['congested_share'] * 100:.1f}%\n(평소 {pk['usual_share'] * 100:.1f}%)",
                (pk["datetime"] - pd.Timedelta(minutes=30), pk["congested_share"] * 100), xytext=(12, -4),
                textcoords="offset points", fontsize=9, color=INK)
    c2 = c[c["datetime"] >= "2022-08-09 06:00"]
    pk2 = c2.loc[c2["congested_share"].idxmax()]
    ax.annotate(f"9일 {pk2['datetime'].hour}시 {pk2['congested_share'] * 100:.1f}%",
                (pk2["datetime"] - pd.Timedelta(minutes=30), pk2["congested_share"] * 100), xytext=(-12, 4),
                textcoords="offset points", fontsize=9, color=INK, ha="right")
    ax.text(pd.Timestamp("2022-08-08 07:05"), 23.2, "회색 = 모델이 맞히는 출퇴근 목표 시각 (8·9시, 18·19·20시)", fontsize=8, color=INK2)
    ax.set_ylabel("정체 도로·방향 비율 (%)", color=INK2, fontsize=9)
    ax.set_ylim(0, 25)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0.9), frameon=False, fontsize=9, labelcolor=INK2)
    ax.set_title("실제 정체: 서울 180개 도로·방향 중 막힌 비율", loc="left", fontsize=11, color=INK)
    _style(ax)
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 3)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d일 %H시"))
    ax.set_xlim(T0, T1)

    fig.suptitle("2022-08-08 강남 폭우: 학습에 없던 날, 경보는 언제 울렸나", x=0.01, ha="left", fontsize=14,
                 color=INK, fontweight="bold")
    fig.text(0.01, 0.005, "모델 · 임계값은 Train · Dev 에서 정한 그대로 (이 날로 다시 고르지 않음). 정체 = 평소 2/3 속도 미만 링크가 도로 길이 30% 이상. "
             "막대 · 선은 그 1시간 구간(18시 = 17~18시). 자료: TOPIS · 기상청 ASOS · 특보 · 단기예보",
             fontsize=7.5, color=INK2)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
