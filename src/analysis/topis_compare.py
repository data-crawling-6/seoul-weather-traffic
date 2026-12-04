"""TOPIS 교통혼잡예보 vs 실제 통행시간 (A 담당, 노션 결과 3.8 '기존 서비스 비교')

비 · 눈 오는 날 TOPIS 예보가 실제보다 얼마나 낮게 봤는지를 맑은 날과 비교한다.
'기존 예보가 비를 반영하나'에 답해 악천후 모드 제안의 근거로 쓴다.

데이터 (data-collect 브랜치, 12/11까지 자동 수집)
  예보  data/raw/topis_forecast/YYYY-MM-DD/link_hourly.csv   매일 05:17, 오늘 · 내일 07~20시 링크 속도
  실제  data/raw/realtime_speed/YYYY-MM-DD/HHMM_link.csv.gz   평일 07:20 ~ 08:45, 17:20 ~ 19:45 (30분마다)
  날씨  ASOS 서울(108) 시간자료. B의 src/clean/weather.py 로 맑음 / 약한 비·눈 / 악천후를 나눈다 (분석 설계 3.3)
  거리  TOPIS 월별 통행속도 파일의 '거리' 열 (data/raw/topis_speed 가장 최근 달)

맞추는 규칙
  - 시각: 예보 timeCd "08" = 실시간 hour_end 8 (07:20 · 07:45 호출) = TOPIS "~08시".
    12/4까지 자료로 0 · +1 · -1시간 어긋남을 비교해 0일 때 링크 속도 상관이 가장 높았다 (0.95 / 0.88 / 0.92)
  - 실제: 한 시간에 두 번(:20 · :45) 받은 링크 통행시간을 평균한다. 정해진 회차만 쓰고 시험 · 수동 실행 회차는 뺀다.
    저장 안 된 회차(config/realtime_gaps.csv)는 빈값이다
  - 링크: 안정 링크 1,753개 중 예보에도 있는 링크만 쓴다 (12/4 기준 1,707개). 예보 · 실제 같은 링크로 더한다
  - 도로 통행시간 = 링크 (거리 / 속도) 합. 링크가 하나라도 빠진 시간은 빈값으로 두고 0으로 채우지 않는다
  - 예보: 그날 05:17에 받은 것(당일)을 쓰고, 그날 수집이 빠졌으면 전날 받은 '내일' 예보로 채운다.
    12/4까지 당일 · 전날 예보는 모든 링크 · 시각에서 값이 같았다 (실행 기록 forecast_same_as_prev_day).
    아침에 새로 받아도 그날 날씨로 바뀌지 않는다는 뜻이다 (추정: 요일 · 시간 패턴으로 만든 예보)

사용법
    python src/analysis/topis_compare.py                   # data-collect 받아서 비교
    python src/analysis/topis_compare.py --no-fetch        # 이미 받은 파일로만
    python src/analysis/topis_compare.py --asos-dir data/raw/asos_dec   # 12월 ASOS가 있는 폴더

결과
    outputs/tables/kmj/topis_compare/topis_compare_rows.csv 날짜 x 시각 x 도로 · 방향
    outputs/tables/kmj/topis_compare/topis_compare_summary.csv 날씨 구분 (x 출근 · 퇴근)
    outputs/figures/kmj/topis_compare.png     발표용 막대그래프
    logs/kmj/topis_compare/topis_compare.json 실행 기록
"""
from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
import tarfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

KST = timezone(timedelta(hours=9))
COLLECT = ROOT / "data" / "raw" / "data_collect"          # data/raw 는 git에 올라가지 않는다
LINKS = ROOT / "outputs" / "tables" / "stable_links_20261122_v01.csv"
GAPS = ROOT / "config" / "realtime_gaps.csv"
OUT_TABLES = ROOT / "outputs" / "tables" / "kmj" / "topis_compare"
OUT_FIG = ROOT / "outputs" / "figures" / "kmj"
LOG = ROOT / "logs" / "kmj" / "topis_compare" / "topis_compare.json"
OK = "INFO-000"
COMMUTE = {8: "출근", 9: "출근", 18: "퇴근", 19: "퇴근", 20: "퇴근"}
WEATHER_ORDER = ["맑음", "약한 비·눈", "악천후", "미확인"]
SLOTS = {"07:20", "07:45", "08:20", "08:45", "17:20", "17:45", "18:20", "18:45", "19:20", "19:45"}
SLOW = 1.2     # 실제가 예보보다 20% 이상 더 걸림


# 1. 받기
def fetch_collect(dest: Path = COLLECT) -> None:
    """data-collect 브랜치의 예보 · 실시간 폴더를 dest 아래에 그대로 푼다 (작업 브랜치는 바꾸지 않는다)"""
    subprocess.run(["git", "fetch", "origin", "data-collect"], cwd=ROOT, check=True)
    tar = subprocess.run(["git", "archive", "--format=tar", "FETCH_HEAD",
                          "data/raw/topis_forecast", "data/raw/realtime_speed"],
                         cwd=ROOT, check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        for m in t.getmembers():
            if not m.isfile():
                continue
            target = dest / Path(m.name).relative_to("data/raw")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(t.extractfile(m).read())


# 2. 읽기
def load_links(forecast_ids: set[str]) -> pd.DataFrame:
    st = pd.read_csv(LINKS, dtype=str, encoding="utf-8-sig")[["link_id", "road_id", "road_name", "direction"]]
    return st[st["link_id"].isin(forecast_ids)].reset_index(drop=True)


def load_distance(speed_dir: Path = ROOT / "data" / "raw" / "topis_speed") -> pd.Series:
    path = sorted(p for p in speed_dir.glob("20??-??.csv"))[-1]
    t = pd.read_csv(path, encoding="utf-8-sig", usecols=["링크아이디", "거리"], low_memory=False)
    t["link_id"] = t["링크아이디"].astype(str)
    return t.drop_duplicates("link_id").set_index("link_id")["거리"].astype(float).rename("distance_m")


def load_forecast(src: Path) -> pd.DataFrame:
    parts = []
    for p in sorted(src.glob("*/link_hourly.csv")):
        f = pd.read_csv(p, dtype={"linkId": str, "stndDt": str, "timeCd": str},
                        encoding="utf-8-sig", usecols=["linkId", "stndDt", "timeCd", "avgSpd"])
        f["run_date"] = p.parent.name
        parts.append(f)
    if not parts:
        raise FileNotFoundError(f"예보 파일이 없습니다: {src}")
    f = pd.concat(parts, ignore_index=True)
    f["date"] = pd.to_datetime(f["stndDt"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
    days = (pd.to_datetime(f["date"]) - pd.to_datetime(f["run_date"])).dt.days
    f["lead"] = days.map({0: "당일", 1: "전날"})
    f["hour_end"] = f["timeCd"].astype(int)
    f = f.rename(columns={"linkId": "link_id", "avgSpd": "fc_spd"}).dropna(subset=["lead"])
    return f[["run_date", "date", "hour_end", "lead", "link_id", "fc_spd"]]


def load_gaps(path: Path = GAPS) -> pd.DataFrame:
    g = pd.read_csv(path, dtype=str)
    return g[["date", "slot", "status"]]


def load_realtime(src: Path, gaps: pd.DataFrame | None = None) -> pd.DataFrame:
    """링크 x 회차. 값이 안 온 링크와 gaps에 적힌 회차는 뺀다 (빈값으로 남는다)"""
    parts = []
    for p in sorted(src.glob("*/*_link.csv.gz")):
        r = pd.read_csv(p, dtype={"link_id": str, "code": str},
                        usecols=["link_id", "hour_end", "code", "prcs_trv_time"])
        r["date"], r["slot"] = p.parent.name, f"{p.name[:2]}:{p.name[2:4]}"
        parts.append(r)
    if not parts:
        raise FileNotFoundError(f"실시간 파일이 없습니다: {src}")
    r = pd.concat(parts, ignore_index=True)
    r = r[r["slot"].isin(SLOTS)]
    if gaps is not None and len(gaps):
        bad = set(zip(gaps["date"], gaps["slot"]))
        r = r[[k not in bad for k in zip(r["date"], r["slot"])]]
    r["trv_s"] = pd.to_numeric(r["prcs_trv_time"], errors="coerce")
    return r[(r["code"] == OK) & r["trv_s"].notna()][["date", "slot", "hour_end", "link_id", "trv_s"]]


def pick_forecast(fc: pd.DataFrame) -> pd.DataFrame:
    """(날짜, 시각, 링크)마다 당일 예보를 쓰고, 없으면 전날 예보"""
    order = fc["lead"].map({"당일": 0, "전날": 1})
    return fc.assign(_o=order).sort_values("_o").drop_duplicates(["date", "hour_end", "link_id"]).drop(columns="_o")


def same_as_prev_day(fc: pd.DataFrame) -> float | None:
    p = fc.pivot_table(index=["date", "hour_end", "link_id"], columns="lead", values="fc_spd")
    if not {"당일", "전날"} <= set(p.columns):
        return None
    p = p.dropna(subset=["당일", "전날"])
    return float((p["당일"] == p["전날"]).mean()) if len(p) else None


# 3. 도로 x 방향 x 시간
def road_sum(link_tt: pd.DataFrame, links: pd.DataFrame, keys: list[str], col: str) -> pd.DataFrame:
    """keys 별로 도로 · 방향 통행시간을 더한다. 링크가 하나라도 빠지면 빈값"""
    n_links = links.groupby(["road_id", "direction"]).size().rename("n_links")
    d = link_tt.merge(links[["link_id", "road_id", "direction"]], on="link_id", how="inner")
    g = d.groupby(keys + ["road_id", "direction"]).agg(**{col: (col, "sum"), "n_ok": (col, "count")})
    # 링크가 전부 빠진 도로도 줄은 남긴다 (빈값으로 세려고)
    grid = link_tt[keys].drop_duplicates().merge(n_links.reset_index()[["road_id", "direction"]], how="cross")
    g = g.reindex(pd.MultiIndex.from_frame(grid))
    g["n_ok"] = g["n_ok"].fillna(0)
    g = g.join(n_links, on=["road_id", "direction"])
    g.loc[g["n_ok"] < g["n_links"], col] = np.nan
    return g[[col]].reset_index()


def actual_hourly(rt: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    link = rt.groupby(["date", "hour_end", "link_id"]).agg(act_tt=("trv_s", "mean")).reset_index()
    slots = rt.groupby(["date", "hour_end"])["slot"].nunique().rename("n_slots")
    return road_sum(link, links, ["date", "hour_end"], "act_tt").join(slots, on=["date", "hour_end"])


def forecast_hourly(fc: pd.DataFrame, links: pd.DataFrame, dist: pd.Series) -> pd.DataFrame:
    f = fc.join(dist, on="link_id")
    f["fc_tt"] = np.where(f["fc_spd"] > 0, f["distance_m"] / (f["fc_spd"] / 3.6), np.nan)
    f = f.dropna(subset=["fc_tt"])
    road = road_sum(f[["date", "hour_end", "link_id", "fc_tt"]], links, ["date", "hour_end"], "fc_tt")
    lead = f.groupby(["date", "hour_end"])["lead"].agg(lambda x: "당일" if (x == "당일").all() else "전날 포함")
    return road.join(lead, on=["date", "hour_end"])


# 4. 날씨
def weather_hourly(asos_dir: Path | None) -> pd.DataFrame | None:
    """끝 시각 기준 시간별 날씨 구분. ASOS가 없으면 None (모두 '미확인')"""
    if asos_dir is None or not any(Path(asos_dir).glob("*.csv")):
        return None
    from src.clean import weather as W
    df = W.load_asos([asos_dir])
    df, ev = W.extract_events(df)
    df = W.mark_impact(df, ev) if len(ev) else df.assign(impact="")
    cls = np.where(df["impact"].fillna("") != "", "악천후",
                   np.where(df["event_id"].notna(), "약한 비·눈", "맑음"))
    kind = df["precip_type"].replace("", np.nan) if "precip_type" in df else np.nan
    out = pd.DataFrame({"datetime": df["datetime"], "weather_class": cls,
                        "precip_mm": df["precip_mm"], "temp_c": df["temp_c"], "precip_type": kind})
    out.loc[df["missing_obs"].fillna(True).values, "weather_class"] = "미확인"
    return out


def add_weather(rows: pd.DataFrame, w: pd.DataFrame | None) -> pd.DataFrame:
    rows = rows.copy()
    rows["datetime"] = pd.to_datetime(rows["date"]) + pd.to_timedelta(rows["hour_end"], unit="h")
    if w is None:
        rows["weather_class"], rows["precip_mm"], rows["temp_c"], rows["precip_type"] = "미확인", np.nan, np.nan, np.nan
        return rows
    rows = rows.merge(w, on="datetime", how="left")
    rows["weather_class"] = rows["weather_class"].fillna("미확인")
    return rows


# 5. 비교
def compare(act: pd.DataFrame, fch: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    road = links.drop_duplicates(["road_id", "direction"])[["road_id", "road_name", "direction"]]
    d = fch.merge(act, on=["date", "hour_end", "road_id", "direction"], how="inner").merge(
        road, on=["road_id", "direction"], how="left")
    d["commute"] = d["hour_end"].map(COMMUTE)
    d["err_min"] = (d["act_tt"] - d["fc_tt"]) / 60          # + 면 실제가 예보보다 더 걸림
    d["ratio"] = d["act_tt"] / d["fc_tt"]
    return d


def summarize(rows: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    ok = rows.dropna(subset=["act_tt", "fc_tt"])
    g = ok.groupby(by, observed=True)
    s = pd.DataFrame({
        "hours": g.apply(lambda x: x[["date", "hour_end"]].drop_duplicates().shape[0], include_groups=False),
        "days": g["date"].nunique(),
        "rows": g.size(),
        "mae_min": g["err_min"].apply(lambda x: x.abs().mean()),
        "bias_min": g["err_min"].mean(),
        "ratio_median": g["ratio"].median(),
        "slow_share": g["ratio"].apply(lambda x: (x >= SLOW).mean()),
        "act_min_mean": g["act_tt"].mean() / 60,
        "fc_min_mean": g["fc_tt"].mean() / 60,
    }).reset_index()
    if "weather_class" in by:
        s["weather_class"] = pd.Categorical(s["weather_class"], WEATHER_ORDER, ordered=True)
        s = s.sort_values(by)
        s["weather_class"] = s["weather_class"].astype(str)
    return s.round(4)


def summary_table(rows: pd.DataFrame) -> pd.DataFrame:
    a = summarize(rows, ["weather_class"]).assign(commute="전체")
    b = summarize(rows, ["weather_class", "commute"])
    return pd.concat([a, b], ignore_index=True)[["weather_class", "commute"] + [
        c for c in a.columns if c not in ("weather_class", "commute")]]


# 6. 그림
def plot(summary: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Malgun Gothic", "NanumGothic", "AppleGothic", "Noto Sans CJK KR"]:
        if name in names:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False

    s = summary[summary["commute"] == "전체"]
    s = s[s["weather_class"] != "미확인"] if (s["weather_class"] != "미확인").any() else s
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    labels = [f"{w}\n({h}시간)" for w, h in zip(s["weather_class"], s["hours"])]
    colors = {"맑음": "#8fb3d9", "약한 비·눈": "#6b8fbf", "악천후": "#d9534f", "미확인": "#bbbbbb"}
    c = [colors.get(w, "#999999") for w in s["weather_class"]]
    axes[0].bar(labels, s["mae_min"], color=c)
    axes[0].set_title("예보 오차 (MAE, 분)")
    axes[1].bar(labels, s["slow_share"] * 100, color=c)
    axes[1].set_title("실제가 예보보다 20% 이상 더 걸린 비율 (%)")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("TOPIS 혼잡예보 vs 실제 (평일 출퇴근, 도로 · 방향 단위)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fetch", action="store_true", help="data-collect를 새로 받지 않고 있는 파일로만")
    ap.add_argument("--src", default=str(COLLECT))
    ap.add_argument("--asos-dir", default=str(ROOT / "data" / "raw" / "asos_dec"),
                    help="12월 ASOS csv 폴더. 없으면 날씨는 '미확인'")
    args = ap.parse_args()
    src = Path(args.src)
    if not args.no_fetch:
        fetch_collect(src)

    fc = load_forecast(src / "topis_forecast")
    links = load_links(set(fc["link_id"]))
    gaps = load_gaps()
    rt = load_realtime(src / "realtime_speed", gaps)
    act = actual_hourly(rt, links)
    fch = forecast_hourly(pick_forecast(fc[fc["link_id"].isin(links["link_id"])]), links, load_distance())
    w = weather_hourly(Path(args.asos_dir))
    rows = add_weather(compare(act, fch, links), w)
    summary = summary_table(rows)

    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    cols = ["date", "hour_end", "commute", "road_id", "road_name", "direction", "lead", "n_slots",
            "act_tt", "fc_tt", "err_min", "ratio", "weather_class", "precip_type", "precip_mm", "temp_c"]
    rows[cols].sort_values(["date", "hour_end", "road_id", "direction", "lead"]).to_csv(
        OUT_TABLES / "topis_compare_rows.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    summary.to_csv(OUT_TABLES / "topis_compare_summary.csv", index=False, encoding="utf-8-sig")
    plot(summary, OUT_FIG / "topis_compare.png")

    log = {
        "run_at": datetime.now(KST).isoformat(timespec="seconds"),
        "forecast_runs": sorted(fc["run_date"].unique().tolist()),
        "realtime_days": sorted(rt["date"].unique().tolist()),
        "realtime_slots": int(rt[["date", "slot"]].drop_duplicates().shape[0]),
        "gap_slots": int(len(gaps)),
        "forecast_same_as_prev_day": same_as_prev_day(fc),
        "links_used": int(len(links)),
        "roads_used": int(links[["road_id", "direction"]].drop_duplicates().shape[0]),
        "rows": int(len(rows)),
        "rows_blank": int(rows[["act_tt", "fc_tt"]].isna().any(axis=1).sum()),
        "weather": "ASOS" if w is not None else "미확인 (ASOS 없음)",
        "weather_hours": rows.drop_duplicates(["date", "hour_end"])["weather_class"].value_counts().to_dict(),
    }
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(log, ensure_ascii=False))
    print(summary[summary["commute"] == "전체"].to_string(index=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
