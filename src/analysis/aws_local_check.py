"""
도로별 강수 확인 (B 담당, 12/5 · 설명용, 모델은 바꾸지 않는다)

질문
  예측 · 경보 · 악천후 모드는 구별 AWS를 '서울 전체 평균 · 최댓값'으로만 썼다 (데이터 수집 5.2).
  도로가 지나는 구의 AWS 강수를 붙이면, 같은 시각 안에서 '비가 더 온 구의 도로가 더 느렸나'를 설명하나?
  설명한다면 도로별로 켜는 악천후 모드(분석 결과 4.7 한계 (6))에 근거가 생기고, 아니면 서울 전체 규칙으로 충분하다.

방법 (Train · Dev만. Test는 쓰지 않는다. 기준은 돌리기 전에 정함)
  1. 링크 → 구: C 도로 선(road_lines GeoJSON, 링크 꺾인 점 평균 위치)을 구 경계(seoul_municipalities_2015)에 넣는다.
     도로 · 방향마다 구별 링크 길이 비율을 가중치로 쓴다.
  2. AWS 지점 → 구: API허브 지점 정보는 활용신청이 안 돼 있어 지점 번호 → 구 표를 직접 적었다(STN_GU).
     확인 ① 410(기상청, 동작구)이 2022-08-08 일강수 381.5mm로 보도된 동작구 기록과 같다.
     확인 ② 두 지점 강수 상관이 구 중심 거리가 멀수록 낮아지는지 본다 (표가 틀리면 이 관계가 약해진다).
     자리가 확실하지 않은 110 · 418은 뺀다.
  3. 도로별 강수 = 구 강수(구 안 지점 평균)의 링크 길이 가중 평균. 서울 평균 = 쓴 지점 전체 평균.
  4. 대상: 여름 시즌 평일 출퇴근(08 · 09 · 18 · 19 · 20시), 서울 어느 지점이든 1시간 강수 1mm 이상인 시각.
  5. 주 지표: 구 사이 강수 차이가 큰 시각(구 최대 − 최소 5mm 이상)마다, 180개 도로 · 방향에서
     도로별 강수와 통행시간 비율(24시간 표, 정답용 평소값 기준)의 스피어만 상관. 시각 평균과 날짜 단위 부트스트랩 95% 구간.
     판정: Train · Dev 모두 구간이 0보다 크면 '도로별 강수가 설명을 더한다', 아니면 '차이 없음 / 보류'.
     (서울 평균은 같은 시각 안에서는 모든 도로가 같아서 이 차이를 설명할 수 없다)
  6. 보조: 같은 시각 안에서 도로별 강수 10mm 이상 도로와 3mm 미만 도로의 정체 비율 차이.

실행
  python src/analysis/aws_local_check.py
결과
  outputs/tables/ljh/aws_local/road_gu_weights.csv · station_gu.csv · station_distance_corr.csv
  outputs/tables/ljh/aws_local/within_hour_spearman.csv · within_hour_summary.csv · congestion_split.csv
  logs/ljh/aws_local_check/aws_local_check.json
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib.path import Path as MPath
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.io_utils import add_model_set  # noqa: E402

KST = timezone(timedelta(hours=9))
TABLE_DIR = ROOT / "outputs" / "tables" / "ljh" / "aws_local"
LOG_DIR = ROOT / "logs" / "ljh" / "aws_local_check"
ROAD_LINES = sorted((ROOT / "data" / "derived" / "road_lines").glob("road_lines_*_v01_(성공).geojson"))[-1]
GU = ROOT / "data" / "shared" / "reference" / "seoul_municipalities_2015.geojson"
LINKS = ROOT / "data" / "derived" / "topis_weather" / "link_hourly_20261122_v02.parquet"
H24 = ROOT / "data" / "derived" / "topis_weather" / "road_hourly_24h_train_dev_v01.parquet"
AWS = ROOT / "data" / "shared" / "train_dev" / "aws_hourly_train_dev.csv"
COMMUTE = [8, 9, 18, 19, 20]
RAIN_HOUR_MM = 1.0       # 서울 어느 지점이든 이 이상이면 '비 오는 시각'
SPREAD_MM = 5.0          # 구 최대 − 최소가 이 이상인 시각만 주 지표에
HEAVY_MM, LIGHT_MM = 10.0, 3.0
N_BOOT = 2000
SEED = 20261205

# 서울 AWS 지점 → 구 (기상청 지점명 기준. 110 · 418은 자리가 확실하지 않아 뺌)
STN_GU = {108: "종로구", 400: "강남구", 401: "서초구", 402: "강동구", 403: "송파구", 404: "강서구", 405: "양천구",
          406: "도봉구", 407: "노원구", 408: "동대문구", 409: "중랑구", 410: "동작구", 411: "마포구", 412: "서대문구",
          413: "광진구", 414: "성북구", 415: "용산구", 416: "은평구", 417: "금천구", 419: "중구", 421: "성동구",
          423: "구로구", 424: "강북구", 425: "관악구", 509: "관악구", 510: "영등포구", 889: "동작구"}


def gu_polygons() -> dict[str, list[MPath]]:
    g = json.loads(GU.read_text(encoding="utf-8"))
    out = {}
    for f in g["features"]:
        geom = f["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        out[f["properties"]["SIG_KOR_NM"]] = [MPath(np.asarray(p[0])) for p in polys]
    return out


def gu_centroids(polys: dict[str, list[MPath]]) -> pd.DataFrame:
    rows = []
    for name, ps in polys.items():
        v = np.vstack([p.vertices for p in ps])
        rows.append({"gu": name, "lon": v[:, 0].mean(), "lat": v[:, 1].mean()})
    return pd.DataFrame(rows)


def road_gu_weights(polys: dict[str, list[MPath]]) -> pd.DataFrame:
    links = (pq.read_table(LINKS, columns=["link_id", "road_id", "road_name", "direction", "distance_m"]).to_pandas()
             .drop_duplicates("link_id"))
    lines = json.loads(ROAD_LINES.read_text(encoding="utf-8"))["features"]
    mid = {str(f["properties"]["link_id"]): np.asarray(f["geometry"]["coordinates"]).reshape(-1, 2).mean(axis=0)
           for f in lines}
    links["link_id"] = links["link_id"].astype(str)
    links = links[links["link_id"].isin(mid)].copy()
    pts = np.vstack([mid[i] for i in links["link_id"]])
    gu = np.full(len(pts), None, dtype=object)
    for name, ps in polys.items():
        inside = np.zeros(len(pts), dtype=bool)
        for p in ps:
            inside |= p.contains_points(pts)
        gu[inside & (gu == None)] = name  # noqa: E711
    links["gu"] = gu
    w = (links.dropna(subset=["gu"]).groupby(["road_id", "road_name", "direction", "gu"])["distance_m"].sum()
         .rename("m").reset_index())
    w["weight"] = w["m"] / w.groupby(["road_id", "direction"])["m"].transform("sum")
    return w, int(links["gu"].isna().sum()), len(links)


def load_aws() -> pd.DataFrame:
    a = pd.read_csv(AWS, encoding="utf-8-sig", usecols=["datetime", "STN", "RN_HR1"])
    a = a[a["STN"].isin(STN_GU)].copy()
    a["rain"] = a["RN_HR1"].where(a["RN_HR1"] >= 0)
    a["datetime"] = pd.to_datetime(a["datetime"])
    a["gu"] = a["STN"].map(STN_GU)
    return a


def station_distance_corr(a: pd.DataFrame, cent: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    wide = a.pivot_table(index="datetime", columns="STN", values="rain")
    wide = wide[wide.max(axis=1) >= RAIN_HOUR_MM]
    c = wide.corr(method="spearman", min_periods=100)
    xy = cent.set_index("gu")
    rows = []
    stns = list(c.columns)
    for i, s1 in enumerate(stns):
        for s2 in stns[i + 1:]:
            g1, g2 = STN_GU[s1], STN_GU[s2]
            dx = (xy.at[g1, "lon"] - xy.at[g2, "lon"]) * 88.0       # km (위도 37.5도 근처)
            dy = (xy.at[g1, "lat"] - xy.at[g2, "lat"]) * 111.0
            rows.append({"stn1": s1, "stn2": s2, "gu1": g1, "gu2": g2, "km": float(np.hypot(dx, dy)),
                         "rain_corr": c.at[s1, s2]})
    t = pd.DataFrame(rows).dropna()
    rho = spearmanr(t["km"], t["rain_corr"])[0]
    return t, float(rho)


def road_rain(a: pd.DataFrame, w: pd.DataFrame) -> pd.DataFrame:
    gu_rain = a.groupby(["datetime", "gu"])["rain"].mean().rename("gu_rain").reset_index()
    rr = w.merge(gu_rain, on="gu")
    rr = rr.dropna(subset=["gu_rain"])
    rr["wr"] = rr["weight"] * rr["gu_rain"]
    out = rr.groupby(["datetime", "road_id", "direction"]).agg(wr=("wr", "sum"), wsum=("weight", "sum")).reset_index()
    out["local_rain"] = out["wr"] / out["wsum"]
    out = out[out["wsum"] >= 0.5]       # 가중치 절반 이상이 강수 자료 있는 구일 때만
    seoul = a.groupby("datetime")["rain"].agg(seoul_mean="mean", seoul_max="max").reset_index()
    spread = gu_rain.groupby("datetime")["gu_rain"].agg(lambda s: s.max() - s.min()).rename("gu_spread").reset_index()
    return out[["datetime", "road_id", "direction", "local_rain"]].merge(seoul, on="datetime").merge(spread, on="datetime")


def boot_mean(t: pd.DataFrame, col: str, rng: np.random.Generator) -> tuple[float, float, float]:
    by_day = {d: g[col].to_numpy() for d, g in t.groupby("date")}
    keys = list(by_day)
    boots = [np.mean(np.concatenate([by_day[k] for k in rng.choice(keys, len(keys))])) for _ in range(N_BOOT)]
    return float(t[col].mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main() -> None:
    t0 = time.perf_counter()
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    polys = gu_polygons()
    cent = gu_centroids(polys)
    w, n_out, n_links = road_gu_weights(polys)
    w.round(4).to_csv(TABLE_DIR / "road_gu_weights.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{"stn": k, "gu": v} for k, v in STN_GU.items()]).to_csv(TABLE_DIR / "station_gu.csv", index=False,
                                                                        encoding="utf-8-sig")
    n_gu = w.groupby(["road_id", "direction"])["gu"].nunique()
    print(f"링크 {n_links}개 중 구 밖 {n_out}개 · 도로 · 방향 {len(n_gu)}개, 지나는 구 수 중앙값 {n_gu.median():.0f} (최대 {n_gu.max()})")

    a = load_aws()
    sd, dist_rho = station_distance_corr(a, cent)
    sd.round(4).to_csv(TABLE_DIR / "station_distance_corr.csv", index=False, encoding="utf-8-sig")
    oos = pd.read_csv(ROOT / "data" / "shared" / "oos" / "aws_hourly_oos.csv", encoding="utf-8-sig")
    stn410_day = float(oos.loc[(oos["STN"] == 410) & (oos["RN_DAY"] >= 0), "RN_DAY"].max())
    print(f"확인 ① 410 2022-08-08 일강수 최대 {stn410_day}mm · 확인 ② 지점 쌍 거리 vs 강수 상관 스피어만 {dist_rho:.2f}")

    rr = road_rain(a, w)
    h = pd.read_parquet(H24, columns=["date", "hour", "datetime", "season", "road_id", "direction", "daytype", "ratio",
                                      "is_congested"])
    h = add_model_set(h)
    h = h[h["season"].astype(str).str.contains("summer") & h["daytype"].eq("평일") & h["hour"].isin(COMMUTE)]
    h = h[h["model_set"].isin(["train", "dev"])].copy()
    h["datetime"] = pd.to_datetime(h["datetime"])
    d = h.merge(rr, on=["datetime", "road_id", "direction"], how="inner")
    d = d[d["seoul_max"] >= RAIN_HOUR_MM].dropna(subset=["ratio", "local_rain"])

    rows = []
    for (ms, dt), g in d[d["gu_spread"] >= SPREAD_MM].groupby(["model_set", "datetime"]):
        if g["local_rain"].nunique() < 3 or len(g) < 100:
            continue
        rho = spearmanr(g["local_rain"], g["ratio"])[0]
        heavy, light = g[g["local_rain"] >= HEAVY_MM], g[g["local_rain"] < LIGHT_MM]
        rows.append({"model_set": ms, "datetime": dt, "date": dt.date(), "roads": len(g), "gu_spread": g["gu_spread"].iloc[0],
                     "seoul_mean": g["seoul_mean"].iloc[0], "spearman": rho,
                     "n_heavy": len(heavy), "n_light": len(light),
                     "ratio_heavy": heavy["ratio"].median() if len(heavy) else np.nan,
                     "ratio_light": light["ratio"].median() if len(light) else np.nan,
                     "cong_heavy": heavy["is_congested"].mean() if len(heavy) else np.nan,
                     "cong_light": light["is_congested"].mean() if len(light) else np.nan})
    wh = pd.DataFrame(rows)
    wh.round(4).to_csv(TABLE_DIR / "within_hour_spearman.csv", index=False, encoding="utf-8-sig")

    summ, cong = [], []
    for ms in ["train", "dev"]:
        t = wh[wh["model_set"] == ms].dropna(subset=["spearman"])
        m, lo, hi = boot_mean(t, "spearman", rng)
        summ.append({"model_set": ms, "hours": len(t), "days": t["date"].nunique(), "mean_spearman": m, "ci_lo": lo,
                     "ci_hi": hi, "share_positive": float((t["spearman"] > 0).mean())})
        tc = t.dropna(subset=["cong_heavy", "cong_light"]).assign(diff=lambda x: x["cong_heavy"] - x["cong_light"],
                                                                   rdiff=lambda x: x["ratio_heavy"] - x["ratio_light"])
        if len(tc):
            m2, lo2, hi2 = boot_mean(tc, "diff", rng)
            m3, lo3, hi3 = boot_mean(tc, "rdiff", rng)
            cong.append({"model_set": ms, "hours": len(tc), "cong_heavy_minus_light": m2, "ci_lo": lo2, "ci_hi": hi2,
                         "ratio_heavy_minus_light": m3, "ratio_ci_lo": lo3, "ratio_ci_hi": hi3})
    summ = pd.DataFrame(summ)
    summ["judge"] = "도로별 강수가 설명을 더한다" if (summ["ci_lo"] > 0).all() else "차이 없음 / 보류"
    summ.round(4).to_csv(TABLE_DIR / "within_hour_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cong).round(4).to_csv(TABLE_DIR / "congestion_split.csv", index=False, encoding="utf-8-sig")
    print(summ.round(3).to_string())
    print(pd.DataFrame(cong).round(3).to_string())

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "aws_local_check.json").write_text(json.dumps({
        "run_at": datetime.now(KST).isoformat(timespec="seconds"), "test_used": False,
        "links": n_links, "links_outside_gu": n_out, "station_410_rn_day_20220808": stn410_day,
        "station_distance_spearman": round(dist_rho, 3), "rule": {"rain_hour_mm": RAIN_HOUR_MM, "spread_mm": SPREAD_MM},
        "judge": summ["judge"].iloc[0], "seconds": round(time.perf_counter() - t0, 1),
    }, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
