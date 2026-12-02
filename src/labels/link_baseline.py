"""
구간(링크) 단위 평소값 · 정체 길이 비율 (B 담당)

도로 전체로 합치면 국지 정체가 묻히므로, 링크마다 평소값을 구하고
도로 · 방향 · 시간마다 '막힌 구간이 도로 길이의 몇 %인가'를 계산한다.

정의
- 링크 평소값   : 같은 시즌 · 링크 · 요일 · 시간대의 맑은 시간 링크 통행시간 중앙값
                  (맑음 = event_id · impact 없음, 칸당 맑은 시간이 MIN_N 미만이면 같은 시즌 · 링크 · 시간의 평일 전체로 대신)
- 링크 비율     : 그 시간 링크 통행시간 ÷ 링크 평소값
- 링크 정체     : 링크 비율 > LINK_RATIO (기본 1.5 = 속도가 평소의 2/3 미만, 도로 단위 기준과 같게)
- 정체 길이 비율: 정체 링크 거리 합 ÷ 도로 전체 거리 (도로 · 방향 · 날짜 · 시간)
- 도로 정체     : 정체 길이 비율 >= ROAD_LENGTH_RATIO (기본 0.3) → is_congested 열 (1 정체 · 0 아님 · 링크가 하나라도 빠지면 빈값)
- 결측 길이 비율: 속도가 없는 링크 거리 합 ÷ 도로 전체 거리 (통제 · 마비 신호로 따로 본다)

기준값은 config/periods.yaml 의 thresholds (congestion_link_ratio · congestion_road_length_ratio)에서 읽는다.

입력
  C 링크 기본표 parquet (팀 공유 드라이브)
  (link_hourly_20261122_v02.parquet, 약 600MB)
  → 연구 기간 · 평일 · 공휴일 제외 · 출퇴근 시간(8 · 9 · 18 · 19 · 20시)만 읽는다

실행
  python src/labels/link_baseline.py
  python src/labels/link_baseline.py --link 경로.parquet --link-ratio 1.5 --road-length-ratio 0.3

결과
  data/shared/{train_dev,holdout}/link_baseline_{split}.parquet          링크 평소값
  data/shared/{train_dev,holdout}/road_congestion_length_{split}.parquet 도로 · 방향 · 시간별 정체 길이 비율 · is_congested
  outputs/tables/ljh/congestion/congestion_length_candidates_train.csv              정체 길이 기준 후보 비교 (학습만)
  logs/ljh/link_baseline/link_baseline.json
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

KST = timezone(timedelta(hours=9))
ROOT = Path(__file__).resolve().parents[2]
import sys  # noqa: E402

if str(ROOT) not in sys.path:  # python src/labels/link_baseline.py 로 바로 실행해도 src 를 찾게
    sys.path.insert(0, str(ROOT))
from src.io_utils import attach_weather_labels  # noqa: E402
DEFAULT_LINK = ROOT / "data" / "derived" / "topis_weather" / "link_hourly_20261122_v02.parquet"
PROC_DIR = ROOT / "data" / "shared"
SPLIT_DIR = {"train": "train_dev", "eval": "holdout"}  # split 값 → data/shared 폴더 · 파일 이름 (io_utils.SPLIT_DIR 과 같음)
TABLE_DIR = ROOT / "outputs" / "tables" / "ljh" / "congestion"

COMMUTE_HOURS = [8, 9, 18, 19, 20]
MIN_N = 5
LENGTH_CANDIDATES = [0.1, 0.2, 0.3, 0.5]   # 정체 길이 비율 기준 후보


def load_thresholds() -> dict:
    """config/periods.yaml 의 정체 기준. 없으면 기본값 (링크 1.5 · 도로 0.3)."""
    th = {"congestion_link_ratio": 1.5, "congestion_road_length_ratio": 0.3}
    try:
        import yaml
        cfg = yaml.safe_load((ROOT / "config" / "periods.yaml").read_text(encoding="utf-8")) or {}
        th.update({k: float(v) for k, v in (cfg.get("thresholds") or {}).items() if k in th})
    except (ImportError, OSError):
        pass
    return th


def add_is_congested(g: pd.DataFrame, road_length_ratio: float) -> pd.DataFrame:
    """도로 · 방향 · 시간마다 정체 여부. 링크가 하나라도 빠지면(is_complete 아님) 빈값으로 둔다."""
    r = g["congestion_length_ratio"]
    g["is_congested"] = (r >= road_length_ratio).astype("Int8").mask(~g["is_complete"])
    return g
COLUMNS = ["link_id", "road_id", "direction", "function_type", "date", "hour", "season", "split",
           "distance_m", "link_travel_time_seconds", "missing_reason", "event_id", "impact"]


def load_links(path: Path) -> pd.DataFrame:
    flt = ((ds.field("in_period") == True) & (ds.field("is_weekday") == True)  # noqa: E712
           & (ds.field("is_holiday") == False) & ds.field("hour").isin(COMMUTE_HOURS))  # noqa: E712
    d = ds.dataset(path).to_table(columns=COLUMNS, filter=flt).to_pandas()
    d["date"] = pd.to_datetime(d["date"])
    attach_weather_labels(d)  # 날씨 판정은 저장소 weather_hourly 에서 (C 표 안의 복사본 대신)
    d["weekday"] = d["date"].dt.weekday.astype("int8")
    clear = d["event_id"].isna() & d["impact"].isna()
    d["weather_group"] = np.where(d["impact"].notna(), "악천후", np.where(clear, "맑음", "약한 비·눈"))
    return d


def make_link_baseline(d: pd.DataFrame) -> pd.DataFrame:
    keys = ["season", "link_id", "weekday", "hour"]
    clear = d[(d["weather_group"] == "맑음") & d["link_travel_time_seconds"].notna()]
    by_day = (clear.groupby(keys)["link_travel_time_seconds"]
              .agg(tt_weekday="median", n_weekday="size").reset_index())
    by_all = (clear.groupby(["season", "link_id", "hour"])["link_travel_time_seconds"]
              .agg(tt_all="median", n_all="size").reset_index())
    meta = d.drop_duplicates(["season", "link_id"])[
        ["season", "split", "link_id", "road_id", "direction", "function_type", "distance_m"]]
    b = (d[keys].drop_duplicates()
         .merge(by_day, on=keys, how="left")
         .merge(by_all, on=["season", "link_id", "hour"], how="left")
         .merge(meta, on=["season", "link_id"], how="left"))
    b["n_weekday"] = b["n_weekday"].fillna(0).astype(int)
    use_day = b["n_weekday"] >= MIN_N
    b["baseline_link_tt_s"] = np.where(use_day, b["tt_weekday"], b["tt_all"])
    b["baseline_n"] = np.where(use_day, b["n_weekday"], b["n_all"])
    b["baseline_level"] = np.where(use_day, "weekday", np.where(b["tt_all"].notna(), "all_weekdays", "none"))
    cols = ["season", "split", "link_id", "road_id", "direction", "function_type", "distance_m",
            "weekday", "hour", "baseline_link_tt_s", "baseline_n", "baseline_level"]
    return b[cols].sort_values(["season", "road_id", "direction", "link_id", "weekday", "hour"]).reset_index(drop=True)


def road_congestion_length(d: pd.DataFrame, b: pd.DataFrame, link_ratio: float) -> pd.DataFrame:
    keys = ["season", "link_id", "weekday", "hour"]
    x = d.merge(b[keys + ["baseline_link_tt_s"]], on=keys, how="left")
    x["link_ratio"] = x["link_travel_time_seconds"] / x["baseline_link_tt_s"]
    valid = x["link_ratio"].notna()
    x["obs_dist"] = x["distance_m"].where(valid, 0.0)
    x["cong_dist"] = x["distance_m"].where(valid & (x["link_ratio"] > link_ratio), 0.0)
    x["miss_dist"] = x["distance_m"].where(x["link_travel_time_seconds"].isna(), 0.0)
    x["is_cong"] = (valid & (x["link_ratio"] > link_ratio)).astype("int16")
    x["is_obs"] = valid.astype("int16")
    g = (x.groupby(["date", "hour", "season", "split", "road_id", "direction", "function_type", "weather_group"])
         .agg(n_links=("link_id", "size"), n_congested_links=("is_cong", "sum"), n_observed_links=("is_obs", "sum"),
              total_distance_m=("distance_m", "sum"), observed_distance_m=("obs_dist", "sum"),
              congested_distance_m=("cong_dist", "sum"), missing_distance_m=("miss_dist", "sum"),
              max_link_ratio=("link_ratio", "max"))
         .reset_index())
    g["congestion_length_ratio"] = g["congested_distance_m"] / g["total_distance_m"]
    g["is_complete"] = g["n_observed_links"] == g["n_links"]  # 링크가 모두 관측된 시간
    g["missing_length_ratio"] = g["missing_distance_m"] / g["total_distance_m"]
    return g.sort_values(["date", "hour", "road_id", "direction"]).reset_index(drop=True)


def compare_candidates(g: pd.DataFrame) -> pd.DataFrame:
    """학습 시즌만: 정체 길이 비율 기준마다 날씨 구분별 해당 시간 비율과 '악천후 ÷ 맑음' 배수."""
    t = g[(g["split"] == "train") & g["is_complete"]]
    rows = []
    for th in LENGTH_CANDIDATES:
        hit = t["congestion_length_ratio"] >= th
        rate = hit.groupby(t["weather_group"]).mean()
        rows.append({"candidate": f"length_ratio>={th:.0%}", "rows": len(t), "positives": int(hit.sum()),
                     "rate_clear": rate.get("맑음"), "rate_light": rate.get("약한 비·눈"),
                     "rate_severe": rate.get("악천후"),
                     "lift_severe_vs_clear": rate.get("악천후") / rate.get("맑음")})
    any_cong = t["n_congested_links"] > 0
    rate = any_cong.groupby(t["weather_group"]).mean()
    rows.append({"candidate": "any_link_congested", "rows": len(t), "positives": int(any_cong.sum()),
                 "rate_clear": rate.get("맑음"), "rate_light": rate.get("약한 비·눈"),
                 "rate_severe": rate.get("악천후"), "lift_severe_vs_clear": rate.get("악천후") / rate.get("맑음")})
    miss = g[g["split"] == "train"].groupby("weather_group")["missing_length_ratio"].mean()
    rows.append({"candidate": "mean_missing_length_ratio", "rows": int((g["split"] == "train").sum()),
                 "positives": None, "rate_clear": miss.get("맑음"), "rate_light": miss.get("약한 비·눈"),
                 "rate_severe": miss.get("악천후"), "lift_severe_vs_clear": miss.get("악천후") / miss.get("맑음")})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description="구간 단위 평소값 · 정체 길이 비율 (B)")
    p.add_argument("--link", type=Path, default=DEFAULT_LINK, help="C 링크 기본표 parquet")
    th = load_thresholds()
    p.add_argument("--link-ratio", type=float, default=th["congestion_link_ratio"],
                   help="링크 정체 기준 (통행시간 ÷ 평소값 초과)")
    p.add_argument("--road-length-ratio", type=float, default=th["congestion_road_length_ratio"],
                   help="도로 정체 기준 (정체 길이 비율 이상)")
    a = p.parse_args()

    d = load_links(a.link)
    b = make_link_baseline(d)
    g = add_is_congested(road_congestion_length(d, b, a.link_ratio), a.road_length_ratio)

    for split in ("train", "eval"):
        out = PROC_DIR / SPLIT_DIR[split]
        out.mkdir(parents=True, exist_ok=True)
        b[b["split"] == split].to_parquet(out / f"link_baseline_{SPLIT_DIR[split]}.parquet", index=False)
        g[g["split"] == split].to_parquet(out / f"road_congestion_length_{SPLIT_DIR[split]}.parquet", index=False)
        print(f"저장: {split} 링크 평소값 {(b['split'] == split).sum():,}칸 · 정체 길이 {(g['split'] == split).sum():,}행")

    cand = compare_candidates(g)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    cand.to_csv(TABLE_DIR / "congestion_length_candidates_train.csv", index=False, encoding="utf-8-sig")

    summary = {
        "run_at": datetime.now(KST).isoformat(timespec="seconds"),
        "input": a.link.name,
        "link_rows": len(d),
        "links": int(d["link_id"].nunique()),
        "link_tt_nan_rows": int(d["link_travel_time_seconds"].isna().sum()),
        "link_ratio_threshold": a.link_ratio,
        "road_length_ratio_threshold": a.road_length_ratio,
        "congested_rows": {s: int(g.loc[g["split"] == s, "is_congested"].sum()) for s in ("train", "eval")},
        "congested_na_rows": int(g["is_congested"].isna().sum()),
        "incomplete_rows": {s: int((~g.loc[g["split"] == s, "is_complete"]).sum()) for s in ("train", "eval")},
        "baseline_cells": len(b),
        "baseline_level_counts": b["baseline_level"].value_counts().to_dict(),
        "road_rows": len(g),
        "min_n": MIN_N,
        "weather_label_mismatch": d.attrs.get("weather_label_mismatch"),
    }
    (ROOT / "logs" / "ljh" / "link_baseline").mkdir(parents=True, exist_ok=True)
    (ROOT / "logs" / "ljh" / "link_baseline" / "link_baseline.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
