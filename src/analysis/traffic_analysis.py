"""[서연] 악천후일-비교일 교통량 변화, 도로 집계, K-means 군집."""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]

import sys  # noqa: E402

if str(ROOT) not in sys.path:  # python src/analysis/traffic_analysis.py 로 바로 실행해도 src 를 찾게
    sys.path.insert(0, str(ROOT))
from src.io_utils import (  # noqa: E402
    add_model_set,
    data_root as _data_root,
    derived_of,
    derived_root as _derived_root,
)

# 원본 데이터 위치: 저장소 data/raw/ (io_utils.data_root). C 결합표는 data/derived/topis_weather/ (io_utils.derived_root)
DATA_ROOT = _data_root()
TRAFFIC_DIR = _derived_root() / "topis_weather"
TRAVEL_FILE = "commute_20261122_v05.parquet"


def _default_travel_path() -> Path:
    """통행시간 v05: data/derived/topis_weather/ (팀 공유 드라이브)."""
    return TRAFFIC_DIR / TRAVEL_FILE
REQUIRED = {"date", "matched_date", "role", "split", "season", "road_id", "road_name",
            "spot_id", "io_type", "hour", "commute_period", "traffic_volume",
            "intensity", "precip_mm", "new_snow_cm"}


def latest_input(root: Path = ROOT) -> Path:
    """교통량·악천후일 결합 CSV. outputs/tables 에 없으면 팀 공유 드라이브에서 받은
    data/derived/topis_traffic_volume/ 파일을 쓴다 (PR #23 에서 큰 CSV 를 저장소에서 뺌)."""
    files = sorted((root / "outputs/tables/ysy").glob("yang_seoyeon_traffic_weather_days_joined_*_(성공)_v*.csv"))
    if not files:
        files = sorted((root / "data" / "derived" / "topis_traffic_volume").glob("traffic_weather_days_joined_*_v*.csv"))
    if not files:
        raise FileNotFoundError("교통량·악천후일 결합 CSV가 없습니다. 팀 공유 드라이브의 CSV를 "
                                "data/derived/topis_traffic_volume/ 에 받아 두세요.")
    return files[-1]


def make_pairs(data: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    missing = REQUIRED - set(data.columns)
    if missing:
        raise ValueError(f"필수 열 누락: {sorted(missing)}")
    d = data.copy()
    d["date"] = pd.to_datetime(d["date"], errors="raise").dt.strftime("%Y-%m-%d")
    d["matched_date"] = pd.to_datetime(d["matched_date"], errors="raise").dt.strftime("%Y-%m-%d")
    d["traffic_volume"] = pd.to_numeric(d["traffic_volume"], errors="coerce")
    keys = ["road_id", "spot_id", "io_type", "hour"]
    bad = d.loc[d["role"].eq("악천후일")].copy()
    control = d.loc[d["role"].eq("비교일"), ["date", *keys, "traffic_volume"]].copy()
    control = control.rename(columns={"date": "matched_date", "traffic_volume": "comparison_volume"})
    if bad.duplicated(["date", *keys]).any() or control.duplicated(["matched_date", *keys]).any():
        raise ValueError("날짜·지점·방향·시간 관측 키가 중복됩니다.")
    pairs = bad.merge(
        control,
        on=["matched_date", *keys],
        how="left",
        validate="one_to_one",
        indicator="_comparison_merge",
    )
    structurally_unmatched = pairs["_comparison_merge"].eq("left_only")
    pairs = pairs.rename(columns={"date": "severe_date", "traffic_volume": "severe_volume"})
    valid = pairs["severe_volume"].notna() & pairs["comparison_volume"].notna() & pairs["comparison_volume"].gt(0)
    pairs["volume_delta"] = np.where(valid, pairs["severe_volume"] - pairs["comparison_volume"], np.nan)
    pairs["volume_change_pct"] = np.where(valid, pairs["volume_delta"] / pairs["comparison_volume"] * 100, np.nan)
    pairs["pair_status"] = np.select(
        [pairs["severe_volume"].isna(), pairs["comparison_volume"].isna(), pairs["comparison_volume"].eq(0)],
        ["악천후값_결측", "비교일값_결측", "비교일값_0"], default="유효")
    report = {
        "severe_rows": len(bad),
        "pair_rows": len(pairs),
        "valid_pairs": int(valid.sum()),
        "missing_or_zero_pairs": int((~valid).sum()),
        "structurally_unmatched_comparison_rows": int(structurally_unmatched.sum()),
        "comparison_volume_missing_rows": int(pairs["comparison_volume"].isna().sum()),
    }
    pairs = pairs.drop(columns="_comparison_merge")
    return pairs, report


def aggregate_roads(pairs: pd.DataFrame) -> pd.DataFrame:
    group = ["split", "model_set", "season", "severe_date", "matched_date", "road_id", "road_name",
             "hour", "commute_period", "intensity", "precip_mm", "new_snow_cm"]
    return (pairs.groupby(group, dropna=False, observed=True)
            .agg(spot_direction_pairs=("pair_status", "size"),
                 valid_pairs=("volume_change_pct", "count"),
                 severe_volume_median=("severe_volume", "median"),
                 comparison_volume_median=("comparison_volume", "median"),
                 volume_delta_median=("volume_delta", "median"),
                 volume_change_pct_median=("volume_change_pct", "median"))
            .reset_index())


def make_features(roads: pd.DataFrame, model_set: str) -> pd.DataFrame:
    selected = roads.loc[roads["model_set"].eq(model_set)].copy()
    selected["is_snow"] = pd.to_numeric(selected["new_snow_cm"], errors="coerce").fillna(0).gt(0)
    selected["is_rain"] = (
        pd.to_numeric(selected["precip_mm"], errors="coerce").fillna(0).gt(0)
        & ~selected["is_snow"]
    )
    rows = []
    for (road_id, road_name), g in selected.groupby(["road_id", "road_name"], observed=True):
        values = g["volume_change_pct_median"]
        rows.append({"model_set": model_set, "road_id": road_id, "road_name": road_name,
                     "median_change_pct": values.median(),
                     "change_iqr": values.quantile(.75) - values.quantile(.25),
                     # 결측은 "감소하지 않음"이 아니므로 분모에서 제외한다.
                     "decrease_share": values.dropna().lt(0).mean() if values.notna().any() else np.nan,
                     "morning_median": g.loc[g["commute_period"].eq("morning"), "volume_change_pct_median"].median(),
                     "evening_median": g.loc[g["commute_period"].eq("evening"), "volume_change_pct_median"].median(),
                     "rain_median": g.loc[g["is_rain"], "volume_change_pct_median"].median(),
                     "snow_median": g.loc[g["is_snow"], "volume_change_pct_median"].median(),
                     "valid_road_hours": int(values.notna().sum())})
    return pd.DataFrame(rows)


def cluster_roads(
    train_features: pd.DataFrame,
    dev_features: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    cols = ["median_change_pct", "change_iqr", "decrease_share", "morning_median", "evening_median"]
    complete = train_features.dropna(subset=cols).copy()
    if len(complete) < 4:
        raise ValueError("K-means에 사용할 완전한 도로 특징이 4개 미만입니다.")
    scaler = StandardScaler()
    x = scaler.fit_transform(complete[cols])
    scores = {}
    inertias = {}
    upper = min(6, len(complete) - 1)
    for k in range(2, upper + 1):
        candidate = KMeans(n_clusters=k, random_state=42, n_init=20).fit(x)
        labels = candidate.labels_
        scores[k] = float(silhouette_score(x, labels))
        inertias[k] = float(candidate.inertia_)
    best_k = max(scores, key=scores.get)
    model = KMeans(n_clusters=best_k, random_state=42, n_init=20)
    complete["cluster"] = model.fit_predict(x)
    train_result = train_features.merge(
        complete[["road_id", "cluster"]], on="road_id", how="left", validate="one_to_one"
    )

    dev_complete = dev_features.dropna(subset=cols).copy()
    if not dev_complete.empty:
        dev_complete["cluster"] = model.predict(scaler.transform(dev_complete[cols]))
    dev_result = dev_features.merge(
        dev_complete[["road_id", "cluster"]], on="road_id", how="left", validate="one_to_one"
    )

    agreement = train_result[["road_id", "cluster"]].merge(
        dev_result[["road_id", "cluster"]], on="road_id", suffixes=("_train", "_dev"), validate="one_to_one"
    )
    comparable = agreement[["cluster_train", "cluster_dev"]].notna().all(axis=1)
    agreement_rate = float(
        agreement.loc[comparable, "cluster_train"].eq(agreement.loc[comparable, "cluster_dev"]).mean()
    ) if comparable.any() else None

    combined = pd.concat([train_result, dev_result], ignore_index=True)
    cluster_summary = (combined.dropna(subset=["cluster"])
        .groupby(["model_set", "cluster"], observed=True)
        .agg(road_count=("road_id", "nunique"),
             median_change_pct=("median_change_pct", "median"),
             median_change_iqr=("change_iqr", "median"),
             median_decrease_share=("decrease_share", "median"),
             morning_median=("morning_median", "median"),
             evening_median=("evening_median", "median"),
             rain_median=("rain_median", "median"),
             snow_median=("snow_median", "median"),
             median_valid_road_hours=("valid_road_hours", "median"))
        .reset_index())

    distances = model.transform(x)
    complete["distance_to_centroid"] = distances[np.arange(len(complete)), complete["cluster"].astype(int)]
    representatives = (complete.sort_values(["cluster", "distance_to_centroid"])
        .groupby("cluster", observed=True).head(5)
        [["cluster", "road_id", "road_name", "distance_to_centroid", *cols]])

    report = {
        "feature_columns": cols,
        "best_k": int(best_k),
        "silhouette_scores": {str(k): v for k, v in scores.items()},
        "elbow_inertias": {str(k): v for k, v in inertias.items()},
        "clustered_roads": len(complete),
        "unclustered_roads": int(train_result["cluster"].isna().sum()),
        "dev_clustered_roads": len(dev_complete),
        "dev_unclustered_roads": int(dev_result["cluster"].isna().sum()),
        "train_dev_comparable_roads": int(comparable.sum()),
        "train_dev_same_cluster_roads": int(
            agreement.loc[comparable, "cluster_train"].eq(agreement.loc[comparable, "cluster_dev"]).sum()
        ),
        "train_dev_cluster_agreement_rate": agreement_rate,
        "fit_scope": "train only",
        "dev_scope": "prediction with train-fitted scaler and centroids",
        "random_state": 42,
    }
    return train_result, dev_result, cluster_summary, representatives, report


def _latest_analysis_report(root: Path) -> tuple[Path, dict]:
    log_dir = root / "logs/ysy/traffic_analysis"
    files = sorted({
        *log_dir.glob("traffic_analysis_*_(성공)_v*.json"),
        *log_dir.glob("yang_seoyeon_traffic_analysis_*_(성공)_v*.json"),
    })
    if not files:
        raise FileNotFoundError("성공한 교통량 분석 JSON 로그가 없습니다.")
    path = files[-1]
    report = json.loads(path.read_text(encoding="utf-8"))
    required_outputs = {"clusters", "dev_clusters", "cluster_summary", "representatives"}
    missing = required_outputs - set(report.get("outputs", {}))
    if missing:
        raise ValueError(f"최신 분석 로그에 시각화 입력 경로가 없습니다: {sorted(missing)}")
    return path, report


def visualize_latest(root: Path = ROOT, data_root: Path = DATA_ROOT) -> dict:
    """[서연] 최신 분석 결과만 읽어 표·그래프·지도를 만든다. 분석은 재실행하지 않는다."""
    try:
        import matplotlib.pyplot as plt
        import geopandas as gpd
        import folium
    except ImportError as exc:
        raise RuntimeError(
            "시각화 패키지가 없습니다. youth-isolation 환경에 matplotlib, geopandas, folium이 필요합니다."
        ) from exc

    # [서연] Windows 제출 환경에서 한글 제목·범례가 네모로 깨지지 않게 한다.
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False

    log_path, analysis = _latest_analysis_report(root)
    output_paths = {name: Path(path) for name, path in analysis["outputs"].items()}
    train = pd.read_csv(output_paths["clusters"], encoding="utf-8-sig")
    development = pd.read_csv(output_paths["dev_clusters"], encoding="utf-8-sig")
    summary = pd.read_csv(output_paths["cluster_summary"], encoding="utf-8-sig")
    representatives = pd.read_csv(output_paths["representatives"], encoding="utf-8-sig")

    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S")
    suffix = f"{stamp}_(성공)_v01"
    figure_dir = root / "outputs/figures/ysy"
    table_dir = root / "outputs/tables/ysy"
    log_dir = root / "logs/ysy/traffic_analysis"
    figure_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "train_dev_plot": figure_dir / f"cluster_train_dev_{suffix}.png",
        "commute_plot": figure_dir / f"cluster_commute_{suffix}.png",
        "weather_plot": figure_dir / f"cluster_weather_{suffix}.png",
        "map_png": figure_dir / f"cluster_map_{suffix}.png",
        "map_html": figure_dir / f"cluster_map_{suffix}.html",
        "dev_unclustered": table_dir / f"yang_seoyeon_cluster_dev_unclassified_{suffix}.csv",
        "interpretation": table_dir / f"yang_seoyeon_cluster_interpretation_{suffix}.json",
        "visualization_log": log_dir / f"traffic_visualization_{suffix}.json",
    }
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("시각화 출력 경로가 이미 존재합니다.")

    split_order = [value for value in ["train", "dev"] if value in set(summary["model_set"])]
    clusters = sorted(summary["cluster"].dropna().astype(int).unique())
    colors = {0: "#d95f02", 1: "#1b9e77", 2: "#7570b3", 3: "#e7298a"}

    def grouped_plot(columns: list[str], labels: list[str], title: str, ylabel: str, path: Path) -> None:
        fig, axes = plt.subplots(1, len(split_order), figsize=(6 * len(split_order), 4), sharey=True)
        if len(split_order) == 1:
            axes = [axes]
        x = np.arange(len(clusters))
        width = 0.8 / len(columns)
        for ax, split in zip(axes, split_order):
            part = summary.loc[summary["model_set"].eq(split)].set_index("cluster")
            for idx, (column, label) in enumerate(zip(columns, labels)):
                values = [part.at[cluster, column] if cluster in part.index else np.nan for cluster in clusters]
                ax.bar(x + (idx - (len(columns) - 1) / 2) * width, values, width, label=label)
            ax.axhline(0, color="black", linewidth=.8)
            ax.set_xticks(x, [f"군집 {cluster}" for cluster in clusters])
            ax.set_title(split)
            ax.set_ylabel(ylabel)
            ax.legend()
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)

    grouped_plot(["median_change_pct"], ["전체"], "군집별 Train/Dev 교통량 변화", "변화율 중앙값(%)", paths["train_dev_plot"])
    grouped_plot(["morning_median", "evening_median"], ["출근", "퇴근"], "군집별 출퇴근 교통량 변화", "변화율 중앙값(%)", paths["commute_plot"])
    grouped_plot(["rain_median", "snow_median"], ["비", "눈"], "군집별 비·눈 교통량 변화", "변화율 중앙값(%)", paths["weather_plot"])

    unclassified = development.loc[development["cluster"].isna()].copy()
    unclassified.to_csv(paths["dev_unclustered"], index=False, encoding="utf-8-sig")

    geo_files = sorted((derived_of(data_root) / "road_lines").glob("road_lines_*_(성공).geojson"))
    mapping_files = sorted(TRAFFIC_DIR.glob("link_hourly_*_v02.parquet"))
    if not geo_files or not mapping_files:
        raise FileNotFoundError("도로 GeoJSON 또는 링크-도로 매핑 Parquet를 찾지 못했습니다.")
    links = gpd.read_file(geo_files[-1])
    mapping = pd.read_parquet(mapping_files[-1], columns=["link_id", "road_id", "road_name"]).drop_duplicates()
    links["link_id"] = links["link_id"].astype(str)
    mapping["link_id"] = mapping["link_id"].astype(str)
    mapped = links.merge(mapping, on="link_id", how="inner", validate="one_to_one")
    mapped = mapped.merge(train[["road_id", "cluster"]], on="road_id", how="inner", validate="many_to_one")
    mapped = gpd.GeoDataFrame(mapped, geometry="geometry", crs=links.crs).to_crs(4326)

    fig, ax = plt.subplots(figsize=(9, 9))
    for cluster, part in mapped.groupby("cluster", observed=True):
        part.plot(ax=ax, color=colors.get(int(cluster), "#666666"), linewidth=1.2, label=f"군집 {int(cluster)}")
    ax.set_axis_off()
    ax.legend()
    ax.set_title("교통량 변화 군집별 분석 도로")
    fig.tight_layout()
    fig.savefig(paths["map_png"], dpi=180, bbox_inches="tight")
    plt.close(fig)

    bounds = mapped.total_bounds
    fmap = folium.Map(location=[(bounds[1] + bounds[3]) / 2, (bounds[0] + bounds[2]) / 2], zoom_start=11)
    for cluster, part in mapped.groupby("cluster", observed=True):
        folium.GeoJson(
            part[["road_id", "road_name", "cluster", "geometry"]],
            name=f"군집 {int(cluster)}",
            style_function=lambda _feature, color=colors.get(int(cluster), "#666666"): {
                "color": color, "weight": 3, "opacity": .8
            },
            tooltip=folium.GeoJsonTooltip(fields=["road_id", "road_name", "cluster"]),
        ).add_to(fmap)
    folium.LayerControl().add_to(fmap)
    fmap.save(paths["map_html"])

    cluster_report = analysis["clustering"]
    summary_records = summary.replace({np.nan: None}).to_dict(orient="records")
    interpretation = {
        "status": "성공",
        "source_analysis_log": str(log_path),
        "best_k": cluster_report["best_k"],
        "silhouette_score": cluster_report["silhouette_scores"][str(cluster_report["best_k"])],
        "train_dev_cluster_agreement_rate": cluster_report["train_dev_cluster_agreement_rate"],
        "dev_unclustered_roads": cluster_report["dev_unclustered_roads"],
        "cluster_statistics": summary_records,
        "representative_roads": representatives.replace({np.nan: None}).to_dict(orient="records"),
        "interpretation_notes": [
            "군집 번호는 순위가 아니라 교통량 변화 특성이 유사한 도로 묶음이다.",
            "군집은 Train 자료로만 학습했고 Dev는 Train 기준으로 예측했다.",
            "교통량 지점이 연결된 52개 도로 결과이며 전체 90개 도로를 대표하지 않는다.",
            "결측으로 군집화되지 않은 Dev 도로는 별도 표에 보존했다.",
        ],
        "outputs": {name: str(path) for name, path in paths.items()},
    }
    paths["interpretation"].write_text(json.dumps(interpretation, ensure_ascii=False, indent=2), encoding="utf-8")
    paths["visualization_log"].write_text(json.dumps(interpretation, ensure_ascii=False, indent=2), encoding="utf-8")
    return interpretation


def combine_travel_time(
    root: Path = ROOT,
    travel_path: Path = _default_travel_path(),
) -> dict:
    """[서연] 최신 교통량 변화와 v05 통행시간 변화를 도로·시간 단위로 결합한다."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("그래프 생성을 위해 matplotlib이 필요합니다.") from exc
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False

    analysis_log, analysis = _latest_analysis_report(root)
    road_hours_path = Path(analysis["outputs"]["road_hours"])
    road_hours = pd.read_csv(road_hours_path, encoding="utf-8-sig", dtype={"road_id": "string"})
    required = {"split", "severe_date", "matched_date", "road_id", "road_name", "hour",
                "commute_period", "intensity", "volume_change_pct_median"}
    missing = required - set(road_hours.columns)
    if missing:
        raise ValueError(f"교통량 도로·시간 결과 필수 열 누락: {sorted(missing)}")
    if not travel_path.exists():
        raise FileNotFoundError(f"통행시간 v05가 없습니다: {travel_path}")

    travel_columns = ["date", "hour", "road_id", "direction", "travel_time_seconds",
                      "road_speed_kmh", "link_count", "observed_link_count"]
    travel = pd.read_parquet(travel_path, columns=travel_columns)
    travel["date"] = pd.to_datetime(travel["date"], errors="raise").dt.strftime("%Y-%m-%d")
    road_hours["severe_date"] = pd.to_datetime(road_hours["severe_date"], errors="raise").dt.strftime("%Y-%m-%d")
    road_hours["matched_date"] = pd.to_datetime(road_hours["matched_date"], errors="raise").dt.strftime("%Y-%m-%d")
    travel["road_id"] = travel["road_id"].astype("string")
    if travel.duplicated(["date", "hour", "road_id", "direction"]).any():
        raise ValueError("통행시간 v05의 날짜·시간·도로·방향 키가 중복됩니다.")
    if road_hours.duplicated(["split", "severe_date", "road_id", "hour"]).any():
        raise ValueError("교통량 도로·시간 결과 키가 중복됩니다.")

    severe_travel = travel.rename(columns={
        "date": "severe_date",
        "travel_time_seconds": "severe_travel_time_seconds",
        "road_speed_kmh": "severe_road_speed_kmh",
        "link_count": "severe_link_count",
        "observed_link_count": "severe_observed_link_count",
    })
    comparison_travel = travel.rename(columns={
        "date": "matched_date",
        "travel_time_seconds": "comparison_travel_time_seconds",
        "road_speed_kmh": "comparison_road_speed_kmh",
        "link_count": "comparison_link_count",
        "observed_link_count": "comparison_observed_link_count",
    })
    base = road_hours[["split", "severe_date", "matched_date", "road_id", "road_name", "hour",
                       "commute_period", "intensity", "volume_change_pct_median"]].copy()
    direction_pairs = base.merge(
        severe_travel,
        on=["severe_date", "road_id", "hour"],
        how="left",
        validate="one_to_many",
        indicator="_severe_merge",
    ).merge(
        comparison_travel,
        on=["matched_date", "road_id", "hour", "direction"],
        how="left",
        validate="many_to_one",
        indicator="_comparison_merge",
    )
    valid = (
        direction_pairs["severe_travel_time_seconds"].notna()
        & direction_pairs["comparison_travel_time_seconds"].notna()
        & direction_pairs["comparison_travel_time_seconds"].gt(0)
    )
    direction_pairs["travel_time_change_pct"] = np.where(
        valid,
        (direction_pairs["severe_travel_time_seconds"] / direction_pairs["comparison_travel_time_seconds"] - 1) * 100,
        np.nan,
    )
    direction_pairs["travel_pair_status"] = np.select(
        [direction_pairs["_severe_merge"].eq("left_only"),
         direction_pairs["_comparison_merge"].eq("left_only"),
         direction_pairs["severe_travel_time_seconds"].isna(),
         direction_pairs["comparison_travel_time_seconds"].isna(),
         direction_pairs["comparison_travel_time_seconds"].eq(0)],
        ["악천후일_키미매칭", "비교일_키미매칭", "악천후일_통행시간결측",
         "비교일_통행시간결측", "비교일_통행시간0"],
        default="유효",
    )
    direction_pairs = direction_pairs.drop(columns=["_severe_merge", "_comparison_merge"])

    group_keys = ["split", "severe_date", "matched_date", "road_id", "road_name", "hour",
                  "commute_period", "intensity", "volume_change_pct_median"]
    travel_road_hour = (direction_pairs.groupby(group_keys, dropna=False, observed=True)
        .agg(direction_count=("direction", "nunique"),
             valid_direction_count=("travel_time_change_pct", "count"),
             travel_time_change_pct_median=("travel_time_change_pct", "median"),
             severe_speed_kmh_median=("severe_road_speed_kmh", "median"),
             comparison_speed_kmh_median=("comparison_road_speed_kmh", "median"))
        .reset_index())

    cluster_frames = []
    for split, key in [("train", "clusters"), ("dev", "dev_clusters")]:
        frame = pd.read_csv(Path(analysis["outputs"][key]), encoding="utf-8-sig", usecols=["road_id", "cluster"])
        frame["split"] = split
        cluster_frames.append(frame)
    cluster_map = pd.concat(cluster_frames, ignore_index=True)
    combined = travel_road_hour.merge(cluster_map, on=["split", "road_id"], how="left", validate="many_to_one")
    combined["year"] = pd.to_datetime(combined["severe_date"], errors="raise").dt.year

    def correlation_row(frame: pd.DataFrame, scope: str, value: str) -> dict:
        usable = frame[["volume_change_pct_median", "travel_time_change_pct_median"]].dropna()
        if len(usable) < 3:
            pearson = spearman = ci_low = ci_high = np.nan
        else:
            pearson = usable.iloc[:, 0].corr(usable.iloc[:, 1], method="pearson")
            spearman = usable.iloc[:, 0].rank().corr(usable.iloc[:, 1].rank(), method="pearson")
            # [서연] Pearson r의 Fisher z 95% 신뢰구간. n=3이면 구간을 계산하지 않는다.
            if len(usable) > 3 and abs(pearson) < 1:
                z = np.arctanh(pearson)
                margin = 1.959963984540054 / np.sqrt(len(usable) - 3)
                ci_low, ci_high = np.tanh([z - margin, z + margin])
            else:
                ci_low = ci_high = np.nan
        return {"scope": scope, "value": value, "valid_rows": len(usable),
                "pearson_r": pearson, "pearson_ci95_low": ci_low,
                "pearson_ci95_high": ci_high, "spearman_rho": spearman,
                "traffic_change_median": usable.iloc[:, 0].median() if len(usable) else np.nan,
                "travel_time_change_median": usable.iloc[:, 1].median() if len(usable) else np.nan}

    correlation_rows = [correlation_row(combined, "overall", "all")]
    for column in ["split", "year", "cluster", "commute_period", "intensity"]:
        for value, group in combined.groupby(column, dropna=False, observed=True):
            correlation_rows.append(correlation_row(group, column, str(value)))
    correlations = pd.DataFrame(correlation_rows)

    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S")
    suffix = f"{stamp}_(성공)_v01"
    table_dir = root / "outputs/tables/ysy"
    figure_dir = root / "outputs/figures/ysy"
    log_dir = root / "logs/ysy/traffic_analysis"
    figure_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "direction_pairs": table_dir / f"yang_seoyeon_traffic_travel_direction_pairs_{suffix}.csv",
        "combined": table_dir / f"yang_seoyeon_traffic_travel_road_hour_{suffix}.csv",
        "correlations": table_dir / f"yang_seoyeon_traffic_travel_correlations_{suffix}.csv",
        "invalid_rows": table_dir / f"yang_seoyeon_traffic_travel_invalid_{suffix}.csv",
        "scatter": figure_dir / f"traffic_travel_scatter_{suffix}.png",
        "log": log_dir / f"traffic_travel_join_{suffix}.json",
    }
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("통행시간 결합 출력 경로가 이미 존재합니다.")

    direction_pairs.to_csv(paths["direction_pairs"], index=False, encoding="utf-8-sig")
    combined.to_csv(paths["combined"], index=False, encoding="utf-8-sig")
    correlations.to_csv(paths["correlations"], index=False, encoding="utf-8-sig")
    invalid = direction_pairs.loc[direction_pairs["travel_pair_status"].ne("유효")].copy()
    invalid.to_csv(paths["invalid_rows"], index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    for ax, split in zip(axes, ["train", "dev"]):
        part = combined.loc[combined["split"].eq(split)]
        for cluster, group in part.groupby("cluster", dropna=False, observed=True):
            label = "미분류" if pd.isna(cluster) else f"군집 {int(cluster)}"
            ax.scatter(group["volume_change_pct_median"], group["travel_time_change_pct_median"],
                       s=12, alpha=.35, label=label)
        ax.axhline(0, color="black", linewidth=.7)
        ax.axvline(0, color="black", linewidth=.7)
        ax.set_title(split)
        ax.set_xlabel("교통량 변화율 중앙값(%)")
        ax.set_ylabel("통행시간 변화율 중앙값(%)")
        ax.legend()
    fig.suptitle("악천후 교통량 변화와 통행시간 변화")
    fig.tight_layout()
    fig.savefig(paths["scatter"], dpi=180, bbox_inches="tight")
    plt.close(fig)

    report = {
        "status": "성공",
        "source_analysis_log": str(analysis_log),
        "traffic_road_hours": len(road_hours),
        "direction_pairs": len(direction_pairs),
        "combined_road_hours": len(combined),
        "valid_travel_direction_pairs": int(valid.sum()),
        "invalid_travel_direction_pairs": int((~valid).sum()),
        "severe_structural_unmatched": int(direction_pairs["travel_pair_status"].eq("악천후일_키미매칭").sum()),
        "comparison_structural_unmatched": int(direction_pairs["travel_pair_status"].eq("비교일_키미매칭").sum()),
        "combined_valid_rows": int(combined[["volume_change_pct_median", "travel_time_change_pct_median"]].notna().all(axis=1).sum()),
        "direction_rule": "TOPIS 방향별 변화를 계산한 뒤 도로·시간 중앙값으로 집계; 교통량 유입·유출과 임의 대응하지 않음",
        "outputs": {name: str(path) for name, path in paths.items()},
    }
    paths["log"].write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def validate_relationships(root: Path = ROOT) -> dict:
    """[서연] 기존 결합 결과의 극단값 영향과 하위집단별 상관 안정성을 검증한다."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("그래프 생성을 위해 matplotlib이 필요합니다.") from exc
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False

    combined_files = sorted((root / "outputs/tables/ysy").glob(
        "yang_seoyeon_traffic_travel_road_hour_*_(성공)_v*.csv"
    ))
    if not combined_files:
        raise FileNotFoundError("성공한 교통량·통행시간 결합 CSV가 없습니다.")
    combined_path = combined_files[-1]
    data = pd.read_csv(combined_path, encoding="utf-8-sig", dtype={"road_id": "string"})
    x_col = "volume_change_pct_median"
    y_col = "travel_time_change_pct_median"
    required = {"split", "severe_date", "road_id", "hour", "commute_period", "intensity",
                "cluster", x_col, y_col}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"민감도 분석 필수 열 누락: {sorted(missing)}")

    # [서연] 기존 결합 CSV에 없던 season은 동일 분석 실행의 도로·시간 표에서 검증해 붙인다.
    _, analysis = _latest_analysis_report(root)
    road_hours = pd.read_csv(Path(analysis["outputs"]["road_hours"]), encoding="utf-8-sig",
                             usecols=["split", "severe_date", "road_id", "hour", "season"],
                             dtype={"road_id": "string"}).drop_duplicates()
    data = data.merge(
        road_hours,
        on=["split", "severe_date", "road_id", "hour"],
        how="left",
        validate="one_to_one",
    )
    if data["season"].isna().any():
        raise ValueError("결합 결과 일부에 season을 연결하지 못했습니다.")
    data["year"] = pd.to_datetime(data["severe_date"], errors="raise").dt.year

    complete = data[[x_col, y_col]].notna().all(axis=1)
    quantiles = {
        x_col: data.loc[complete, x_col].quantile([.01, .99]).to_dict(),
        y_col: data.loc[complete, y_col].quantile([.01, .99]).to_dict(),
    }
    outlier = complete & (
        data[x_col].lt(quantiles[x_col][.01]) | data[x_col].gt(quantiles[x_col][.99])
        | data[y_col].lt(quantiles[y_col][.01]) | data[y_col].gt(quantiles[y_col][.99])
    )
    data["sensitivity_outlier"] = outlier

    def correlation_row(frame: pd.DataFrame, dataset: str, scope: str, value: str) -> dict:
        usable = frame[[x_col, y_col]].dropna()
        if len(usable) < 3:
            pearson = spearman = ci_low = ci_high = np.nan
        else:
            pearson = usable[x_col].corr(usable[y_col], method="pearson")
            spearman = usable[x_col].rank().corr(usable[y_col].rank(), method="pearson")
            if len(usable) > 3 and abs(pearson) < 1:
                z = np.arctanh(pearson)
                margin = 1.959963984540054 / np.sqrt(len(usable) - 3)
                ci_low, ci_high = np.tanh([z - margin, z + margin])
            else:
                ci_low = ci_high = np.nan
        return {"dataset": dataset, "scope": scope, "value": value, "valid_rows": len(usable),
                "pearson_r": pearson, "pearson_ci95_low": ci_low,
                "pearson_ci95_high": ci_high, "spearman_rho": spearman,
                "traffic_change_median": usable[x_col].median() if len(usable) else np.nan,
                "travel_time_change_median": usable[y_col].median() if len(usable) else np.nan}

    rows = []
    datasets = {"full": data, "trimmed_1_99pct": data.loc[~data["sensitivity_outlier"]]}
    for dataset_name, frame in datasets.items():
        rows.append(correlation_row(frame, dataset_name, "overall", "all"))
        for column in ["split", "season", "year", "cluster", "commute_period", "intensity"]:
            for value, group in frame.groupby(column, dropna=False, observed=True):
                rows.append(correlation_row(group, dataset_name, column, str(value)))
    correlations = pd.DataFrame(rows)

    # [서연] 노션 C 연관성 점검: 여름 하천변 도로의 수위 상승과 통행시간 변화.
    # 절대 수위는 관측소마다 기준이 달라 사용하지 않고 공용 설계의 주 관측소·3시간 상승폭만 쓴다.
    riverside_primary = {
        "올림픽대로": "서울시(한강대교)",
        "강변북로": "서울시(한강대교)",
        "동부간선도로": "서울시(월계2교)",
        "내부순환로": "서울시(중랑교)",
    }
    water_path = root / "data/shared/train_dev/waterlevel_hourly_train_dev.csv"
    water_rows = []
    if water_path.exists():
        water = pd.read_csv(water_path, encoding="utf-8-sig", parse_dates=["datetime"])
        river = data.loc[
            data["road_name"].isin(riverside_primary)
            & data["season"].astype(str).str.match(r"^(S\d{4}|\d{4}_summer)$", na=False)
        ].copy()
        river["datetime"] = pd.to_datetime(river["severe_date"], errors="raise") + pd.to_timedelta(
            pd.to_numeric(river["hour"], errors="raise"), unit="h"
        )
        river["water_station"] = river["road_name"].map(riverside_primary)
        river = river.merge(
            water[["datetime", "obsnm", "wl_rise_3h", "over_attwl", "over_wrnwl"]],
            left_on=["datetime", "water_station"], right_on=["datetime", "obsnm"],
            how="left", validate="many_to_one",
        )
        for (split, road_id, road_name), group in river.groupby(
            ["split", "road_id", "road_name"], observed=True
        ):
            usable = group[["wl_rise_3h", y_col]].dropna()
            coefficient = usable["wl_rise_3h"].corr(usable[y_col], method="spearman") if len(usable) >= 3 else np.nan
            water_rows.append({
                "split": split, "road_id": road_id, "road_name": road_name,
                "station": riverside_primary[road_name], "valid_rows": len(usable),
                "spearman_rho_wl_rise3h_travel_change": coefficient,
                "attention_hours": int(group["over_attwl"].fillna(False).astype(bool).sum()),
                "warning_hours": int(group["over_wrnwl"].fillna(False).astype(bool).sum()),
            })
    water_relationships = pd.DataFrame(water_rows)

    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S")
    suffix = f"{stamp}_(성공)_v01"
    table_dir = root / "outputs/tables/ysy"
    figure_dir = root / "outputs/figures/ysy"
    log_dir = root / "logs/ysy/traffic_analysis"
    figure_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "outliers": table_dir / f"yang_seoyeon_traffic_travel_outliers_{suffix}.csv",
        "sensitivity": table_dir / f"yang_seoyeon_traffic_travel_sensitivity_{suffix}.csv",
        "waterlevel": table_dir / f"yang_seoyeon_riverside_waterlevel_relationships_{suffix}.csv",
        "plot": figure_dir / f"traffic_travel_sensitivity_{suffix}.png",
        "log": log_dir / f"traffic_travel_sensitivity_{suffix}.json",
    }
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("민감도 분석 출력 경로가 이미 존재합니다.")
    data.loc[data["sensitivity_outlier"]].to_csv(paths["outliers"], index=False, encoding="utf-8-sig")
    correlations.to_csv(paths["sensitivity"], index=False, encoding="utf-8-sig")
    water_relationships.to_csv(paths["waterlevel"], index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(2, 2, figsize=(12, 10), sharex="row", sharey="row")
    for row_idx, (dataset_name, frame) in enumerate(datasets.items()):
        for col_idx, split in enumerate(["train", "dev"]):
            ax = axes[row_idx, col_idx]
            part = frame.loc[frame["split"].eq(split)]
            for cluster, group in part.groupby("cluster", dropna=False, observed=True):
                label = "미분류" if pd.isna(cluster) else f"군집 {int(cluster)}"
                ax.scatter(group[x_col], group[y_col], s=12, alpha=.35, label=label)
            ax.axhline(0, color="black", linewidth=.7)
            ax.axvline(0, color="black", linewidth=.7)
            ax.set_title(f"{dataset_name} · {split}")
            ax.set_xlabel("교통량 변화율 중앙값(%)")
            ax.set_ylabel("통행시간 변화율 중앙값(%)")
            ax.legend()
    fig.suptitle("교통량–통행시간 관계의 극단값 민감도")
    fig.tight_layout()
    fig.savefig(paths["plot"], dpi=180, bbox_inches="tight")
    plt.close(fig)

    overall = correlations.loc[correlations["scope"].eq("overall")].set_index("dataset")
    def overall_values(dataset: str) -> dict:
        item = overall.loc[dataset]
        return {"valid_rows": int(item["valid_rows"]),
                "pearson_r": float(item["pearson_r"]),
                "spearman_rho": float(item["spearman_rho"])}

    report = {
        "status": "성공",
        "source_combined": str(combined_path),
        "complete_rows": int(complete.sum()),
        "outlier_rows": int(outlier.sum()),
        "outlier_rule": "두 변화율 중 하나라도 전체 유효 자료의 1백분위 미만 또는 99백분위 초과",
        "thresholds": {
            column: {"p01": float(values[.01]), "p99": float(values[.99])}
            for column, values in quantiles.items()
        },
        "overall_full": overall_values("full"),
        "overall_trimmed": overall_values("trimmed_1_99pct"),
        "interpretation_rule": "전체와 민감도 결과가 크게 다르면 극단값 영향을 명시하고 인과관계로 해석하지 않음",
        "waterlevel_rule": "여름 하천변 4개 도로·공용 주 관측소의 3시간 수위 상승폭과 통행시간 변화의 탐색적 연관성; 인과 해석 금지",
        "waterlevel_rows": len(water_relationships),
        "outputs": {name: str(path) for name, path in paths.items()},
    }
    paths["log"].write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def run(root: Path = ROOT, input_path: Path | None = None) -> dict:
    source = input_path or latest_input(root)
    data = pd.read_csv(source, encoding="utf-8-sig", dtype={"road_id": "string", "spot_id": "string"})
    # 마지막 Test 시즌은 발표 직전 최종 평가 전까지 분석에서 제외한다.
    data = add_model_set(data, include_test=False, project_root=root)
    if set(data["model_set"]) - {"train", "dev"}:
        raise ValueError("교통량 분석에는 Train·Dev만 허용됩니다.")
    data["source_split"] = data["split"]
    data["split"] = data["model_set"]
    pairs, pair_report = make_pairs(data)
    roads = aggregate_roads(pairs)
    train_features = make_features(roads, "train")
    dev_features = make_features(roads, "dev")
    clusters, dev_clusters, cluster_summary, representatives, cluster_report = cluster_roads(
        train_features, dev_features
    )
    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S")
    suffix = f"{stamp}_(성공)_v01"
    table_dir = root / "outputs/tables/ysy"
    log_dir = root / "logs/ysy/traffic_analysis"
    log_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "pairs": table_dir / f"yang_seoyeon_traffic_pairs_{suffix}.csv",
        "road_hours": table_dir / f"yang_seoyeon_road_traffic_change_{suffix}.csv",
        "features": table_dir / f"yang_seoyeon_road_cluster_features_{suffix}.csv",
        "clusters": table_dir / f"yang_seoyeon_road_kmeans_clusters_{suffix}.csv",
        "dev_clusters": table_dir / f"yang_seoyeon_road_kmeans_dev_{suffix}.csv",
        "cluster_summary": table_dir / f"yang_seoyeon_road_cluster_summary_{suffix}.csv",
        "representatives": table_dir / f"yang_seoyeon_road_cluster_representatives_{suffix}.csv",
        "log": log_dir / f"traffic_analysis_{suffix}.json",
    }
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("분석 출력 경로가 이미 존재합니다.")
    pairs.to_csv(paths["pairs"], index=False, encoding="utf-8-sig")
    roads.to_csv(paths["road_hours"], index=False, encoding="utf-8-sig")
    train_features.to_csv(paths["features"], index=False, encoding="utf-8-sig")
    clusters.to_csv(paths["clusters"], index=False, encoding="utf-8-sig")
    dev_clusters.to_csv(paths["dev_clusters"], index=False, encoding="utf-8-sig")
    cluster_summary.to_csv(paths["cluster_summary"], index=False, encoding="utf-8-sig")
    representatives.to_csv(paths["representatives"], index=False, encoding="utf-8-sig")
    report = {"status": "성공", "input": str(source), "rows": {"source": len(data), "pairs": len(pairs),
              "road_hours": len(roads), "train_roads": len(train_features), "dev_roads": len(dev_features)},
              "excluded_model_set": "test",
              "pairing": pair_report,
              "clustering": cluster_report, "outputs": {k: str(v) for k, v in paths.items()}}
    paths["log"].write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def combine_news(root: Path = ROOT, data_root: Path = DATA_ROOT,
                 news_dir: Path | None = None, combined_path: Path | None = None,
                 summary_path: Path | None = None) -> dict:
    """[서연] 기존 분석 결과에 뉴스 후보를 연결한다. 수집·학습은 재실행하지 않는다."""
    import matplotlib.pyplot as plt
    import re
    news_dir = news_dir or derived_of(data_root) / "naver_news"
    def latest(folder, pattern):
        files = sorted(folder.glob(pattern))
        if not files:
            raise FileNotFoundError(f"입력 없음: {folder / pattern}")
        return files[-1]
    table_dir = root / "outputs/tables/ysy"
    combined_path = combined_path or latest(table_dir, "yang_seoyeon_traffic_travel_road_hour_*_(성공)_v*.csv")
    summary_path = summary_path or latest(table_dir, "yang_seoyeon_road_cluster_summary_*_(성공)_v*.csv")
    candidate_path = latest(news_dir, "news_road_candidates_*_(성공)_v*.csv")
    event_path = candidate_path.with_name(candidate_path.name.replace("news_road_candidates", "news_event_links"))
    def read(path):
        return pd.read_csv(path, encoding="utf-8-sig", dtype={"road_id": "string"})
    traffic, summary, news, events = map(read, [combined_path, summary_path, candidate_path, event_path])
    if "model_set" in summary.columns and "split" not in summary.columns:
        summary = summary.rename(columns={"model_set": "split"})
    keys = ["split", "event_date", "road_id"]
    x, y = "volume_change_pct_median", "travel_time_change_pct_median"
    traffic = traffic.rename(columns={"severe_date": "event_date"})
    for frame in [traffic, news, events]:
        frame["event_date"] = pd.to_datetime(frame["event_date"], errors="raise").dt.strftime("%Y-%m-%d")
    # 예전 뉴스 산출물의 eval에는 Dev와 Test가 함께 있으므로 날짜로 다시 나누고 Test를 제외한다.
    for frame in [news, events]:
        frame["date"] = frame["event_date"]
    news = add_model_set(news, include_test=False, project_root=root)
    events = add_model_set(events, include_test=False, project_root=root)
    news["split"] = news["model_set"]
    events["split"] = events["model_set"]
    if traffic.duplicated(keys + ["hour"]).any() or news.duplicated(keys + ["article_id"]).any():
        raise ValueError("교통 또는 뉴스 연결 키 중복")
    if summary.duplicated(["split", "cluster"]).any():
        raise ValueError("군집 요약 키 중복")
    counts = traffic.dropna(subset=["cluster"]).groupby(["split", "cluster"])["road_id"].nunique()
    expected = summary.set_index(["split", "cluster"])["road_count"]
    if not counts.sort_index().equals(expected.sort_index()):
        raise ValueError("교통 결합 파일과 군집 요약의 도로 수 불일치")
    for col in ["road_name", "cluster", "intensity"]:
        if traffic.groupby(keys)[col].nunique(dropna=False).gt(1).any():
            raise ValueError(f"도로·날짜 내 {col} 불일치")
    traffic[[x,y]] = traffic[[x,y]].replace([np.inf,-np.inf], np.nan)
    traffic["both_valid"] = traffic[[x,y]].notna().all(axis=1)
    daily = traffic.groupby(keys, dropna=False).agg(
        traffic_road_name=("road_name", "first"), cluster=("cluster", "first"),
        intensity=("intensity", "first"), observed_hours=("hour", "nunique"),
        valid_volume_hours=(x,"count"), valid_travel_hours=(y,"count"),
        paired_valid_hours=("both_valid","sum"), volume_daily_median=(x,"median"),
        travel_daily_median=(y,"median")).reset_index()
    # 동일 기사·날짜의 발행일 후보를 보존한다. 실제 사건일은 미확인이다.
    meta = events[["split","event_date","article_id","published_date_candidate","date_offset"]]
    if meta.duplicated(["split","event_date","article_id"]).any():
        raise ValueError("뉴스 날짜 연결 키 중복")
    cases = news.merge(meta, on=["split","event_date","article_id"], how="left", validate="many_to_one", indicator="metadata_match")
    cases = cases.merge(daily, on=keys, how="left", validate="many_to_one", indicator="traffic_match")
    norm = lambda v: re.sub(r"\s+", "", str(v))
    name_ok = cases["road_name"].map(norm).eq(cases["traffic_road_name"].map(norm))
    cases["analysis_candidate"] = (cases["case_status"].eq("candidate_review") & cases["road_evidence"].eq("title") & cases["date_status"].eq("in_window") & cases["relevance"].eq("candidate") & cases["traffic_match"].eq("both") & cases["metadata_match"].eq("both") & name_ok & cases["paired_valid_hours"].gt(0))
    cases["review_note"] = "기사 본문·실제 사건일·시간·인과관계 미확인"
    eligible = cases.loc[cases["analysis_candidate"]].copy()
    # 기사 수가 많은 도로·날짜에 가중치를 주지 않는다.
    selected = eligible[keys].drop_duplicates().merge(daily, on=keys, validate="one_to_one")
    cluster_cases = selected.groupby(["split","cluster"], dropna=False).agg(
        candidate_road_days=("road_id","size"), candidate_roads=("road_id","nunique"),
        volume_median=("volume_daily_median","median"), travel_median=("travel_daily_median","median")).reset_index()
    cluster_cases = cluster_cases.merge(summary, on=["split","cluster"], how="outer", validate="one_to_one")
    cluster_cases[["candidate_road_days","candidate_roads"]] = cluster_cases[["candidate_road_days","candidate_roads"]].fillna(0).astype(int)
    representatives = eligible.sort_values(["paired_valid_hours","travel_daily_median","article_id"], ascending=[False,False,True]).drop_duplicates(keys).groupby(["split","cluster"],dropna=False).head(5)
    hourly = traffic.merge(selected[keys], on=keys, how="inner", validate="many_to_one")
    date_support = events.loc[events["relevance"].eq("candidate") & events["date_status"].eq("in_window")].copy()
    date_support["support_scope"] = "날짜별 검색 후보; 서울·사건일·도로 미확인"
    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%f")
    suffix = f"{stamp}_(성공)_v01"
    fig_dir = root / "outputs/figures/ysy"
    log_dir = root / "logs/ysy/traffic_analysis"
    for folder in [table_dir, fig_dir, log_dir]: folder.mkdir(parents=True, exist_ok=True)
    frames = {"news_case_audit":cases,"news_case_road_days":selected,"news_case_hourly":hourly,"news_cluster_cases":cluster_cases,"news_representative_cases":representatives,"news_date_support":date_support}
    paths = {k:table_dir / f"yang_seoyeon_{k}_{suffix}.csv" for k in frames}
    paths.update(plot=fig_dir / f"news_cases_{suffix}.png", log=log_dir / f"traffic_news_join_{suffix}.json")
    if any(p.exists() for p in paths.values()): raise FileExistsError("출력 경로 중복")
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(8,5))
    for (split, cluster), group in selected.groupby(["split","cluster"],dropna=False):
        ax.scatter(group["volume_daily_median"],group["travel_daily_median"],label=f"{split} / {cluster}")
    ax.axhline(0,color="gray"); ax.axvline(0,color="gray")
    ax.set(xlabel="교통량 변화율 중앙값(%)",ylabel="통행시간 변화율 중앙값(%)",title="뉴스 연결 후보 도로·날짜별 교통 변화")
    if not selected.empty: ax.legend()
    fig.tight_layout(); fig.savefig(paths["plot"],dpi=180); plt.close(fig)
    for k, frame in frames.items(): frame.to_csv(paths[k],index=False,encoding="utf-8-sig")
    report = {"status":"성공","inputs":{ "combined":str(combined_path),"summary":str(summary_path),"news":str(candidate_path),"events":str(event_path)},"traffic_rows":len(traffic),"news_candidates":len(news),"traffic_matched":int(cases["traffic_match"].eq("both").sum()),"eligible_candidates":len(eligible),"eligible_unique_articles":int(eligible["article_id"].nunique()),"output_rows":{k:len(v) for k,v in frames.items()},"limitations":"제목 기반 검토 후보만 연결; 사건일·시간·원인 미확인. 뉴스는 학습에 사용하지 않음. 도로·날짜별 중앙값은 관측 출퇴근 시간에 한정.","outputs":{k:str(v) for k,v in paths.items()}}
    paths["log"].write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    return report


def analyze_dtw(root: Path = ROOT, combined_path: Path | None = None) -> dict:
    """[서연] 출퇴근 구간별 대표 패턴의 DTW 및 고정 시간 거리 비교."""
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import adjusted_rand_score
    from scipy.stats import spearmanr
    import matplotlib.pyplot as plt
    import platform
    table = root / "outputs/tables/ysy"
    if combined_path is None:
        files = sorted(table.glob("yang_seoyeon_traffic_travel_road_hour_*_(성공)_v*.csv"))
        if not files:
            raise FileNotFoundError("교통량·통행시간 결합 CSV 없음")
        combined_path = files[-1]
    d = pd.read_csv(combined_path, encoding="utf-8-sig", dtype={"road_id":"string"})
    cols = ["volume_change_pct_median", "travel_time_change_pct_median"]
    keys = ["split", "road_id", "severe_date", "hour"]
    required = set(keys + cols + ["road_name", "cluster", "commute_period"])
    if required - set(d):
        raise ValueError(f"필수 열 누락: {required - set(d)}")
    if d[keys].isna().any().any() or d.duplicated(keys).any():
        raise ValueError("관측 키 결측 또는 중복")
    d["severe_date"] = pd.to_datetime(d["severe_date"], errors="raise").dt.strftime("%Y-%m-%d")
    if d.duplicated(keys).any():
        raise ValueError("날짜 정규화 후 관측 키 중복")
    hours = [8,9,18,19,20]
    if not d.hour.isin(hours).all() or set(d.split) != {"train","dev"}:
        raise ValueError("예상하지 않은 시간대 또는 split")
    if not d.commute_period.eq(d.hour.map({8:"morning",9:"morning",18:"evening",19:"evening",20:"evening"})).all():
        raise ValueError("출퇴근 시간대 불일치")
    if set(d.loc[d.split.eq("train"),"severe_date"]) & set(d.loc[d.split.eq("dev"),"severe_date"]):
        raise ValueError("Train/Dev 날짜 중복")
    for c in cols:
        d[c] = pd.to_numeric(d[c], errors="coerce").replace([np.inf,-np.inf],np.nan)
    # 동일 날짜·시간에 두 변수 모두 유효한 관측만 사용한다.
    d.loc[~d[cols].notna().all(axis=1),cols] = np.nan
    meta = d.groupby(["split","road_id"], observed=True).agg(road_name=("road_name","first"), kmeans_cluster=("cluster","first"))
    for c in ["road_name","cluster"]:
        if d.groupby(["split","road_id"])[c].nunique(dropna=False).gt(1).any():
            raise ValueError(f"도로별 {c} 불일치")
    profiles = d.groupby(["split","road_id","hour"])[cols].agg(["median","count"])
    records=[]; arrays={"train":[],"dev":[]}; ids={"train":[],"dev":[]}
    for (split,rid), row in meta.iterrows():
        p=profiles.loc[split,rid].reindex(hours)
        values=p.loc[:,[(c,"median") for c in cols]].to_numpy(float)
        counts=p[(cols[0],"count")].fillna(0).to_numpy(int)
        valid=bool(np.isfinite(values).all() and (counts>=3).all())
        for i,h in enumerate(hours):
            records.append(dict(split=split,road_id=rid,road_name=row.road_name,hour=h,valid_days=int(counts[i]),volume_median=values[i,0],travel_median=values[i,1],eligible=valid))
        if valid:
            ids[split].append(rid); arrays[split].append(values)
    if len(ids["train"])<4:
        raise ValueError("완전한 train 패턴 4개 미만")
    train=np.asarray(arrays["train"]); development=np.asarray(arrays["dev"]).reshape(-1,5,2)
    scaler=StandardScaler().fit(train.reshape(-1,2))
    train=scaler.transform(train.reshape(-1,2)).reshape(-1,5,2)
    development=scaler.transform(development.reshape(-1,2)).reshape(-1,5,2) if len(development) else development
    def distance(a,b,warp):
        total=0.
        for lo,hi in [(0,2),(2,5)]:
            x,y=a[lo:hi],b[lo:hi]; n=len(x)
            cost=np.full((n+1,n+1),np.inf); cost[0,0]=0
            for i in range(1,n+1):
                for j in range(max(1,i-warp),min(n,i+warp)+1):
                    cost[i,j]=np.sum((x[i-1]-y[j-1])**2)+min(cost[i-1,j],cost[i,j-1],cost[i-1,j-1])
            total+=cost[n,n]
        return float(np.sqrt(total))
    def matrix(a,b,w):
        return np.array([[distance(x,y,w) for y in b] for x in a]).reshape(len(a),len(b))
    scores=[]; assignments=meta.reset_index(); matrices={}; labels_by={}; medoids_by={}
    for method,w in [("euclidean",0),("dtw",1)]:
        D=matrix(train,train,w); matrices[method]=D
        candidates=[]
        for k in range(2,min(6,len(train)-1)+1):
            try: model=AgglomerativeClustering(n_clusters=k,metric="precomputed",linkage="average")
            except TypeError: model=AgglomerativeClustering(n_clusters=k,affinity="precomputed",linkage="average")
            labels=model.fit_predict(D); score=float(silhouette_score(D,labels,metric="precomputed"))
            scores.append(dict(method=method,k=k,silhouette=score)); candidates.append((score,k,labels))
        _,k,labels=max(candidates,key=lambda v:(v[0],-v[1])); labels_by[method]=labels
        medoids=[int(ix[np.argmin(D[np.ix_(ix,ix)].sum(axis=1))]) for c in range(k) for ix in [np.flatnonzero(labels==c)]]
        medoids_by[method]=[str(ids["train"][i]) for i in medoids]
        E=matrix(development,train[medoids],w)
        pred=E.argmin(axis=1) if len(development) else []
        mapping={(s,r):int(l) for s,ls in [("train",labels),("dev",pred)] for r,l in zip(ids[s],ls)}
        assignments[method+"_cluster"]=[mapping.get((s,r),np.nan) for s,r in zip(assignments.split,assignments.road_id)]
    upper=np.triu_indices(len(train),1); eu=matrices["euclidean"][upper]; dt=matrices["dtw"][upper]
    if not np.all(dt<=eu+1e-9): raise AssertionError("DTW 거리 검증 실패")
    stamp=datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%f")+"_(성공)_v01"
    figdir=root/"outputs/figures/ysy"; logdir=root/"logs/ysy/traffic_analysis"
    for folder in [table,figdir,logdir]: folder.mkdir(parents=True,exist_ok=True)
    frames={"dtw_profiles":pd.DataFrame(records),"dtw_clusters":assignments,"dtw_scores":pd.DataFrame(scores)}
    for method,D in matrices.items(): frames["dtw_distance_"+method]=pd.DataFrame(D,index=ids["train"],columns=ids["train"]).rename_axis("road_id").reset_index()
    paths={k:table/f"yang_seoyeon_{k}_{stamp}.csv" for k in frames}
    paths.update(plot=figdir/f"dtw_patterns_{stamp}.png",log=logdir/f"traffic_dtw_{stamp}.json")
    if any(p.exists() for p in paths.values()): raise FileExistsError("출력 경로 중복")
    plt.rcParams["font.family"]="Malgun Gothic" if platform.system()=="Windows" else "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    raw=np.asarray(arrays["train"])
    for c,rid in enumerate(medoids_by["dtw"]):
        a=raw[ids["train"].index(rid)]
        for j in range(2):
            for q,(lo,hi) in enumerate([(0,2),(2,5)]):
                axes[j,q].plot(hours[lo:hi],a[lo:hi,j],marker="o",label=f"Cluster {c}")
    for j in range(2):
        for q,(lo,hi) in enumerate([(0,2),(2,5)]):
            ax=axes[j,q]; ax.set_xticks(hours[lo:hi]); ax.axhline(0,color="gray",lw=.7); ax.set_ylabel(["Volume change (%)","Travel time change (%)"][j]); ax.set_title(["Morning","Evening"][q]); ax.legend()
    fig.tight_layout(); fig.savefig(paths["plot"],dpi=180); plt.close(fig)
    for k,f in frames.items(): f.to_csv(paths[k],index=False,encoding="utf-8-sig")
    agreement={}
    for s,g in assignments.groupby("split"):
        v=g.dropna(subset=["dtw_cluster","kmeans_cluster"])
        agreement[s]={"comparable":len(v),"ari":float(adjusted_rand_score(v.kmeans_cluster,v.dtw_cluster)) if len(v)>1 else None}
    rho=float(spearmanr(eu,dt).statistic) if np.std(eu)>0 and np.std(dt)>0 else None
    report={"status":"성공","input":str(combined_path),"input_rows":len(d),"eligible_roads":{s:len(v) for s,v in ids.items()},"excluded_roads":{s:int((assignments.split.eq(s)&assignments.dtw_cluster.isna()).sum()) for s in ids},"min_paired_days_per_hour":3,"train_scaler_mean":scaler.mean_.tolist(),"train_scaler_scale":scaler.scale_.tolist(),"medoids":medoids_by,"scores":scores,"distance_rank_correlation":rho,"warping_reduced_pairs":int((dt<eu-1e-9).sum()),"road_pairs":len(eu),"dtw_euclidean_ari":float(adjusted_rand_score(labels_by["dtw"],labels_by["euclidean"])),"kmeans_comparison":agreement,"limitations":"대표 시간대 중앙값 패턴; 출근 2점은 DTW와 고정 거리 동일, 퇴근 3점만 최대 1슬롯 정렬 허용. 날짜 연속 시계열이나 실제 지연 시간 추정 아님. Train 평균/표준편차 및 군집만 학습, Dev는 최근접 Train medoid 배정. Test는 제외. 최소 3일 기준은 탐색적 설정.","outputs":{k:str(p) for k,p in paths.items()}}
    paths["log"].write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    return report


def visualize_dtw_map(root: Path = ROOT, data_root: Path = DATA_ROOT) -> dict:
    """[서연] 기존 DTW 군집 결과와 공식 링크 매핑을 지도에 표시한다."""
    import geopandas as gpd
    import folium
    import matplotlib.pyplot as plt
    def latest(folder, pattern):
        files = sorted(folder.glob(pattern))
        if not files:
            raise FileNotFoundError(f'입력 없음: {folder / pattern}')
        return files[-1]
    source = latest(root / 'outputs/tables/ysy', 'yang_seoyeon_dtw_clusters_*_(성공)_v*.csv')
    geo = latest(derived_of(data_root) / 'road_lines', 'road_lines_*_(성공).geojson')
    mapping = latest(TRAFFIC_DIR, 'link_hourly_*_v02.parquet')
    d = pd.read_csv(source, dtype={'road_id': 'string'})
    if d.duplicated(['split','road_id']).any():
        raise ValueError('DTW 도로 키 중복')
    train = d.loc[d.split.eq('train'), ['road_id','road_name','kmeans_cluster','dtw_cluster']].rename(columns={'dtw_cluster':'dtw_train'})
    dev = d.loc[d.split.eq('dev'), ['road_id','dtw_cluster']].rename(columns={'dtw_cluster':'dtw_dev'})
    roads = train.merge(dev,on='road_id',how='outer',validate='one_to_one')
    roads['transition'] = np.select([roads.dtw_train.isna() | roads.dtw_dev.isna(), roads.dtw_train.eq(roads.dtw_dev)], ['Unclassified','Unchanged'], default='Changed')
    links = gpd.read_file(geo)
    if links.crs is None: raise ValueError('GeoJSON CRS 누락')
    m = pd.read_parquet(mapping,columns=['link_id','road_id']).drop_duplicates()
    for f in [links,m]: f['link_id'] = f.link_id.astype(str)
    m['road_id'] = m.road_id.astype('string')
    if m.link_id.duplicated().any(): raise ValueError('링크-도로 매핑 중복')
    mapped = links[['link_id','geometry']].merge(m,on='link_id',validate='one_to_one').merge(roads,on='road_id',validate='many_to_one')
    mapped = gpd.GeoDataFrame(mapped,geometry='geometry',crs=links.crs).to_crs(4326)
    mapped = mapped.loc[mapped.geometry.notna() & ~mapped.geometry.is_empty].copy()
    if mapped.empty: raise ValueError('지도에 표시할 도로 없음')
    roads['mapped_links'] = roads.road_id.map(mapped.groupby('road_id').size()).fillna(0).astype(int)
    stamp = datetime.now().astimezone().strftime('%Y%m%dT%H%M%S%f') + '_(성공)_v01'
    figdir=root/'outputs/figures/ysy'; table=root/'outputs/tables/ysy'; logdir=root/'logs/ysy/traffic_analysis'
    for p in [figdir,table,logdir]: p.mkdir(parents=True,exist_ok=True)
    paths={'html':figdir/f'dtw_map_{stamp}.html','png':figdir/f'dtw_map_{stamp}.png','coverage':table/f'yang_seoyeon_dtw_map_coverage_{stamp}.csv','log':logdir/f'traffic_dtw_map_{stamp}.json'}
    if any(p.exists() for p in paths.values()): raise FileExistsError('출력 경로 중복')
    colors=['#2563eb','#ea580c','#16a34a','#9333ea','#0891b2','#be123c']
    def cluster_label(v): return 'Unclassified' if pd.isna(v) else f'Cluster {int(v)}'
    for c in ['kmeans_cluster','dtw_train','dtw_dev']: mapped[c+'_label']=mapped[c].map(cluster_label)
    def color(v):
        if v.startswith('Cluster '): return colors[int(v.split()[-1])%len(colors)]
        return {'Changed':'#dc2626','Unchanged':'#16a34a','Unclassified':'#9ca3af'}.get(v,'#9ca3af')
    layers=[('kmeans_cluster_label','K-means Train'),('dtw_train_label','DTW Train'),('dtw_dev_label','DTW Dev'),('transition','DTW Train/Dev transition')]
    bounds=mapped.total_bounds
    fmap=folium.Map(location=[(bounds[1]+bounds[3])/2,(bounds[0]+bounds[2])/2],zoom_start=11)
    fields=['road_id','road_name','kmeans_cluster_label','dtw_train_label','dtw_dev_label','transition']
    fig,axes=plt.subplots(2,2,figsize=(13,12))
    for i,((col,title),ax) in enumerate(zip(layers,axes.flat)):
        layer=folium.FeatureGroup(name=title,show=i==1)
        for label,part in mapped.groupby(col):
            part.plot(ax=ax,color=color(label),linewidth=1.5,label=label)
            folium.GeoJson(part[fields+['geometry']],style_function=lambda f,c=color(label): {'color':c,'weight':4,'opacity':.85},tooltip=folium.GeoJsonTooltip(fields=fields)).add_to(layer)
        layer.add_to(fmap); ax.set_title(title); ax.set_axis_off(); ax.legend(loc='lower left',fontsize=8)
    folium.LayerControl(collapsed=False).add_to(fmap)
    fmap.fit_bounds([[bounds[1],bounds[0]],[bounds[3],bounds[2]]]); fmap.save(str(paths['html']))
    fig.tight_layout(); fig.savefig(paths['png'],dpi=180); plt.close(fig)
    roads.to_csv(paths['coverage'],index=False,encoding='utf-8-sig')
    report={'status':'성공','inputs':{'clusters':str(source),'geometry':str(geo),'mapping':str(mapping)},'roads':len(roads),'mapped_roads':int(roads.mapped_links.gt(0).sum()),'mapped_links':len(mapped),'unmapped_roads':roads.loc[roads.mapped_links.eq(0),'road_id'].tolist(),'transition_counts':roads.transition.value_counts().to_dict(),'limitations':'군집 번호는 방법 간 직접 대응하지 않음. 지도는 공식 매핑 링크에 한정; 공간 통계 검정 아님.','outputs':{k:str(v) for k,v in paths.items()}}
    paths['log'].write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report


def weather_mode_delay_band(extra_minutes: float) -> tuple[str, str]:
    """[서연] 노션 4.4의 추가 지연시간 구간과 지도 색을 반환한다."""
    if pd.isna(extra_minutes):
        return "자료 없음", "#9ca3af"
    if float(extra_minutes) >= 15:
        return "15분 이상", "#b91c1c"
    if float(extra_minutes) >= 8:
        return "8~15분", "#f59e0b"
    return "8분 미만", "#16a34a"


def prepare_weather_mode_rows(
    profiles: pd.DataFrame,
    baselines: pd.DataFrame,
    vulnerable: pd.DataFrame,
    *,
    weather_scope: str,
    model_set: str,
    target_hour: int,
) -> pd.DataFrame:
    """[서연] Train·Dev 통행시간 곡선을 시제품용 도로·방향 표로 만든다.

    A의 도로별 예측값이 나오기 전까지 쓰는 분석 기반 대체값이다. Test/Holdout은
    받지 않으며, Train·Dev 공유 평소 통행시간 중앙값에 악천후 비율을 곱한다.
    """
    required_profiles = {
        "weather_scope", "model_set", "road_id", "road_name", "direction",
        "hour", "travel_time_ratio_median",
    }
    required_baselines = {
        "split", "road_id", "direction", "hour", "baseline_travel_time_s",
    }
    required_vulnerable = {
        "type", "road_id", "direction", "hit_share", "median_event_ratio",
        "is_vulnerable",
    }
    for label, frame, required in [
        ("통행시간 곡선", profiles, required_profiles),
        ("평소값", baselines, required_baselines),
        ("취약 도로", vulnerable, required_vulnerable),
    ]:
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{label} 필수 열 누락: {sorted(missing)}")

    p = profiles.loc[
        profiles["weather_scope"].eq(weather_scope)
        & profiles["model_set"].eq(model_set)
        & pd.to_numeric(profiles["hour"], errors="coerce").eq(target_hour)
    ].copy()
    if p.empty:
        raise ValueError(
            f"통행시간 곡선 없음: scope={weather_scope}, model_set={model_set}, hour={target_hour}"
        )
    p["road_id"] = p["road_id"].astype("string")
    p["direction"] = p["direction"].astype("string")
    if p.duplicated(["road_id", "direction"]).any():
        raise ValueError("통행시간 곡선의 도로·방향 키가 중복됩니다.")

    # baseline_train_dev.csv의 split은 과거 train/eval 구분이고, model_set은 별도로
    # add_model_set()에서 만든다. 현재 공유 표에는 split=train만 있으므로 model_set과
    # 직접 비교하지 않고 Train·Dev용 행만 사용한다.
    b = baselines.loc[
        baselines["split"].isin(["train", "dev"])
        & pd.to_numeric(baselines["hour"], errors="coerce").eq(target_hour)
    ].copy()
    b["road_id"] = b["road_id"].astype("string")
    b["direction"] = b["direction"].astype("string")
    b["baseline_travel_time_s"] = pd.to_numeric(
        b["baseline_travel_time_s"], errors="coerce"
    )
    b = (
        b.groupby(["road_id", "direction"], observed=True, as_index=False)
        .agg(baseline_travel_time_s=("baseline_travel_time_s", "median"))
    )

    v = vulnerable.loc[vulnerable["type"].eq(weather_scope)].copy()
    v["road_id"] = v["road_id"].astype("string")
    v["direction"] = v["direction"].astype("string")
    if v.duplicated(["road_id", "direction"]).any():
        raise ValueError("취약 도로의 도로·방향 키가 중복됩니다.")
    v = v[[
        "road_id", "direction", "hit_share", "median_event_ratio", "is_vulnerable"
    ]]

    out = p.merge(b, on=["road_id", "direction"], how="left", validate="one_to_one")
    baseline_coverage = out["baseline_travel_time_s"].notna().mean()
    if baseline_coverage < 0.95:
        raise ValueError(f"시제품 평소값 연결률이 95% 미만입니다: {baseline_coverage:.1%}")
    out = out.merge(v, on=["road_id", "direction"], how="left", validate="one_to_one")
    out["travel_time_ratio_median"] = pd.to_numeric(
        out["travel_time_ratio_median"], errors="coerce"
    )
    out["expected_travel_time_s"] = (
        out["baseline_travel_time_s"] * out["travel_time_ratio_median"]
    )
    out["extra_minutes"] = (
        (out["expected_travel_time_s"] - out["baseline_travel_time_s"]) / 60
    )
    out["baseline_minutes"] = out["baseline_travel_time_s"] / 60
    out["expected_minutes"] = out["expected_travel_time_s"] / 60
    out["is_vulnerable"] = out["is_vulnerable"].fillna(False).astype(bool)
    bands = out["extra_minutes"].map(weather_mode_delay_band)
    out["delay_band"] = bands.map(lambda value: value[0])
    out["map_color"] = bands.map(lambda value: value[1])

    out["priority_rank"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    candidates = out.loc[out["is_vulnerable"]].sort_values(
        ["hit_share", "median_event_ratio", "extra_minutes"],
        ascending=[False, False, False],
        na_position="last",
    )
    out.loc[candidates.index, "priority_rank"] = np.arange(1, len(candidates) + 1)
    return out


def attach_prediction_horizons(
    roads: pd.DataFrame,
    predictions: pd.DataFrame,
    *,
    event_date: pd.Timestamp,
    base_hour: int,
) -> pd.DataFrame:
    """[서연] 같은 기준시각의 1·3시간 뒤 예측을 지도 도로표에 붙인다.

    실제값(``actual_*``)은 서비스 표시에 사용하지 않는다. 예측이 없는
    도로·방향은 결측으로 남긴다.
    """
    required = {
        "date", "target_hour", "horizon", "t_hour", "road_id", "direction",
        "prior_tt_min", "pred_delay_min",
    }
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"예측표 필수 열 누락: {sorted(missing)}")

    pred = predictions.copy()
    pred["date"] = pd.to_datetime(pred["date"], errors="raise")
    pred["horizon"] = pd.to_numeric(pred["horizon"], errors="raise").astype(int)
    pred["t_hour"] = pd.to_numeric(pred["t_hour"], errors="raise").astype(int)
    pred["target_hour"] = pd.to_numeric(pred["target_hour"], errors="raise").astype(int)
    pred = pred.loc[
        pred["date"].eq(pd.Timestamp(event_date))
        & pred["t_hour"].eq(int(base_hour))
        & pred["horizon"].isin([1, 3])
        & pred["target_hour"].eq(pred["t_hour"] + pred["horizon"])
    ].copy()
    if pred.empty:
        raise ValueError(
            f"같은 기준시각의 예측값이 없습니다: {event_date:%Y-%m-%d} {base_hour:02d}:00"
        )
    pred["road_id"] = pred["road_id"].astype("string")
    pred["direction"] = pred["direction"].astype("string")
    if pred.duplicated(["horizon", "road_id", "direction"]).any():
        raise ValueError("예측표의 시간·도로·방향 키가 중복됩니다.")

    out = roads.copy()
    out["road_id"] = out["road_id"].astype("string")
    out["direction"] = out["direction"].astype("string")
    for horizon in [1, 3]:
        part = pred.loc[pred["horizon"].eq(horizon), [
            "road_id", "direction", "target_hour", "prior_tt_min", "pred_delay_min",
        ]].rename(columns={
            "target_hour": f"prediction_{horizon}h_target_hour",
            "prior_tt_min": f"prediction_{horizon}h_baseline_minutes",
            "pred_delay_min": f"prediction_{horizon}h_extra_minutes",
        })
        part[f"prediction_{horizon}h_expected_minutes"] = (
            pd.to_numeric(part[f"prediction_{horizon}h_baseline_minutes"], errors="coerce")
            + pd.to_numeric(part[f"prediction_{horizon}h_extra_minutes"], errors="coerce")
        )
        out = out.merge(
            part, on=["road_id", "direction"], how="left", validate="one_to_one",
        )
        bands = out[f"prediction_{horizon}h_extra_minutes"].map(weather_mode_delay_band)
        out[f"prediction_{horizon}h_delay_band"] = bands.map(lambda value: value[0])
        out[f"prediction_{horizon}h_map_color"] = bands.map(lambda value: value[1])
    return out


def build_weather_mode_prototype(
    root: Path = ROOT,
    data_root: Path = DATA_ROOT,
    *,
    event_date: str | None = None,
    target_hour: int | None = None,
) -> dict:
    """[서연] B 발동시간과 C 분석을 결합한 Folium 악천후 모드 시제품."""
    import folium
    import geopandas as gpd
    from branca.element import MacroElement, Template

    shared = root / "data/shared/train_dev"
    holdout = root / "data/shared/holdout"
    trigger_rule_path = root / "logs/ljh/trigger_rule/trigger_rule.json"
    vulnerable_path = shared / "vulnerable_roads_train_dev.csv"
    baseline_path = shared / "baseline_train_dev.csv"
    prediction_path = holdout / "prediction_test_holdout.parquet"
    district_path = root / "data/shared/reference/seoul_municipalities_2015.geojson"
    table_dir = root / "outputs/tables/ysy"
    figure_dir = root / "outputs/figures/ysy"
    log_dir = root / "logs/ysy/traffic_analysis"
    profile_files = sorted(table_dir.glob("yang_seoyeon_travel_curve_profiles_*_(성공)_v*.csv"))
    geo_files = sorted(
        (derived_of(data_root) / "road_lines").glob("road_lines_*_(성공).geojson")
    )
    mapping_files = sorted(TRAFFIC_DIR.glob("link_hourly_*_v02.parquet"))
    required_paths = [
        trigger_rule_path, vulnerable_path, baseline_path, prediction_path, district_path,
    ]
    missing_paths = [str(path) for path in required_paths if not path.exists()]
    if missing_paths or not profile_files or not geo_files or not mapping_files:
        raise FileNotFoundError({
            "missing": missing_paths,
            "profile_found": bool(profile_files),
            "geometry_found": bool(geo_files),
            "mapping_found": bool(mapping_files),
        })

    predictions = pd.read_parquet(prediction_path)
    service_date = pd.Timestamp(event_date or "2026-01-23")
    service_target_hour = int(target_hour or 20)
    event_predictions = predictions.loc[
        pd.to_datetime(predictions["date"], errors="raise").eq(service_date)
        & pd.to_numeric(predictions["target_hour"], errors="raise").eq(service_target_hour)
        & pd.to_numeric(predictions["horizon"], errors="raise").eq(3)
    ].copy()
    if event_predictions.empty:
        raise ValueError(
            f"조건에 맞는 Test 3시간 전 예측값이 없습니다: "
            f"{service_date:%Y-%m-%d} {service_target_hour:02d}:00"
        )
    base_hours = pd.to_numeric(event_predictions["t_hour"], errors="raise").unique()
    if len(base_hours) != 1:
        raise ValueError("Test 예측표의 기준시각이 하나로 정해지지 않습니다.")
    base_hour = int(base_hours[0])
    # B파트가 Train에서 확정한 규칙을 Test 시점의 예보·현재 관측에 그대로
    # 적용한다. 목표 시각의 실제 weather_kind는 미래 정보이므로 쓰지 않는다.
    from src.analysis.case_timeline import mode_hours

    trigger_rows = mode_hours("test")
    trigger_event = trigger_rows.loc[
        pd.to_datetime(trigger_rows["date"], errors="raise").eq(service_date)
        & pd.to_numeric(trigger_rows["target_hour"], errors="raise").eq(service_target_hour)
        & pd.to_numeric(trigger_rows["horizon"], errors="raise").eq(3)
    ].copy()
    if len(trigger_event) != 1:
        raise ValueError(
            f"B 악천후 모드 판단 행이 하나가 아닙니다: "
            f"{service_date:%Y-%m-%d} {service_target_hour:02d}:00, rows={len(trigger_event)}"
        )
    trigger_event = trigger_event.iloc[0]
    snow_forecast = (
        float(trigger_event["sno_max"] or 0) > 0
        or float(trigger_event["pty_snow_regions"] or 0) >= 1
    )
    rain_forecast = (
        float(trigger_event["pcp_max"] or 0) >= 1
        or float(trigger_event["pty_rain_regions"] or 0) >= 1
    )
    weather_scope = "snow" if snow_forecast else "rain" if rain_forecast else "all"
    event = pd.Series({
        "date": service_date,
        "target_hour": service_target_hour,
        "model_set": "test",
        "horizon": 3,
        "mode_on": bool(trigger_event["mode_on"]),
    })

    profiles = pd.read_csv(profile_files[-1], encoding="utf-8-sig")
    baselines = pd.read_csv(baseline_path, encoding="utf-8-sig")
    vulnerable = pd.read_csv(vulnerable_path, encoding="utf-8-sig")
    roads = prepare_weather_mode_rows(
        profiles,
        baselines,
        vulnerable,
        weather_scope=weather_scope,
        # C의 군집 기반 평소 패턴 참고값은 동결된 Dev 분석을 그대로 사용한다.
        model_set="dev",
        target_hour=int(event["target_hour"]),
    )
    roads = attach_prediction_horizons(
        roads,
        predictions,
        event_date=pd.Timestamp(event["date"]),
        base_hour=base_hour,
    )

    mapping_columns = ["link_id", "road_id", "road_name", "direction"]
    try:
        mapping = pd.read_parquet(mapping_files[-1], columns=mapping_columns).drop_duplicates()
        join_columns = ["road_id", "direction"]
    except Exception:
        mapping_columns = ["link_id", "road_id", "road_name"]
        mapping = pd.read_parquet(mapping_files[-1], columns=mapping_columns).drop_duplicates()
        join_columns = ["road_id"]
        roads = roads.sort_values(
            "extra_minutes", ascending=False, na_position="last"
        ).drop_duplicates("road_id")
    links = gpd.read_file(geo_files[-1])
    if links.crs is None:
        raise ValueError("도로 GeoJSON의 좌표계가 없습니다.")
    links["link_id"] = links["link_id"].astype(str)
    mapping["link_id"] = mapping["link_id"].astype(str)
    mapping["road_id"] = mapping["road_id"].astype("string")
    roads["road_id"] = roads["road_id"].astype("string")
    if "direction" in mapping.columns:
        mapping["direction"] = mapping["direction"].astype("string")
    mapped = links[["link_id", "geometry"]].merge(
        mapping, on="link_id", how="inner", validate="one_to_one"
    )
    mapped = mapped.merge(roads, on=join_columns, how="inner", validate="many_to_one")
    mapped = gpd.GeoDataFrame(mapped, geometry="geometry", crs=links.crs).to_crs(4326)
    mapped = mapped.loc[mapped.geometry.notna() & ~mapped.geometry.is_empty].copy()
    if mapped.empty:
        raise ValueError("시제품 지도에 표시할 도로가 없습니다.")

    districts = gpd.read_file(district_path)
    if districts.empty or "SIG_CD" not in districts.columns:
        raise ValueError("서울 자치구 경계 자료가 비어 있거나 SIG_CD 열이 없습니다.")
    if districts.crs is None:
        districts = districts.set_crs(4326)
    districts = districts.to_crs(4326)
    district_names = {
        "11110": "종로구", "11140": "중구", "11170": "용산구",
        "11200": "성동구", "11215": "광진구", "11230": "동대문구",
        "11260": "중랑구", "11290": "성북구", "11305": "강북구",
        "11320": "도봉구", "11350": "노원구", "11380": "은평구",
        "11410": "서대문구", "11440": "마포구", "11470": "양천구",
        "11500": "강서구", "11530": "구로구", "11545": "금천구",
        "11560": "영등포구", "11590": "동작구", "11620": "관악구",
        "11650": "서초구", "11680": "강남구", "11710": "송파구",
        "11740": "강동구",
    }
    pastel_colors = [
        "#FADADD", "#FCE1C3", "#FFF1B8", "#E3F2C1", "#CDECCF",
        "#CBEFE8", "#CDE8F6", "#D9E1FA", "#E4D7F5", "#F0D5ED",
        "#F7D6E0", "#F9E2CC", "#F6EDC7", "#DDEDC8", "#CFE7D5",
        "#D1ECEB", "#D6E9F5", "#DBE0F2", "#E7DAEF", "#F1D9E6",
        "#F6DFD6", "#E8E3C8", "#D9E8CF", "#D3E5E1", "#DEE0EE",
    ]
    districts["district_name"] = districts["SIG_CD"].astype(str).map(district_names)
    if districts["district_name"].isna().any() or len(districts) != 25:
        raise ValueError("서울 25개 자치구 코드 또는 개수가 예상과 다릅니다.")
    districts["pastel_color"] = pastel_colors

    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%f") + "_(성공)_v01"
    for directory in [table_dir, figure_dir, log_dir]:
        directory.mkdir(parents=True, exist_ok=True)
    paths = {
        "html": figure_dir / f"weather_mode_prototype_{stamp}.html",
        "roads": table_dir / f"ysy_weather_mode_prototype_roads_{stamp}.csv",
        "log": log_dir / f"weather_mode_prototype_{stamp}.json",
    }
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("시제품 출력 경로가 이미 존재합니다.")

    bounds = mapped.total_bounds
    fmap = folium.Map(
        location=[(bounds[1] + bounds[3]) / 2, (bounds[0] + bounds[2]) / 2],
        zoom_start=11,
        max_zoom=15,
        tiles=None,
        prefer_canvas=True,
    )
    # OSM은 로컬 file:// HTML 요청을 403으로 차단할 수 있어 지역명·도로명이
    # 한 레이어에 포함된 Esri World Street Map을 쓴다.
    # 타일이 막혀도 도로 레이어는 회색 배경 위에서 그대로 볼 수 있다.
    fmap.get_root().header.add_child(folium.Element(
        """<style>
        .leaflet-container{background:#f3f4f6 !important;}
        .road-guide-panel{background:#fff;border-radius:9px;box-shadow:0 1px 7px rgba(0,0,0,.35);
          font:13px/1.45 sans-serif;overflow:hidden;}
        .road-guide-toggle{display:flex;align-items:center;justify-content:space-between;gap:12px;
          width:100%;padding:9px 11px;border:0;background:#fff;color:#0f172a;font-size:14px;
          font-weight:800;cursor:pointer;text-align:left;}
        .road-guide-summary{display:flex;flex-direction:column;}
        .road-guide-summary small{color:#64748b;font-size:10px;font-weight:500;margin-top:1px;}
        .road-guide-toggle .guide-arrow{font-size:12px;transition:transform .15s ease;}
        .road-guide-panel.expanded .guide-arrow{transform:rotate(180deg);}
        .road-guide-body{display:none;width:270px;max-height:42vh;overflow-y:auto;padding:0 16px 16px;}
        .road-guide-panel.expanded .road-guide-body{display:block;}
        .road-guide-body .leaflet-control-layers-list{display:block;margin:0;}
        .leaflet-control-layers-overlays{display:flex;flex-wrap:wrap;gap:4px 10px;padding:0 5px 6px 0;}
        .leaflet-control-layers-overlays:before{content:'지도 표시';display:block;flex-basis:100%;font-size:11px;
          font-weight:700;color:#64748b;margin:4px 0 1px;}
        .leaflet-control-layers-overlays label{margin:0 0 4px;white-space:nowrap;}
        .nearby-road-control{background:#fff;margin-top:8px;padding:6px 0 2px;
          width:100%;font:13px/1.45 sans-serif;}
        .nearby-road-control button{border:0;border-radius:6px;padding:7px 9px;
          background:#0f766e;color:#fff;font-weight:700;cursor:pointer;}
        .nearby-road-control button.secondary{background:#475569;margin-left:4px;}
        .nearby-road-control ol{margin:7px 0 0;padding-left:21px;}
        .nearby-road-control .nearby-note{color:#475569;font-size:11px;margin-top:5px;}
        .forecast-time-control{padding:7px 0 8px;border-bottom:1px solid #cbd5e1;margin-bottom:7px;}
        .forecast-time-buttons{display:flex;gap:4px;margin-top:4px;}
        .forecast-time-buttons button{flex:1;border:1px solid #cbd5e1;border-radius:5px;
          padding:5px 2px;background:#f8fafc;color:#475569;font-size:11px;}
        .forecast-time-buttons button.active{background:#0f766e;color:#fff;border-color:#0f766e;font-weight:700;}
        .forecast-time-buttons button:disabled{opacity:.48;cursor:not-allowed;}
        .forecast-time-note{color:#64748b;font-size:10px;margin-top:4px;}
        .map-band-filters{display:flex;flex-wrap:wrap;gap:5px 10px;padding:8px 5px 10px 0;
          border-bottom:1px solid #cbd5e1;}
        .map-band-filters b{flex-basis:100%;font-size:11px;color:#64748b;}
        .map-band-filters label{white-space:nowrap;cursor:pointer;}
        .leaflet-container a.leaflet-popup-close-button{top:10px;right:25px;width:40px;height:40px;
          font-size:35px;line-height:32px;color:#475569;}
        .leaflet-popup-content{margin-left:20px;margin-right:20px;}
        </style>"""
    ))
    folium.TileLayer(
        tiles=(
            "https://server.arcgisonline.com/ArcGIS/rest/services/"
            "World_Street_Map/MapServer/tile/{z}/{y}/{x}"
        ),
        attr="Tiles &copy; Esri",
        name="서울 도로·지역명 배경",
        overlay=False,
        control=False,
        show=True,
        opacity=0.72,
        max_native_zoom=13,
        max_zoom=15,
    ).add_to(fmap)
    # 자치구 색은 위치 구분용이며 분석 결과값이 아니다. 지연 색 도로선이
    # 위에서 선명하게 보이도록 낮은 투명도의 파스텔 면을 먼저 그린다.
    folium.GeoJson(
        districts[["SIG_CD", "district_name", "pastel_color", "geometry"]],
        name="서울 자치구 (파스텔)",
        control=False,
        style_function=lambda feature: {
            "fillColor": feature["properties"]["pastel_color"],
            "fillOpacity": 0.52,
            "color": "#475569",
            "weight": 2.2,
            "opacity": 0.9,
        },
        highlight_function=lambda feature: {
            "fillOpacity": 0.65,
            "color": "#1E293B",
            "weight": 3,
        },
        show=True,
    ).add_to(fmap)
    district_labels = folium.FeatureGroup(
        name="자치구 이름", show=True, control=False,
    )
    label_points = districts.to_crs(5179).copy()
    label_points["geometry"] = label_points.geometry.representative_point()
    label_points = label_points.to_crs(4326)
    for district in label_points.itertuples():
        folium.Marker(
            location=[district.geometry.y, district.geometry.x],
            icon=folium.DivIcon(
                html=(
                    '<div style="font-size:12px;font-weight:700;color:#334155;'
                    'white-space:nowrap;text-shadow:-1px -1px 0 #fff,1px -1px 0 #fff,'
                    '-1px 1px 0 #fff,1px 1px 0 #fff">'
                    f"{district.district_name}</div>"
                )
            ),
        ).add_to(district_labels)
    district_labels.add_to(fmap)
    event_label = f"{event['date']:%Y.%m.%d} {base_hour:02d}:00 기준"
    weather_label = (
        {"rain": "강우 대응", "snow": "강설 대응", "all": "악천후 대응"}[weather_scope]
        if bool(event["mode_on"]) else "악천후 모드 미발동"
    )
    title = f"""
    <div style="position:fixed;top:10px;left:50px;z-index:9999;background:white;
      padding:12px 16px;border:1px solid #bbb;border-radius:8px;font-size:14px">
      <b>서울 도로 기상 대응 현황</b><br>{event_label} · {weather_label}<br>
      <span style="font-size:12px;color:#555">예상 지연시간 기반 도로 상태 안내</span>
    </div>
    """
    fmap.get_root().html.add_child(folium.Element(title))

    mapped["priority_display"] = mapped["priority_rank"].map(
        lambda value: "-" if pd.isna(value) else f"{int(value)}번"
    )
    for column in ["baseline_minutes", "expected_minutes", "extra_minutes"]:
        mapped[column] = pd.to_numeric(mapped[column], errors="coerce").round(1)
    # 화면에 표시되는 세 값의 산술 관계가 반올림 뒤에도 유지되도록
    # 예상 통행시간은 표시용 평소 통행시간과 지연시간의 합으로 맞춘다.
    mapped["expected_minutes"] = (
        mapped["baseline_minutes"] + mapped["extra_minutes"]
    ).round(1)
    for horizon in [1, 3]:
        for column in ["baseline_minutes", "expected_minutes", "extra_minutes"]:
            name = f"prediction_{horizon}h_{column}"
            mapped[name] = pd.to_numeric(mapped[name], errors="coerce").round(1)
        mapped[f"prediction_{horizon}h_expected_minutes"] = (
            mapped[f"prediction_{horizon}h_baseline_minutes"]
            + mapped[f"prediction_{horizon}h_extra_minutes"]
        ).round(1)
    road_name_column = "road_name_x" if "road_name_x" in mapped.columns else "road_name"
    road_feature_fields = [
        "road_id", road_name_column, "direction", "baseline_minutes",
        "expected_minutes", "extra_minutes", "delay_band", "priority_display",
    ]
    prediction_fields = [
        f"prediction_{horizon}h_{field}"
        for horizon in [1, 3]
        for field in [
            "target_hour", "baseline_minutes", "expected_minutes", "extra_minutes",
            "delay_band", "map_color",
        ]
    ]
    dynamic_fields = ["map_color"] + prediction_fields
    # 세 구간이 같은 위치에서 겹쳐도 체크박스를 다시 누를 필요 없이
    # 위험도가 높은 선이 항상 위에 보이도록 Leaflet pane 높이를 고정한다.
    delay_panes = {
        "8분 미만": ("delay-low", 430),
        "8~15분": ("delay-medium", 440),
        "15분 이상": ("delay-high", 450),
    }
    for pane_name, z_index in delay_panes.values():
        folium.map.CustomPane(
            pane_name, z_index=z_index, pointer_events=False,
        ).add_to(fmap)
    folium.map.CustomPane(
        "road-interaction", z_index=620, pointer_events=True,
    ).add_to(fmap)
    folium.map.CustomPane(
        "road-hover-inner", z_index=630, pointer_events=False,
    ).add_to(fmap)
    folium.map.CustomPane(
        "road-labels", z_index=640, pointer_events=True,
    ).add_to(fmap)
    for band in ["8분 미만", "8~15분", "15분 이상"]:
        part = mapped.loc[mapped["delay_band"].eq(band)].copy()
        if part.empty:
            continue
        color = part["map_color"].iloc[0]
        pane_name = delay_panes[str(band)][0]
        band_layer = folium.FeatureGroup(name=str(band), show=True, control=False)
        # 색 선 아래에 밝은 casing을 깔아 교차·평행 도로의 경계를 구분한다.
        outline_layer = folium.GeoJson(
            part[["link_id", "delay_band"] + dynamic_fields + ["geometry"]],
            name=f"{band}-outline",
            control=False,
            pane=pane_name,
            style_function=lambda feature: {
                "color": "#F8FAFC", "weight": 8, "opacity": 0.95,
            },
        )
        outline_layer.add_to(band_layer)
        visible_layer = folium.GeoJson(
            part[["link_id"] + road_feature_fields + dynamic_fields + ["geometry"]],
            name=str(band),
            control=False,
            pane=pane_name,
            style_function=lambda feature, c=color: {"color": c, "weight": 5, "opacity": 0.85},
        )
        visible_layer.add_to(band_layer)
        hover_inner_layer = folium.GeoJson(
            part[["link_id", "geometry"]],
            name=f"{band}-hover-inner",
            control=False,
            pane="road-hover-inner",
            style_function=lambda feature, c=color: {
                "color": c, "weight": 10, "opacity": 0.0,
            },
        )
        hover_inner_layer.add_to(band_layer)
        # 확대 수준과 관계없이 선 주변의 넓은 영역에서 hover·click이 동작한다.
        interaction_layer = folium.GeoJson(
            part[["link_id"] + road_feature_fields + dynamic_fields + ["geometry"]],
            name=f"{band}-interaction",
            control=False,
            pane="road-interaction",
            style_function=lambda feature, c=color: {
                "color": c, "weight": 16, "opacity": 0.001,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=[road_name_column, "direction", "extra_minutes"],
                aliases=["도로", "방향", "예상 지연시간(분)"],
                sticky=False,
            ),
        )
        interaction_layer.add_to(band_layer)
        # hover 시 모든 기본 도로 위에 검은 실선 외곽선과 10px 색 선을 그린다.
        hover_behavior = MacroElement()
        hover_behavior._template = Template(f"""
        {{% macro script(this, kwargs) %}}
        (function() {{
          window.weatherRoadLayers = window.weatherRoadLayers || [];
          window.weatherVisibleRoadLayers = window.weatherVisibleRoadLayers || [];
          window.weatherOutlineRoadLayers = window.weatherOutlineRoadLayers || [];
          window.weatherHoverRoadLayers = window.weatherHoverRoadLayers || [];
          const hoverInnerByLink = {{}};
          {hover_inner_layer.get_name()}.eachLayer(function(layer) {{
            hoverInnerByLink[String(layer.feature.properties.link_id)] = layer;
            window.weatherHoverRoadLayers.push(layer);
          }});
          {interaction_layer.get_name()}.eachLayer(function(layer) {{
            const key = String(layer.feature.properties.link_id);
            window.weatherRoadLayers.push(layer);
            layer.bindPopup('<div></div>', {{maxWidth: 360}});
            layer.on('mouseover click', function() {{
              if (window.updateWeatherRoadContent) {{
                window.updateWeatherRoadContent(layer);
              }}
              const hoverInner = hoverInnerByLink[key];
              const mode = window.weatherTimeMode || 'current';
              const hoverColor = mode === 'current'
                ? '{color}'
                : (layer.feature.properties['prediction_' + mode + '_map_color'] || '#9ca3af');
              if (hoverInner) hoverInner.setStyle({{
                color: hoverColor, weight: 10, opacity: 1.0
              }});
              layer.setStyle({{
                color: '#000000', weight: 20, opacity: 1.0, dashArray: null
              }});
            }});
            layer.on('mouseout', function() {{
              const hoverInner = hoverInnerByLink[key];
              if (hoverInner) hoverInner.setStyle({{weight: 10, opacity: 0.0}});
              layer.setStyle({{
                color: '{color}', weight: 16, opacity: 0.001, dashArray: null
              }});
            }});
          }});
          {visible_layer.get_name()}.eachLayer(function(layer) {{
            window.weatherVisibleRoadLayers.push(layer);
          }});
          {outline_layer.get_name()}.eachLayer(function(layer) {{
            window.weatherOutlineRoadLayers.push(layer);
          }});
        }})();
        {{% endmacro %}}
        """)
        hover_behavior.add_to(band_layer)
        label_lines = part.copy()
        label_lines["display_road_name"] = label_lines[road_name_column]
        label_lines = label_lines.dissolve(
            by=["road_id", "display_road_name", "direction"], as_index=False,
        )
        label_points = label_lines.to_crs(5179).copy()
        label_points["geometry"] = label_points.geometry.representative_point()
        label_points = label_points.to_crs(4326).sort_values(
            "extra_minutes", ascending=False,
        )
        for label_index, road in enumerate(label_points.itertuples()):
            if str(band) != "8분 미만":
                label_min_zoom = 11
            elif label_index < 40:
                label_min_zoom = 12
            elif label_index < 80:
                label_min_zoom = 13
            else:
                label_min_zoom = 14
            priority = "-" if pd.isna(road.priority_rank) else f"{int(road.priority_rank)}번"
            label_text = f"{road.display_road_name} · {road.direction}"
            def minute_text(value: float) -> str:
                number = round(float(value), 1)
                return str(int(number)) if number.is_integer() else f"{number:.1f}"

            popup_html = (
                "<div style='min-width:260px;line-height:1.55'>"
                f"<b style='font-size:18px'>{label_text}</b>"
                "<hr style='margin:10px -10px 12px;width:calc(100% + 20px);border:0;border-top:1px solid #94a3b8'>"
                "<b>표시 시점</b>　평소 패턴 참고값<br>"
                f"<b>평소 통행시간(분)</b>　{minute_text(road.baseline_minutes)}<br>"
                f"<b>예상 통행시간(분)</b>　{minute_text(road.expected_minutes)}<br>"
                f"<b>예상 지연시간(분)</b>　{minute_text(road.extra_minutes)}<br>"
                f"<b>지연 구간</b>　{road.delay_band}</div>"
            )
            marker = folium.Marker(
                location=[road.geometry.y, road.geometry.x],
                pane="road-labels",
                icon=folium.DivIcon(
                    class_name=f"road-label-marker road-label-min-{label_min_zoom}",
                    html=(
                        '<div style="display:inline-block;padding:2px 5px;'
                        'background:rgba(255,255,255,.94);color:#1E293B;border:2px solid #334155;'
                        'border-radius:4px;font-size:11px;font-weight:700;'
                        'white-space:nowrap;box-shadow:0 1px 3px #555">'
                        f"{label_text}</div>"
                    )
                ),
                tooltip=folium.Tooltip(
                    f"<b>{label_text}</b><br>예상 지연시간 · {road.delay_band}",
                    sticky=False,
                ),
                popup=folium.Popup(popup_html, max_width=330),
            )
            marker.add_to(band_layer)
            label_properties = {
                road_name_column: road.display_road_name,
                "road_id": road.road_id,
                "direction": road.direction,
                "baseline_minutes": road.baseline_minutes,
                "expected_minutes": road.expected_minutes,
                "extra_minutes": road.extra_minutes,
                "delay_band": road.delay_band,
                "map_color": road.map_color,
                "priority_display": priority,
            }
            for field in prediction_fields:
                value = getattr(road, field)
                label_properties[field] = None if pd.isna(value) else value
            label_properties = {
                key: (value.item() if hasattr(value, "item") else value)
                for key, value in label_properties.items()
            }
            label_registration = MacroElement()
            label_registration._template = Template(f"""
            {{% macro script(this, kwargs) %}}
            window.weatherRoadLabelMarkers = window.weatherRoadLabelMarkers || [];
            {marker.get_name()}.feature = {{properties: {json.dumps(label_properties, ensure_ascii=False)}}};
            {marker.get_name()}.on('mouseover click', function() {{
              if (window.updateWeatherRoadContent) {{
                window.updateWeatherRoadContent({marker.get_name()});
              }}
            }});
            window.weatherRoadLabelMarkers.push({marker.get_name()});
            {{% endmacro %}}
            """)
            label_registration.add_to(band_layer)
        band_layer.add_to(fmap)
    # 확대 수준에 따라 중요한 라벨부터 차례로 공개한다. 초록 도로는
    # 확대 11부터 빨강·주황, 12부터 초록 40개, 13부터 다음 40개,
    # 14부터 나머지를 표시해 정보량을 단계적으로 늘린다.
    # 각 라벨은 지연 구간 FeatureGroup 안에 있어 체크박스와 함께 켜고 꺼진다.
    label_visibility = MacroElement()
    label_visibility._template = Template(f"""
    {{% macro script(this, kwargs) %}}
    function updateRoadLabelVisibility() {{
      const currentZoom = {fmap.get_name()}.getZoom();
      document.querySelectorAll('.road-label-marker').forEach(function(el) {{
        const match = el.className.match(/road-label-min-([0-9]+)/);
        const minZoom = match ? Number(match[1]) : 14;
        const band = el.dataset.weatherBand || '';
        const bandEnabled = !window.isWeatherBandEnabled || window.isWeatherBandEnabled(band);
        el.style.display = currentZoom >= minZoom && bandEnabled ? 'block' : 'none';
      }});
    }}
    {fmap.get_name()}.on('zoomend layeradd layerremove', function() {{
      window.setTimeout(updateRoadLabelVisibility, 0);
    }});
    window.setTimeout(updateRoadLabelVisibility, 0);
    {{% endmacro %}}
    """)
    label_visibility.add_to(fmap)
    # 현재 위치(또는 사용자가 지도에서 선택한 위치)에서 2km 안의 도로를
    # 예상 지연시간순으로 비교한다. 위치 좌표는 브라우저에서만 사용한다.
    nearby_roads = MacroElement()
    nearby_roads._template = Template(f"""
    {{% macro script(this, kwargs) %}}
    (function() {{
      const map = {fmap.get_name()};
      let locationMarker = null;
      let clickSelectionEnabled = false;

      function installNearbyPanel() {{
          if (window.roadGuidePanel) return;
          const GuideControl = L.Control.extend({{
            options: {{position: 'bottomleft'}},
            onAdd: function() {{
              const panel = L.DomUtil.create('div', 'road-guide-panel');
              panel.innerHTML = `
                <button type="button" class="road-guide-toggle" aria-expanded="false">
                  <span class="road-guide-summary"><span>도로 안내</span>
                    <small>시간·위치·도로 상태 보기</small></span>
                  <span class="guide-arrow">▲</span>
                </button>
                <div class="road-guide-body">
                  <div class="forecast-time-control">
                    <b>예측 시간</b>
                    <div class="forecast-time-buttons">
                      <button type="button" class="active" data-time-mode="current">평소 패턴</button>
                      <button type="button" data-time-mode="1h">1시간 후</button>
                      <button type="button" data-time-mode="3h">3시간 후</button>
                    </div>
                    <div class="forecast-time-note">시간을 선택하면 도로별 예상 지연시간이 표시됩니다.</div>
                  </div>
                  <div class="map-band-filters">
                    <b>지도 표시</b>
                    <label><input type="checkbox" data-delay-filter="8분 미만" checked> 8분 미만</label>
                    <label><input type="checkbox" data-delay-filter="8~15분" checked> 8~15분</label>
                    <label><input type="checkbox" data-delay-filter="15분 이상" checked> 15분 이상</label>
                  </div>
                </div>`;
              L.DomEvent.disableClickPropagation(panel);
              L.DomEvent.disableScrollPropagation(panel);
              panel.querySelector('.road-guide-toggle').addEventListener('click', function() {{
                const expanded = panel.classList.toggle('expanded');
                this.setAttribute('aria-expanded', String(expanded));
              }});
              panel.querySelectorAll('[data-time-mode]').forEach(function(button) {{
                button.addEventListener('click', function() {{
                  setForecastTime(this.dataset.timeMode);
                  panel.querySelectorAll('[data-time-mode]').forEach(function(item) {{
                    item.classList.toggle('active', item === button);
                  }});
                }});
              }});
              panel.querySelectorAll('[data-delay-filter]').forEach(function(input) {{
                input.addEventListener('change', applyBandVisibility);
              }});
              window.roadGuidePanel = panel;
              return panel;
            }}
          }});
          map.addControl(new GuideControl());
          const guideBody = window.roadGuidePanel.querySelector('.road-guide-body');
          const box = L.DomUtil.create('div', 'nearby-road-control', guideBody);
          box.innerHTML = `
            <b>내 주변 도로</b><br>
            <button type="button" class="find-my-location">내 위치 확인</button>
            <button type="button" class="secondary choose-location">지도에서 선택</button>
            <div class="nearby-note">반경 2km 안의 분석 대상 도로를 비교합니다. 위치는 저장하지 않습니다.</div>
            <div class="nearby-results">위치를 선택하면 주변 도로를 안내합니다.</div>`;
          L.DomEvent.disableClickPropagation(box);
          L.DomEvent.disableScrollPropagation(box);
          box.querySelector('.find-my-location').addEventListener('click', locateUser);
          box.querySelector('.choose-location').addEventListener('click', function() {{
            clickSelectionEnabled = true;
            box.querySelector('.nearby-results').textContent = '지도에서 현재 위치를 클릭해 주세요.';
          }});
          window.nearbyRoadBox = box;
          setForecastTime('current');
      }}
      window.setTimeout(installNearbyPanel, 0);
      window.weatherTimeMode = 'current';

      const timeVaryingFields = [
        'target_hour', 'baseline_minutes', 'expected_minutes', 'extra_minutes',
        'delay_band', 'map_color'
      ];

      function preserveCurrentValues(properties) {{
        if (properties._weatherCurrent) return;
        properties._weatherCurrent = {{}};
        timeVaryingFields.forEach(function(field) {{
          properties._weatherCurrent[field] = properties[field];
        }});
      }}

      function modeValue(properties, field) {{
        preserveCurrentValues(properties);
        if (window.weatherTimeMode === 'current') return properties._weatherCurrent[field];
        return properties['prediction_' + window.weatherTimeMode + '_' + field];
      }}

      function applyActiveProperties(layer) {{
        const properties = layer.feature.properties || {{}};
        const activeValues = {{}};
        timeVaryingFields.forEach(function(field) {{
          activeValues[field] = modeValue(properties, field);
        }});
        timeVaryingFields.forEach(function(field) {{
          properties[field] = activeValues[field];
        }});
      }}

      function safeText(value) {{
        return String(value == null ? '-' : value)
          .replace(/&/g, '&amp;').replace(/</g, '&lt;')
          .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
      }}

      function minuteNumberText(value) {{
        const number = Number(value);
        if (!Number.isFinite(number)) return '자료 없음';
        const rounded = Math.sign(number) *
          Math.round((Math.abs(number) + Number.EPSILON) * 10) / 10;
        return Number.isInteger(rounded) ? String(rounded) : rounded.toFixed(1);
      }}

      function updateRoadContent(layer) {{
        const properties = layer.feature.properties || {{}};
        const roadName = properties['{road_name_column}'] || properties.road_name || properties.road_id;
        const direction = properties.direction || '-';
        const band = modeValue(properties, 'delay_band') || '자료 없음';
        const timeLabel = window.weatherTimeMode === 'current'
          ? '평소 패턴 참고값'
          : (window.weatherTimeMode === '1h' ? '1시간 후' : '3시간 후');
        const tooltipHtml = '<b>' + safeText(roadName) + ' · ' + safeText(direction) +
          '</b><br>예상 지연시간 · ' + safeText(band);
        if (layer.getTooltip()) layer.setTooltipContent(tooltipHtml);

        const popupHtml = '<div style="min-width:260px;line-height:1.55">' +
          '<b style="font-size:18px">' + safeText(roadName) + ' · ' + safeText(direction) + '</b>' +
          '<hr style="margin:10px -10px 12px;width:calc(100% + 20px);border:0;border-top:1px solid #94a3b8">' +
          '<b>표시 시점</b>　' + safeText(timeLabel) + '<br>' +
          '<b>평소 통행시간(분)</b>　' + minuteNumberText(modeValue(properties, 'baseline_minutes')) + '<br>' +
          '<b>예상 통행시간(분)</b>　' + minuteNumberText(modeValue(properties, 'expected_minutes')) + '<br>' +
          '<b>예상 지연시간(분)</b>　' + minuteNumberText(modeValue(properties, 'extra_minutes')) + '<br>' +
          '<b>지연 구간</b>　' + safeText(band) + '</div>';
        const boundPopup = layer.getPopup();
        if (boundPopup) {{
          boundPopup.setContent(popupHtml);
          if (boundPopup.isOpen()) boundPopup.update();
        }}
        if (map._popup && map._popup._source === layer) {{
          map._popup.setContent(popupHtml);
          map._popup.update();
        }}
      }}
      window.updateWeatherRoadContent = updateRoadContent;

      function isBandEnabled(band) {{
        const input = window.roadGuidePanel &&
          window.roadGuidePanel.querySelector('[data-delay-filter="' + band + '"]');
        return !input || input.checked;
      }}
      window.isWeatherBandEnabled = isBandEnabled;

      function applyBandVisibility() {{
        (window.weatherVisibleRoadLayers || []).forEach(function(layer) {{
          const properties = layer.feature.properties || {{}};
          const enabled = isBandEnabled(modeValue(properties, 'delay_band'));
          const color = modeValue(properties, 'map_color') || '#9ca3af';
          layer.setStyle({{color: color, weight: 5, opacity: enabled ? 0.85 : 0}});
        }});
        (window.weatherOutlineRoadLayers || []).forEach(function(layer) {{
          const properties = layer.feature.properties || {{}};
          const enabled = isBandEnabled(modeValue(properties, 'delay_band'));
          layer.setStyle({{opacity: enabled ? 0.95 : 0}});
        }});
        (window.weatherHoverRoadLayers || []).forEach(function(layer) {{
          layer.setStyle({{opacity: 0}});
        }});
        (window.weatherRoadLayers || []).forEach(function(layer) {{
          const properties = layer.feature.properties || {{}};
          const enabled = isBandEnabled(modeValue(properties, 'delay_band'));
          layer.setStyle({{opacity: enabled ? 0.001 : 0}});
          const element = layer.getElement();
          if (element) element.style.pointerEvents = enabled ? 'auto' : 'none';
          if (!enabled && map._popup && map._popup._source === layer) map.closePopup();
        }});
        (window.weatherRoadLabelMarkers || []).forEach(function(layer) {{
          const properties = layer.feature.properties || {{}};
          const enabled = isBandEnabled(modeValue(properties, 'delay_band'));
          const element = layer.getElement();
          if (element) element.dataset.weatherBand = modeValue(properties, 'delay_band') || '';
          if (!enabled && map._popup && map._popup._source === layer) map.closePopup();
        }});
        if (window.updateRoadLabelVisibility) window.updateRoadLabelVisibility();
      }}

      function setForecastTime(mode) {{
        window.weatherTimeMode = mode;
        (window.weatherRoadLayers || []).forEach(function(layer) {{
          applyActiveProperties(layer);
          updateRoadContent(layer);
        }});
        (window.weatherRoadLabelMarkers || []).forEach(function(layer) {{
          applyActiveProperties(layer);
          updateRoadContent(layer);
        }});
        applyBandVisibility();
        if (locationMarker && window.nearbyRoadBox) {{
          showNearbyRoads(locationMarker.getLatLng(), '선택 위치');
        }}
      }}

      function locateUser() {{
        const results = window.nearbyRoadBox.querySelector('.nearby-results');
        if (!navigator.geolocation) {{
          results.textContent = '이 브라우저에서는 위치 확인을 지원하지 않습니다. 지도에서 선택해 주세요.';
          return;
        }}
        results.textContent = '현재 위치를 확인하고 있습니다…';
        navigator.geolocation.getCurrentPosition(
          function(position) {{
            showNearbyRoads(L.latLng(position.coords.latitude, position.coords.longitude), '현재 위치');
          }},
          function() {{
            results.textContent = '위치를 확인하지 못했습니다. 위치 권한을 허용하거나 지도에서 선택해 주세요.';
          }},
          // 반경 2km 비교에는 GPS급 정밀도가 필요하지 않다. 최근 5분 안의
          // 위치를 재사용하고 네트워크 기반 위치를 허용해 응답을 빠르게 한다.
          {{enableHighAccuracy: false, timeout: 3000, maximumAge: 600000}}
        );
      }}

      map.on('click', function(event) {{
        if (!clickSelectionEnabled) return;
        clickSelectionEnabled = false;
        showNearbyRoads(event.latlng, '선택 위치');
      }});

      function flattenLatLngs(value, output) {{
        if (!value) return output;
        if (typeof value.lat === 'number' && typeof value.lng === 'number') {{
          output.push(value);
          return output;
        }}
        value.forEach(function(item) {{ flattenLatLngs(item, output); }});
        return output;
      }}

      function distanceToLayerMeters(position, layer) {{
        const points = flattenLatLngs(layer.getLatLngs(), []);
        if (!points.length) return Infinity;
        const zoom = 15;
        const target = map.project(position, zoom);
        const onePixelMeters = map.distance(position, map.unproject(target.add([1, 0]), zoom));
        let minimumPixels = Infinity;
        if (points.length === 1) return map.distance(position, points[0]);
        for (let index = 1; index < points.length; index += 1) {{
          const start = map.project(points[index - 1], zoom);
          const end = map.project(points[index], zoom);
          minimumPixels = Math.min(
            minimumPixels,
            L.LineUtil.pointToSegmentDistance(target, start, end)
          );
        }}
        return minimumPixels * onePixelMeters;
      }}

      function showNearbyRoads(position, positionLabel) {{
        if (locationMarker) map.removeLayer(locationMarker);
        locationMarker = L.circleMarker(position, {{
          radius: 8, color: '#ffffff', weight: 3, fillColor: '#2563eb', fillOpacity: 1
        }}).addTo(map).bindTooltip(positionLabel, {{permanent: false}});
        map.setView(position, Math.max(map.getZoom(), 13));

        const nearestByRoad = {{}};
        (window.weatherRoadLayers || []).forEach(function(layer) {{
          const properties = layer.feature.properties || {{}};
          const distance = distanceToLayerMeters(position, layer);
          if (!Number.isFinite(distance) || distance > 2000) return;
          const key = [properties.road_id, properties.direction].join('|');
          const rawExtraMinutes = modeValue(properties, 'extra_minutes');
          const candidate = {{
            roadName: properties['{road_name_column}'] || properties.road_name || properties.road_id,
            direction: properties.direction || '-',
            extraMinutes: rawExtraMinutes == null ? NaN : Number(rawExtraMinutes),
            delayBand: modeValue(properties, 'delay_band') || '자료 없음',
            distance: distance,
            layer: layer
          }};
          if (!nearestByRoad[key] || candidate.distance < nearestByRoad[key].distance) {{
            nearestByRoad[key] = candidate;
          }}
        }});

        const candidates = Object.values(nearestByRoad).sort(function(a, b) {{
          const delayA = Number.isFinite(a.extraMinutes) ? a.extraMinutes : Infinity;
          const delayB = Number.isFinite(b.extraMinutes) ? b.extraMinutes : Infinity;
          return delayA - delayB || a.distance - b.distance;
        }});
        const results = window.nearbyRoadBox.querySelector('.nearby-results');
        if (!candidates.length) {{
          results.innerHTML = '<div style="margin-top:7px">반경 2km 안에 분석 대상 도로가 없습니다.</div>';
          return;
        }}
        const best = candidates.slice(0, 3);
        const caution = candidates.slice().sort(function(a, b) {{
          return (Number.isFinite(b.extraMinutes) ? b.extraMinutes : -Infinity) -
                 (Number.isFinite(a.extraMinutes) ? a.extraMinutes : -Infinity);
        }})[0];
        results.innerHTML = '<div style="margin-top:7px"><b>상대적으로 원활한 주변 도로</b></div><ol>' +
          best.map(function(item) {{
            return '<li><b>' + item.roadName + ' ' + item.direction +
              '</b> · 예상 지연시간 ' + minuteNumberText(item.extraMinutes) +
              '분 · ' + Math.round(item.distance) + 'm</li>';
          }}).join('') + '</ol>' +
          '<div style="margin-top:5px;color:#b91c1c"><b>주의:</b> ' + caution.roadName + ' ' +
          caution.direction + ' · 예상 지연시간 ' +
          minuteNumberText(caution.extraMinutes) + '분</div>';
      }}
    }})();
    {{% endmacro %}}
    """)
    nearby_roads.add_to(fmap)
    fmap.fit_bounds([[bounds[1], bounds[0]], [bounds[3], bounds[2]]])
    fmap.save(str(paths["html"]))

    road_output_columns = [
        "weather_scope", "model_set", "road_id", "road_name", "direction", "hour",
        "baseline_minutes", "expected_minutes", "extra_minutes", "delay_band",
        "is_vulnerable", "priority_rank", "hit_share", "median_event_ratio",
        "prediction_1h_target_hour", "prediction_1h_baseline_minutes",
        "prediction_1h_expected_minutes", "prediction_1h_extra_minutes",
        "prediction_1h_delay_band", "prediction_3h_target_hour",
        "prediction_3h_baseline_minutes", "prediction_3h_expected_minutes",
        "prediction_3h_extra_minutes", "prediction_3h_delay_band",
    ]
    roads[road_output_columns].to_csv(paths["roads"], index=False, encoding="utf-8-sig")
    report = {
        "status": "성공",
        "test_excluded": False,
        "event": {
            "date": event["date"].strftime("%Y-%m-%d"),
            "target_hour": int(event["target_hour"]),
            "model_set": str(event["model_set"]),
            "weather_scope": weather_scope,
            "base_hour": base_hour,
            "mode_on": bool(event["mode_on"]),
        },
        "roads": int(len(roads)),
        "mapped_links": int(len(mapped)),
        "vulnerable_road_directions": int(roads["is_vulnerable"].sum()),
        "delay_band_counts": roads["delay_band"].value_counts(dropna=False).to_dict(),
        "value_source": {
            "current": "동결된 Dev 통행시간 곡선 기반 참고값",
            "future": "A 최종 5단계 CatBoost Test 도로별 pred_delay_min",
        },
        "limitations": (
            "평소 패턴 값은 동결된 Dev 분석 기반 참고값이고 1·3시간 뒤는 최종 Test 예측값임. "
            "발표용 과거 사례 화면이며 실시간 이동시간·경로 추천이 아님."
        ),
        "inputs": {
            "trigger_rule": str(trigger_rule_path),
            "vulnerable": str(vulnerable_path),
            "profiles": str(profile_files[-1]),
            "baseline": str(baseline_path),
            "prediction": str(prediction_path),
            "geometry": str(geo_files[-1]),
            "mapping": str(mapping_files[-1]),
            "districts": str(district_path),
        },
        "outputs": {name: str(path) for name, path in paths.items()},
    }
    paths["log"].write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def extract_road_control(root: Path, data_root: Path, news_dir: Path | None = None) -> dict:
    """[서연] 제목 기반 통제 및 위험 후보 추출. 실제 통제 여부는 수동 검증한다."""
    folder = news_dir or derived_of(data_root) / "naver_news"
    files = sorted(folder.glob("news_road_candidates_*_(성공)_v*.csv"))
    if not files:
        raise FileNotFoundError(folder)
    source = files[-1]
    data = pd.read_csv(source, encoding="utf-8-sig", dtype={"road_id": "string"})
    keys = ["split", "event_date", "road_id", "article_id"]
    required = keys + ["road_name", "title", "url", "date_status", "road_evidence", "case_status"]
    if set(required) - set(data.columns):
        raise ValueError(f"필수 열 누락: {set(required) - set(data.columns)}")
    title = data["title"].fillna("")
    control = title.str.contains(r"통제|통행\s*(?:제한|금지|차단)|도로\s*(?:폐쇄|차단)|차량\s*진입\s*금지", regex=True)
    hazard = title.str.contains(r"침수|결빙|블랙아이스", regex=True)
    out = data.loc[control | hazard].copy()
    out["control_keyword"] = control.loc[out.index]
    out["hazard_keyword"] = hazard.loc[out.index]
    out["candidate_type"] = np.where(out["control_keyword"], "통제 표현", "위험 표현만")
    out["verification_status"] = "미검증"
    out["verified_event_date"] = ""
    out["verified_control_status"] = ""
    out["verification_note"] = ""
    out = out.drop_duplicates(keys)
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S%f")
    tables = root / "outputs/tables/ysy"
    logs = root / "logs/ysy/traffic_analysis"
    tables.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    detail = tables / f"yang_seoyeon_road_control_candidates_{stamp}_(성공)_v01.csv"
    summary = tables / f"yang_seoyeon_road_control_summary_{stamp}_(성공)_v01.csv"
    log = logs / f"traffic_road_control_{stamp}_(성공)_v01.json"
    if any(p.exists() for p in (detail, summary, log)):
        raise FileExistsError("통제 도로 출력 경로 중복")
    out.to_csv(detail, index=False, encoding="utf-8-sig")
    direct = out.loc[out["control_keyword"] & out["date_status"].eq("in_window") & out["road_evidence"].eq("title")]
    grouped = direct.groupby(["split", "event_date", "road_id", "road_name"], dropna=False).agg(candidate_articles=("article_id", "nunique")).reset_index()
    grouped["verification_status"] = "미검증"
    grouped.to_csv(summary, index=False, encoding="utf-8-sig")
    log = logs / f"traffic_road_control_{stamp}_(성공)_v01.json"
    result = {"status": "성공", "source": str(source), "input_rows": len(data), "candidate_rows": len(out), "control_keyword_rows": int(out["control_keyword"].sum()), "hazard_only_rows": int((~out["control_keyword"]).sum()), "priority_control_rows": len(direct), "priority_unique_articles": int(direct["article_id"].nunique()), "priority_road_days": len(grouped), "confirmed_controls": 0, "outputs": {"detail": str(detail), "summary": str(summary), "log": str(log)}, "limitations": "제목의 통제 표현과 도로명이 함께 등장한 검토 후보. 해당 도로의 실제 통제, 해제 여부, 사건일 및 원인은 미검증. 위험 표현만 있는 행은 통제 요약에서 제외."}
    log.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _analyze_hotspots_anomalies_legacy(
    root: Path = ROOT,
    data_root: Path = DATA_ROOT,
    combined_path: Path | None = None,
) -> dict:
    """[서연] Train·Dev의 공간 집중과 이상 관측을 탐색한다. Test는 읽지 않는다."""
    import geopandas as gpd
    import matplotlib.pyplot as plt
    from scipy.spatial.distance import cdist
    from sklearn.ensemble import IsolationForest

    table = root / "outputs/tables/ysy"

    def latest(folder: Path, pattern: str) -> Path:
        paths = sorted(folder.glob(pattern))
        if not paths:
            raise FileNotFoundError(str(folder / pattern))
        return paths[-1]

    source = combined_path or latest(table, "yang_seoyeon_traffic_travel_road_hour_*_(성공)_v*.csv")
    geo_source = latest(derived_of(data_root) / "road_lines", "road_lines_*_(성공).geojson")
    map_source = latest(TRAFFIC_DIR, "link_hourly_*_v02.parquet")
    d = pd.read_csv(source, dtype={"road_id": "string"}, encoding="utf-8-sig")
    keys = ["split", "road_id", "severe_date", "hour"]
    cols = ["volume_change_pct_median", "travel_time_change_pct_median"]
    d["severe_date"] = pd.to_datetime(d["severe_date"], errors="raise").dt.strftime("%Y-%m-%d")
    if d[keys].isna().any().any() or d.duplicated(keys).any() or set(d["split"]) != {"train", "dev"}:
        raise ValueError("Train·Dev 관측 키 또는 split 오류")
    if set(d.loc[d["split"].eq("train"), "severe_date"]) & set(d.loc[d["split"].eq("dev"), "severe_date"]):
        raise ValueError("Train/Dev 날짜 중복")
    for column in cols:
        d[column] = pd.to_numeric(d[column], errors="coerce").replace([np.inf, -np.inf], np.nan)

    links = gpd.read_file(geo_source)
    mapping = pd.read_parquet(map_source, columns=["link_id", "road_id"]).drop_duplicates()
    links["link_id"] = links["link_id"].astype(str)
    mapping["link_id"] = mapping["link_id"].astype(str)
    mapping["road_id"] = mapping["road_id"].astype(str)
    mapped = links[["link_id", "geometry"]].merge(mapping, on="link_id", validate="one_to_one")
    roads = gpd.GeoDataFrame(mapped, geometry="geometry", crs=links.crs).to_crs(5179).dissolve(by="road_id")[["geometry"]]
    if not set(d["road_id"]).issubset(roads.index):
        raise ValueError("분석 도로 geometry 누락")

    rng = np.random.default_rng(42)
    hotspot_frames = []

    def bh_adjust(p_values: np.ndarray) -> np.ndarray:
        order = np.argsort(p_values)
        n = len(p_values)
        adjusted = np.empty(n)
        ranked = p_values[order] * n / np.arange(1, n + 1)
        adjusted[order] = np.minimum(1, np.minimum.accumulate(ranked[::-1])[::-1])
        return adjusted

    for split, part in d.groupby("split"):
        agg = part.groupby("road_id").agg(
            road_name=("road_name", "first"),
            value=(cols[1], "median"),
            valid_days=("severe_date", lambda s: s[part.loc[s.index, cols[1]].notna()].nunique()),
        )
        agg = agg.loc[agg["value"].notna() & agg["valid_days"].ge(3)].sort_index()
        if len(agg) < 10:
            raise ValueError("공간 분석 유효 도로 부족")
        centers = roads.loc[agg.index].geometry.centroid
        distance = cdist(np.c_[centers.x, centers.y], np.c_[centers.x, centers.y])
        np.fill_diagonal(distance, np.inf)
        values = agg["value"].to_numpy()
        n = len(values)
        sd = values.std()
        if sd == 0:
            raise ValueError("통행시간 변화 분산 0")
        permutations = np.stack([rng.permutation(values) for _ in range(9999)])
        for k in [4, 6, 8]:
            weights = np.zeros((n, n))
            np.put_along_axis(weights, np.argsort(distance, axis=1)[:, :k], 1, axis=1)
            weights = np.maximum(weights, weights.T)
            np.fill_diagonal(weights, 1)
            sums = weights.sum(axis=1)
            denominator = sd * np.sqrt((n * (weights * weights).sum(axis=1) - sums * sums) / (n - 1))
            z_score = (weights @ values - values.mean() * sums) / denominator
            simulated = (permutations @ weights.T - values.mean() * sums) / denominator
            p_value = (1 + (np.abs(simulated) >= np.abs(z_score) - 1e-12).sum(axis=0)) / (len(simulated) + 1)
            q_value = bh_adjust(p_value)
            out = agg.reset_index().assign(
                split=split, k=k, gi_z=z_score, p_perm=p_value, q_bh=q_value,
                neighbor_count=sums.astype(int) - 1,
            )
            out["hotspot_status"] = np.select(
                [(q_value < .05) & (z_score > 0), (q_value < .05) & (z_score < 0)],
                ["hot", "cold"], default="not_significant",
            )
            hotspot_frames.append(out)
    hot = pd.concat(hotspot_frames, ignore_index=True)

    complete = d[cols].notna().all(axis=1)
    features = pd.concat([d[cols], pd.get_dummies(d[["hour", "intensity"]].astype(str), dtype=float)], axis=1)
    training = complete & d["split"].eq("train")
    if training.sum() < 30:
        raise ValueError("이상치 학습 자료 부족")
    model = IsolationForest(n_estimators=200, contamination="auto", random_state=42, n_jobs=-1)
    model.fit(features.loc[training])
    d["anomaly_score"] = np.nan
    d.loc[complete, "anomaly_score"] = -model.score_samples(features.loc[complete])
    thresholds = {}
    for rate in [1, 5, 10]:
        threshold = float(d.loc[training, "anomaly_score"].quantile(1 - rate / 100))
        thresholds[str(rate)] = threshold
        d[f"anomaly_{rate}pct"] = d["anomaly_score"].ge(threshold) & complete
    d["anomaly_status"] = np.select([~complete, d["anomaly_5pct"]], ["missing", "anomaly"], default="normal")
    d = d.merge(
        hot.loc[hot["k"].eq(6), ["split", "road_id", "gi_z", "q_bh", "hotspot_status"]],
        on=["split", "road_id"], how="left", validate="many_to_one",
    )
    candidates = d.loc[d["anomaly_5pct"]].sort_values("anomaly_score", ascending=False)
    summary = d.groupby("split").agg(
        rows=("road_id", "size"), valid=("anomaly_score", "count"), anomalies=("anomaly_5pct", "sum")
    ).reset_index()

    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%f") + "_(성공)_v01"
    fig_dir = root / "outputs/figures/ysy"
    log_dir = root / "logs/ysy/traffic_analysis"
    for folder in [table, fig_dir, log_dir]:
        folder.mkdir(parents=True, exist_ok=True)
    frames = {"gi_hotspots": hot, "isolation_forest": d,
              "anomaly_candidates": candidates, "anomaly_summary": summary}
    paths = {name: table / f"yang_seoyeon_{name}_{stamp}.csv" for name in frames}
    paths.update(map=fig_dir / f"gi_hotspots_{stamp}.png",
                 log=log_dir / f"traffic_hotspots_anomalies_{stamp}.json")
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("출력 경로 중복")
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, split in zip(axes, ["train", "dev"]):
        layer = roads.join(hot.loc[hot["k"].eq(6) & hot["split"].eq(split)].set_index("road_id"))
        for status, color in [("not_significant", "#aaaaaa"), ("hot", "#d73027"), ("cold", "#4575b4")]:
            group = layer.loc[layer["hotspot_status"].eq(status)]
            if not group.empty:
                group.plot(ax=ax, color=color, label=status, linewidth=1.5)
        ax.set_title(split)
        ax.set_axis_off()
        ax.legend()
    fig.tight_layout()
    fig.savefig(paths["map"], dpi=180)
    plt.close(fig)
    for name, frame in frames.items():
        frame.to_csv(paths[name], index=False, encoding="utf-8-sig")
    report = {
        "status": "성공",
        "inputs": {"combined": str(source), "geometry": str(geo_source), "mapping": str(map_source)},
        "rows": len(d), "thresholds": thresholds,
        "summary": summary.to_dict("records"),
        "hotspot_counts": hot.groupby(["split", "k", "hotspot_status"]).size().rename("count").reset_index().to_dict("records"),
        "test_excluded": True,
        "limitations": "Gi*는 도로 중심점 대칭 kNN·9999회 순열·BH 보정의 탐색 분석이다. Isolation Forest는 Train에만 적합하고 Dev에 적용하며, 이상치가 사고나 인과를 뜻하지 않는다.",
        "outputs": {name: str(path) for name, path in paths.items()},
    }
    paths["log"].write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return report


def analyze_hotspots_anomalies(
    root: Path = ROOT,
    data_root: Path = DATA_ROOT,
    combined_path: Path | None = None,
) -> dict:
    """[서연] 노션 기준의 링크 Gi*와 맑은 시간 Isolation Forest를 실행한다.

    Gi*: 악천후 링크 통행시간/정답용 링크 평소값, 500m 이웃, 정규근사 p값의 BH 보정.
    IF: 맑은 시간 도로 통행시간/과거 28일 입력용 평소값, Train 적합 후 Dev 적용.
    Test 자료는 읽지 않는다.
    """
    import geopandas as gpd
    import matplotlib.pyplot as plt
    from scipy.sparse import csr_matrix
    from scipy.stats import norm
    from sklearn.ensemble import IsolationForest

    table = root / "outputs/tables/ysy"
    derived = derived_of(data_root)

    def latest(folder: Path, pattern: str) -> Path:
        paths = sorted(folder.glob(pattern))
        if not paths:
            raise FileNotFoundError(str(folder / pattern))
        return paths[-1]

    link_source = latest(derived / "topis_weather", "link_hourly_*_v02.parquet")
    geo_source = latest(derived / "road_lines", "road_lines_*_(성공).geojson")
    baseline_source = root / "data/shared/train_dev/link_baseline_train_dev.parquet"
    commute_source = _default_travel_path()
    prior_source = root / "data/shared/train_dev/prior_road_train_dev.parquet"
    for path in [baseline_source, commute_source, prior_source]:
        if not path.exists():
            raise FileNotFoundError(path)

    # [서연] 링크 단위 악천후 비율. baseline_link_tt_s는 정답/공간 취약도에만 사용한다.
    link_cols = ["link_id", "road_id", "road_name", "direction", "date", "hour", "season",
                 "split", "link_travel_time_seconds", "event_id", "impact"]
    links_hourly = pd.read_parquet(link_source, columns=link_cols)
    links_hourly = add_model_set(links_hourly, include_test=False)
    links_hourly = links_hourly.loc[
        links_hourly["model_set"].isin(["train", "dev"])
        & links_hourly["impact"].notna()
    ].copy()
    links_hourly["weekday"] = pd.to_datetime(links_hourly["date"], errors="raise").dt.day_of_week
    baseline = pd.read_parquet(baseline_source)
    baseline["link_id"] = baseline["link_id"].astype(str)
    links_hourly["link_id"] = links_hourly["link_id"].astype(str)
    base_keys = ["season", "split", "link_id", "road_id", "direction", "weekday", "hour"]
    links_hourly = links_hourly.merge(
        baseline[base_keys + ["baseline_link_tt_s"]], on=base_keys, how="left", validate="many_to_one"
    )
    valid_ratio = (
        links_hourly["link_travel_time_seconds"].notna()
        & links_hourly["baseline_link_tt_s"].gt(0)
    )
    links_hourly["link_tt_ratio"] = np.where(
        valid_ratio,
        links_hourly["link_travel_time_seconds"] / links_hourly["baseline_link_tt_s"],
        np.nan,
    )
    link_values = (links_hourly.groupby(["model_set", "link_id", "road_id", "road_name"], observed=True)
                   .agg(value=("link_tt_ratio", "median"),
                        valid_hours=("link_tt_ratio", "count"),
                        event_count=("event_id", "nunique"))
                   .reset_index())
    link_values = link_values.loc[link_values["value"].notna() & link_values["valid_hours"].ge(3)].copy()

    geometry = gpd.read_file(geo_source)[["link_id", "geometry"]]
    geometry["link_id"] = geometry["link_id"].astype(str)
    geometry = geometry.to_crs(5179).drop_duplicates("link_id")
    if link_values["link_id"].isin(geometry["link_id"]).mean() < .99:
        raise ValueError("Gi* 링크 geometry 연결률이 99% 미만입니다.")

    def bh_adjust(p_values: np.ndarray) -> np.ndarray:
        order = np.argsort(p_values)
        n = len(p_values)
        adjusted = np.empty(n)
        ranked = p_values[order] * n / np.arange(1, n + 1)
        adjusted[order] = np.minimum(1, np.minimum.accumulate(ranked[::-1])[::-1])
        return adjusted

    hotspot_frames = []
    for model_set, values_frame in link_values.groupby("model_set", observed=True):
        layer = geometry.merge(values_frame, on="link_id", how="inner", validate="one_to_one")
        layer = layer.sort_values("link_id").reset_index(drop=True)
        centers = layer.geometry.centroid
        xy = np.c_[centers.x, centers.y]
        # [서연] Train에서 정한 500m 고정 이웃. 자기 자신을 포함한다.
        from scipy.spatial import cKDTree
        tree = cKDTree(xy)
        neighbor_lists = tree.query_ball_point(xy, r=500.0)
        rows = np.repeat(np.arange(len(layer)), [len(v) for v in neighbor_lists])
        columns = np.concatenate(neighbor_lists)
        weights = csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(len(layer), len(layer)))
        x = layer["value"].to_numpy(float)
        n = len(x)
        sums = np.asarray(weights.sum(axis=1)).ravel()
        denominator = x.std(ddof=0) * np.sqrt((n * sums - sums * sums) / (n - 1))
        valid = denominator > 0
        z_score = np.full(n, np.nan)
        z_score[valid] = ((weights @ x) - x.mean() * sums)[valid] / denominator[valid]
        p_value = np.where(valid, 2 * norm.sf(np.abs(z_score)), 1.0)
        q_value = bh_adjust(p_value)
        out = pd.DataFrame(layer.drop(columns="geometry")).assign(
            gi_z=z_score, p_normal=p_value, q_bh=q_value,
            neighbor_count=sums.astype(int) - 1,
        )
        out["hotspot_status"] = np.select(
            [(q_value < .05) & (z_score > 0), (q_value < .05) & (z_score < 0)],
            ["hot", "cold"], default="not_significant",
        )
        hotspot_frames.append(out)
    hot = pd.concat(hotspot_frames, ignore_index=True)

    # [서연] 맑은 시간 이상 탐지. 미래 정보가 없는 prior_tt_s만 입력에 사용한다.
    commute_cols = ["date", "hour", "season", "split", "road_id", "road_name", "direction",
                    "travel_time_seconds", "event_id", "impact", "commute_period"]
    clear = pd.read_parquet(commute_source, columns=commute_cols)
    clear = add_model_set(clear, include_test=False)
    clear = clear.loc[
        clear["model_set"].isin(["train", "dev"])
        & clear["event_id"].isna() & clear["impact"].isna()
    ].copy()
    prior = pd.read_parquet(prior_source)
    prior_keys = ["season", "split", "date", "hour", "road_id", "direction"]
    clear = clear.merge(
        prior[prior_keys + ["prior_tt_s", "prior_n", "prior_source", "prior_replaced"]],
        on=prior_keys, how="left", validate="one_to_one",
    )
    clear["travel_time_ratio"] = np.where(
        clear["travel_time_seconds"].notna() & clear["prior_tt_s"].gt(0),
        clear["travel_time_seconds"] / clear["prior_tt_s"], np.nan,
    )
    feature = pd.concat([
        clear[["travel_time_ratio"]],
        pd.get_dummies(clear[["hour", "direction"]].astype(str), dtype=float),
    ], axis=1)
    complete = feature.notna().all(axis=1)
    train = complete & clear["model_set"].eq("train")
    if train.sum() < 30:
        raise ValueError("맑은 시간 Isolation Forest Train 자료가 30행 미만입니다.")
    model = IsolationForest(n_estimators=300, contamination="auto", random_state=42, n_jobs=-1)
    model.fit(feature.loc[train])
    clear["anomaly_score"] = np.nan
    clear.loc[complete, "anomaly_score"] = -model.score_samples(feature.loc[complete])
    threshold = float(clear.loc[train, "anomaly_score"].quantile(.95))
    clear["anomaly_5pct"] = complete & clear["anomaly_score"].ge(threshold)
    clear["anomaly_status"] = np.select(
        [~complete, clear["anomaly_5pct"]], ["missing", "사고·통제 의심"], default="normal"
    )
    candidates = clear.loc[clear["anomaly_5pct"]].sort_values("anomaly_score", ascending=False)
    summary = clear.groupby("model_set").agg(
        rows=("road_id", "size"), valid=("anomaly_score", "count"), anomalies=("anomaly_5pct", "sum"),
        dates=("date", "nunique"), roads=("road_id", "nunique"),
    ).reset_index()

    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%f") + "_(성공)_v02"
    fig_dir = root / "outputs/figures/ysy"
    log_dir = root / "logs/ysy/traffic_analysis"
    for folder in [table, fig_dir, log_dir]:
        folder.mkdir(parents=True, exist_ok=True)
    frames = {"gi_link_hotspots": hot, "isolation_forest_clear": clear,
              "anomaly_clear_candidates": candidates, "anomaly_clear_summary": summary}
    paths = {name: table / f"yang_seoyeon_{name}_{stamp}.csv" for name in frames}
    paths.update(map=fig_dir / f"gi_link_hotspots_{stamp}.png",
                 log=log_dir / f"traffic_hotspots_anomalies_{stamp}.json")
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("출력 경로 중복")

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, model_set in zip(axes, ["train", "dev"]):
        result = hot.loc[hot["model_set"].eq(model_set), ["link_id", "hotspot_status"]]
        layer = geometry.merge(result, on="link_id", how="inner")
        for status, color in [("not_significant", "#aaaaaa"), ("hot", "#d73027"), ("cold", "#4575b4")]:
            group = layer.loc[layer["hotspot_status"].eq(status)]
            if not group.empty:
                group.plot(ax=ax, color=color, label=status, linewidth=1.2)
        ax.set_title(model_set)
        ax.set_axis_off()
        ax.legend()
    fig.tight_layout()
    fig.savefig(paths["map"], dpi=180)
    plt.close(fig)
    for name, frame in frames.items():
        frame.to_csv(paths[name], index=False, encoding="utf-8-sig")
    report = {
        "status": "성공",
        "inputs": {"link_hourly": str(link_source), "link_baseline": str(baseline_source),
                   "commute": str(commute_source), "prior_road": str(prior_source),
                   "geometry": str(geo_source)},
        "gi_rule": "악천후 링크 통행시간/시즌 링크 평소값; 500m; Gi* 정규근사 p값; BH-FDR",
        "gi_rows": len(hot),
        "hotspot_counts": hot.groupby(["model_set", "hotspot_status"]).size().rename("count").reset_index().to_dict("records"),
        "isolation_rule": "맑은 시간 실제 통행시간/과거 28일 입력용 평소값; Train fit; Train 95백분위",
        "isolation_threshold": threshold,
        "summary": summary.to_dict("records"),
        "test_excluded": True,
        "limitations": "Gi*의 시즌 링크 평소값은 정답/공간 취약도에만 사용하고 예측 입력으로 사용하지 않음. 이상 후보는 사고·통제 의심 라벨이며 뉴스 확인 전 확정 사례가 아님.",
        "outputs": {name: str(path) for name, path in paths.items()},
    }
    paths["log"].write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return report


def run_notion_method_updates(root: Path = ROOT, data_root: Path = DATA_ROOT) -> dict:
    """[서연] 노션 확정 기준 보완 분석을 한 번에 실행한다. Test는 두 함수 모두 제외한다."""
    core = run(root, None)
    relationships = validate_relationships(root)
    spatial_anomaly = analyze_hotspots_anomalies(root, data_root)
    return {
        "status": "성공",
        "test_excluded": True,
        "core_with_elbow": core,
        "relationships": relationships,
        "spatial_anomaly": spatial_anomaly,
    }


def analyze_travel_time_curves(root: Path = ROOT) -> dict:
    """[서연] 도로·방향별 악천후 통행시간 비율 곡선을 K-means와 DTW로 군집한다.

    Train으로만 모델을 적합하고 Dev는 배정·안정성 확인에만 사용한다. Test는 읽지 않는다.
    전체 악천후, 눈, 비를 각각 계산하며 교통량 변화는 군집 해석용 보조 지표로만 붙인다.
    """
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import adjusted_rand_score
    import matplotlib.pyplot as plt

    hours = [8, 9, 18, 19, 20]
    commute_path = _default_travel_path()
    baseline_path = root / "data/shared/train_dev/baseline_train_dev.csv"
    if not commute_path.exists() or not baseline_path.exists():
        raise FileNotFoundError("v05 통행시간 또는 Train·Dev 도로 평소값이 없습니다.")

    columns = ["date", "hour", "season", "split", "road_id", "road_name", "direction",
               "travel_time_seconds", "commute_period", "impact", "event_id"]
    commute = pd.read_parquet(commute_path, columns=columns)
    commute = add_model_set(commute, include_test=False)
    commute = commute.loc[
        commute["model_set"].isin(["train", "dev"])
        & commute["impact"].notna() & commute["hour"].isin(hours)
    ].copy()
    commute["date"] = pd.to_datetime(commute["date"], errors="raise")
    commute["weekday"] = commute["date"].dt.day_of_week
    commute["weather_kind"] = np.where(
        commute["impact"].astype(str).str.contains("눈", na=False), "snow", "rain"
    )
    baseline = pd.read_csv(baseline_path, encoding="utf-8-sig")
    base_keys = ["season", "split", "road_id", "direction", "weekday", "hour"]
    commute = commute.merge(
        baseline[base_keys + ["baseline_travel_time_s", "baseline_n", "baseline_level"]],
        on=base_keys, how="left", validate="many_to_one",
    )
    commute["travel_time_ratio"] = np.where(
        commute["travel_time_seconds"].notna() & commute["baseline_travel_time_s"].gt(0),
        commute["travel_time_seconds"] / commute["baseline_travel_time_s"], np.nan,
    )
    # [서연] 같은 관측을 전체·눈/비 두 범위에 복제해 동일한 코드로 비교한다.
    scoped = pd.concat([
        commute.assign(weather_scope="all"),
        commute.assign(weather_scope=commute["weather_kind"]),
    ], ignore_index=True)
    profile_long = (scoped.groupby(
        ["weather_scope", "model_set", "road_id", "road_name", "direction", "hour"],
        observed=True, dropna=False,
    ).agg(ratio_median=("travel_time_ratio", "median"),
          valid_hours=("travel_time_ratio", "count"),
          event_count=("event_id", "nunique"),
          valid_dates=("date", lambda value: value[scoped.loc[value.index, "travel_time_ratio"].notna()].nunique()))
     .reset_index())

    assignments = []
    score_rows = []
    profile_rows = []
    auxiliary_rows = []
    scope_reports = {}

    def dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
        total = 0.0
        for lo, hi in [(0, 2), (2, 5)]:
            x, y = a[lo:hi], b[lo:hi]
            n = len(x)
            cost = np.full((n + 1, n + 1), np.inf)
            cost[0, 0] = 0.0
            for i in range(1, n + 1):
                for j in range(max(1, i - 1), min(n, i + 1) + 1):
                    cost[i, j] = (x[i - 1] - y[j - 1]) ** 2 + min(
                        cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1]
                    )
            total += cost[n, n]
        return float(np.sqrt(total))

    for scope in ["all", "snow", "rain"]:
        part = profile_long.loc[profile_long["weather_scope"].eq(scope)].copy()
        scope_observations = scoped.loc[scoped["weather_scope"].eq(scope)]
        observation_counts = {
            model_set: {
                "events": int(group["event_id"].nunique()),
                "dates": int(group["date"].nunique()),
                "hours": int(group["travel_time_ratio"].notna().sum()),
            }
            for model_set, group in scope_observations.groupby("model_set", observed=True)
        }
        wide = part.pivot_table(
            index=["model_set", "road_id", "road_name", "direction"],
            columns="hour", values="ratio_median", aggfunc="first",
        ).reindex(columns=hours)
        counts = part.pivot_table(
            index=["model_set", "road_id", "road_name", "direction"],
            columns="hour", values="valid_dates", aggfunc="first",
        ).reindex(columns=hours).fillna(0)
        eligible = wide.notna().all(axis=1) & counts.ge(3).all(axis=1)
        train_index = (wide.index.get_level_values("model_set") == "train") & eligible
        dev_index = (wide.index.get_level_values("model_set") == "dev") & eligible
        train = wide.loc[train_index].copy()
        dev = wide.loc[dev_index].copy()
        if len(train) < 6:
            scope_reports[scope] = {
                "status": "표본부족", "train_eligible": len(train), "dev_eligible": len(dev),
                "rule": "5개 시간대별 유효 사건일 3일 이상",
                "observations": observation_counts,
            }
            continue

        scaler = StandardScaler().fit(train)
        x_train = scaler.transform(train)
        x_dev = scaler.transform(dev) if len(dev) else np.empty((0, len(hours)))
        k_candidates = range(2, min(6, len(train) - 1) + 1)
        models = {}

        def stability(train_labels: np.ndarray, dev_labels: np.ndarray) -> tuple[int, int, float | None]:
            train_map = pd.DataFrame({
                "road_direction": [(value[1], value[3]) for value in train.index],
                "cluster_train": train_labels,
            })
            dev_map = pd.DataFrame({
                "road_direction": [(value[1], value[3]) for value in dev.index],
                "cluster_dev": dev_labels,
            })
            agreement = train_map.merge(dev_map, on="road_direction", how="inner", validate="one_to_one")
            same = agreement["cluster_train"].eq(agreement["cluster_dev"])
            return len(agreement), int(same.sum()), float(same.mean()) if len(same) else None

        for k in k_candidates:
            candidate = KMeans(n_clusters=k, random_state=42, n_init=50).fit(x_train)
            counts_k = pd.Series(candidate.labels_).value_counts()
            candidate_dev = candidate.predict(x_dev) if len(dev) else np.array([], dtype=int)
            comparable_k, same_k, agreement_k = stability(candidate.labels_, candidate_dev)
            score_rows.append({
                "weather_scope": scope, "method": "kmeans", "k": k,
                "silhouette": float(silhouette_score(x_train, candidate.labels_)),
                "inertia": float(candidate.inertia_), "min_cluster_size": int(counts_k.min()),
                "dev_comparable": comparable_k, "dev_same_cluster": same_k,
                "dev_agreement_rate": agreement_k,
            })
            models[k] = candidate
        k = 3 if 3 in models else min(models)
        kmeans = models[k]
        km_train = kmeans.labels_
        km_dev = kmeans.predict(x_dev) if len(dev) else np.array([], dtype=int)

        distance_train = np.array([[dtw_distance(a, b) for b in x_train] for a in x_train])
        dtw_candidates = []
        for dtw_k in k_candidates:
            try:
                dtw_model = AgglomerativeClustering(
                    n_clusters=dtw_k, metric="precomputed", linkage="average"
                )
            except TypeError:
                dtw_model = AgglomerativeClustering(
                    n_clusters=dtw_k, affinity="precomputed", linkage="average"
                )
            candidate_train = dtw_model.fit_predict(distance_train)
            counts_dtw = pd.Series(candidate_train).value_counts()
            medoids_candidate = []
            for cluster in range(dtw_k):
                indices = np.flatnonzero(candidate_train == cluster)
                medoids_candidate.append(int(indices[
                    np.argmin(distance_train[np.ix_(indices, indices)].sum(axis=1))
                ]))
            candidate_distance_dev = np.array([
                [dtw_distance(value, x_train[medoid]) for medoid in medoids_candidate]
                for value in x_dev
            ])
            candidate_dev = candidate_distance_dev.argmin(axis=1) if len(dev) else np.array([], dtype=int)
            comparable_dtw, same_dtw, agreement_dtw = stability(candidate_train, candidate_dev)
            candidate_score = float(silhouette_score(
                distance_train, candidate_train, metric="precomputed"
            ))
            score_rows.append({
                "weather_scope": scope, "method": "dtw", "k": dtw_k,
                "silhouette": candidate_score, "inertia": np.nan,
                "min_cluster_size": int(counts_dtw.min()),
                "dev_comparable": comparable_dtw, "dev_same_cluster": same_dtw,
                "dev_agreement_rate": agreement_dtw,
            })
            dtw_candidates.append({
                "k": dtw_k, "score": candidate_score, "min_size": int(counts_dtw.min()),
                "train": candidate_train, "dev": candidate_dev,
                "medoids": medoids_candidate, "agreement": agreement_dtw,
            })
        eligible_dtw = [candidate for candidate in dtw_candidates if candidate["min_size"] >= 5]
        if eligible_dtw:
            selected_dtw = max(eligible_dtw, key=lambda value: (value["score"], -value["k"]))
            dtw_status = "보조 분석 사용"
            dtw_k = selected_dtw["k"]
            dtw_train = selected_dtw["train"].astype(float)
            dtw_dev = selected_dtw["dev"].astype(float)
        else:
            # [서연] 작은 군집을 억지로 채택하지 않고 K-means 주 분석만 보존한다.
            dtw_status = "소군집으로 제외"
            dtw_k = None
            dtw_train = np.full(len(train), np.nan)
            dtw_dev = np.full(len(dev), np.nan)

        def add_assignment(index: pd.MultiIndex, km: np.ndarray, dtw: np.ndarray) -> None:
            for values, km_label, dtw_label in zip(index, km, dtw):
                model_set, road_id, road_name, direction = values
                assignments.append({
                    "weather_scope": scope, "model_set": model_set, "road_id": road_id,
                    "road_name": road_name, "direction": direction,
                    "kmeans_cluster": int(km_label),
                    "dtw_cluster": int(dtw_label) if pd.notna(dtw_label) else np.nan,
                })
        add_assignment(train.index, km_train, dtw_train)
        add_assignment(dev.index, km_dev, dtw_dev)

        comparable, same_count, agreement_rate = stability(km_train, km_dev)
        if dtw_k is not None:
            dtw_comparable, dtw_same, dtw_agreement = stability(dtw_train, dtw_dev)
            dtw_cluster_sizes = pd.Series(dtw_train).value_counts().sort_index().to_dict()
            kmeans_dtw_ari = float(adjusted_rand_score(km_train, dtw_train))
        else:
            dtw_comparable, dtw_same, dtw_agreement = 0, 0, None
            dtw_cluster_sizes = {}
            kmeans_dtw_ari = None
        cluster_sizes = pd.Series(km_train).value_counts().sort_index().to_dict()
        interpretation_status = "주 분석 사용" if agreement_rate is not None and agreement_rate >= .60 else "불안정_해석보류"
        scope_reports[scope] = {
            "status": "성공", "interpretation_status": interpretation_status,
            "selected_k": k, "dtw_status": dtw_status, "dtw_selected_k": dtw_k,
            "train_eligible": len(train), "dev_eligible": len(dev),
            "comparable": comparable, "same_cluster": same_count,
            "agreement_rate": agreement_rate,
            "train_cluster_sizes": {str(key): int(value) for key, value in cluster_sizes.items()},
            "dtw_comparable": dtw_comparable, "dtw_same_cluster": dtw_same,
            "dtw_agreement_rate": dtw_agreement,
            "dtw_train_cluster_sizes": {str(key): int(value) for key, value in dtw_cluster_sizes.items()},
            "kmeans_dtw_ari_train": kmeans_dtw_ari,
            "selection_rule": "k=3 기본; k=2~6 실루엣·inertia·최소 군집 크기를 함께 보고",
            "dtw_selection_rule": "k=2~6 중 최소 군집 5개 이상인 후보에서 실루엣 최대",
            "observations": observation_counts,
        }
        for index, row in wide.loc[train_index | dev_index].iterrows():
            for hour, ratio in row.items():
                profile_rows.append({
                    "weather_scope": scope, "model_set": index[0], "road_id": index[1],
                    "road_name": index[2], "direction": index[3], "hour": hour,
                    "travel_time_ratio_median": ratio,
                })

    assignment_frame = pd.DataFrame(assignments)
    scores = pd.DataFrame(score_rows)
    profiles = pd.DataFrame(profile_rows)

    # [서연] 기존 52개 도로 교통량은 주 군집의 원인 해석을 돕는 보조 지표로만 사용한다.
    combined_files = sorted((root / "outputs/tables/ysy").glob(
        "yang_seoyeon_traffic_travel_road_hour_*_(성공)_v*.csv"
    ))
    if combined_files and not assignment_frame.empty:
        traffic = pd.read_csv(combined_files[-1], encoding="utf-8-sig", dtype={"road_id": "string"})
        traffic["model_set"] = traffic["split"].replace({"train": "train", "dev": "dev"})
        traffic_summary = (traffic.groupby(["model_set", "road_id"], observed=True)
                           .agg(traffic_change_pct_median=("volume_change_pct_median", "median"),
                                traffic_valid_hours=("volume_change_pct_median", "count"))
                           .reset_index())
        auxiliary = assignment_frame.merge(
            traffic_summary, on=["model_set", "road_id"], how="left", validate="many_to_one"
        )
        auxiliary_rows = auxiliary.to_dict("records")
    auxiliary = pd.DataFrame(auxiliary_rows)

    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%f") + "_(성공)_v01"
    table_dir = root / "outputs/tables/ysy"
    figure_dir = root / "outputs/figures/ysy"
    log_dir = root / "logs/ysy/traffic_analysis"
    for folder in [table_dir, figure_dir, log_dir]:
        folder.mkdir(parents=True, exist_ok=True)
    frames = {
        "travel_curve_profiles": profiles,
        "travel_curve_clusters": assignment_frame,
        "travel_curve_scores": scores,
        "travel_curve_traffic_auxiliary": auxiliary,
    }
    paths = {name: table_dir / f"yang_seoyeon_{name}_{stamp}.csv" for name in frames}
    paths.update(plot=figure_dir / f"travel_curve_clusters_{stamp}.png",
                 log=log_dir / f"traffic_travel_curve_clustering_{stamp}.json")
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("통행시간 곡선 군집 출력 경로 중복")

    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    successful_scopes = [scope for scope, value in scope_reports.items() if value["status"] == "성공"]
    fig, axes = plt.subplots(max(1, len(successful_scopes)), 2, figsize=(12, 4 * max(1, len(successful_scopes))), squeeze=False)
    for row_index, scope in enumerate(successful_scopes):
        scope_assign = assignment_frame.loc[
            assignment_frame["weather_scope"].eq(scope) & assignment_frame["model_set"].eq("train")
        ]
        scope_profile = profiles.loc[
            profiles["weather_scope"].eq(scope) & profiles["model_set"].eq("train")
        ].merge(scope_assign[["road_id", "direction", "kmeans_cluster", "dtw_cluster"]],
                on=["road_id", "direction"], validate="many_to_one")
        for column, ax in [("kmeans_cluster", axes[row_index, 0]), ("dtw_cluster", axes[row_index, 1])]:
            means = scope_profile.groupby([column, "hour"])["travel_time_ratio_median"].median().reset_index()
            for cluster, group in means.groupby(column):
                ax.plot(group["hour"], group["travel_time_ratio_median"], marker="o", label=f"군집 {int(cluster)}")
            ax.axhline(1, color="gray", linewidth=.8)
            ax.set(title=f"{scope} · {column}", xlabel="시간", ylabel="통행시간 / 평소값", xticks=hours)
            if means.empty:
                ax.text(.5, .5, "최소 군집 크기 미달로 제외", ha="center", va="center", transform=ax.transAxes)
            else:
                ax.legend()
    fig.tight_layout()
    fig.savefig(paths["plot"], dpi=180)
    plt.close(fig)
    for name, frame in frames.items():
        frame.to_csv(paths[name], index=False, encoding="utf-8-sig")
    report = {
        "status": "성공", "test_excluded": True,
        "inputs": {"commute": str(commute_path), "baseline": str(baseline_path),
                   "traffic_auxiliary": str(combined_files[-1]) if combined_files else None},
        "unit": "road_id × direction", "hours": hours,
        "ratio_rule": "악천후 통행시간 / 같은 시즌·도로·방향·요일·시간 맑은 평소 통행시간",
        "scope_reports": scope_reports,
        "limitations": "시즌 평소값은 군집용 정답 기준이며 예측 입력으로 사용하지 않음. 눈·비는 표본 부족 시 군집을 확정하지 않음. 교통량은 52개 도로 보조 해석만 수행.",
        "outputs": {name: str(path) for name, path in paths.items()},
    }
    paths["log"].write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return report


def select_representative_cases(root: Path = ROOT) -> dict:
    """[서연] 최신 이상치·뉴스 결과를 도로×날짜로 묶어 수동 검토용 대표 사례를 고른다."""
    table = root / "outputs/tables/ysy"
    log_dir = root / "logs/ysy/traffic_analysis"

    def latest(pattern: str) -> Path:
        paths = sorted(table.glob(pattern))
        if not paths:
            raise FileNotFoundError(str(table / pattern))
        return paths[-1]

    anomaly_path = latest("yang_seoyeon_anomaly_candidates_*_(성공)_v*.csv")
    news_path = latest("yang_seoyeon_news_case_audit_*_(성공)_v*.csv")
    control_path = latest("yang_seoyeon_road_control_candidates_*_(성공)_v*.csv")
    anomaly = pd.read_csv(anomaly_path, encoding="utf-8-sig", dtype={"road_id": "string"})
    news = pd.read_csv(news_path, encoding="utf-8-sig", dtype={"road_id": "string"})
    control = pd.read_csv(control_path, encoding="utf-8-sig", dtype={"road_id": "string"})
    anomaly = anomaly.rename(columns={"severe_date": "event_date"})
    keys = ["split", "event_date", "road_id"]
    for frame in [anomaly, news, control]:
        frame["event_date"] = pd.to_datetime(frame["event_date"], errors="raise").dt.strftime("%Y-%m-%d")
    if set(anomaly["split"]) - {"train", "dev"}:
        raise ValueError("대표 사례 입력에 Test 또는 알 수 없는 split이 있습니다.")
    if anomaly.duplicated(keys + ["hour"]).any():
        raise ValueError("이상치 입력 키 중복")

    # 같은 도로·날짜에서 이상 점수가 가장 높은 시간대를 대표로 사용한다.
    road_days = anomaly.sort_values("anomaly_score", ascending=False).drop_duplicates(keys).copy()
    eligible_news = news.loc[news["analysis_candidate"].fillna(False)].copy()
    news_summary = eligible_news.groupby(keys, dropna=False).agg(
        news_articles=("article_id", "nunique"),
        representative_title=("title", "first"),
        representative_url=("url", "first"),
    ).reset_index()
    control_summary = control.loc[control["control_keyword"].fillna(False)].groupby(keys, dropna=False).agg(
        control_keyword_articles=("article_id", "nunique"),
    ).reset_index()
    candidates = road_days.merge(news_summary, on=keys, how="left", validate="one_to_one")
    candidates = candidates.merge(control_summary, on=keys, how="left", validate="one_to_one")
    candidates[["news_articles", "control_keyword_articles"]] = candidates[
        ["news_articles", "control_keyword_articles"]
    ].fillna(0).astype(int)

    volume = candidates["volume_change_pct_median"]
    travel = candidates["travel_time_change_pct_median"]
    candidates["case_type"] = np.select(
        [
            travel.ge(20) & volume.le(-10),
            travel.ge(20),
            travel.le(-20) & volume.le(-10),
            volume.le(-20),
        ],
        ["통행시간 급증·교통량 감소", "통행시간 급증", "통행시간 감소·교통량 감소", "교통량 급감"],
        default="복합 이상",
    )
    candidates["evidence_level"] = np.select(
        [
            candidates["news_articles"].gt(0) & candidates["control_keyword_articles"].gt(0),
            candidates["news_articles"].gt(0),
        ],
        ["뉴스·통제표현 후보 있음", "뉴스 제목 후보 있음"],
        default="수치 이상만 확인",
    )
    anomaly_rank = candidates["anomaly_score"].rank(pct=True)
    candidates["selection_score"] = (
        anomaly_rank
        + candidates["news_articles"].gt(0).astype(float) * 0.25
        + candidates["control_keyword_articles"].gt(0).astype(float) * 0.15
        + candidates["anomaly_1pct"].fillna(False).astype(float) * 0.10
    )
    candidates["manual_review_status"] = "기사 본문·사건일·실제 통제·인과관계 미확인"
    candidates = candidates.sort_values(
        ["selection_score", "anomaly_score"], ascending=False
    ).reset_index(drop=True)
    candidates.insert(0, "candidate_rank", np.arange(1, len(candidates) + 1))

    # 뉴스 근거가 있는 사례를 우선하되, 나머지는 다른 도로·유형으로 채운다.
    selected_indices: list[int] = []
    used_roads: set[str] = set()
    used_types: set[str] = set()
    for index, row in candidates.loc[candidates["news_articles"].gt(0)].iterrows():
        if row["road_id"] not in used_roads and len(selected_indices) < 3:
            selected_indices.append(index)
            used_roads.add(row["road_id"])
            used_types.add(row["case_type"])
    for require_new_type in [True, False]:
        for index, row in candidates.iterrows():
            if len(selected_indices) >= 5:
                break
            if index in selected_indices or row["road_id"] in used_roads:
                continue
            if require_new_type and row["case_type"] in used_types:
                continue
            selected_indices.append(index)
            used_roads.add(row["road_id"])
            used_types.add(row["case_type"])
    representatives = candidates.loc[selected_indices].copy().reset_index(drop=True)
    representatives.insert(0, "representative_order", np.arange(1, len(representatives) + 1))
    representatives["selection_reason"] = np.where(
        representatives["news_articles"].gt(0),
        "이상 교통 수치와 같은 도로·날짜의 뉴스 제목 후보가 함께 존재",
        "이상 점수가 높고 기존 선정 사례와 도로 또는 변화 유형이 다름",
    )

    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%f") + "_(성공)_v01"
    table.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "candidates": table / f"yang_seoyeon_representative_case_candidates_{stamp}.csv",
        "representatives": table / f"yang_seoyeon_representative_cases_{stamp}.csv",
        "log": log_dir / f"traffic_representative_cases_{stamp}.json",
    }
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("대표 사례 출력 경로 중복")
    candidates.to_csv(paths["candidates"], index=False, encoding="utf-8-sig")
    representatives.to_csv(paths["representatives"], index=False, encoding="utf-8-sig")
    report = {
        "status": "성공",
        "inputs": {"anomaly": str(anomaly_path), "news": str(news_path), "control": str(control_path)},
        "candidate_road_days": len(candidates),
        "news_matched_road_days": int(candidates["news_articles"].gt(0).sum()),
        "control_keyword_road_days": int(candidates["control_keyword_articles"].gt(0).sum()),
        "representative_cases": len(representatives),
        "representative_keys": representatives[keys + ["hour", "case_type", "evidence_level"]].to_dict("records"),
        "test_excluded": True,
        "limitations": "수치와 뉴스 제목을 도로·날짜 기준으로 연결한 수동 검토 후보이다. 기사 본문, 실제 사건 시각, 통제 여부 및 인과관계는 확정하지 않는다.",
        "outputs": {name: str(path) for name, path in paths.items()},
    }
    paths["log"].write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def analyze_cluster_sensitivity(root: Path = ROOT, min_cluster_size: int = 5) -> dict:
    """[서연] 관측률과 최소 군집 크기에 따른 K-means 안정성을 비교한다.

    기존 본 분석을 교체하지 않고 실패 원인 설명용 민감도 표만 생성한다.
    """
    table = root / "outputs/tables/ysy"
    log_dir = root / "logs/ysy/traffic_analysis"
    sources = sorted(table.glob("yang_seoyeon_road_traffic_change_*_(성공)_v*.csv"))
    if not sources:
        raise FileNotFoundError("도로·시간 교통량 변화표가 없습니다.")
    source = sources[-1]
    roads = pd.read_csv(source, encoding="utf-8-sig", dtype={"road_id": "string"})
    required = {"model_set", "road_id", "spot_direction_pairs", "valid_pairs", "volume_change_pct_median"}
    missing = required - set(roads.columns)
    if missing:
        raise ValueError(f"군집 민감도 입력 열 누락: {sorted(missing)}")
    if set(roads["model_set"]) - {"train", "dev"}:
        raise ValueError("군집 민감도 입력에 Test가 포함되어 있습니다.")
    roads["coverage"] = roads["valid_pairs"] / roads["spot_direction_pairs"].replace(0, np.nan)
    feature_columns = ["median_change_pct", "change_iqr", "decrease_share",
                       "morning_median", "evening_median"]
    rows: list[dict] = []
    selected_rows: list[dict] = []

    for threshold, label in [(0.0, "전체"), (0.5, "관측률_50%이상"), (1.0, "관측률_100%")]:
        filtered = roads.copy()
        if threshold > 0:
            filtered.loc[filtered["coverage"].lt(threshold), "volume_change_pct_median"] = np.nan
        train = make_features(filtered, "train").dropna(subset=feature_columns).copy()
        dev = make_features(filtered, "dev").dropna(subset=feature_columns).copy()
        if len(train) < 7:
            raise ValueError(f"{label}: Train 완전 도로가 너무 적습니다.")
        scaler = StandardScaler()
        x_train = scaler.fit_transform(train[feature_columns])
        x_dev = scaler.transform(dev[feature_columns]) if not dev.empty else np.empty((0, len(feature_columns)))
        scenario_rows: list[dict] = []
        upper = min(6, len(train) - 1)
        for k in range(2, upper + 1):
            model = KMeans(n_clusters=k, random_state=42, n_init=20)
            train_labels = model.fit_predict(x_train)
            dev_labels = model.predict(x_dev) if len(dev) else np.array([], dtype=int)
            train_counts = pd.Series(train_labels).value_counts()
            dev_counts = pd.Series(dev_labels).value_counts() if len(dev_labels) else pd.Series(dtype=int)
            train_map = pd.DataFrame({"road_id": train["road_id"], "train_cluster": train_labels})
            dev_map = pd.DataFrame({"road_id": dev["road_id"], "dev_cluster": dev_labels})
            agreement = train_map.merge(dev_map, on="road_id", how="inner", validate="one_to_one")
            same = agreement["train_cluster"].eq(agreement["dev_cluster"])
            result = {
                "coverage_rule": label,
                "coverage_threshold": threshold,
                "k": k,
                "silhouette": float(silhouette_score(x_train, train_labels)),
                "train_roads": len(train),
                "dev_roads": len(dev),
                "train_min_cluster_size": int(train_counts.min()),
                "dev_min_cluster_size": int(dev_counts.min()) if not dev_counts.empty else 0,
                "min_size_eligible": bool(train_counts.min() >= min_cluster_size),
                "comparable_roads": len(agreement),
                "same_cluster_roads": int(same.sum()),
                "agreement_rate": float(same.mean()) if len(agreement) else np.nan,
                "excluded_road_hours": int(
                    filtered["volume_change_pct_median"].isna().sum()
                    - roads["volume_change_pct_median"].isna().sum()
                ),
            }
            rows.append(result)
            scenario_rows.append(result)
        eligible = [item for item in scenario_rows if item["min_size_eligible"]]
        if not eligible:
            raise ValueError(f"{label}: 최소 군집 크기 {min_cluster_size}를 만족하는 k가 없습니다.")
        selected_rows.append(max(eligible, key=lambda item: item["silhouette"]))

    detail = pd.DataFrame(rows)
    selected = pd.DataFrame(selected_rows)
    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%f") + "_(성공)_v01"
    table.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "candidates": table / f"yang_seoyeon_cluster_sensitivity_candidates_{stamp}.csv",
        "selected": table / f"yang_seoyeon_cluster_sensitivity_selected_{stamp}.csv",
        "log": log_dir / f"traffic_cluster_sensitivity_{stamp}.json",
    }
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("군집 민감도 출력 경로 중복")
    detail.to_csv(paths["candidates"], index=False, encoding="utf-8-sig")
    selected.to_csv(paths["selected"], index=False, encoding="utf-8-sig")
    report = {
        "status": "성공",
        "input": str(source),
        "min_cluster_size": min_cluster_size,
        "selected": selected.to_dict("records"),
        "test_excluded": True,
        "interpretation": "관측률과 최소 군집 크기를 바꿔도 낮은 일치율이 지속되는지 확인하는 실패 원인 민감도 분석",
        "outputs": {name: str(path) for name, path in paths.items()},
    }
    paths["log"].write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="[서연] 교통량 변화·도로 집계·K-means")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--visualize-only", action="store_true", help="최신 성공 분석 결과의 표·그래프·지도만 생성")
    parser.add_argument("--combine-travel-time", action="store_true", help="최신 교통량과 v05 비교일 기준 통행시간 결합")
    parser.add_argument("--validate-relationships", action="store_true", help="결합 결과의 극단값 민감도와 하위집단별 안정성 검증")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--travel-path", type=Path,
                        default=_default_travel_path())
    parser.add_argument("--combine-news", action="store_true")
    parser.add_argument("--extract-road-control", action="store_true")
    parser.add_argument("--news-dir", type=Path)
    parser.add_argument("--combined-path", type=Path)
    parser.add_argument("--summary-path", type=Path)
    parser.add_argument("--analyze-dtw", action="store_true")
    parser.add_argument("--visualize-dtw-map", action="store_true")
    parser.add_argument("--hotspots-anomalies", action="store_true")
    parser.add_argument("--representative-cases", action="store_true")
    parser.add_argument("--cluster-sensitivity", action="store_true")
    parser.add_argument("--notion-method-updates", action="store_true",
                        help="노션 기준 CI·연도·수위 관계, 링크 Gi*, 맑은 시간 이상 탐지를 한 번에 실행")
    parser.add_argument("--travel-time-clustering", action="store_true",
                        help="도로·방향 통행시간 비율 곡선의 k=3 K-means·DTW와 눈·비 비교")
    parser.add_argument("--weather-mode-prototype", action="store_true",
                        help="최종 Test 예측값을 연결한 Folium 악천후 교통 대응 지도 생성")
    parser.add_argument("--prototype-date", help="발표용 Test 사례일 YYYY-MM-DD (기본 2026-01-23)")
    parser.add_argument("--prototype-hour", type=int, help="3시간 뒤 목표 시각 (기본 20시)")
    args = parser.parse_args()
    selected_modes = sum([args.weather_mode_prototype, args.travel_time_clustering, args.notion_method_updates, args.cluster_sensitivity, args.representative_cases, args.hotspots_anomalies, args.extract_road_control, args.visualize_only,
                          args.combine_travel_time, args.validate_relationships, args.combine_news,
                          args.analyze_dtw, args.visualize_dtw_map])
    if selected_modes > 1:
        parser.error("실행 모드 옵션은 한 번에 하나만 사용할 수 있습니다.")
    if args.weather_mode_prototype:
        result = build_weather_mode_prototype(
            args.root,
            args.data_root,
            event_date=args.prototype_date,
            target_hour=args.prototype_hour,
        )
    elif args.travel_time_clustering:
        result = analyze_travel_time_curves(args.root)
    elif args.notion_method_updates:
        result = run_notion_method_updates(args.root, args.data_root)
    elif args.cluster_sensitivity:
        result = analyze_cluster_sensitivity(args.root)
    elif args.representative_cases:
        result = select_representative_cases(args.root)
    elif args.hotspots_anomalies:
        result = analyze_hotspots_anomalies(args.root, args.data_root, args.combined_path)
    elif args.visualize_dtw_map:
        result = visualize_dtw_map(args.root, args.data_root)
    elif args.analyze_dtw:
        result = analyze_dtw(args.root, args.combined_path)
    elif args.extract_road_control:
        result = extract_road_control(args.root, args.data_root, args.news_dir)
    elif args.combine_news:
        result = combine_news(args.root, args.data_root, args.news_dir, args.combined_path, args.summary_path)
    elif args.visualize_only:
        result = visualize_latest(args.root, args.data_root)
    elif args.combine_travel_time:
        result = combine_travel_time(args.root, args.travel_path)
    elif args.validate_relationships:
        result = validate_relationships(args.root)
    else:
        result = run(args.root, args.input)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
