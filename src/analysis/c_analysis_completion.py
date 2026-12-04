"""[서연] C파트 보완 분석: 날씨 조건 연관성·취약 간선도로 열선 비교.

Test/Holdout은 읽지 않는다. 회귀 결과는 탐색적 연관성이며 인과효과로 해석하지 않는다.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def _latest_combined(root: Path) -> Path:
    files = sorted((root / "outputs/tables/ysy").glob(
        "yang_seoyeon_traffic_travel_road_hour_*_(성공)_v*.csv"
    ))
    if not files:
        raise FileNotFoundError("교통량·통행시간 결합 결과가 없습니다.")
    return files[-1]


def _hc3_fit(frame: pd.DataFrame, *, scope: str, dataset: str) -> pd.DataFrame:
    """도로 고정효과를 포함한 OLS와 HC3 95% 신뢰구간을 계산한다."""
    y_col = "travel_time_change_pct_median"
    x_col = "volume_change_pct_median"
    columns = [y_col, x_col, "intensity", "commute_period", "split", "road_id"]
    data = frame[columns].dropna().copy()
    if len(data) < 100:
        raise ValueError(f"{scope}/{dataset}: 회귀 유효 행이 100개 미만입니다.")

    weather_reference = "호우"
    if weather_reference not in set(data["intensity"].astype(str)):
        raise ValueError("날씨 강도 기준범주 '호우'가 없습니다.")

    design = pd.DataFrame({
        "intercept": 1.0,
        "traffic_volume_change_pct": pd.to_numeric(data[x_col], errors="raise"),
    }, index=data.index)
    weather = pd.get_dummies(data["intensity"].astype(str), prefix="weather", dtype=float)
    weather = weather.drop(columns=[f"weather_{weather_reference}"], errors="raise")
    commute = pd.get_dummies(data["commute_period"].astype(str), prefix="commute", dtype=float)
    commute = commute.drop(columns=["commute_morning"], errors="ignore")
    road = pd.get_dummies(data["road_id"].astype(str), prefix="road", dtype=float)
    road = road.drop(columns=[sorted(road.columns)[0]])
    parts = [design, weather, commute, road]
    if data["split"].nunique() > 1:
        split = pd.get_dummies(data["split"].astype(str), prefix="split", dtype=float)
        split = split.drop(columns=["split_train"], errors="ignore")
        parts.append(split)
    x_frame = pd.concat(parts, axis=1).astype(float)
    x = x_frame.to_numpy()
    y = pd.to_numeric(data[y_col], errors="raise").to_numpy(float)

    xtx_inv = np.linalg.pinv(x.T @ x)
    beta = xtx_inv @ x.T @ y
    residual = y - x @ beta
    leverage = np.sum((x @ xtx_inv) * x, axis=1)
    leverage = np.clip(leverage, 0, 1 - 1e-10)
    omega = np.square(residual / (1 - leverage))
    meat = x.T @ (x * omega[:, None])
    covariance = xtx_inv @ meat @ xtx_inv
    standard_error = np.sqrt(np.maximum(np.diag(covariance), 0))
    ci_low = beta - 1.959963984540054 * standard_error
    ci_high = beta + 1.959963984540054 * standard_error
    total_ss = np.square(y - y.mean()).sum()
    r_squared = 1 - np.square(residual).sum() / total_ss if total_ss > 0 else np.nan

    rows = []
    for index, term in enumerate(x_frame.columns):
        if term == "traffic_volume_change_pct":
            term_type = "traffic_control"
            label = "교통량 변화율 1%p"
            reference = ""
        elif term.startswith("weather_"):
            term_type = "weather_intensity"
            label = term.removeprefix("weather_")
            reference = weather_reference
        elif term.startswith("commute_"):
            term_type = "time_control"
            label = term.removeprefix("commute_")
            reference = "morning"
        elif term.startswith("split_"):
            term_type = "split_control"
            label = term.removeprefix("split_")
            reference = "train"
        else:
            continue
        rows.append({
            "scope": scope,
            "dataset": dataset,
            "term_type": term_type,
            "term": label,
            "reference": reference,
            "coefficient_pct_point": beta[index],
            "hc3_se": standard_error[index],
            "ci95_low": ci_low[index],
            "ci95_high": ci_high[index],
            "ci_excludes_zero": bool(ci_low[index] > 0 or ci_high[index] < 0),
            "valid_rows": len(data),
            "roads": data["road_id"].nunique(),
            "r_squared": r_squared,
        })
    return pd.DataFrame(rows)


def analyze_weather_adjusted_relationships(root: Path = ROOT) -> dict:
    """교통량·도로·시간을 통제한 날씨 강도별 지연 변화와 HC3 CI를 저장한다."""
    source = _latest_combined(root)
    data = pd.read_csv(source, encoding="utf-8-sig", dtype={"road_id": "string"})
    required = {
        "split", "road_id", "intensity", "commute_period",
        "volume_change_pct_median", "travel_time_change_pct_median",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"날씨 연관성 필수 열 누락: {sorted(missing)}")
    if set(data["split"].dropna().astype(str)) - {"train", "eval", "dev"}:
        raise ValueError("Train·Dev 이외 자료가 포함됐습니다.")
    data["split"] = data["split"].replace({"eval": "dev"})

    complete = data[["volume_change_pct_median", "travel_time_change_pct_median"]].notna().all(axis=1)
    x = data.loc[complete, "volume_change_pct_median"]
    y = data.loc[complete, "travel_time_change_pct_median"]
    trimmed = complete & x.between(x.quantile(.01), x.quantile(.99)) & y.between(y.quantile(.01), y.quantile(.99))
    datasets = {"full": data.loc[complete], "trimmed_1_99pct": data.loc[trimmed]}

    results = []
    for dataset_name, frame in datasets.items():
        results.append(_hc3_fit(frame, scope="pooled", dataset=dataset_name))
        for split in ["train", "dev"]:
            results.append(_hc3_fit(
                frame.loc[frame["split"].eq(split)], scope=split, dataset=dataset_name,
            ))
    coefficients = pd.concat(results, ignore_index=True)

    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%f")
    suffix = f"{stamp}_(성공)_v01"
    table_dir = root / "outputs/tables/ysy"
    log_dir = root / "logs/ysy/traffic_analysis"
    table_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    output = table_dir / f"ysy_weather_adjusted_relationships_{suffix}.csv"
    log = log_dir / f"weather_adjusted_relationships_{suffix}.json"
    coefficients.to_csv(output, index=False, encoding="utf-8-sig")
    report = {
        "status": "성공",
        "source": str(source),
        "test_excluded": True,
        "model": "통행시간 변화율 ~ 교통량 변화율 + 날씨 강도 + 출퇴근 + split + 도로 고정효과",
        "uncertainty": "HC3 robust 95% confidence interval",
        "reference": {"weather_intensity": "호우", "commute_period": "morning", "split": "train"},
        "rows": len(coefficients),
        "limitations": "관측자료의 조건부 연관성이며 날씨의 인과효과로 해석하지 않음",
        "outputs": {"coefficients": str(output), "log": str(log)},
    }
    log.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def installation_road_token(value: object) -> str:
    """설치위치 맨 앞의 본선 도로명만 추출한다. 예: 종암로23길은 종암로와 다르다."""
    text = "" if pd.isna(value) else str(value).strip()
    return re.split(r"[\s(]", text, maxsplit=1)[0]


def analyze_vulnerable_road_heating(root: Path = ROOT) -> dict:
    """눈 반복 취약 주간선도로와 정확히 같은 본선의 열선 설치 여부를 집계한다."""
    vulnerable_path = root / "data/shared/train_dev/vulnerable_roads_train_dev.csv"
    heating_path = root / "data/derived/seoul_road_heating/자치구별 도로열선 설치현황_20261001.csv"
    for path in [vulnerable_path, heating_path]:
        if not path.exists():
            raise FileNotFoundError(path)
    vulnerable = pd.read_csv(vulnerable_path, encoding="utf-8-sig", dtype={"road_id": "string"})
    heating = pd.read_csv(heating_path, encoding="utf-8-sig")
    required_v = {"type", "road_id", "road_name", "function_type", "direction", "is_vulnerable"}
    required_h = {"관리기관", "설치위치 (시점 ~ 종점)", "설치연장(m)"}
    if required_v - set(vulnerable.columns) or required_h - set(heating.columns):
        raise ValueError("취약 도로 또는 열선 표의 필수 열이 없습니다.")

    targets = vulnerable.loc[
        vulnerable["type"].eq("snow")
        & vulnerable["is_vulnerable"].astype(bool)
        & vulnerable["function_type"].eq("주간선도로")
    ].copy()
    targets = (targets.groupby(["road_id", "road_name", "function_type"], observed=True)
               .agg(directions=("direction", lambda s: "|".join(sorted(set(map(str, s))))),
                    max_hit_share=("hit_share", "max"),
                    median_event_ratio=("median_event_ratio", "max"))
               .reset_index())
    heating["installed_road_name"] = heating["설치위치 (시점 ~ 종점)"].map(installation_road_token)
    heating["설치연장(m)"] = pd.to_numeric(heating["설치연장(m)"], errors="coerce")

    rows = []
    for item in targets.itertuples(index=False):
        matched = heating.loc[heating["installed_road_name"].eq(item.road_name)]
        rows.append({
            "road_id": item.road_id,
            "road_name": item.road_name,
            "function_type": item.function_type,
            "directions": item.directions,
            "max_hit_share": item.max_hit_share,
            "median_event_ratio": item.median_event_ratio,
            "exact_heating_installations": len(matched),
            "exact_heating_total_m": matched["설치연장(m)"].sum(min_count=1),
            "has_exact_heating": bool(len(matched)),
            "matched_locations": " | ".join(matched["설치위치 (시점 ~ 종점)"].astype(str)),
        })
    result = pd.DataFrame(rows)

    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%f")
    suffix = f"{stamp}_(성공)_v01"
    table_dir = root / "outputs/tables/ysy"
    log_dir = root / "logs/ysy/traffic_analysis"
    table_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    output = table_dir / f"ysy_vulnerable_arterial_heating_{suffix}.csv"
    log = log_dir / f"vulnerable_arterial_heating_{suffix}.json"
    result.to_csv(output, index=False, encoding="utf-8-sig")
    report = {
        "status": "성공",
        "test_excluded": True,
        "target": "Train 눈 반복 취약 주간선도로",
        "matching_rule": "설치위치 첫 토큰의 본선 도로명이 분석 도로명과 정확히 같은 경우만 인정; 도로명+숫자+길은 제외",
        "target_roads": len(result),
        "roads_with_exact_heating": int(result["has_exact_heating"].sum()),
        "exact_installations": int(result["exact_heating_installations"].sum()),
        "exact_total_m": float(result["exact_heating_total_m"].fillna(0).sum()),
        "inputs": {"vulnerable": str(vulnerable_path), "heating": str(heating_path)},
        "outputs": {"comparison": str(output), "log": str(log)},
    }
    log.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report



def match_clear_anomalies_to_news(root: Path = ROOT) -> dict:
    """맑은 시간 이상 후보를 기존 뉴스의 날짜·도로 후보와 대조한다."""
    anomaly_files = sorted((root / "outputs/tables/ysy").glob(
        "yang_seoyeon_anomaly_clear_candidates_*_(성공)_v02.csv"
    ))
    news_files = sorted((root / "data/derived/naver_news").glob(
        "news_road_candidates_*_(성공)_v01.csv"
    ))
    if not anomaly_files or not news_files:
        raise FileNotFoundError("맑은 시간 이상 후보 또는 뉴스 도로 후보가 없습니다.")
    anomaly_path = anomaly_files[-1]
    news_path = news_files[-1]
    anomalies = pd.read_csv(anomaly_path, encoding="utf-8-sig", dtype={"road_id": "string"})
    news = pd.read_csv(news_path, encoding="utf-8-sig", dtype={"road_id": "string"})
    anomalies["date"] = pd.to_datetime(anomalies["date"], errors="raise").dt.strftime("%Y-%m-%d")
    news["event_date"] = pd.to_datetime(news["event_date"], errors="raise").dt.strftime("%Y-%m-%d")

    road_days = (anomalies.groupby(
        ["model_set", "date", "road_id", "road_name"], observed=True,
    ).agg(
        anomaly_rows=("road_id", "size"),
        max_anomaly_score=("anomaly_score", "max"),
        max_travel_time_ratio=("travel_time_ratio", "max"),
        hours=("hour", lambda s: "|".join(map(str, sorted(set(map(int, s)))))),
        directions=("direction", lambda s: "|".join(sorted(set(map(str, s))))),
    ).reset_index())
    news_days = (news.groupby(["event_date", "road_id"], observed=True)
                 .agg(news_match_count=("article_id", "nunique"),
                      representative_title=("title", "first"),
                      representative_url=("url", "first"),
                      news_case_status=("case_status", lambda s: "|".join(sorted(set(map(str, s))))))
                 .reset_index()
                 .rename(columns={"event_date": "date"}))
    matched = road_days.merge(news_days, on=["date", "road_id"], how="left", validate="one_to_one")
    matched["news_match_count"] = matched["news_match_count"].fillna(0).astype(int)
    matched["news_evidence_status"] = np.where(
        matched["news_match_count"].gt(0), "기존 뉴스 후보 있음", "기존 뉴스 후보 없음",
    )
    matched = matched.sort_values(
        ["news_match_count", "max_anomaly_score"], ascending=[False, False],
    )

    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%f")
    suffix = f"{stamp}_(성공)_v01"
    table_dir = root / "outputs/tables/ysy"
    log_dir = root / "logs/ysy/traffic_analysis"
    output = table_dir / f"ysy_clear_anomaly_news_match_{suffix}.csv"
    log = log_dir / f"clear_anomaly_news_match_{suffix}.json"
    matched.to_csv(output, index=False, encoding="utf-8-sig")
    report = {
        "status": "성공",
        "test_excluded": True,
        "matching_rule": "맑은 시간 이상 후보를 기존 뉴스 도로 후보와 날짜·road_id가 같은 경우에만 연결",
        "anomaly_rows": len(anomalies),
        "anomaly_road_days": len(matched),
        "news_matched_road_days": int(matched["news_match_count"].gt(0).sum()),
        "limitations": "뉴스는 악천후 검색어로 수집되어 맑은 날 사고·통제를 포괄하지 않으며, 일치해도 인과관계를 뜻하지 않음",
        "inputs": {"anomalies": str(anomaly_path), "news": str(news_path)},
        "outputs": {"comparison": str(output), "log": str(log)},
    }
    log.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report

def main() -> None:
    result = {
        "status": "성공",
        "test_excluded": True,
        "weather_relationships": analyze_weather_adjusted_relationships(),
        "vulnerable_road_heating": analyze_vulnerable_road_heating(),
        "clear_anomaly_news_match": match_clear_anomalies_to_news(),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
