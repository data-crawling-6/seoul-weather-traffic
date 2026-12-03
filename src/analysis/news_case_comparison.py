"""[서연] 검증한 대표 뉴스 사례와 C 교통 결과·A Dev 예측을 한 표로 정리한다.

기존 산출물만 읽으며 뉴스 수집, 모델 학습, Test/Holdout 열람은 하지 않는다.
뉴스가 방향을 특정하지 않으므로 A 예측은 사례 도로의 방향별 값을 중앙값으로 요약한다.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]


def _latest(folder: Path, pattern: str) -> Path:
    files = sorted(folder.glob(pattern))
    if not files:
        raise FileNotFoundError(f"입력 파일 없음: {folder / pattern}")
    return files[-1]


def _markdown_table(frame: pd.DataFrame) -> str:
    """추가 패키지 없이 작은 결과표를 Markdown으로 만든다."""
    def text(value: object) -> str:
        if pd.isna(value):
            return "-"
        if isinstance(value, float):
            value = round(value, 2)
            return str(int(value)) if value.is_integer() else str(value)
        return str(value).replace("|", "\\|").replace("\n", " ")

    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    separator = "| " + " | ".join(["---"] * len(frame.columns)) + " |"
    rows = ["| " + " | ".join(text(value) for value in row) + " |" for row in frame.itertuples(index=False, name=None)]
    return "\n".join([header, separator, *rows])


def _prediction_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    required = {
        "date", "target_hour", "horizon", "t_hour", "road_id", "direction",
        "actual_delay_min", "pred_delay_min", "abs_error_min",
    }
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"A 예측표 필수 열 누락: {sorted(missing)}")
    pred = predictions.copy()
    pred["event_date"] = pd.to_datetime(pred["date"], errors="raise").dt.strftime("%Y-%m-%d")
    pred["road_id"] = pred["road_id"].astype("string")
    pred = pred.loc[pd.to_numeric(pred["horizon"], errors="raise").isin([1, 3])]
    grouped = pred.groupby(
        ["event_date", "road_id", "target_hour", "horizon", "t_hour"],
        as_index=False,
    ).agg(
        prediction_directions=("direction", "nunique"),
        prediction_rows=("direction", "size"),
        actual_delay_min_median=("actual_delay_min", "median"),
        predicted_delay_min_median=("pred_delay_min", "median"),
        absolute_error_min_median=("abs_error_min", "median"),
    )
    frames: list[pd.DataFrame] = []
    keys = ["event_date", "road_id", "target_hour"]
    for horizon in [1, 3]:
        part = grouped.loc[grouped["horizon"].eq(horizon)].drop(columns="horizon")
        part = part.rename(columns={
            column: f"h{horizon}_{column}"
            for column in part.columns if column not in keys
        })
        frames.append(part)
    return frames[0].merge(frames[1], on=keys, how="outer", validate="one_to_one")


def build_news_case_comparison(root: Path = ROOT) -> dict:
    table_dir = root / "outputs" / "tables" / "ysy"
    report_dir = root / "outputs" / "reports" / "ysy"
    representative_path = _latest(
        table_dir, "yang_seoyeon_representative_cases_*_(성공)_v*.csv"
    )
    manual_path = _latest(
        table_dir, "ysy_representative_case_manual_review_*_(성공)_v*.csv"
    )
    prediction_path = root / "data" / "shared" / "train_dev" / "prediction_dev_train_dev.parquet"
    if not prediction_path.exists():
        raise FileNotFoundError(f"A Dev 예측표 없음: {prediction_path}")

    representatives = pd.read_csv(
        representative_path, encoding="utf-8-sig", dtype={"road_id": "string"}
    )
    manual = pd.read_csv(
        manual_path, encoding="utf-8-sig", dtype={"road_id": "string"}
    )
    predictions = pd.read_parquet(prediction_path)
    keys = ["representative_order", "event_date", "road_id", "road_name", "hour"]
    if representatives.duplicated(keys).any() or manual.duplicated(keys).any():
        raise ValueError("대표 사례 또는 수동 검증표의 사례 키가 중복됩니다.")
    if set(manual["representative_order"]) != set(representatives["representative_order"]):
        raise ValueError("대표 사례와 수동 검증표의 사례 번호가 일치하지 않습니다.")

    cases = representatives.merge(
        manual,
        on=keys,
        how="left",
        validate="one_to_one",
        suffixes=("", "_manual"),
    )
    cases["event_date"] = pd.to_datetime(cases["event_date"], errors="raise").dt.strftime("%Y-%m-%d")
    cases["target_hour"] = pd.to_numeric(cases["hour"], errors="raise").astype(int)
    prediction_summary = _prediction_summary(predictions)
    comparison = cases.merge(
        prediction_summary,
        on=["event_date", "road_id", "target_hour"],
        how="left",
        validate="one_to_one",
    )
    comparison["prediction_available"] = comparison[
        ["h1_predicted_delay_min_median", "h3_predicted_delay_min_median"]
    ].notna().any(axis=1)
    comparison["prediction_scope_note"] = comparison["prediction_available"].map({
        True: "A Dev 예측 비교 가능; 뉴스가 방향을 특정하지 않아 도로 방향 중앙값 사용",
        False: "A Dev 예측 범위 밖인 Train 사례; 예측값을 임의로 채우지 않음",
    })

    columns = [
        "representative_order", "split", "event_date", "road_id", "road_name",
        "target_hour", "intensity", "case_type", "review_status", "article_relation",
        "representative_title", "representative_url", "manual_conclusion", "limitation",
        "volume_change_pct_median", "travel_time_change_pct_median",
        "h1_t_hour", "h1_prediction_directions", "h1_actual_delay_min_median",
        "h1_predicted_delay_min_median", "h1_absolute_error_min_median",
        "h3_t_hour", "h3_prediction_directions", "h3_actual_delay_min_median",
        "h3_predicted_delay_min_median", "h3_absolute_error_min_median",
        "prediction_available", "prediction_scope_note",
    ]
    missing_columns = set(columns) - set(comparison.columns)
    if missing_columns:
        raise ValueError(f"최종 비교표 열 누락: {sorted(missing_columns)}")
    comparison = comparison[columns].sort_values("representative_order")

    output_path = table_dir / "ysy_news_traffic_prediction_comparison_v01.csv"
    report_path = report_dir / "ysy_news_case_comparison_v01.md"
    report_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output_path, index=False, encoding="utf-8-sig")

    display = comparison[[
        "representative_order", "event_date", "road_name", "target_hour",
        "review_status", "volume_change_pct_median", "travel_time_change_pct_median",
        "h1_predicted_delay_min_median", "h3_predicted_delay_min_median",
        "prediction_scope_note",
    ]].copy()
    display.columns = [
        "순번", "날짜", "도로", "시간", "기사 검증", "교통량 변화율(%)",
        "통행시간 변화율(%)", "1시간 전 예측 지연(분)", "3시간 전 예측 지연(분)", "해석 범위",
    ]
    report = (
        "# 뉴스·교통·예측 대표 사례 비교\n\n"
        "기존에 수집·검증한 대표 뉴스 5건을 교통량·통행시간 결과와 연결했다. "
        "A 예측은 제공된 Dev 날짜에만 연결했고, Train 사례에는 임의의 예측값을 넣지 않았다. "
        "뉴스가 방향을 특정하지 않으므로 예측 지연은 같은 도로의 방향별 중앙값이다.\n\n"
        + _markdown_table(display)
        + "\n\n## 해석 시 주의사항\n\n"
        "- 뉴스는 사고·통제·침수 등 외부 상황을 확인하는 보조 근거이며 인과관계의 증명으로 사용하지 않는다.\n"
        "- 기사 게시 시각과 분석 시간대가 정확히 일치하지 않는 사례는 수동 검증표의 한계를 함께 제시한다.\n"
        "- Test/Holdout 자료는 읽지 않았다.\n"
    )
    report_path.write_text(report, encoding="utf-8")
    return {
        "status": "성공",
        "cases": len(comparison),
        "prediction_available_cases": int(comparison["prediction_available"].sum()),
        "test_excluded": True,
        "outputs": {"table": str(output_path), "report": str(report_path)},
    }


if __name__ == "__main__":
    import json

    print(json.dumps(build_news_case_comparison(), ensure_ascii=False, indent=2))
