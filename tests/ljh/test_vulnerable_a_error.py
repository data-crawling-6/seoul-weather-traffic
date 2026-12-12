"""vulnerable_a_error (취약 도로 A 덜 예측)의 표본 선택 · 이중 차이 · 재현율 검증. 데이터 파일을 읽지 않는다."""
import numpy as np
import pandas as pd
import pytest

from src.analysis import vulnerable_a_error as v


def joined():
    """비 악천후 · 여름 맑음 · 눈 악천후 · 겨울 맑음 행이 섞인 표"""
    return pd.DataFrame({
        "road_id": ["R1", "R2", "R1", "R2", "R1"],
        "direction": ["상", "상", "상", "상", "상"],
        "weather_class": ["악천후", "악천후", "맑음", "악천후", "맑음"],
        "weather_kind": ["비", "비", "", "눈", ""],
        "season": ["2025_summer", "2025_summer", "2025_summer", "2024-25_winter", "2024-25_winter"],
        "actual_ratio": [1.5, 1.2, 1.0, 1.4, 1.0],
        "pred_ratio": [1.1, 1.1, 1.0, 1.0, 1.1],
        "actual_delay_min": [5.0, 2.0, 0.0, 4.0, 0.0],
        "pred_delay_min": [1.0, 1.0, 0.0, 0.0, 1.0],
    })


def test_cells_keeps_kind_and_matching_clear_season_only():
    g = v.cells(joined(), "비", {"R1|상"})
    # 비 악천후 2행 + 여름 맑음 1행. 눈 악천후 · 겨울 맑음은 빠진다
    assert g.index.tolist() == [0, 1, 2]
    assert g["weather"].tolist() == ["악천후", "악천후", "맑음"]
    assert g["group"].tolist() == ["목록", "나머지", "목록"]
    assert g["gap"].round(6).tolist() == [0.4, 0.1, 0.0]
    assert g["under_min"].tolist() == [4.0, 1.0, 0.0]


def test_cells_snow_uses_winter_clear():
    g = v.cells(joined(), "눈", {"R2|상"})
    assert g.index.tolist() == [3, 4]
    assert g["group"].tolist() == ["목록", "나머지"]


def did_frame():
    """날짜마다 같은 값: 악천후 목록 0.3 · 나머지 0.1, 맑음 둘 다 0.1 → 이중 차이 0.2"""
    rows = []
    for day in pd.date_range("2025-07-01", periods=6):
        for weather, listed, rest in [("악천후", .3, .1), ("맑음", .1, .1)]:
            rows += [dict(date=day, weather=weather, group="목록", gap=listed),
                     dict(date=day, weather=weather, group="나머지", gap=rest)]
    return pd.DataFrame(rows)


def test_did_point_and_bootstrap_interval():
    r = v.did(did_frame())
    assert r["악천후 차이"] == pytest.approx(.2)
    assert r["맑음 차이"] == pytest.approx(0)
    assert r["이중 차이"] == pytest.approx(.2)
    # 날짜마다 값이 같으면 부트스트랩 구간도 한 점
    assert r["이중 lo"] == pytest.approx(.2) and r["이중 hi"] == pytest.approx(.2)
    assert r["악천후 날짜"] == 6


def test_did_is_reproducible():
    d = did_frame()
    d.loc[d.index % 3 == 0, "gap"] += .05
    assert v.did(d) == v.did(d)


def test_summary_rows_recall():
    x = pd.DataFrame({
        "weather": "악천후", "group": "목록", "date": pd.to_datetime(["2025-07-01"] * 4 + ["2025-07-02"]),
        "road_id": ["R1"] * 5, "direction": ["상"] * 5,
        "actual_ratio": 1.4, "pred_ratio": 1.1, "gap": .3, "under_min": 2.0, "abs_error_min": 2.0,
        "big": [True, True, True, False, True], "a_flag": [True, False, False, False, False],
        v.B_COL: [False, True, False, True, False],
    })
    (row,) = v.summary_rows(x)
    assert row["큰 지연 칸"] == 4
    assert row["큰 지연 A 재현율"] == pytest.approx(1 / 4)
    assert row["큰 지연 A+B 재현율"] == pytest.approx(2 / 4)
    assert row["A 놓친 것 중 B"] == pytest.approx(1 / 3)
    assert row["B 경보 칸 하루"] == pytest.approx(1.0)
    assert row["days"] == 2
