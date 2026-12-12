import pandas as pd
import pytest

from src.analysis.case_comparison_map import delay_band, display_number, select_case_rows


def _rows():
    rows = []
    for t_hour, target_hour in [(15, 18), (17, 20)]:
        for i in range(180):
            rows.append({
                "date": "2025-12-04", "t_hour": t_hour,
                "target_hour": target_hour, "horizon": 3,
                "road_id": f"R{i:03d}", "road_name": f"도로{i}",
                "direction": "상행", "prior_tt_min": 10.0,
                "actual_ratio": 1.1, "pred_ratio": 1.05,
                "actual_delay_min": 1.0, "pred_delay_min": 0.5,
                "abs_error_min": 0.5,
            })
    return pd.DataFrame(rows)


def test_selects_two_three_hour_cases_without_reopening_test():
    selected = select_case_rows(_rows())
    assert len(selected) == 360
    assert set(selected["scenario"]) == {"accurate", "missed"}
    assert set(selected["horizon"]) == {3}


def test_rejects_incomplete_case():
    with pytest.raises(ValueError, match="180행"):
        select_case_rows(_rows().iloc[:-1])


def test_delay_bands_and_number_format_match_service_rules():
    assert delay_band(7.99)[0] == "8분 미만"
    assert delay_band(8)[0] == "8~15분"
    assert delay_band(15)[0] == "15분 이상"
    assert display_number(1.0) == "1"
    assert display_number(1.24) == "1.2"
