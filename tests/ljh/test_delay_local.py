"""큰 지연 경보와 지역 기상 실험의 시점·결측·경보 수 검증."""
import pandas as pd
import pytest

from src.analysis import delay_local as dl


def weather():
    hours = pd.date_range("2025-02-06 12:00", periods=5, freq="h")
    aws = pd.DataFrame({
        "datetime": hours.repeat(3), "STN": [1, 2, 3] * 5,
        "RN_HR1": [9, 9, 9, 1, 1, 1, 2, 2, 2, 2, 6, 12, 80, 80, 80],
        "TA": [4, 4, 4, 3, 3, 3, 1, 1, 1, -2, 0, 3, 30, 30, 30],
    })
    stations = pd.DataFrame({"stn": [1, 2, 3], "gu": ["가", "가", "나"]})
    weights = pd.DataFrame({"road_id": ["R"] * 4, "direction": ["상", "상", "하", "하"],
                            "gu": ["가", "나"] * 2, "weight": [.75, .25, .25, .75]})
    keys = pd.DataFrame({"date": pd.Timestamp("2025-02-06"), "target_hour": [18, 16],
                         "horizon": [3, 1], "road_id": "R", "direction": ["상", "하"]}, index=[7, 2])
    return keys, aws, stations, weights


def test_weather_uses_issue_hour_and_exact_lags_by_direction():
    f = dl.local_weather(*weather())
    assert f.index.tolist() == [7, 2]
    assert f.rain_1h.tolist() == [6, 10]
    assert f.rain_3h.tolist() == [9, 13]
    assert f.temp.tolist() == [0, 2]
    assert f.local_temp_drop_3h.tolist() == [4, 2]
    assert f.freeze_risk.tolist() == [1, 0]
    assert f.at[7, "rain_diff"] == pytest.approx(6 - 20 / 3)


def test_sparse_coverage_falls_back_per_variable_and_missing_hour_is_not_zero():
    keys, aws, stations, weights = weather()
    aws.loc[[9, 10], "RN_HR1"] = -99
    aws.loc[11, "TA"] = -99
    f = dl.local_weather(keys, aws.drop([6, 7, 8]), stations, weights)
    assert f.rain_coverage.tolist() == [.25, .75]
    assert f.temp_coverage.tolist() == [.75, .25]
    assert f.rain_1h.tolist() == [12, 12]
    assert f.temp.tolist() == [-1, -1]
    assert f.rain_3h.isna().all()
    assert f.rain_missing.tolist() == [1, 0]
    assert f.temp_missing.tolist() == [0, 1]


def test_alert_budget_preserves_a_and_never_moves_slots_between_hours():
    d = pd.DataFrame({"date": "2025-02-06", "target_hour": [8, 8, 8, 9, 8],
                      "horizon": [1, 1, 1, 1, 3], "road_id": list("ABCDA"), "direction": "상",
                      "a_flag": [True, False, False, False, False],
                      "baseline": [True, True, False, False, False],
                      "score": [.01, .2, .3, .99, .99]}, index=[4, 5, 7, 3, 1])
    assert dl.allocate(d, "score").tolist() == [True, False, True, False, False]
    d.loc[5, "score"] = .3
    assert dl.allocate(d.iloc[::-1], "score").reindex(d.index).tolist() == d.baseline.tolist()


def test_dev_metrics_use_unrounded_truth_and_report_false_alarms():
    d = pd.DataFrame({"y_ratio": [1.29999, 1.3, 1.7], "alert": [True, False, True],
                      "error_min": [1., 2., 4.]})
    m = dl.metrics(d)
    assert (m["big"], m["hits"], m["false_alerts"], m["alerts"]) == (2, 1, 1, 2)
    assert m["recall"] == m["precision"] == .5
    assert m["big_mae_min"] == 3.


def test_reject_unknown_split_before_training():
    with pytest.raises(ValueError, match="Train"):
        dl.check_split(pd.DataFrame({"model_set": ["train", "dev", "test"]}))


def test_four_arms_keep_hourly_budget_and_separate_regression():
    d = pd.DataFrame({
        "date": pd.Timestamp("2025-02-06"), "horizon": 3, "target_hour": 18,
        "road_id": list("ABC"), "direction": "상", "season": "2024-25_winter",
        "weather_class": "악천후", "y_ratio": [1.1, 1.8, 1.1], "pred_ratio": [1.4, 1.1, 1.0],
        "E0": [.2, .3, .9], "E1": [.3, .9, .8], "E2": [.1, .95, .7], "E3": [.8, .5, .6],
        "abs_error_min": [2., 3., 1.], "local_error_min": [1., 1., 1.],
    })
    out = dl.compare(d, .85)
    bad = out.query("season == '전체' and weather == '악천후'").set_index("experiment")
    assert bad.alerts.to_dict() == dict(E0=2, E1=2, E2=2, E3=2)
    assert bad.hits.to_dict() == dict(E0=0, E1=1, E2=1, E3=0)
    assert bad.mae_min.to_dict() == dict(E0=2, E1=2, E2=1, E3=1)


def test_alignment_rejects_dropped_and_duplicate_dev_predictions():
    keys, *_ = weather()
    with pytest.raises(ValueError):
        dl.attach(keys, keys.iloc[:1])
    with pytest.raises(ValueError):
        dl.attach(keys, pd.concat([keys, keys]))


def test_local_inputs_cannot_shadow_city_or_target_columns():
    local = dl.local_weather(*weather())
    existing = set(dl.pred.FEATURES_5 + dl.am.NUMERIC + dl.am.CATEGORICAL) | dl.pred.FORBIDDEN
    assert not existing.intersection(local.columns)
