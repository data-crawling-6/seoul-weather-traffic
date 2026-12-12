"""하이브리드 경보의 시점, 변수, 임계값, 경보량 검증."""
import numpy as np
import pandas as pd
import pytest


def traffic():
    return pd.DataFrame({
        "ratio_t0": [1.5, 1.], "ratio_t1": [1.2, 1.], "ratio_t2": [1.1, 1.],
        "ratio_t0_missing": [0, 0], "ratio_t1_missing": [0, 1], "ratio_t2_missing": [0, 0],
        "city_ratio_t0": [1.1, 1.], "type_ratio_t0": [1.3, 1.],
        "precip_1h": [3., 0.], "new_snow_3h_cm": [2., 0.],
        "y_ratio": [2., 1.], "weather_class": ["악천후", "맑음"],
    })


def test_new_features_use_observed_traffic_only_and_propagate_gaps():
    from src.analysis import delay_hybrid_fit as fit
    raw = traffic()
    x = fit.features(raw)
    np.testing.assert_allclose(x.loc[0, fit.TREND], [.3, .4, .2, .4, .2])
    np.testing.assert_allclose(x.loc[0, fit.INTERACTIONS], [1.5, 1.])
    assert pd.isna(x.loc[1, "ratio_change_1h"]) and pd.isna(x.loc[1, "ratio_acceleration"])
    assert x.loc[1, "ratio_change_2h"] == 0
    raw["weather_class"], raw["y_ratio"] = "맑음", 0
    pd.testing.assert_frame_equal(fit.features(raw), x)
    raw.loc[0, "ratio_t0_missing"] = 1
    assert fit.features(raw).loc[0].isna().all()


def test_modes_use_exact_horizon_and_refuse_missing_or_late_forecasts():
    from src.analysis import delay_hybrid_fit as fit
    keys = pd.DataFrame({"date": pd.Timestamp("2024-12-01"), "target_hour": [18, 18],
                         "horizon": [3, 1], "model_set": "dev"})
    trigger = keys.assign(mode_on=[True, False], forecast_base=pd.Timestamp("2024-12-01 14:00"))
    assert fit.join_modes(keys, trigger.iloc[::-1]).mode_on.tolist() == [True, False]
    with pytest.raises(ValueError):
        fit.join_modes(keys, trigger.iloc[:1])
    trigger.loc[0, "forecast_base"] = pd.Timestamp("2024-12-01 15:00")
    with pytest.raises(ValueError):
        fit.join_modes(keys, trigger)


def test_hybrid_switch_preserves_normal_hours_and_can_open_new_alerts():
    from src.analysis import delay_hybrid as h
    fixed = pd.Series([True, False, True, False])
    mode = pd.Series([False, False, True, True])
    p = np.array([0., 1., .1, .2])
    assert h.switch(fixed, mode, p, .2).tolist() == [True, False, False, True]


def test_mode_only_optimization_handles_ties_and_false_alarm_cost():
    from src.analysis import delay_hybrid as h
    # 점수 .2의 세 행은 함께 선택한다. .9와 .2의 F1은 같아 더 높은 기준을 쓴다.
    y = pd.Series([True, False, False, True])
    pr, levels = h.optimize(y, np.array([.9, .2, .2, .2]))
    assert levels == {"f1": .9, "f2": .2, "cost4": .2}
    assert pr.loc[pr.threshold == .2, "alerts"].item() == 4
    assert pr.loc[pr.threshold == .9, "cost4"].item() == 4
    # 오경보가 지나치게 많으면 비용 기준으로 경보를 내지 않는 선택도 허용한다.
    _, levels = h.optimize(pd.Series([True] + [False] * 5), np.full(6, .5))
    assert levels["cost4"] > .5


def test_train_thresholds_are_independent_of_dev_truth_and_late_train_stops():
    from src.analysis import delay_hybrid as h
    past = pd.DataFrame({"date": pd.Timestamp("2024-06-01"), "train_end": pd.Timestamp("2024-03-01"),
                         "E1": [.8, .9, .1, .2, .2, .3], "y_ratio": [2., 1.3, 1., 1., 1., 2.],
                         "mode_on": [True, True, True, True, False, False]})
    dev = pd.DataFrame({"date": pd.Timestamp("2025-02-01"), "E1": [.1, .9], "y_ratio": [1., 2.]})
    prob, rule, _ = h.rules(past, dev, "E1")
    dev["y_ratio"] = 0.
    prob2, rule2, _ = h.rules(past, dev, "E1")
    np.testing.assert_allclose(prob, prob2)
    assert rule == rule2
    past["date"] = pd.Timestamp("2025-02-01")
    with pytest.raises(ValueError):
        h.rules(past, dev, "E1")


def test_off_mode_never_changes_with_risk_score_or_weather_truth():
    from src.analysis import delay_hybrid as h
    d = pd.DataFrame({"date": pd.Timestamp("2025-06-02"), "target_hour": [8, 8, 9, 9],
                      "horizon": 1, "road_id": list("ABAB"), "direction": "상",
                      "baseline": [False, True, False, False], "a_flag": False,
                      "E1": [.8, .1, .9, .8], "E10": [.1, .8, .9, .8], "E11": [.1, .8, .9, .8],
                      "mode_on": [False, False, True, True], "weather_class": "맑음"})
    flags = h.fixed_alerts(d)
    assert flags["E1"].tolist() == [True, False, False, False]
    assert flags["E10"].tolist() == [False, True, False, False]
    assert h.switch(flags["E1"], d.mode_on, d.E10, .9).tolist() == [True, False, True, False]


def test_comparison_preserves_e1_off_mode_and_uses_train_only_thresholds():
    from src.analysis import delay_hybrid as h
    past = pd.DataFrame({"date": pd.Timestamp("2024-06-01"), "train_end": pd.Timestamp("2024-03-01"),
                         "season": "2024_summer", "horizon": 1, "y_ratio": [2., 1.3, 1., 1., 1., 2.],
                         "mode_on": [True, True, True, True, False, False]})
    dev = pd.DataFrame({"date": pd.Timestamp("2025-06-02"), "target_hour": [8, 8, 9, 9],
                        "horizon": 1, "road_id": list("ABAB"), "direction": "상",
                        "baseline": [False, True, False, False], "a_flag": False,
                        "season": "2025_summer", "y_ratio": [1.5, 1., 1.8, 1.],
                        "mode_on": [False, False, True, True], "weather_class": "악천후"})
    for arm in ["E1", "E10", "E11"]:
        past[arm] = [.8, .9, .1, .2, .2, .3]
        dev[arm] = [.01, .001, .99, .01]
    result = h.compare(past, dev)
    m = result["metrics"].query("season == '전체' and weather == '악천후'").set_index("method")
    assert m.loc["E1", "hits"] == 1
    assert m.loc["E9", "hits"] == 2 and m.loc["E9", "zero_hits"] == 1
    assert m.loc["E9", "mode_on_alerts"] == 1
    assert m.loc["E9", "f2"] == 1
    assert m.loc["E10_fixed", "alerts"] == m.loc["E1", "alerts"]
    assert m.loc["E11_hybrid", "hits"] == 2
    dev["y_ratio"] = [1., 1.3, 1., 2.]
    dev["weather_class"] = "맑음"
    pd.testing.assert_frame_equal(h.compare(past, dev)["thresholds"], result["thresholds"])


def test_frozen_scores_check_history_order_and_match_dev_by_road_key():
    from src.analysis import delay_hybrid as h
    past = pd.DataFrame({"date": pd.to_datetime(["2024-01-01", "2024-01-02"]),
                         "season": "winter", "horizon": 1, "weather_class": "맑음",
                         "y_ratio": [1., 1.5], "train_end": pd.Timestamp("2023-09-30"),
                         "E1": [.02, .7]})
    dev = past.assign(road_id=["A", "B"], target_hour=8, direction="상")
    frozen = dev.assign(seed_0=[.1, .8], a_flag=False, baseline=[False, True])
    history = past.assign(score=[.01, .6])
    p, d = h.reference(past, dev, history, frozen.iloc[::-1])
    assert p.E1.tolist() == [.01, .6] and p.E1_refit.tolist() == [.02, .7]
    assert d.E1.tolist() == [.1, .8] and d.E1_refit.tolist() == [.02, .7]
    assert d.baseline.tolist() == [False, True]
    with pytest.raises(ValueError):
        h.reference(past, dev, history.iloc[::-1], frozen)
    with pytest.raises(ValueError):
        h.reference(past, dev, history, frozen.assign(y_ratio=1.))
