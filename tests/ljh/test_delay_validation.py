"""후속 경보 실험 — 시계열 분리, 계절별 매칭, 경보 선정과 진단 검증."""
import pandas as pd
import pytest


def seasons():
    return pd.DataFrame({
        "date": pd.to_datetime(["2022-12-01", "2023-06-01", "2023-12-01", "2024-06-01",
                                "2024-12-01", "2025-06-01"]),
        "season": list("abcdef"), "season_kind": ["winter", "summer"] * 3,
        "model_set": ["train"] * 4 + ["dev"] * 2,
    }, index=[2, 6, 8, 1, 3, 9])


def test_season_pairs_keep_order_and_use_only_matching_train_rows():
    from src.analysis import delay_validation_fit as fit
    parts = {kind: (tr.index.tolist(), dv.index.tolist())
             for kind, tr, dv in fit.season_pairs(seasons())}
    assert parts == {"winter": ([2, 8], [3]), "summer": ([6, 1], [9])}


def test_forward_folds_are_past_only_and_exclude_dev():
    from src.analysis import delay_validation_fit as fit
    folds = [(tr.index.tolist(), val.index.tolist()) for tr, val in fit.forward_folds(seasons())]
    assert folds == [([2, 6], [8]), ([2, 6, 8], [1])]


def test_invalid_dates_or_holdout_stop_training():
    from src.analysis import delay_validation_fit as fit
    d = seasons()
    d.loc[3, "date"] = pd.Timestamp("2023-01-01")
    with pytest.raises(ValueError):
        list(fit.season_pairs(d))
    d.loc[3, "model_set"] = "test"
    with pytest.raises(ValueError):
        list(fit.forward_folds(d))


def test_classifier_is_invariant_to_future_truth_and_uses_only_b_inputs():
    from src.analysis import delay_validation_fit as fit
    d = pd.DataFrame({c: [0., 1., 0., 1.] for c in fit.am.NUMERIC})
    for c in fit.am.CATEGORICAL:
        d[c] = ["x", "y", "x", "y"]
    d["y_ratio"] = [1., 1.3, 1., 2.]
    model = fit.e1_model(d, seed=0)
    expected = model.predict_proba(d)[:, 1]
    assert expected[1] > expected[0]
    d["y_ratio"] = [2., 1., 2., 1.]
    assert (model.predict_proba(d)[:, 1] == expected).all()


def test_cutoffs_keep_ties_and_do_not_use_dev_records():
    from src.analysis import delay_validation as v
    # 최고 점수의 양성 하나만 선택하면 F1=2/3. 네 건을 모두 고르면 F1도 2/3.
    assert v.cutoff([1, 0, 0, 1], [.9, .2, .2, .2], 1) == .9
    assert v.cutoff([1, 0, 0, 1], [.9, .2, .2, .2], 2) == .2
    past = pd.DataFrame({"date": [pd.Timestamp("2025-01-01")],
                         "train_end": [pd.Timestamp("2024-12-01")]})
    with pytest.raises(ValueError):
        v.calibrate(past, pd.DataFrame({"date": [pd.Timestamp("2025-01-01")]}))


def example():
    return pd.DataFrame({
        "date": pd.to_datetime(["2025-02-06"] * 3 + ["2025-02-07"] * 2),
        "target_hour": [8, 8, 8, 9, 9], "horizon": 1,
        "road_id": list("ABCDE"), "direction": "상", "season": "winter",
        "baseline": [True, False, False, False, False],
        "a_flag": [True, False, False, False, False],
        "y_ratio": [1., 1.3, 1.25, 1.8, 1.], "seed_0": [.1, .7, .6, .95, .8],
        "weather_class": "악천후", "event": ["w1"] * 3 + ["w2"] * 2,
    })


def test_independent_can_warn_in_zero_budget_hours_and_tracks_false_alarms():
    from src.analysis import delay_validation as v
    d = example()
    d["alert"] = d.seed_0 >= .8
    d["no_budget"] = ~d.groupby(v.dl.TIME).baseline.transform("any")
    m = v.alert_stats(d)
    assert (m["zero_hits"], m["zero_false"], m["false_per_day"]) == (1, 1, .5)
    assert m["recall"] == m["precision"] == .5
    assert v.equal_total(d).tolist() == [False, False, False, True, False]


def test_leave_one_event_out_recomputes_denominator_and_keeps_zero_positive_events():
    from src.analysis import delay_validation as v
    d = example()
    d["alert"] = d.seed_0 >= .8
    r = v.events(d).set_index("event")
    assert r.loc["w1", "remaining_recall"] == 1
    assert r.loc["w2", "remaining_recall"] == 0
    assert r.loc["w2", "hit_delta"] == 1
    assert r.loc["w2", "remaining_big"] == 1
    assert r.loc["w1", "remaining_recall_gain"] == 1
    d.loc[1, "y_ratio"] = 1.
    assert pd.isna(v.events(d).set_index("event").loc["w2", "remaining_recall"])


def test_rolling_calibration_outputs_ordered_probabilities_and_frozen_thresholds():
    from src.analysis import delay_validation as v
    past = pd.DataFrame({"date": pd.Timestamp("2024-06-01"), "train_end": pd.Timestamp("2024-03-01"),
                         "score": [.1, .1, .2, .9, .8, .7], "y_ratio": [1., 1., 1., 1.3, 1.7, 1.6]})
    dev = example()
    prob, rule = v.calibrate(past, dev)
    assert prob[0] < prob[3]
    assert 0 < rule["watch"] <= rule["danger"] < 1
    dev["y_ratio"] = 1.
    dev["baseline"] = False
    assert v.calibrate(past, dev)[1] == rule


def test_arms_rerank_only_remaining_slots_and_keep_regression_separate():
    from src.analysis import delay_validation as v
    d = example()
    d.loc[2, "baseline"] = True
    d["abs_error_min"], d["base_error"], d["local_error"] = 5., 4., 3.
    for c in ["seed_1", "seed_2", "E4", "E5", "E6", "E7"]:
        d[c] = d.seed_0
    d.loc[2, "E4"] = .99
    r = v.fixed_metrics(d)
    parts = r[(r.season == "전체") & (r.weather == "악천후")].set_index("experiment")
    assert parts.loc["E5", "hits"] == 1
    assert parts.loc["E4", "hits"] == 0
    assert parts.alerts.eq(2).all()
    assert parts.loc["E1", "mae_min"] == 5
    assert parts.loc["E4", "mae_min"] == parts.loc["E5", "mae_min"] == 4
    assert parts.loc["E6", "mae_min"] == parts.loc["E7", "mae_min"] == 3


def test_missed_and_false_classification_distinguishes_slot_exhaustion():
    from src.analysis import delay_validation as v
    d = example()
    d["alert"] = d.baseline
    d["no_budget"] = ~d.groupby(v.dl.TIME).baseline.transform("any")
    d["ratio_t0"], d["ratio_t0_missing"] = 1., 0
    d["road_name"], d["function_type"] = "도로", "일반"
    result = v.errors(d)
    reason = result.loc[result.dimension == "reason"].set_index("value")
    assert reason.loc["no_budget", "missed"] == 1
    assert reason.loc["all_slots_a", "missed"] == 1
    assert reason.loc["a_alert", "false_alerts"] == 1
