"""E1 안정성, 계절 분리 E4~E7, 독립 경보 (Train·Dev만 사용).

저장소 루트에서 순서대로 실행한다.
    python -m src.analysis.delay_local           # 먼저: 대조할 E0~E3 표 (delay_local/dev_metrics.csv)
    python -m src.analysis.delay_validation_fit
    python -m src.analysis.delay_validation

첫 단계는 data/derived/delay_validation에 중간 점수를 저장한다.
둘째 단계는 기존 E0~E3 집계와 대조하고 별도 폴더에 요약표만 쓴다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss

from src.analysis import delay_local as dl
from src.analysis import prediction as pred
from src.analysis.delay_validation_fit import CACHE, SEEDS

DEST = dl.TABLES / "delay_validation"


def ratio(a, b):
    return a / b if b else np.nan


def cutoff(y, probability, beta):
    """동점은 묶어 Fβ가 가장 큰 기준을 선택한다. 같은 성능이면 높은 기준 우선."""
    data = pd.DataFrame({"positive": y, "score": probability})
    groups = data.groupby("score").positive.agg(["sum", "size"]).sort_index(ascending=False)
    totals = groups.cumsum()
    f = (1 + beta**2) * totals["sum"] / (beta**2 * data.positive.sum() + totals["size"])
    return float(f.idxmax())


def calibrate(past, dev):
    """Train의 순차 검증 점수에만 로지스틱 보정과 두 임계값을 맞춘다."""
    if not (past.train_end < past.date).all() or not past.date.max() < dev.date.min():
        raise ValueError("보정 학습과 평가 시점이 겹칩니다.")

    def logits(values):
        p = np.clip(np.asarray(values), 1e-10, 1 - 1e-10)
        return np.log(p / (1 - p)).reshape(-1, 1)

    y = past.y_ratio >= pred.BIG_DELAY
    model = LogisticRegression().fit(logits(past.score), y)
    if model.coef_[0, 0] <= 0:
        raise ValueError("위험 점수 순서가 뒤집혔습니다.")
    fitted = model.predict_proba(logits(past.score))[:, 1]
    rule = dict(watch=cutoff(y, fitted, 2), danger=cutoff(y, fitted, 1),
                intercept=model.intercept_[0], slope=model.coef_[0, 0])
    return model.predict_proba(logits(dev.seed_0))[:, 1], rule


def equal_total(d):
    """사후 비교 전용. 전체 Dev의 기존 경보 총수만 맞추고 시간대와 A 제약을 푼다."""
    order = d.sort_values(["seed_0", *pred.KEY], ascending=[False] + [True] * len(pred.KEY))
    return pd.Series(d.index.isin(order.index[:int(d.baseline.sum())]), index=d.index)


def alert_stats(d):
    big = d.y_ratio >= pred.BIG_DELAY
    hits = d.alert & big
    false = d.alert & ~big
    days = d.date.nunique()
    return dict(rows=len(d), days=days, big=big.sum(), alerts=d.alert.sum(), hits=hits.sum(),
                missed=(~d.alert & big).sum(), false_alerts=false.sum(),
                precision=ratio(hits.sum(), d.alert.sum()), recall=ratio(hits.sum(), big.sum()),
                false_per_day=ratio(false.sum(), days), zero_big=(d.no_budget & big).sum(),
                zero_hits=(d.no_budget & hits).sum(), zero_false=(d.no_budget & false).sum())


def events(d):
    """한 기상 사건의 모든 도로·시각을 빼고 포착률 변화가 유지되는지 계산한다."""
    big = d.y_ratio >= pred.BIG_DELAY
    data = d.assign(big=big, hits=d.alert & big, base_hits=d.baseline & big,
                    false_alerts=d.alert & ~big)
    g = data.groupby(["season", "event"], observed=True)
    r = g[["big", "hits", "base_hits", "false_alerts"]].sum()
    r["first_date"] = g.date.min()
    r["last_date"] = g.date.max()
    r["hit_delta"] = r.hits - r.base_hits
    r["remaining_big"] = r.big.sum() - r.big
    denom = r.remaining_big.replace(0, np.nan)
    r["remaining_recall"] = (r.hits.sum() - r.hits) / denom
    r["remaining_recall_gain"] = (r.hit_delta.sum() - r.hit_delta) / denom
    return r.reset_index()


def scopes(d):
    for season, part in [("전체", d), *d.groupby("season", observed=True)]:
        for weather, sub in [("전체", part), *part.groupby("weather_class", observed=True)]:
            yield dict(horizon=int(d.horizon.iloc[0]), season=season, weather=weather), sub


def fixed_metrics(d):
    """모든 시간에서 먼저 선정한다. 목표 시점 날씨와 실제 지연은 평가에만 쓴다."""
    d = d.copy()
    budget = d.groupby(dl.TIME).baseline.sum()
    rows = []
    for arm, col, error in [("E0", None, "abs_error_min"), ("E1", "seed_0", "abs_error_min"),
                            ("E4", "E4", "base_error"), ("E5", "E5", "base_error"),
                            ("E6", "E6", "local_error"), ("E7", "E7", "local_error")]:
        d["alert"] = dl.allocate(d, col) if col else d.baseline
        if not d.groupby(dl.TIME).alert.sum().equals(budget) or (d.a_flag & ~d.alert).any():
            raise ValueError("경보량 또는 기존 A 경보 변경")
        d["error_min"] = d[error]
        for key, sub in scopes(d):
            rows.append(dict(experiment=arm, **key, **dl.metrics(sub)))
    return pd.DataFrame(rows)


def errors(d):
    """경보 제약과 점수 순위에 따른 분류. 날씨나 도로가 원인이라고 추론하지 않는다."""
    g = d.groupby(dl.TIME)
    full = g.a_flag.transform("sum") == g.baseline.transform("sum")
    reason = np.select([d.a_flag, d.alert, d.no_budget, full],
                       ["a_alert", "rank_alert", "no_budget", "all_slots_a"], default="below_rank")
    state = np.select([d.ratio_t0_missing > 0, d.ratio_t0 >= 1.2],
                      ["missing", "slow"], default="normal")
    road = d.road_id.astype(str) + " " + d.road_name.astype(str) + " " + d.direction.astype(str)
    rows = []
    for dim, values in [("reason", reason), ("state_at_issue", state), ("road", road),
                        ("target_hour", d.target_hour), ("function_type", d.function_type)]:
        for val, part in d.groupby(values, observed=True):
            rows.append(dict(dimension=dim, value=val, **alert_stats(part)))
    return pd.DataFrame(rows)


def stability(d):
    """시드별 고정 경보 수 성과. 2월 6일을 제외한 결과는 보조 분석이다."""
    rows = []
    for seed in SEEDS:
        flags = dl.allocate(d, f"seed_{seed}")
        for key, part in scopes(d.assign(alert=flags)):
            rows.append(dict(seed=seed, exclusion="none", **key, **alert_stats(part)))
            if key["weather"] == pred.BAD_CLASS and key["season"] == "2024-25_winter":
                rest = part[part.date != pd.Timestamp("2025-02-06")]
                rows.append(dict(seed=seed, exclusion="2025-02-06", **key, **alert_stats(rest)))
    return pd.DataFrame(rows)


def independent(d, past):
    """독립 경보에는 기존 A·B 점수, 당일 경보 수, 실제 기상 판정을 입력하지 않는다."""
    prob, rule = calibrate(past, d)
    flags = {"E0": d.baseline, "E1": d.alert, "equal_total_offline": equal_total(d),
             "watch_or_higher": prob >= rule["watch"], "danger": prob >= rule["danger"]}
    rows = []
    for method, mask in flags.items():
        for key, part in scopes(d.assign(alert=mask)):
            rows.append(dict(method=method, **key, **alert_stats(part)))
    y = d.y_ratio >= pred.BIG_DELAY
    rule.update(horizon=int(d.horizon.iloc[0]), train_oof_rows=len(past),
                train_oof_end=past.date.max(), dev_start=d.date.min(),
                raw_brier=brier_score_loss(y, d.seed_0), calibrated_brier=brier_score_loss(y, prob))
    return pd.DataFrame(rows), pd.DataFrame([rule])


def forward_metrics(past):
    """각 검증 시즌의 순위 성능. 임계값을 고른 자료에 독립 경보 성적을 내지 않는다."""
    rows = []
    for season, group in past.groupby("season", observed=True):
        for weather, part in [("전체", group), ("악천후", group[group.weather_class == pred.BAD_CLASS])]:
            big = part.y_ratio >= pred.BIG_DELAY
            rows.append(dict(horizon=int(part.horizon.iloc[0]), season=season, weather=weather,
                             train_end=group.train_end.max(), validation_start=group.date.min(),
                             rows=len(part), big=big.sum(), prevalence=big.mean(),
                             average_precision=average_precision_score(big, part.score)))
    return pd.DataFrame(rows)


def load_dev(horizon):
    scores = pd.read_parquet(CACHE / f"scores_{horizon}.parquet")
    errors_a = pd.read_parquet(CACHE / "regression.parquet", filters=[("horizon", "==", horizon)])
    d = dl.attach(scores, errors_a)
    if d[["E0", "E4", "E5", "E6", "E7", "base_error", "local_error",
          *[f"seed_{s}" for s in SEEDS]]].isna().any().any():
        raise ValueError("예측 누락")
    d["alert"] = dl.allocate(d, "seed_0")
    d["no_budget"] = ~d.groupby(dl.TIME).baseline.transform("any")
    w = pd.read_csv(dl.DATA / "weather_hourly_train_dev.csv", parse_dates=["datetime"],
                    usecols=["datetime", "impact_event_id", "event_id"]).set_index("datetime")
    target = d.date + pd.to_timedelta(d.target_hour, unit="h")
    event = target.map(w.impact_event_id.fillna(w.event_id)).astype("Int64").astype("string")
    d["event"] = event.fillna("day:" + d.date.dt.strftime("%Y-%m-%d"))
    return d


def evaluate(horizon):
    d = load_dev(horizon)
    past = pd.read_parquet(CACHE / f"past_{horizon}.parquet")
    bad = d.loc[d.weather_class == pred.BAD_CLASS]
    trials, rules = independent(d, past)
    return {"fixed": fixed_metrics(d), "seeds": stability(d), "independent": trials,
            "thresholds": rules, "forward": forward_metrics(past),
            "events": events(bad).assign(horizon=horizon),
            "errors": errors(bad).assign(horizon=horizon),
            "shap": pd.read_parquet(CACHE / f"shap_{horizon}.parquet")}


def main():
    parts = [evaluate(h) for h in (1, 3)]
    tables = {name: pd.concat([p[name] for p in parts], ignore_index=True) for name in parts[0]}
    prev = pd.read_csv(dl.TABLES / "delay_local/dev_metrics.csv")
    identity = ["experiment", "horizon", "season", "weather"]
    fixed = tables["fixed"]
    old = prev[prev.experiment.isin(["E0", "E1"])].set_index(identity).sort_index()
    new = fixed[fixed.experiment.isin(["E0", "E1"])].set_index(identity).sort_index()
    pd.testing.assert_frame_equal(old, new, check_exact=False, atol=1e-7, rtol=0)
    tables["fixed"] = pd.concat([prev, fixed[~fixed.experiment.isin(["E0", "E1"])]], ignore_index=True)
    DEST.mkdir(exist_ok=True)
    for name, table in tables.items():
        table.to_csv(DEST / f"{name}.csv", index=False, encoding="utf-8-sig", float_format="%.10g")
    print(tables["fixed"].query("season == '전체' and weather == '악천후'").to_string(index=False))


if __name__ == "__main__":
    main()
