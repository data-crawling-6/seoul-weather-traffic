"""하이브리드 경보 E8~E11. 저장소 루트에서 다음 순서로 실행한다.

    python -m src.analysis.delay_validation_fit  # 이전 E1 중간 점수가 없을 때만
    python -m src.analysis.delay_hybrid_fit
    python -m src.analysis.delay_hybrid

E8은 모드가 꺼져 있으면 E1, 켜져 있으면 기존 독립 경보의 주의 이상을 사용한다.
E9는 Train 순차 검증의 모드 발동 행에서만 F2 기준을 다시 구한다.
E10·E11은 각각 변화량 추가, 변화량과 기상 상호작용 추가. 고정 경보량과
하이브리드를 모두 비교한다. 하이브리드의 일반 시간은 모두 기존 E1으로 고정한다.
비용은 미탐 1건을 헛경보 4건으로 가정한 민감도 분석이며 실제 비용이 아니다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score

from src.analysis import delay_hybrid_fit as fit
from src.analysis import delay_local as dl
from src.analysis import delay_validation as val
from src.analysis import delay_validation_fit as previous
from src.analysis import prediction as pred

DEST = dl.TABLES / "delay_hybrid"


def reference(past, dev, history, frozen):
    """E8·E9의 E1과 A∪B는 이전 실행에서 고정. 재학습한 E1은 변수 비교용으로 남긴다."""
    # 이전 순차 검증 표에는 도로 키가 없다. 같은 입력·분할·행 순서의 공통 열을 모두 대조한다.
    common = ["date", "season", "horizon", "weather_class", "y_ratio", "train_end"]
    if not past[common].reset_index(drop=True).equals(history[common].reset_index(drop=True)):
        raise ValueError("이전 순차 검증 표와 행 순서 또는 정답이 다릅니다.")
    past = past.rename(columns={"E1": "E1_refit"}).assign(E1=history.score.to_numpy())
    dev = dev.rename(columns={"E1": "E1_refit"}).drop(columns=["a_flag", "baseline"], errors="ignore")
    keep = pred.KEY + ["seed_0", "a_flag", "baseline", "y_ratio"]
    d = dl.attach(dev, frozen[keep].rename(columns={"seed_0": "E1", "y_ratio": "old_ratio"}))
    if not d.y_ratio.eq(d.old_ratio).all():
        raise ValueError("이전 Dev 정답 불일치")
    return past, d.drop(columns="old_ratio")


def switch(normal, mode_on, probability, threshold):
    # 주의: 모드가 켜진 시간에는 경보를 B 확률 기준으로 통째로 바꾼다.
    # 그래서 기존 A 경보(a_flag)가 이 시간에 빠질 수 있다. 고정 경보량 비교(fixed_alerts)와 달리
    # 하이브리드는 A 경보를 지키지 않으며, 경보 수도 E0와 다르다 (비교는 F2 · 비용 열로).
    return normal.where(~mode_on, probability >= threshold)


def fixed_alerts(d):
    """위험 순위만 바꾸고 E0의 시간별 경보 수와 기존 A 경보를 유지한다."""
    budget = d.groupby(dl.TIME).baseline.sum()
    result = {}
    for arm in [*fit.INPUTS, "E1_refit"]:
        if arm not in d:
            continue
        flags = dl.allocate(d, arm)
        actual = d.assign(flag=flags).groupby(dl.TIME).flag.sum()
        if not actual.equals(budget) or (d.a_flag & ~flags).any():
            raise ValueError("고정 경보량 또는 A 경보 불일치")
        result[arm] = flags
    return result


def quality(hits, alerts, big):
    return {"f1": 2 * hits / (alerts + big), "f2": 5 * hits / (alerts + 4 * big),
            "cost4": alerts - hits + 4 * (big - hits)}


def optimize(y, probability):
    """동점을 묶고 높은 기준부터 검사한다. 모든 후보에 경보 없음도 포함한다."""
    data = pd.DataFrame({"threshold": probability, "big": np.asarray(y, dtype=int)})
    n = data.big.sum()
    if n == 0 or not np.isfinite(probability).all():
        raise ValueError("모드 발동 표본의 양성 또는 점수 확인 필요")
    counts = data.groupby("threshold").big.agg(hits="sum", alerts="size").sort_index(ascending=False)
    counts.loc[1.01] = [0, 0]  # 보정 확률은 1 이하
    curve = counts.sort_index(ascending=False).cumsum().reset_index()
    curve["precision"] = curve.hits / curve.alerts.replace(0, np.nan)
    curve["recall"] = curve.hits / n
    curve = curve.assign(**quality(curve.hits, curve.alerts, n))
    chosen = {metric: float(curve.loc[curve[metric].idxmax(), "threshold"]) for metric in ("f1", "f2")}
    chosen["cost4"] = float(curve.loc[curve.cost4.idxmin(), "threshold"])
    return curve, chosen


def rules(past, dev, arm):
    """과거 순차 검증 전체로 점수를 보정한 뒤 모드 발동 구간에서 임계값을 고른다."""
    train = past[["date", "train_end", "y_ratio", arm]].rename(columns={arm: "score"})
    future = dev[["date", arm]].rename(columns={arm: "seed_0"})
    probability, params = val.calibrate(train, future)
    on = past.loc[past.mode_on]
    p = expit(params["intercept"] + params["slope"] * logit(on[arm].clip(1e-10, 1 - 1e-10)))
    curve, levels = optimize(on.y_ratio >= pred.BIG_DELAY, p)
    return probability, {**params, **levels}, curve


def summarize(d, methods):
    """먼저 경보를 고르고 날씨별로 평가한다. 하루 평균은 해당 범위가 있는 날짜 수로 나눈다."""
    rows = []
    for method, flags in methods.items():
        for key, sub in val.scopes(d.assign(alert=flags)):
            stats = val.alert_stats(sub)
            scores = quality(stats["hits"], stats["alerts"], stats["big"])
            rows.append(dict(method=method, **key, **stats, **scores,
                             mode_on_rows=sub.mode_on.sum(), mode_on_alerts=(sub.alert & sub.mode_on).sum()))
    return pd.DataFrame(rows)


def compare(past, dev):
    """E8과 E9는 같은 점수에서 임계값만 변경. E10과 E11은 E9와 동일한 절차."""
    horizon = int(dev.horizon.iloc[0])
    if not past.horizon.eq(horizon).all() or not dev.horizon.eq(horizon).all():
        raise ValueError("시차가 혼합된 자료")
    d = dev.copy()
    d["no_budget"] = ~d.groupby(dl.TIME).baseline.transform("any")
    fixed = fixed_alerts(d)
    base = fixed["E1"]
    methods = {"E0": d.baseline, "E1": base}
    if "E1_refit" in fixed:
        methods["E1_refit"] = fixed["E1_refit"]
    trials, curves = [], []
    rank = rank_metrics(past)
    on = rank.loc[(rank.season == "전체") & (rank.scope == "on")]
    candidates = on.loc[on.arm.isin(fit.INPUTS)]
    best = candidates.loc[candidates.ap.idxmax(), "arm"]
    for arm in fit.INPUTS:
        p, rule, curve = rules(past, d, arm)
        trials.append(dict(arm=arm, selected_by_train_ap=arm == best, **rule,
                           train_end=past.date.max(), rows=len(past), on_rows=past.mode_on.sum()))
        # 최적점·양 끝·등간격 표본을 보관한다. 선택에는 모든 고유 점수를 사용했다.
        chosen = curve.threshold.isin([rule[k] for k in ("f1", "f2", "cost4")])
        chosen.iloc[np.linspace(0, len(curve) - 1, 101, dtype=int)] = True
        curves.append(curve.loc[chosen].assign(arm=arm))
        if arm == "E1":
            methods["independent_watch"] = p >= rule["watch"]
            methods["E8"] = switch(base, d.mode_on, p, rule["watch"])
            methods["E9"] = switch(base, d.mode_on, p, rule["f2"])
            methods["E9_f1"] = switch(base, d.mode_on, p, rule["f1"])
            methods["E9_cost4"] = switch(base, d.mode_on, p, rule["cost4"])
        else:
            methods[f"{arm}_fixed"] = fixed[arm]
            methods[f"{arm}_hybrid"] = switch(base, d.mode_on, p, rule["f2"])
    return {"metrics": summarize(d, methods),
            "thresholds": pd.DataFrame(trials).assign(horizon=horizon),
            "train_pr": pd.concat(curves, ignore_index=True).assign(horizon=horizon),
            "train_ap": rank.assign(horizon=horizon)}


def verify_reference(metrics):
    """지난 실험의 두 기준과 독립 주의 이상을 날짜·시차가 같은 Dev에서 재현한다."""
    ref = pd.read_csv(dl.TABLES / "delay_validation/independent.csv")
    ref["method"] = ref.method.replace({"watch_or_higher": "independent_watch"})
    keys = ["horizon", "method", "season", "weather"]
    cols = ["rows", "big", "alerts", "hits", "false_alerts"]

    def select(d):
        return d[d.method.isin(["E0", "E1", "independent_watch"])].set_index(keys)[cols].sort_index()

    pd.testing.assert_frame_equal(select(metrics), select(ref))


def main():
    parts = []
    for h in (1, 3):
        past = pd.read_parquet(fit.CACHE / f"past_{h}.parquet")
        dev = pd.read_parquet(fit.CACHE / f"dev_{h}.parquet")
        history = pd.read_parquet(previous.CACHE / f"past_{h}.parquet")
        frozen = pd.read_parquet(previous.CACHE / f"scores_{h}.parquet")
        parts.append(compare(*reference(past, dev, history, frozen)))
    results = {k: pd.concat([part[k] for part in parts], ignore_index=True) for k in parts[0]}
    verify_reference(results["metrics"])
    DEST.mkdir(exist_ok=True)
    for name, frame in results.items():
        frame.to_csv(DEST / f"{name}.csv", index=False, encoding="utf-8-sig", float_format="%.17g")
    print(results["metrics"].query("season == '전체' and weather == '악천후'")[
        ["horizon", "method", "alerts", "hits", "recall", "precision", "false_per_day"]].to_string(index=False))


def rank_metrics(past):
    """모델 선택용 Train 순차 검증 순위 성능. 전체와 각 검증 시즌을 분리한다."""
    rows = []
    for season, part in [("전체", past), *past.groupby("season", observed=True)]:
        for scope, subset in [("all", part), ("on", part.loc[part.mode_on])]:
            y = subset.y_ratio >= pred.BIG_DELAY
            for arm in [*fit.INPUTS, "E1_refit"]:
                if arm not in subset:
                    continue
                rows.append(dict(arm=arm, season=season, scope=scope, rows=len(subset), big=y.sum(),
                                 ap=average_precision_score(y, subset[arm])))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
