"""Train·Dev 전용 후속 실험의 모델 학습. 실행 순서는 delay_validation 참조."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from src.analysis import alert_model as am
from src.analysis import delay_local as dl
from src.analysis import prediction as pred

CACHE = dl.ROOT / "data/derived/delay_validation"
SEEDS = (0, 1, 2)


def _check_dates(d):
    dl.check_split(d)
    if d.date.isna().any() or d.loc[d.model_set == "train", "date"].max() >= d.loc[
        d.model_set == "dev", "date"
    ].min():
        raise ValueError("Train과 Dev의 시간 순서 오류")


def season_pairs(d):
    """겨울·여름 각각 과거 시즌으로 학습하고 같은 계절의 Dev만 예측한다."""
    _check_dates(d)
    if set(d.season_kind) != {"winter", "summer"}:
        raise ValueError("계절 누락 또는 미확인 계절")
    for kind, part in d.groupby("season_kind", observed=True):
        tr = part.loc[part.model_set == "train"]
        dv = part.loc[part.model_set == "dev"]
        if tr.empty or dv.empty:
            raise ValueError(f"{kind} 학습 또는 평가 표본 없음")
        yield kind, tr, dv


def forward_folds(d):
    """최초 겨울·여름을 확보한 후 Train 안에서 다음 한 시즌씩 순차 검증."""
    _check_dates(d)
    train = d.loc[d.model_set == "train"]
    ordered = train.groupby("season", observed=True).date.min().sort_values()
    for season in ordered.index[2:]:
        val = train.loc[train.season == season]
        past = train.loc[train.date < val.date.min()]
        if set(past.season) & set(val.season) or not len(past):
            raise ValueError("시계열 학습 구간 오류")
        yield past, val


def regression():
    """E4·E5와 E6·E7의 회귀를 분리 학습. 고정 경보량을 정할 때는 사용하지 않는다."""
    f, _ = pred.load()
    _check_dates(f)
    maps = dl.TABLES / "aws_local"
    aws = pd.read_csv(dl.DATA / "aws_hourly_train_dev.csv", parse_dates=["datetime"],
                      usecols=["datetime", "STN", "RN_HR1", "TA"])
    local = dl.local_weather(f[pred.KEY], aws, pd.read_csv(maps / "station_gu.csv"),
                             pd.read_csv(maps / "road_gu_weights.csv"))
    CACHE.mkdir(parents=True, exist_ok=True)
    pd.concat([f[pred.KEY], local], axis=1).to_parquet(CACHE / "local.parquet", index=False)
    cols = pred.FEATURES_5
    frame = pd.concat([f[cols + ["date", "model_set", "y_ratio", "prior_target_s"]], local], axis=1)
    del f
    errors = []
    for kind, tr, dv in season_pairs(frame):
        row = dv[pred.KEY].copy()
        for name, features in [("base_error", cols), ("local_error", cols + list(local))]:
            print("Regression", kind, name, len(tr), len(dv), flush=True)
            model = pred.fit_catboost(tr, cols=features)
            ratio = model.predict(pred.catboost_frame(dv, features))
            row[name] = np.abs(ratio - dv.y_ratio) * dv.prior_target_s / 60
        errors.append(row)
    pd.concat(errors).to_parquet(CACHE / "regression.parquet", index=False)


B_INPUTS = am.NUMERIC + am.CATEGORICAL


def e1_model(tr, seed):
    """기존 E1과 동일한 학습. 시드 반복과 SHAP 계산을 위해 모델을 반환한다."""
    model = CatBoostClassifier(iterations=300, depth=6, learning_rate=.08, random_seed=seed,
                               auto_class_weights="Balanced", cat_features=am.CATEGORICAL,
                               verbose=False, allow_writing_files=False)
    return model.fit(tr[B_INPUTS], (tr.y_ratio >= pred.BIG_DELAY).astype(int))


def historical_scores(raw):
    """과거 Train만으로 전처리·학습하고 다음 시즌의 독립 경보 보정용 점수를 얻는다."""
    pieces = []
    for past, val in forward_folds(raw):
        print("Forward", val.season.iloc[0], len(past), len(val), flush=True)
        pair = am.prepare(pd.concat([past, val.assign(model_set="dev")]))
        m = e1_model(pair.loc[past.index], 0)
        out = val[["date", "season", "horizon", "weather_class", "y_ratio"]].copy()
        out["score"] = m.predict_proba(pair.loc[val.index, B_INPUTS])[:, 1]
        out["train_end"] = past.date.max()
        pieces.append(out)
    return pd.concat(pieces, ignore_index=True)


def explain(model, dv, horizon):
    """악천후 Dev에서 고정 난수로 최대 2,000개 도로·시간 표본의 평균 절대 SHAP."""
    bad = dv.loc[dv.weather_class == pred.BAD_CLASS]
    sample = bad.sample(n=min(len(bad), 2000), random_state=0)
    pool = Pool(sample[B_INPUTS], cat_features=am.CATEGORICAL)
    values = model.get_feature_importance(pool, type="ShapValues")[:, :-1]
    return pd.DataFrame({"horizon": horizon, "feature": B_INPUTS, "n": len(sample),
                         "mean_abs_shap": np.abs(values).mean(axis=0)}).sort_values(
        "mean_abs_shap", ascending=False)


def fit_alerts(horizon):
    """같은 Dev 키에 통합 E0·E1과 계절별 E4~E7 점수를 붙인다."""
    local = pd.read_parquet(CACHE / "local.parquet", filters=[("horizon", "==", horizon)])
    extra = [c for c in local if c not in pred.KEY]
    b = am.load_data()
    dl.check_split(b)
    raw = dl.attach(b.loc[b.horizon == horizon], local)
    del local, b
    if raw.y_ratio.isna().any():
        raise ValueError("큰 지연 정답 누락")
    historical_scores(raw).to_parquet(CACHE / f"past_{horizon}.parquet", index=False)

    d = am.prepare(raw)
    tr = d.loc[d.model_set == "train"]
    dv = d.loc[d.model_set == "dev"]
    cols = pred.KEY + ["season", "weather_class", "y_ratio", "road_name", "function_type",
                       "ratio_t0", "ratio_t0_missing"]
    out = dv[cols].copy()
    print(horizon, "E0", flush=True)
    out["E0"] = dl.scores(tr, dv, [], False)
    for seed in SEEDS:
        print(horizon, "E1", seed, flush=True)
        model = e1_model(tr, seed)
        out[f"seed_{seed}"] = model.predict_proba(dv[B_INPUTS])[:, 1]
        if seed == 0:
            explain(model, dv, horizon).to_parquet(CACHE / f"shap_{horizon}.parquet", index=False)
    del tr, dv, d
    for kind, train, dev in season_pairs(raw):
        pair = am.prepare(pd.concat([train, dev]))
        tr, dv = pair.loc[train.index], pair.loc[dev.index]
        for arm, added, dedicated in [("E4", [], False), ("E5", [], True),
                                      ("E6", extra, False), ("E7", extra, True)]:
            print(horizon, kind, arm, flush=True)
            out.loc[dv.index, arm] = dl.scores(tr, dv, added, dedicated)
        del pair, tr, dv
    out["target_hour"] = out.target_hour.astype(int)
    a = pd.read_parquet(dl.DATA / "prediction_dev_train_dev.parquet",
                        columns=pred.KEY + ["pred_ratio", "abs_error_min"],
                        filters=[("horizon", "==", horizon)])
    out = dl.attach(out, a)
    log = dl.ROOT / "logs/ljh/combined_eval/combined_dev.json"
    rule = json.loads(log.read_text(encoding="utf-8"))["thresholds"][str(horizon)]
    out["a_flag"] = out.pred_ratio >= pred.BIG_DELAY
    out["baseline"] = out.a_flag | (out.E0 >= rule["특보와 같은 경보량"])
    out.to_parquet(CACHE / f"scores_{horizon}.parquet", index=False)


if __name__ == "__main__":
    regression()
    for h in (1, 3):
        fit_alerts(h)
