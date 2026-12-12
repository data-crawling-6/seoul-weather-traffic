"""E8~E11용 순차 검증 및 Dev 점수 생성. Test 입력 경로는 사용하지 않는다."""
from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from src.analysis import alert_model as am
from src.analysis import delay_local as dl
from src.analysis import delay_validation_fit as fit
from src.analysis import prediction as pred

CACHE = dl.ROOT / "data/derived/delay_hybrid"
TREND = ["ratio_change_1h", "ratio_change_2h", "ratio_acceleration", "road_city_gap", "road_type_gap"]
INTERACTIONS = ["rain_traffic_interaction", "snow_traffic_interaction"]
INPUTS = {"E1": [], "E10": TREND, "E11": TREND + INTERACTIONS}


def features(raw):
    """결측을 평소 속도로 대체하기 전에 계산한다. 강수·신적설에는 현재 초과 배율을 곱한다."""
    now, prev, older = [raw[f"ratio_t{i}"].mask(raw[f"ratio_t{i}_missing"].astype(bool))
                        for i in range(3)]
    excess = (now - 1).clip(lower=0)
    return pd.DataFrame({
        "ratio_change_1h": now - prev,
        "ratio_change_2h": now - older,
        "ratio_acceleration": (now - prev) - (prev - older),
        "road_city_gap": now - raw.city_ratio_t0,
        "road_type_gap": now - raw.type_ratio_t0,
        "rain_traffic_interaction": excess * raw.precip_1h,
        "snow_traffic_interaction": excess * raw.new_snow_3h_cm,
    })


def join_modes(raw, modes):
    """기존 Train 선정 발동 규칙만 사용. 목표 시각 실제 강수·정체 열은 읽지 않는다."""
    key = dl.TIME + ["model_set"]
    joined = raw.merge(modes[key + ["forecast_base", "mode_on"]], on=key, how="left",
                       validate="many_to_one")
    issue = joined.date + pd.to_timedelta(joined.target_hour.astype(int) - joined.horizon, unit="h")
    if (joined.forecast_base.to_numpy() + np.timedelta64(1, "h") > issue.to_numpy()).any():
        raise ValueError("예측 당시 공개되지 않은 예보")
    if not pd.api.types.is_bool_dtype(joined.mode_on) or joined.mode_on.isna().any():
        raise ValueError("발동 기록 누락 또는 형식 오류")
    return joined.drop(columns="forecast_base")


def score_split(train, val, *, dev):
    """한 시차의 동일한 학습·평가 행에 모델별 점수를 붙인다."""
    if train.date.max() >= val.date.min() or not train.model_set.eq("train").all():
        raise ValueError("미래 학습 또는 잘못된 학습 구간")
    if not val.model_set.eq("dev" if dev else "train").all():
        raise ValueError("검증 구간 오류")
    pair = am.prepare(pd.concat([train, val.assign(model_set="dev")], ignore_index=True))
    tr, dv = pair.iloc[:len(train)], pair.iloc[len(train):]
    out = val[pred.KEY + ["season", "weather_class", "y_ratio", "mode_on"]].copy()
    out["train_end"] = train.date.max()
    h = int(out.horizon.iloc[0])
    for arm, extra in INPUTS.items():
        print(h, train.date.max().date(), arm, len(tr), len(dv), flush=True)
        cols = fit.B_INPUTS + extra
        model = CatBoostClassifier(iterations=300, depth=6, learning_rate=.08, random_seed=0,
                                   auto_class_weights="Balanced", cat_features=am.CATEGORICAL,
                                   verbose=False, allow_writing_files=False, thread_count=6)
        model.fit(tr[cols], (tr.y_ratio >= pred.BIG_DELAY).astype(int))
        out[arm] = model.predict_proba(dv[cols])[:, 1]
    # 평가 단계에서 이전 실행의 A·B 경보를 키로 연결해 고정한다.
    return out


def main():
    b = am.load_data()
    dl.check_split(b)
    if b.y_ratio.isna().any() or b.duplicated(pred.KEY).any():
        raise ValueError("큰 지연 정답 누락 또는 중복 키")
    modes = pd.read_csv(dl.DATA / "trigger_hours_train_dev.csv", parse_dates=["date", "forecast_base"],
                        usecols=dl.TIME + ["model_set", "forecast_base", "mode_on"])
    CACHE.mkdir(parents=True, exist_ok=True)
    for h in (1, 3):
        raw = join_modes(b.loc[b.horizon == h], modes)
        raw = pd.concat([raw, features(raw)], axis=1)
        past = [score_split(tr, val, dev=False) for tr, val in fit.forward_folds(raw)]
        pd.concat(past).to_parquet(CACHE / f"past_{h}.parquet", index=False)
        dev = score_split(raw.loc[raw.model_set == "train"], raw.loc[raw.model_set == "dev"], dev=True)
        dev.to_parquet(CACHE / f"dev_{h}.parquet", index=False)


if __name__ == "__main__":
    main()
