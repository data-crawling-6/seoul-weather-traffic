"""B 후속 실험 — 큰 지연 전용 분류기와 도로별 AWS 관측 (Train · Dev 전용).

저장소 루트에서 python -m src.analysis.delay_local 실행.
E0 기존 경보, E1 전용 분류기, E2 기존 분류기 + 지역 기상, E3 전용 + 지역 기상.
기존 A 경보와 시간별 A∪B 건수는 고정한다. 지역 기상을 더한 A 회귀의 오차는
별도로 측정하며 경보 선정에는 사용하지 않는다. 계절별 수치는 동일 모델의 평가다.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.analysis import alert_model as am
from src.analysis import prediction as pred

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/shared/train_dev"
TABLES = ROOT / "outputs/tables/ljh"
ROAD = ["road_id", "direction"]
TIME = ["date", "target_hour", "horizon"]


def check_split(d: pd.DataFrame) -> None:
    if set(d["model_set"]) != {"train", "dev"}:
        raise ValueError("Train · Dev 두 집합만 허용합니다.")


def local_weather(keys: pd.DataFrame, aws: pd.DataFrame, stations: pd.DataFrame,
                  weights: pd.DataFrame) -> pd.DataFrame:
    """예측 시각 t까지의 관측만 사용. 관측 시각에 이용 가능하다고 가정한다."""
    if aws.duplicated(["datetime", "STN"]).any():
        raise ValueError("중복된 관측소·시각")
    a = aws.merge(stations, left_on="STN", right_on="stn", validate="many_to_one")
    a["RN_HR1"] = a["RN_HR1"].where(a["RN_HR1"] >= 0)
    a["TA"] = a["TA"].where(a["TA"] > -90)
    city = a.groupby("datetime")[["RN_HR1", "TA"]].mean()
    district = a.groupby(["datetime", "gu"])[["RN_HR1", "TA"]].mean().unstack()
    w = weights.pivot(index=ROAD, columns="gu", values="weight").fillna(0)
    if (w < 0).any().any() or not np.allclose(w.sum(axis=1), 1, atol=.001):
        raise ValueError("도로·방향별 자치구 가중치 오류")
    w = w.div(w.sum(axis=1), axis=0)
    road = w.index.get_indexer(pd.MultiIndex.from_frame(keys[ROAD]))
    if (road < 0).any():
        raise ValueError("자치구 가중치가 없는 도로·방향")
    issue = pd.to_datetime(keys["date"]) + pd.to_timedelta(
        keys["target_hour"].astype(int) - keys["horizon"], unit="h")
    times = issue.unique().to_numpy()
    # 행 간격이 한 시간이 아닐 수 있어 정확한 시각으로 조회한다.
    hours = pd.DatetimeIndex(np.unique(np.concatenate([
        times - np.timedelta64(i, "h") for i in range(4)
    ])))
    idx = [hours.get_indexer(issue.to_numpy() - np.timedelta64(i, "h")) for i in range(4)]
    city = city.reindex(hours)

    def weighted(col):
        values = district[col].reindex(index=hours, columns=w.columns).to_numpy()
        valid = np.isfinite(values)
        coverage = valid @ w.to_numpy().T
        total = np.nan_to_num(values) @ w.to_numpy().T
        avg = np.divide(total, coverage, where=coverage > 0, out=np.full_like(total, np.nan))
        avg = np.where(coverage >= .5, avg, city[col].to_numpy()[:, None])
        return avg, coverage[idx[0], road]

    rain, rc = weighted("RN_HR1")
    temp, tc = weighted("TA")
    r, t = rain[idx[0], road], temp[idx[0], road]
    rain3 = r + rain[idx[1], road] + rain[idx[2], road]
    return pd.DataFrame({
        "rain_1h": r, "rain_3h": rain3,
        "rain_diff": r - city["RN_HR1"].to_numpy()[idx[0]],
        "temp": t, "local_temp_drop_3h": temp[idx[3], road] - t,
        "freeze_risk": np.where(np.isfinite(t + r), ((t <= 0) & (r > 0)).astype(float), np.nan),
        "rain_coverage": rc, "temp_coverage": tc,
        "rain_missing": (rc < .5).astype(int), "temp_missing": (tc < .5).astype(int),
        "rain_3h_missing": np.isnan(rain3).astype(int),
        "temp_drop_missing": np.isnan(temp[idx[3], road] - t).astype(int),
    }, index=keys.index)


def allocate(d: pd.DataFrame, score: str) -> pd.Series:
    """기존 A를 유지하고 같은 날짜·시각·시차의 남은 자리만 점수 순으로 배정한다."""
    order = d.sort_values([score, *ROAD], ascending=[False, True, True])
    g = order.groupby(TIME, observed=True)
    slots = g["baseline"].transform("sum") - g["a_flag"].transform("sum")
    rank = g.cumcount() + 1 - g["a_flag"].cumsum()
    return (order["a_flag"] | (rank <= slots)).reindex(d.index)


def metrics(d: pd.DataFrame) -> dict:
    big = d["y_ratio"] >= pred.BIG_DELAY
    hits = int((big & d["alert"]).sum())
    alerts = int(d["alert"].sum())
    return dict(rows=len(d), big=int(big.sum()), alerts=alerts, hits=hits,
                false_alerts=alerts - hits, recall=hits / big.sum() if big.any() else np.nan,
                precision=hits / alerts if alerts else np.nan, mae_min=d["error_min"].mean(),
                big_mae_min=d.loc[big, "error_min"].mean())


def attach(d: pd.DataFrame, extra: pd.DataFrame) -> pd.DataFrame:
    """키가 한쪽에만 있어 평가 표본이 달라지지 않게 한다."""
    joined = d.merge(extra, on=pred.KEY, how="left", validate="one_to_one", indicator=True)
    if len(joined) != len(extra) or not joined["_merge"].eq("both").all():
        raise ValueError("예측과 입력의 키가 다릅니다.")
    return joined.drop(columns="_merge")


def compare(d: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """시차 하나의 전체 Dev에서 선정한 다음에만 날씨와 계절로 나눈다."""
    d = d.copy()
    d["a_flag"] = d["pred_ratio"] >= pred.BIG_DELAY
    d["baseline"] = d["a_flag"] | (d["E0"] >= threshold)
    budget = d.groupby(TIME, observed=True)["baseline"].sum()
    rows = []
    for arm in ["E0", "E1", "E2", "E3"]:
        d["alert"] = d["baseline"] if arm == "E0" else allocate(d, arm)
        if not d.groupby(TIME, observed=True)["alert"].sum().equals(budget):
            raise ValueError("시간별 경보 수가 달라졌습니다.")
        d["error_min"] = d["local_error_min" if arm in ("E2", "E3") else "abs_error_min"]
        for season, part in [("전체", d), *d.groupby("season", observed=True)]:
            for weather, sub in [("전체", part), *part.groupby("weather_class", observed=True)]:
                rows.append(dict(experiment=arm, horizon=int(d["horizon"].iloc[0]),
                                 season=season, weather=weather, **metrics(sub)))
    return pd.DataFrame(rows)


def regression() -> tuple[pd.DataFrame, list[str]]:
    """기존 5단계 회귀 설정에 지역 관측만 추가한다."""
    f, _ = pred.load()
    check_split(f)
    maps = TABLES / "aws_local"
    aws = pd.read_csv(DATA / "aws_hourly_train_dev.csv", parse_dates=["datetime"],
                      usecols=["datetime", "STN", "RN_HR1", "TA"])
    local = local_weather(f[pred.KEY], aws, pd.read_csv(maps / "station_gu.csv"),
                          pd.read_csv(maps / "road_gu_weights.csv"))
    print("AWS", len(f), "rows, missing shares:", local[["rain_missing", "temp_missing"]].mean().to_dict(),
          flush=True)
    cols = pred.FEATURES_5 + list(local)
    f = pd.concat([f, local], axis=1)
    train = f.loc[f.model_set == "train", cols + [pred.TARGET]]
    dev = f.loc[f.model_set == "dev"]
    model = pred.fit_catboost(train, cols=cols)
    ratio = model.predict(pred.catboost_frame(dev, cols))
    f.loc[dev.index, "local_error_min"] = np.abs(ratio - dev.y_ratio) * dev.prior_target_s / 60
    return f[pred.KEY + list(local) + ["local_error_min"]], list(local)


def scores(tr: pd.DataFrame, dv: pd.DataFrame, extra: list[str], dedicated: bool) -> np.ndarray:
    """기존 B는 구간 정체, 전용 모델은 도로 통행시간 1.3배 이상을 학습한다."""
    nums = am.NUMERIC + extra
    cols = nums + am.CATEGORICAL
    if dedicated:
        model = CatBoostClassifier(iterations=300, depth=6, learning_rate=.08, random_seed=0,
                                   auto_class_weights="Balanced", cat_features=am.CATEGORICAL,
                                   verbose=False, allow_writing_files=False)
        label = (tr["y_ratio"] >= pred.BIG_DELAY).astype(int)
    else:
        # 기존 B와 같은 설정. 지역 관측이 서울 전체에서 비어 있으면 Train 중앙값 사용.
        numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()) if extra else StandardScaler()
        pre = ColumnTransformer([("num", numeric, nums),
                                 ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20),
                                  am.CATEGORICAL)])
        model = make_pipeline(pre, LogisticRegression(class_weight="balanced", max_iter=3000, C=1.0))
        label = tr["y"]
    model.fit(tr[cols], label)
    return model.predict_proba(dv[cols])[:, 1]


def run() -> pd.DataFrame:
    local, names = regression()
    print("Local regression done", flush=True)
    b = am.load_data()
    check_split(b)
    if b["y_ratio"].isna().any():
        raise ValueError("통행시간 정답이 없는 경보 입력")
    d = am.prepare(attach(b, local))
    del b, local
    a = pd.read_parquet(DATA / "prediction_dev_train_dev.parquet",
                        columns=pred.KEY + ["pred_ratio", "abs_error_min"])
    a["target_hour"] = a["target_hour"].astype(str)
    log = ROOT / "logs/ljh/combined_eval/combined_dev.json"
    thresholds = json.loads(log.read_text(encoding="utf-8"))["thresholds"]
    results = []
    for horizon in (1, 3):
        tr = d.loc[(d.horizon == horizon) & (d.model_set == "train")]
        dv = d.loc[(d.horizon == horizon) & (d.model_set == "dev")]
        out = attach(dv[pred.KEY + ["season", "weather_class", "y_ratio", "local_error_min"]],
                     a.loc[a.horizon == horizon])
        for arm, extra, dedicated in [("E0", [], False), ("E1", [], True),
                                      ("E2", names, False), ("E3", names, True)]:
            print(horizon, arm, len(tr), len(dv), flush=True)
            out[arm] = scores(tr, dv, extra, dedicated)
        results.append(compare(out, thresholds[str(horizon)]["특보와 같은 경보량"]))
    return pd.concat(results, ignore_index=True)


if __name__ == "__main__":
    result = run()
    dest = TABLES / "delay_local"
    dest.mkdir(exist_ok=True)
    result.to_csv(dest / "dev_metrics.csv", index=False, encoding="utf-8-sig", float_format="%.8f")
    print(result.loc[(result.season == "전체") & (result.weather == "악천후")].to_string(index=False))
