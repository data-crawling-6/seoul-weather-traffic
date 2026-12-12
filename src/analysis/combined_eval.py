"""
예측 + 경보 통합 평가 (B 담당) - 발표 결론 "평균은 A 예측, 큰 정체는 B 경보"를 숫자로

질문
  A 예측 모델(5단계 CatBoost, 몇 분 더 걸리나)이 놓친 큰 지연 가운데 B 경보 모델이 몇 %를 미리 알렸나.
  둘을 합치면(A가 크게 막힌다고 하거나 B가 경보를 내면 알림) 큰 지연을 얼마나 잡고 헛알림은 얼마나 느나.

두 모델 (둘 다 이미 정해 둔 그대로. 여기서 새로 고르는 값은 없다)
  A  data/shared/train_dev/prediction_dev_train_dev.parquet (A prediction_share.py, Train 학습 · Dev 예측)
     'A가 큰 지연이라고 함' = 예측 비율 >= 1.3
  B  alert_model.py 의 로지스틱 회귀 (Train 학습). 임계값은 alert_model.py 와 같은 두 운영 기준
       특보와 같은 경보량 : Dev 겨울 특보 경보 수와 같은 수만큼 울리는 임계값 (정답을 보지 않고 정함, 발표 기준)
       재현율 80%         : Dev 겨울에서 재현율 80% 이상 중 정밀도 최대 (참고)

정의 (돌리기 전에 정함)
  큰 지연      실제 비율(통행시간 / 입력용 평소값) >= 1.3. why10 분석에서 A가 거의 100% 낮게 예측한 구간
  A가 놓침     큰 지연인데 A 예측 비율 < 1.3
  잡음         같은 도로 · 방향 · 목표 시각 · 예측 거리(h)에 B 경보가 울림 (h 시간 전 알림)
  합친 알림    A 예측 >= 1.3 또는 B 경보
  지연 묶음    같은 날 · 도로 · 방향 · 출근(8 · 9시) / 퇴근(18 ~ 20시)에서 큰 지연이 처음 나온 시각.
               그 시각을 3시간 전(h=3) / 1시간 전(h=1)에 알렸나
  범위         Dev 전체(2024-25 겨울 + 2025 여름)와 계절별, 목표 시각 날씨(악천후 / 전체).
               B 경보량 기준은 정답을 쓰지 않아 겨울 숫자도 고른 데 맞춘 값이 아니다.
               재현율 80% 기준은 겨울 정답으로 골랐으니 여름 숫자를 본다.

모드
  기본     Dev. Test 폴더는 읽지 않는다.
  --test   팀이 Test를 연 뒤(logs/kmj/final/test_opened.json, data/shared/holdout/prediction_test_holdout.parquet)
           같은 방식으로 Test를 본다. B 모델과 임계값은 Dev에서 정한 그대로(Train 학습) 쓰고 다시 고르지 않는다.

실행
  python src/analysis/combined_eval.py
  python src/analysis/combined_eval.py --test        # Test를 연 뒤에만
결과 ({mode} = dev / test)
  outputs/tables/ljh/combined/combined_{mode}_summary.csv     기준 x h x 범위: A · B · 합친 알림의 재현율 · 정밀도 · 하루 알림 수, A가 놓친 것 중 B가 잡은 %
  outputs/tables/ljh/combined/combined_{mode}_by_size.csv     큰 지연 크기(1.3~1.6, 1.6배 이상)별
  outputs/tables/ljh/combined/combined_{mode}_episodes.csv    지연 묶음 첫 시각을 몇 시간 전에 알렸나
  outputs/tables/ljh/combined/combined_{mode}_minutes.csv     A가 덜 예측한 분 가운데 B 경보가 울린 칸의 몫
  outputs/figures/ljh/combined/combined_{mode}_v1.png         발표용 그림
  logs/ljh/combined_eval/combined_{mode}.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis import alert_model as am  # noqa: E402
from src.io_utils import load_processed  # noqa: E402

KST = timezone(timedelta(hours=9))
BIG = 1.3
A_PRED = {"dev": ROOT / "data" / "shared" / "train_dev" / "prediction_dev_train_dev.parquet",
          "test": ROOT / "data" / "shared" / "holdout" / "prediction_test_holdout.parquet"}
LOCK_PATH = ROOT / "logs" / "kmj" / "final" / "test_opened.json"
TABLE_DIR = ROOT / "outputs" / "tables" / "ljh" / "combined"
FIG_DIR = ROOT / "outputs" / "figures" / "ljh" / "combined"
LOG_DIR = ROOT / "logs" / "ljh" / "combined_eval"
RULES = ["특보와 같은 경보량", "재현율 80%"]
KEY = ["date", "target_hour", "horizon", "road_id", "direction"]


def alert_scores(mode: str) -> tuple[pd.DataFrame, dict]:
    """B 로지스틱 회귀 점수와 경보(두 기준). 학습 · 임계값은 alert_model.py 와 같다 (Train 학습, Dev 겨울에서 정함)."""
    if mode == "test":
        # 예보 표도 Test 시즌까지 읽도록 (학습 · 임계값 고르기는 그대로 Train · Dev 행만 쓴다)
        am.load_processed = lambda name, **kw: load_processed(name, include_test=True, **kw)
        f = load_processed("features", include_test=True)
        c = load_processed("road_congestion_length", include_test=True)
    else:
        f = load_processed("features")
        c = load_processed("road_congestion_length")
    if mode == "dev" and (f["model_set"] == "test").any():
        raise RuntimeError("Dev 모드인데 Test 행이 들어왔습니다.")
    c = c[["date", "hour", "road_id", "direction", "is_congested"]].rename(columns={"hour": "target_hour"})
    f["date"], c["date"] = pd.to_datetime(f["date"]), pd.to_datetime(c["date"])
    for col in ["road_id", "direction"]:
        f[col], c[col] = f[col].astype(str), c[col].astype(str)
    d = f.merge(c, on=["date", "target_hour", "road_id", "direction"], how="left", validate="many_to_one")
    d = d[d["is_congested"].notna()].copy()     # alert_model.py 와 같게 (정답 없는 칸은 뺀다 → 같은 모델 · 임계값)
    d["y"] = d["is_congested"].astype(int)
    d = am.prepare(am.add_forecast(d))

    models, thr_log = fit_alert(d)
    out = []
    for h in [1, 3]:
        ev = d[(d["model_set"] == mode) & (d["horizon"] == h)]
        o = ev[KEY + ["y"]].copy()
        o = o.join(alert_flags(models[h], thr_log[h], ev))
        out.append(o)
    return pd.concat(out, ignore_index=True), thr_log


def fit_alert(d: pd.DataFrame) -> tuple[dict, dict]:
    """h마다 B 로지스틱 회귀(Train 학습)와 두 기준 임계값(Dev 겨울). d = alert_model.prepare 를 거친 Train · Dev 표."""
    models, thr_log = {}, {}
    for h in [1, 3]:
        tr = d[(d["model_set"] == "train") & (d["horizon"] == h)]
        dv = d[(d["model_set"] == "dev") & (d["horizon"] == h)]
        pre = am.ColumnTransformer([("num", am.StandardScaler(), am.NUMERIC),
                                    ("cat", am.OneHotEncoder(handle_unknown="ignore", min_frequency=20), am.CATEGORICAL)])
        m = am.make_pipeline(pre, am.LogisticRegression(class_weight="balanced", max_iter=3000, C=1.0))
        m.fit(tr[am.NUMERIC + am.CATEGORICAL], tr["y"])
        s_dev = m.predict_proba(dv[am.NUMERIC + am.CATEGORICAL])[:, 1]
        # 임계값 (alert_model.py 와 같은 규칙, Dev 겨울 행에서)
        win = dv["season"].astype(str).eq("2024-25_winter").to_numpy()
        thr80, _, _ = am.threshold_rule(dv.loc[win, "y"].to_numpy(), s_dev[win])
        warn_w = ((dv.loc[win, "warn_snow"] > 0) | (dv.loc[win, "warn_rain"] > 0)).to_numpy()
        budget = max(int(warn_w.sum()), 1)
        thr_budget = float(np.sort(s_dev[win])[::-1][budget - 1])
        models[h] = m
        thr_log[h] = {"특보와 같은 경보량": thr_budget, "재현율 80%": thr80, "winter_warning_alerts": budget}
    return models, thr_log


def alert_flags(model, thr: dict, x: pd.DataFrame) -> pd.DataFrame:
    """준비된 행 x 의 B 점수 · 두 기준 경보 · 특보 경보."""
    s = model.predict_proba(x[am.NUMERIC + am.CATEGORICAL])[:, 1]
    o = pd.DataFrame({"b_score": s}, index=x.index)
    for rule in RULES:
        o[f"b_alert_{rule}"] = s >= thr[rule]
    o["warn_alert"] = ((x["warn_snow"] > 0) | (x["warn_rain"] > 0)).to_numpy()
    return o


def load_joined(mode: str) -> tuple[pd.DataFrame, dict]:
    if mode == "test" and not LOCK_PATH.exists():
        raise RuntimeError("Test가 아직 열리지 않았습니다 (logs/kmj/final/test_opened.json 없음). Dev 모드로 돌리세요.")
    a = pd.read_parquet(A_PRED[mode])
    a["date"] = pd.to_datetime(a["date"])
    for col in ["road_id", "direction"]:
        a[col] = a[col].astype(str)
    a["target_hour"] = a["target_hour"].astype(int)
    b, thr = alert_scores(mode)
    b["target_hour"] = b["target_hour"].astype(int)
    j = a.merge(b, on=KEY, how="left", validate="one_to_one")
    info = {"a_rows": len(a), "b_matched": int(j["b_score"].notna().sum())}
    j = j[j["b_score"].notna()].copy()
    j["big"] = j["actual_ratio"] >= BIG
    j["a_flag"] = j["pred_ratio"] >= BIG
    j["block"] = np.where(j["target_hour"] < 12, "출근", "퇴근")
    j["under_min"] = (j["actual_delay_min"] - j["pred_delay_min"]).clip(lower=0)
    return j, {**info, "thresholds": thr}


def summarize(g: pd.DataFrame, b_col: str) -> dict:
    n_days = g["date"].nunique()
    big, a, b = g["big"].to_numpy(), g["a_flag"].to_numpy(), g[b_col].to_numpy()
    w = g["warn_alert"].to_numpy()
    both = a | b
    missed = big & ~a
    yy = g["y"].to_numpy() == 1

    def rec(flag, pos):
        return float((flag & pos).sum() / max(pos.sum(), 1))

    def prec(flag):
        return float((flag & big).sum() / max(flag.sum(), 1))
    return {
        "rows": len(g), "days": n_days, "big_rows": int(big.sum()), "big_share": float(big.mean()),
        "A_recall": rec(a, big), "B_recall": rec(b, big), "A_or_B_recall": rec(both, big), "warning_recall": rec(w, big),
        "A_missed_big": int(missed.sum()), "B_caught_of_A_missed": rec(b, missed),
        "A_precision": prec(a), "B_precision": prec(b), "A_or_B_precision": prec(both), "warning_precision": prec(w),
        "A_alerts_per_day": a.sum() / n_days, "B_alerts_per_day": b.sum() / n_days,
        "A_or_B_alerts_per_day": both.sum() / n_days, "warning_alerts_per_day": w.sum() / n_days,
        "A_or_B_false_per_day": (both & ~big).sum() / n_days,
        # B 자기 정답(도로 정체)으로 본 재현율도 함께
        "congested_rows": int(yy.sum()), "A_recall_congested": rec(a, yy), "B_recall_congested": rec(b, yy),
        "A_or_B_recall_congested": rec(both, yy),
    }


def scopes(j: pd.DataFrame, mode: str = "dev"):
    yield ("Test 전체" if mode == "test" else "Dev 전체"), "전체", j
    bad = j["weather_class"].eq("악천후")
    yield "전체 시즌", "악천후", j[bad]
    for season in sorted(j["season"].unique()):
        s = j["season"].eq(season)
        yield season, "전체", j[s]
        yield season, "악천후", j[s & bad]


def episodes(j: pd.DataFrame, b_col: str) -> pd.DataFrame:
    """지연 묶음 첫 시각을 3시간 전 / 1시간 전에 알렸나 (A 예측 >= 1.3, B 경보, 합친 알림, 특보)."""
    h1 = j[j["horizon"] == 1].sort_values(["road_id", "direction", "date", "target_hour"])
    prev = h1.groupby(["road_id", "direction", "date", "block"])["big"].shift(1, fill_value=False).astype(bool)
    starts = h1[h1["big"] & ~prev][["date", "target_hour", "road_id", "direction", "season", "weather_class"]]
    flags = {}
    for h in [1, 3]:
        k = j[j["horizon"] == h].set_index(["date", "target_hour", "road_id", "direction"])
        idx = pd.MultiIndex.from_frame(starts[["date", "target_hour", "road_id", "direction"]])
        for name, col in [("A", "a_flag"), ("B", b_col), ("특보", "warn_alert")]:
            flags[(name, h)] = k[col].reindex(idx).fillna(False).to_numpy().astype(bool)
    flags[("A 또는 B", 1)] = flags[("A", 1)] | flags[("B", 1)]
    flags[("A 또는 B", 3)] = flags[("A", 3)] | flags[("B", 3)]
    rows = []
    bad = starts["weather_class"].eq("악천후").to_numpy()
    summer = starts["season"].astype(str).str.contains("summer").to_numpy()
    for scope, m in [("전체", np.ones(len(starts), bool)), ("악천후", bad),
                     ("여름", summer), ("여름 · 악천후", summer & bad), ("겨울 · 악천후", ~summer & bad)]:
        for name in ["특보", "A", "B", "A 또는 B"]:
            f3, f1 = flags[(name, 3)][m], flags[(name, 1)][m]
            rows.append({"범위": scope, "알림": name, "지연 묶음": int(m.sum()),
                         "3시간 전": float(f3.mean()) if m.any() else np.nan,
                         "1시간 전에야": float((~f3 & f1).mean()) if m.any() else np.nan,
                         "놓침": float((~f3 & ~f1).mean()) if m.any() else np.nan})
    return pd.DataFrame(rows)


def figure(summary: pd.DataFrame, path: Path, mode: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for name in ["Malgun Gothic", "NanumGothic", "AppleGothic", "Noto Sans CJK KR", "WenQuanYi Zen Hei"]:
        if any(name == f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False
    rule = RULES[0]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.05, 1]})

    # 왼쪽: 악천후 큰 지연, h=3 - A가 잡은 것 / A가 놓쳤지만 B가 잡은 것 / 둘 다 놓침
    ax = axes[0]
    s = summary[(summary["rule"] == rule) & (summary["scope_weather"] == "악천후") & (summary["scope_season"] == "전체 시즌")]
    labels, a_part, b_part = [], [], []
    for h in [3, 1]:
        r = s[s["horizon"] == h].iloc[0]
        labels.append(f"{h}시간 전 예측")
        a_part.append(r["A_recall"])
        b_part.append(r["A_or_B_recall"] - r["A_recall"])
    y = np.arange(len(labels))
    ax.barh(y, a_part, color="#4C78A8", label="A 예측이 1.3배 이상이라고 함")
    ax.barh(y, b_part, left=a_part, color="#F58518", label="A는 놓쳤지만 B 경보가 울림")
    for i in range(len(labels)):
        ax.text(a_part[i] / 2, i, f"{a_part[i]:.0%}", ha="center", va="center", color="white", fontsize=11)
        ax.text(a_part[i] + b_part[i] / 2, i, f"+{b_part[i]:.0%}", ha="center", va="center", color="white", fontsize=11)
        ax.text(a_part[i] + b_part[i] + 0.01, i, f"합쳐서 {a_part[i] + b_part[i]:.0%}", va="center", fontsize=10)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("악천후 때 큰 지연(평소 1.3배 이상)을 미리 알린 비율", fontsize=11)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=9, frameon=False)
    ax.invert_yaxis()

    # 오른쪽: 같은 악천후 시간에서 재현율 · 정밀도 (특보 / A / B / 합침). 점 옆 숫자 = 하루 알림 수
    ax = axes[1]
    colors = {"특보": "#9D9D9D", "A": "#4C78A8", "B": "#F58518", "A_or_B": "#54A24B"}
    names = {"특보": "특보", "A": "A 예측", "B": "B 경보", "A_or_B": "A + B"}
    for h, marker in [(1, "o"), (3, "s")]:
        r = s[s["horizon"] == h].iloc[0]
        for k in ["특보", "A", "B", "A_or_B"]:
            pre = "warning" if k == "특보" else k
            x_, y_ = r[f"{pre}_recall"], r[f"{pre}_precision"]
            ax.scatter(x_, y_, s=90, marker=marker, color=colors[k], zorder=3,
                       label=f"{names[k]}" if h == 1 else None)
            if k in ("특보", "A_or_B", "A"):      # B는 A + B와 거의 겹쳐서 숫자를 생략 (표에 있음)
                ax.annotate(f"{r[f'{pre}_alerts_per_day']:.0f}개/일", (x_, y_), textcoords="offset points",
                            xytext=(8, -14 if k == "A_or_B" else 4), fontsize=8.5, color="#444")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.8)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("재현율: 큰 지연 가운데 미리 알린 비율")
    ax.set_ylabel("정밀도: 알림 가운데 실제 큰 지연")
    ax.set_title("악천후 시간 · 알림별 재현율과 정밀도 (● 1시간 전, ■ 3시간 전)\n숫자 = 악천후 날 하루 알림 수 (도로 · 방향 × 시각 칸)", fontsize=10)
    ax.legend(fontsize=9, frameon=False, loc="upper right")
    ax.grid(alpha=0.3)
    for a_ in axes:
        a_.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"예측(A) + 경보(B) 통합 평가 · {'Dev 2024-25 겨울 + 2025 여름' if mode == 'dev' else 'Test'} · B 기준: {rule}",
                 fontsize=10, color="#555")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="Test를 연 뒤 같은 방식으로 본다")
    ap.add_argument("--out", type=Path, help="결과 폴더를 바꿀 때 (기본: outputs/tables/ljh/combined)")
    args = ap.parse_args()
    mode = "test" if args.test else "dev"
    t0 = time.time()
    table_dir = args.out or TABLE_DIR
    fig_dir = args.out or FIG_DIR
    j, info = load_joined(mode)

    rows, sizes, eps, mins = [], [], [], []
    for rule in RULES:
        b_col = f"b_alert_{rule}"
        for h in [1, 3]:
            jh = j[j["horizon"] == h]
            for season, weather, g in scopes(jh, mode):
                rows.append({"rule": rule, "horizon": h, "scope_season": season, "scope_weather": weather,
                             **summarize(g, b_col)})
            bad = jh[jh["weather_class"].eq("악천후") & jh["big"]]
            for lab, g in bad.groupby(pd.cut(bad["actual_ratio"], [BIG, 1.6, np.inf], right=False,
                                             labels=["1.3~1.6배", "1.6배 이상"]), observed=True):
                missed = g[~g["a_flag"]]
                sizes.append({"rule": rule, "horizon": h, "실제 지연": lab, "행": len(g),
                              "A 예측 평균 비율": g["pred_ratio"].mean(), "실제 평균 비율": g["actual_ratio"].mean(),
                              "A 잡음": g["a_flag"].mean(), "B 잡음": g[b_col].mean(),
                              "A 또는 B": (g["a_flag"] | g[b_col]).mean(),
                              "A 놓친 것 중 B": missed[b_col].mean() if len(missed) else np.nan})
            for weather in ["전체", "악천후"]:
                g = jh if weather == "전체" else jh[jh["weather_class"].eq("악천후")]
                gb = g[g["big"]]
                tot = gb["under_min"].sum()
                mins.append({"rule": rule, "horizon": h, "범위": weather, "큰 지연 행": len(gb),
                             "A가 덜 예측한 분 합": tot, "평균 덜 예측한 분": gb["under_min"].mean(),
                             "그중 B 경보 칸 몫": gb.loc[gb[b_col], "under_min"].sum() / max(tot, 1e-9),
                             "B 경보 칸 평균 덜 예측 분": gb.loc[gb[b_col], "under_min"].mean(),
                             "B 경보 없는 칸 평균 덜 예측 분": gb.loc[~gb[b_col], "under_min"].mean()})
        eps.append(episodes(j, b_col).assign(rule=rule))

    summary = pd.DataFrame(rows)
    size = pd.DataFrame(sizes)
    ep = pd.concat(eps, ignore_index=True)
    mn = pd.DataFrame(mins)
    table_dir.mkdir(parents=True, exist_ok=True)
    summary.round(4).to_csv(table_dir / f"combined_{mode}_summary.csv", index=False, encoding="utf-8-sig")
    size.round(4).to_csv(table_dir / f"combined_{mode}_by_size.csv", index=False, encoding="utf-8-sig")
    ep.round(4).to_csv(table_dir / f"combined_{mode}_episodes.csv", index=False, encoding="utf-8-sig")
    mn.round(4).to_csv(table_dir / f"combined_{mode}_minutes.csv", index=False, encoding="utf-8-sig")
    figure(summary, fig_dir / f"combined_{mode}_v1.png", mode)

    log = {"run_at": datetime.now(KST).isoformat(timespec="seconds"), "mode": mode, "big_ratio": BIG,
           **info, "rows": len(j), "seconds": round(time.time() - t0, 1)}
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / f"combined_{mode}.json").write_text(json.dumps(log, ensure_ascii=False, indent=1, default=str),
                                                   encoding="utf-8")
    pd.set_option("display.width", 250)
    cols = ["rule", "horizon", "scope_season", "scope_weather", "big_rows", "A_recall", "B_recall", "A_or_B_recall",
            "warning_recall", "warning_precision", "warning_alerts_per_day", "B_caught_of_A_missed", "A_precision", "B_precision", "A_or_B_precision",
            "A_alerts_per_day", "B_alerts_per_day", "A_or_B_alerts_per_day"]
    print(summary[cols].round(3).to_string(index=False))
    print(size.round(3).to_string(index=False))
    print(ep.round(3).to_string(index=False))
    print(mn.round(3).to_string(index=False))
    print(json.dumps(log, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
