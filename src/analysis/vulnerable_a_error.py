"""
반복 취약 도로에서 A 예측이 더 작게 나오나, 그 차이를 B 경보가 메우나 (B 보충 분석, Dev · Test)

A의 final_eval 지표에도 '취약도로' 구분이 있지만, 비 목록 도로를 눈 오는 날에도 섞어 세고 오차 크기(MAE)만 본다.
여기서는
  - 비 목록은 비 악천후 시간에, 눈 목록은 눈 악천후 시간에만 맞춰 본다 (목록을 정한 방식과 같게)
  - 오차 크기 대신 '덜 예측한 정도' = 실제 비율 - 예측 비율 (양수면 A가 덜 막힌다고 봄)
  - 같은 계절 맑은 날의 같은 비교를 빼서 (이중 차이) '원래 큰 도로라 오차가 큰 것'을 걷어 낸다
  - 날짜 단위 부트스트랩 95% 구간
  - 큰 지연(실제 1.3배 이상)을 A가 알린 비율, A + B('특보와 같은 경보량')가 알린 비율

목록: data/shared/train_dev/vulnerable_roads_train_dev.csv (Train + Dev로 정함, 비 9 · 눈 8). Test로 다시 고르지 않는다.
A 예측: 팀 공유 파일 (Dev = Train 학습, Test = Train + Dev 학습). B 경보: combined_eval.py 와 같은 모델 · 임계값.
판정 (돌리기 전에 정함): Test 이중 차이의 95% 구간이 0보다 크면 '취약 도로에서 A가 더 작게 예측한다'.
  (A의 지표 표에서 취약 도로 악천후 MAE가 크다는 건 먼저 봤다. 덜 예측한 쪽인지 · 맑은 날 대비인지는 이 계산이 처음)

실행
  python src/analysis/vulnerable_a_error.py
결과
  outputs/tables/ljh/a_vulnerable/a_vulnerable_summary.csv · a_vulnerable_did.csv · a_vulnerable_roads.csv
  outputs/figures/ljh/a_vulnerable/a_vulnerable_v1.png, logs/ljh/a_vulnerable/a_vulnerable.json
"""
from __future__ import annotations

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
from src.analysis import combined_eval as ce  # noqa: E402

KST = timezone(timedelta(hours=9))
VULN_PATH = ROOT / "data" / "shared" / "train_dev" / "vulnerable_roads_train_dev.csv"
TABLE_DIR = ROOT / "outputs" / "tables" / "ljh" / "a_vulnerable"
FIG_DIR = ROOT / "outputs" / "figures" / "ljh" / "a_vulnerable"
LOG_DIR = ROOT / "logs" / "ljh" / "a_vulnerable"
B_COL = "b_alert_특보와 같은 경보량"
KINDS = {"비": "summer", "눈": "winter"}       # 목록 종류 → 맑은 날 대조 계절
N_BOOT, SEED = 2000, 0


def lists() -> dict[str, set]:
    v = pd.read_csv(VULN_PATH, encoding="utf-8-sig")
    v = v[v["is_vulnerable"].astype(bool)]
    return {k: set(g["road_id"].astype(str) + "|" + g["direction"].astype(str)) for k, g in v.groupby("type_name")}


def cells(j: pd.DataFrame, kind: str, listed: set) -> pd.DataFrame:
    """그 종류의 악천후 시간 + 같은 계절 맑은 시간, 목록 · 나머지 표시"""
    key = j["road_id"].astype(str) + "|" + j["direction"].astype(str)
    bad = j["weather_class"].eq("악천후") & j["weather_kind"].astype(str).eq(kind)
    clear = j["weather_class"].eq("맑음") & j["season"].astype(str).str.contains(KINDS[kind])
    g = j[bad | clear].copy()
    g["weather"] = np.where(bad[bad | clear], "악천후", "맑음")
    g["group"] = np.where(key[bad | clear].isin(listed), "목록", "나머지")
    g["gap"] = g["actual_ratio"] - g["pred_ratio"]
    g["under_min"] = g["actual_delay_min"] - g["pred_delay_min"]
    return g


def summary_rows(g: pd.DataFrame) -> list[dict]:
    rows = []
    for (w, grp), x in g.groupby(["weather", "group"]):
        big, a, b = x["big"].to_numpy(), x["a_flag"].to_numpy(), x[B_COL].to_numpy().astype(bool)
        missed = big & ~a
        rows.append({"weather": w, "group": grp, "rows": len(x), "days": x["date"].nunique(),
                     "도로·방향": x[["road_id", "direction"]].drop_duplicates().shape[0],
                     "실제 평균": x["actual_ratio"].mean(), "A 예측 평균": x["pred_ratio"].mean(),
                     "덜 예측(비율)": x["gap"].mean(), "덜 예측(분)": x["under_min"].mean(),
                     "MAE 분": x["abs_error_min"].mean(), "큰 지연 칸": int(big.sum()),
                     "큰 지연 A 재현율": (big & a).sum() / max(big.sum(), 1),
                     "큰 지연 A+B 재현율": (big & (a | b)).sum() / max(big.sum(), 1),
                     "A 놓친 것 중 B": (missed & b).sum() / max(missed.sum(), 1),
                     "B 경보 칸 하루": b.sum() / max(x["date"].nunique(), 1)})
    return rows


def did(g: pd.DataFrame) -> dict:
    """(악천후 목록 - 악천후 나머지) - (맑음 목록 - 맑음 나머지), 덜 예측(비율). 날짜 단위 부트스트랩"""
    def by_day(x):
        s = x.groupby(["date", "group"])["gap"].agg(["sum", "count"]).unstack("group", fill_value=0)
        return s
    parts = {w: by_day(g[g["weather"] == w]) for w in ["악천후", "맑음"]}

    def diff(s):
        return s[("sum", "목록")].sum() / s[("count", "목록")].sum() - s[("sum", "나머지")].sum() / s[("count", "나머지")].sum()

    def diff_arr(s, idx):
        sl, cl = s[("sum", "목록")].to_numpy()[idx].sum(1), s[("count", "목록")].to_numpy()[idx].sum(1)
        sr, cr = s[("sum", "나머지")].to_numpy()[idx].sum(1), s[("count", "나머지")].to_numpy()[idx].sum(1)
        return sl / np.maximum(cl, 1) - sr / np.maximum(cr, 1)
    rng = np.random.default_rng(SEED)
    boots = {}
    for w, s in parts.items():
        idx = rng.integers(0, len(s), size=(N_BOOT, len(s)))
        boots[w] = diff_arr(s, idx)
    d_bad, d_clear = diff(parts["악천후"]), diff(parts["맑음"])
    bb = boots["악천후"]
    dd = boots["악천후"] - boots["맑음"]
    return {"악천후 차이": d_bad, "악천후 lo": np.quantile(bb, 0.025), "악천후 hi": np.quantile(bb, 0.975),
            "맑음 차이": d_clear, "이중 차이": d_bad - d_clear,
            "이중 lo": np.quantile(dd, 0.025), "이중 hi": np.quantile(dd, 0.975),
            "악천후 날짜": len(parts["악천후"])}


def road_rows(g: pd.DataFrame) -> pd.DataFrame:
    x = g[(g["group"] == "목록")]
    t = x.groupby(["road_name", "direction", "weather"]).agg(rows=("gap", "size"), 실제=("actual_ratio", "mean"),
                                                             예측=("pred_ratio", "mean"), 덜예측=("gap", "mean"),
                                                             덜예측_분=("under_min", "mean")).reset_index()
    return t


def figure(did_tab: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for name in ["Malgun Gothic", "AppleGothic", "NanumGothic"]:
        if any(name in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False
    d = did_tab[did_tab["horizon"] == 3].copy()
    d["label"] = d["kind"] + " 목록\n" + d["set"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = np.arange(len(d))[::-1]
    col = np.where(d["set"] == "Test", "#257de0", "#9c9c9c")
    ax.errorbar(d["이중 차이"] * 100, y, xerr=[(d["이중 차이"] - d["이중 lo"]) * 100, (d["이중 hi"] - d["이중 차이"]) * 100],
                fmt="none", ecolor=col, elinewidth=2)
    ax.scatter(d["이중 차이"] * 100, y, color=col, zorder=3)
    ax.axvline(0, color="#191919", lw=0.8)
    ax.set_yticks(y, d["label"])
    ax.set_xlabel("취약 도로가 나머지보다 더 덜 예측된 정도 (%p, 맑은 날 차이를 뺌)")
    ax.set_title("A 예측은 반복 취약 도로에서 지연을 더 작게 본다 (h=3, 95% 구간)", loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.005, "덜 예측 = 실제 비율 - 예측 비율. 비 목록은 비 악천후 · 여름 맑음, 눈 목록은 눈 악천후 · 겨울 맑음. 날짜 단위 부트스트랩 2000회.",
             fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    L = lists()
    summ, dids, roads = [], [], []
    for mode in ["dev", "test"]:        # dev 먼저 (test 는 읽기 함수를 바꾼다)
        j, _ = ce.load_joined(mode)
        name = "Dev" if mode == "dev" else "Test"
        for kind in KINDS:
            for h in [1, 3]:
                g = cells(j[j["horizon"] == h], kind, L[kind])
                tag = {"set": name, "kind": kind, "horizon": h}
                summ += [{**tag, **r} for r in summary_rows(g)]
                dids.append({**tag, **did(g)})
                if h == 3:
                    roads.append(road_rows(g).assign(**tag))
        print(mode, "done", round(time.perf_counter() - t0), flush=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    summ, dids, roads = pd.DataFrame(summ), pd.DataFrame(dids), pd.concat(roads, ignore_index=True)
    dids["판정"] = np.where(dids["이중 lo"] > 0, "더 작게 예측", np.where(dids["이중 hi"] < 0, "더 크게 예측", "차이 확인 못 함"))
    summ.round(4).to_csv(TABLE_DIR / "a_vulnerable_summary.csv", index=False, encoding="utf-8-sig")
    dids.round(4).to_csv(TABLE_DIR / "a_vulnerable_did.csv", index=False, encoding="utf-8-sig")
    roads.round(4).to_csv(TABLE_DIR / "a_vulnerable_roads.csv", index=False, encoding="utf-8-sig")
    print(dids.round(3).to_string(index=False))
    print(summ[summ["horizon"] == 3].round(3).to_string(index=False))
    figure(dids, FIG_DIR / "a_vulnerable_v1.png")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "a_vulnerable.json").write_text(json.dumps({
        "run_at": datetime.now(KST).isoformat(timespec="seconds"), "lists": {k: sorted(v) for k, v in L.items()},
        "judged": dids[["set", "kind", "horizon", "판정"]].to_dict("records"),
        "seconds": round(time.perf_counter() - t0, 1)}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
