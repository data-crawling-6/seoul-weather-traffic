"""확인용: LightGBM으로 3단계 vs 5단계 (같은 입력, 같은 설정, Dev만). 판정 함수는 A의 final_eval 그대로"""
import sys, time
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.analysis import prediction as p
from src.analysis import final_eval as fe
import lightgbm as lgb

CAT = p.CATBOOST_CATEGORICAL
def frame(x, cols, cats=None):
    out = x[cols].copy()
    for c in [c for c in CAT if c in cols]:
        out[c] = pd.Categorical(out[c].astype(str), categories=cats[c] if cats else None)
    for c in set(p.FLAG_COLS) & set(cols):
        out[c] = out[c].astype(int)
    for c in set(p.WATER_FLAGS) & set(cols):
        out[c] = out[c].astype("float64")
    return out

f = fe.load_all(include_test=False)
fit, ev = fe.split(f, open_test=False)
assert (ev["model_set"] == "dev").all()
for seed in [0, 1]:
    for st, cols in [("3", p.FEATURES), ("5", p.FEATURES_5)]:
        s = time.perf_counter()
        X = frame(fit, cols)
        cats = {c: X[c].cat.categories for c in CAT if c in cols}
        m = lgb.LGBMRegressor(n_estimators=800, learning_rate=0.08, num_leaves=63, max_depth=6,
                              objective="regression", random_state=seed, verbose=-1,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8)
        m.fit(X, fit[p.TARGET])
        ev[f"pred_L{st}_s{seed}"] = m.predict(frame(ev, cols, cats))
        print(st, seed, round(time.perf_counter() - s, 1), flush=True)
h3 = ev.loc[ev["horizon"] == 3]
bad, clear = h3.loc[h3["weather_class"] == p.BAD_CLASS], h3.loc[h3["weather_class"] == "맑음"]
rows = []
for seed in [0, 1]:
    b, n = f"pred_L3_s{seed}", f"pred_L5_s{seed}"
    lo, hi = fe.event_bootstrap(bad, b, n)
    rows.append({"모델": f"LightGBM 시드{seed}: 5 vs 3", "bad_mae_base": fe.mae_min(bad, b), "bad_mae": fe.mae_min(bad, n),
                 "bad_change": fe.mae_min(bad, n) / fe.mae_min(bad, b) - 1, "lo": lo, "hi": hi,
                 "clear_mae_base": fe.mae_min(clear, b), "clear_mae": fe.mae_min(clear, n),
                 "clear_change": fe.mae_min(clear, n) / fe.mae_min(clear, b) - 1})
r = pd.DataFrame(rows)
r.round(4).to_csv(ROOT / "outputs/tables/ljh/why10/b_lgbm_check.csv", index=False, encoding="utf-8-sig")
print(r.round(4).to_string())
