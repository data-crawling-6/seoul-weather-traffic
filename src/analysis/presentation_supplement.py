"""[정희] 발표 전 보완: 통제로 빈 속도(결측) 확인 · 비 반복 도로 근거 한 표 (보충 분석, 공식 결과 아님)

왜
  통제된 도로는 택시 · 검지기 속도가 비어서 정답(정체 · 통행시간 비율)에서 빠진다.
  이것이 '악천후 지연이 작게 나온 이유'인지, 얼마나 자주 일어나는지 숫자로 확인한다.
  Q2(어디서 반복되나)는 비 · 도시고속도로가 가장 단단하므로, 반복 취약 도로 · 공식 통제 공지 · 뉴스를 한 표로 묶는다.

입력 (모두 이미 만든 표, 새 수집 없음)
  data/shared/{train_dev,holdout}/road_congestion_length_*.parquet  (B 정체 정답, 평일 출퇴근 도로 · 방향 × 시간)
  data/shared/train_dev/vulnerable_roads_train_dev.csv              (B 반복 취약 도로, Train · Dev로 고름)
  outputs/tables/ljh/notice_closure/closure_events.csv · closure_roads.csv  (TOPIS 공지 날씨 통제, notice_closure.py)
  data/derived/naver_news/news_road_candidates_*.csv                (C 뉴스 도로 후보, 가장 최근 파일)
  outputs/tables/ljh/test_open/vulnerable_test_check.csv            (반복 취약 도로 Test 확인)

① 결측 확인
  도로 · 방향 × 시간 한 행의 '결측 길이 비율'(속도가 빈 링크 길이 ÷ 도로 길이)을 날씨 구분 · 도로 유형 · 세트별로 센다.
  정체 정답은 링크가 하나라도 비면 빈값이다(link_baseline.py, is_complete). 그 수는 label_blank_rows 열에 센다.
  도로 길이의 50% 이상이 빈 행은 '도로 대부분이 빈 시간'(통제 · 수집 중단 의심)으로 보고, 이런 행이 있었던 도로 · 날짜를 모아
  같은 날 같은 도로에 TOPIS 날씨 통제 공지가 있었는지 붙인다.
  Test(2025~26 겨울 · 2026 여름)는 12/5에 이미 열었다. 여기서는 모델을 평가하지 않고 결측을 세기만 한다.

② 비 반복 도로 근거
  도로 단위로 묶는다(방향은 '취약 방향' 열에 적는다). 반복 취약(비) 도로이거나, 공지 통제 · 뉴스 후보가 하나라도 있는 도로만 남긴다.
  뉴스는 C가 기사 제목에서 도로를 찾은 후보다(악천후일 ±1일 검색이라 날씨 기사에 치우침).
  news_articles는 고유 기사 수, news_days는 기사가 연결된 악천후 사건 날짜 수(기사 하나가 여러 날에 연결될 수 있다).

실행
  python src/analysis/presentation_supplement.py
결과
  outputs/tables/ljh/supplement/missing_by_weather.csv · missing_lift.csv · missing_road_days.csv · q2_rain_evidence.csv
  logs/ljh/supplement/supplement.json
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.io_utils import add_model_set  # noqa: E402

KST = timezone(timedelta(hours=9))
SHARED = ROOT / "data" / "shared"
CONG_PATHS = [
    SHARED / "train_dev" / "road_congestion_length_train_dev.parquet",
    SHARED / "holdout" / "road_congestion_length_holdout.parquet",
]
VULN_PATH = SHARED / "train_dev" / "vulnerable_roads_train_dev.csv"
ROADS_PATH = ROOT / "config" / "roads.csv"
NOTICE_DIR = ROOT / "outputs" / "tables" / "ljh" / "notice_closure"
NEWS_DIR = ROOT / "data" / "derived" / "naver_news"
VULN_TEST_PATH = ROOT / "outputs" / "tables" / "ljh" / "test_open" / "vulnerable_test_check.csv"
OUT_DIR = ROOT / "outputs" / "tables" / "ljh" / "supplement"
LOG_DIR = ROOT / "logs" / "ljh" / "supplement"

BLANK_RATIO = 0.5  # 도로 길이의 절반 이상이 빈 시간 = '도로 대부분이 빈 시간' (정답 빈값 기준은 링크 하나라도 빔)
SET_ORDER = ["train", "dev", "test"]
CONG_COLS = [
    "date", "hour", "season", "road_id", "direction", "function_type",
    "weather_group", "missing_length_ratio", "is_congested",
]


# ---------------------------------------------------------------- ① 결측
def load_congestion() -> pd.DataFrame:
    frames = [pd.read_parquet(p, columns=CONG_COLS) for p in CONG_PATHS]
    df = pd.concat(frames, ignore_index=True)
    df = add_model_set(df, include_test=True)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    for col in ("road_id", "direction", "function_type"):
        df[col] = df[col].astype(str)
    return df


def missing_by_weather(df: pd.DataFrame) -> pd.DataFrame:
    """세트 × 날씨 × 도로 유형(+ 전체)별 결측 요약."""
    base = df.assign(
        any_missing=df["missing_length_ratio"] > 0,
        blank=df["missing_length_ratio"] >= BLANK_RATIO,
        label_blank=df["is_congested"].isna(),
    )
    parts = []
    for ftype, part in [("전체", base)] + list(base.groupby("function_type")):
        g = part.groupby(["model_set", "weather_group"]).agg(
            rows=("missing_length_ratio", "size"),
            mean_missing_ratio=("missing_length_ratio", "mean"),
            share_any_missing=("any_missing", "mean"),
            blank_rows=("blank", "sum"),
            share_blank=("blank", "mean"),
            label_blank_rows=("label_blank", "sum"),
        ).reset_index()
        g.insert(2, "function_type", ftype)
        parts.append(g)
    out = pd.concat(parts, ignore_index=True)
    out["model_set"] = pd.Categorical(out["model_set"], SET_ORDER, ordered=True)
    return out.sort_values(["function_type", "model_set", "weather_group"]).reset_index(drop=True)


def missing_lift(summary: pd.DataFrame) -> pd.DataFrame:
    """악천후의 '50% 이상 빈 행' 비율이 맑음의 몇 배인지 (세트 · 도로 유형별)."""
    rows = []
    for (ftype, mset), part in summary.groupby(["function_type", "model_set"], observed=True):
        by = part.set_index("weather_group")
        if "악천후" not in by.index or "맑음" not in by.index:
            continue
        bad, clear = by.loc["악천후"], by.loc["맑음"]
        rows.append({
            "function_type": ftype,
            "model_set": mset,
            "bad_rows": int(bad["rows"]),
            "bad_blank_rows": int(bad["blank_rows"]),
            "bad_share_blank": bad["share_blank"],
            "clear_share_blank": clear["share_blank"],
            "lift_blank": bad["share_blank"] / clear["share_blank"] if clear["share_blank"] > 0 else float("nan"),
        })
    return pd.DataFrame(rows)


def explode_notice_roads(events: pd.DataFrame) -> pd.DataFrame:
    """공지 한 줄의 road_ids('R005|R006')를 도로 한 줄씩으로 편다."""
    ev = events.copy()
    ev["road_id"] = ev["road_ids"].astype(str).str.split("|")
    ev = ev.explode("road_id")
    ev["road_id"] = ev["road_id"].str.strip()
    ev["date"] = pd.to_datetime(ev["date"]).dt.normalize()
    return ev[ev["road_id"].str.match(r"^R\d{3}$", na=False)]


def missing_road_days(df: pd.DataFrame, events: pd.DataFrame, road_names: pd.Series) -> pd.DataFrame:
    """50% 이상 빈 행이 있었던 도로 · 날짜. 같은 날 같은 도로의 날씨 통제 공지를 붙인다."""
    blank = df[df["missing_length_ratio"] >= BLANK_RATIO]
    if blank.empty:
        return pd.DataFrame()
    agg = blank.groupby(["date", "model_set", "road_id", "function_type"]).agg(
        blank_rows=("hour", "size"),
        hours=("hour", lambda s: " · ".join(str(h) for h in sorted(set(int(x) for x in s)))),
        directions=("direction", lambda s: " · ".join(sorted(set(s)))),
        weather=("weather_group", lambda s: " · ".join(sorted(set(s)))),
    ).reset_index()
    agg["road_name"] = agg["road_id"].map(road_names)
    ev = explode_notice_roads(events)
    ev = ev[ev["stage"].isin(["통제", "해제"])]
    titles = ev.groupby(["date", "road_id"])["title"].apply(lambda s: " / ".join(s.head(2))).rename("notice_titles")
    agg = agg.merge(titles.reset_index(), on=["date", "road_id"], how="left")
    agg["notice_closure"] = agg["notice_titles"].notna()
    agg["bad_weather"] = agg["weather"].str.contains("악천후")
    agg["model_set"] = pd.Categorical(agg["model_set"], SET_ORDER, ordered=True)
    cols = ["date", "model_set", "road_id", "road_name", "function_type", "directions", "hours",
            "blank_rows", "weather", "bad_weather", "notice_closure", "notice_titles"]
    return agg[cols].sort_values(["date", "road_id"]).reset_index(drop=True)


# ---------------------------------------------------------------- ② 비 반복 도로 근거
def latest_news_candidates() -> Path | None:
    files = sorted(NEWS_DIR.glob("news_road_candidates_*.csv"))
    return files[-1] if files else None


def news_by_road(news: pd.DataFrame) -> pd.DataFrame:
    """도로별 뉴스 후보: 기사 수(고유 article_id) · 사건 날짜 수 · 날짜 목록."""
    if news.empty:
        return pd.DataFrame(columns=["road_id", "news_articles", "news_days", "news_dates"])
    news = news.copy()
    news["event_date"] = pd.to_datetime(news["event_date"]).dt.strftime("%Y-%m-%d")
    return news.groupby("road_id").agg(
        news_articles=("article_id", "nunique"),
        news_days=("event_date", "nunique"),
        news_dates=("event_date", lambda s: " · ".join(sorted(set(s)))),
    ).reset_index()


def q2_rain_evidence(vuln: pd.DataFrame, closure_roads: pd.DataFrame, news: pd.DataFrame,
                     blank_days: pd.DataFrame, roads: pd.DataFrame) -> pd.DataFrame:
    rain = vuln[vuln["type"] == "rain"].copy()
    rain_v = rain[rain["is_vulnerable"].astype(bool)]
    by_road = rain.groupby("road_id").agg(
        best_hit_share=("hit_share", "max"),
        median_event_ratio=("median_event_ratio", "max"),
    ).reset_index()
    vdirs = rain_v.groupby("road_id")["direction"].apply(lambda s: " · ".join(sorted(s))).rename("vulnerable_dirs")
    by_road = by_road.merge(vdirs.reset_index(), on="road_id", how="left")
    by_road["vulnerable"] = by_road["vulnerable_dirs"].notna()

    cr = closure_roads[closure_roads["kind"] == "rain"][
        ["road_id", "days", "days_pre", "days_study", "events"]
    ].rename(columns={"days": "notice_days", "days_pre": "notice_days_pre",
                      "days_study": "notice_days_study", "events": "notice_events"})
    out = by_road.merge(cr, on="road_id", how="left").merge(news_by_road(news), on="road_id", how="left")

    if not blank_days.empty:
        bd = blank_days[blank_days["bad_weather"]].groupby("road_id").agg(
            bad_weather_blank_days=("date", "nunique")).reset_index()
        out = out.merge(bd, on="road_id", how="left")
    else:
        out["bad_weather_blank_days"] = 0
    for col in ["notice_days", "notice_days_pre", "notice_days_study", "notice_events",
                "news_articles", "news_days", "bad_weather_blank_days"]:
        out[col] = out[col].fillna(0).astype(int)
    out["news_dates"] = out["news_dates"].fillna("")
    out = out.merge(roads[["road_id", "road_name", "function_type"]], on="road_id", how="left")
    out["sources"] = (
        out["vulnerable"].astype(int)
        + (out["notice_days"] > 0).astype(int)
        + (out["news_articles"] > 0).astype(int)
    )
    keep = out[(out["vulnerable"]) | (out["notice_days"] > 0) | (out["news_articles"] > 0)]
    cols = ["road_id", "road_name", "function_type", "vulnerable", "vulnerable_dirs", "best_hit_share",
            "median_event_ratio", "notice_days", "notice_days_pre", "notice_days_study", "notice_events",
            "news_articles", "news_days", "news_dates", "bad_weather_blank_days", "sources"]
    return keep[cols].sort_values(["sources", "vulnerable", "notice_days", "news_articles"],
                                  ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- 실행
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    roads = pd.read_csv(ROADS_PATH, encoding="utf-8-sig")
    road_names = roads.set_index("road_id")["road_name"]

    cong = load_congestion()
    summary = missing_by_weather(cong)
    lift = missing_lift(summary)
    events = pd.read_csv(NOTICE_DIR / "closure_events.csv", encoding="utf-8-sig")
    blank_days = missing_road_days(cong, events, road_names)

    vuln = pd.read_csv(VULN_PATH, encoding="utf-8-sig")
    closure_roads = pd.read_csv(NOTICE_DIR / "closure_roads.csv", encoding="utf-8-sig")
    news_path = latest_news_candidates()
    news = pd.read_csv(news_path, encoding="utf-8-sig") if news_path else pd.DataFrame()
    q2 = q2_rain_evidence(vuln, closure_roads, news, blank_days, roads)

    summary.to_csv(OUT_DIR / "missing_by_weather.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    lift.to_csv(OUT_DIR / "missing_lift.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    blank_days.to_csv(OUT_DIR / "missing_road_days.csv", index=False, encoding="utf-8-sig")
    q2.to_csv(OUT_DIR / "q2_rain_evidence.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

    total = summary[summary["function_type"] == "전체"]
    vt = pd.read_csv(VULN_TEST_PATH, encoding="utf-8-sig") if VULN_TEST_PATH.exists() else pd.DataFrame()
    bad_days = blank_days[blank_days["bad_weather"]] if not blank_days.empty else blank_days
    log = {
        "run_at": datetime.now(KST).isoformat(timespec="seconds"),
        "note": "보충 분석(공식 결과 아님). Test는 12/5에 열린 뒤 결측을 세기만 함",
        "rows": int(len(cong)),
        "blank_ratio": BLANK_RATIO,
        "share_blank_by_set_weather": {
            f"{r.model_set}/{r.weather_group}": round(float(r.share_blank), 6) for r in total.itertuples()
        },
        "blank_road_days": int(len(blank_days)),
        "blank_road_days_bad_weather": int(len(bad_days)),
        "blank_road_days_bad_weather_with_notice": int(bad_days["notice_closure"].sum()) if len(bad_days) else 0,
        "q2_roads": int(len(q2)),
        "q2_roads_all_three_sources": int((q2["sources"] == 3).sum()),
        "vulnerable_test_check": vt.to_dict("records"),
        "news_file": news_path.name if news_path else None,
        "outputs": [str(p.relative_to(ROOT)) for p in sorted(OUT_DIR.glob("*.csv"))],
    }
    (LOG_DIR / "supplement.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in log.items() if k != "vulnerable_test_check"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
