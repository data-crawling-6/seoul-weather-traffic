"""[정희] TOPIS 공지사항으로 본 날씨 통제 도로 (보충 분석, 공식 결과 아님)

입력
  data/raw/topis_notice/notice_all.csv   (crawling/topis_notice.py, 2015-10 ~ 지금 공지 전체)
  config/roads.csv · config/road_aliases.csv  (C 의 도로 별칭 사전, crawling/naver_news.py 와 같은 것)
  data/shared/train_dev/vulnerable_roads_train_dev.csv  (B 반복 취약 도로, Train · Dev 로 고른 것)

1단계 날씨 통제 공지 고르기 (돌리기 전에 정함)
  제목 + 본문에 날씨 단어가 있고(비: 침수 · 수위 · 호우 · 폭우 · 강우 · 홍수 · 범람 / 눈: 폭설 · 대설 · 강설 · 적설 · 결빙 ·
  빙판 · 제설 · 눈길), 통제 단어(통제 · 차단 · 진입 금지 · 운행 제한 · 우회)가 있고, 분석 도로 90개 중 하나 이상이 나오는 글.
  버스안내(0202) · 기상안내(0204)는 뺀다 (버스 우회 · 특보 안내라 도로 통제 기록이 아니다).
  날씨 단어가 있어도 집회 · 행사 · 쿨링로드 · 공사 · 함몰 응급복구 글은 뺀다.
  날씨 단어가 없는 통제 · 해제 공지는 제목의 도로가 같은 도로의 날씨 통제 공지 ±1일 안에 있을 때만 같은 사건으로 넣는다.
  공지마다 단계(예정 · 통제 · 해제)를 붙이고, 통제일은 실제 통제 · 해제 공지로만 센다 ('통제예정'만 있는 날은 뺀다).
  도로 이름은 C 의 별칭 사전으로 찾고, '종로구'처럼 뒤에 구 · 동 · 역 · ○가가 붙은 경우는 도로로 세지 않는다.
  통제 대상은 제목에 나온 도로를 먼저 쓰고, 제목에 없을 때만 본문에서 찾는다. '우회' 앞뒤에만 나온 도로는 우회로라 뺀다.

① 반복 취약 도로와 공식 통제 기록이 겹치나
  도로마다 날씨 통제 공지가 있었던 날 수와 사건 수(하루 안에 이어진 날은 한 번)를 센다
  (전체 · 연구 기간 이전 2015-10 ~ 2022-09 · 연구 기간). 순위는 날 수, 반복은 사건 수로 본다.
  주 결과는 연구 기간 이전, 보조는 전체 기간. 동점은 그 기간 안의 공지 수로만 가른다.
  비 통제 날 수 상위 10개 도로 가운데 B 의 비 취약 도로(도로 단위 6개)가 몇 개인지, 90개 중 무작위로 10개를 골랐을 때보다
  많은지 초기하분포로 본다. 눈도 같은 방법. 연구 기간 이전은 속도 자료와 기간까지 겹치지 않는 확인이다.

② 악천후 모드 · 특보 · 통제 순서 (연구 기간 평일만)
  통제 공지가 있던 평일마다: 본문에서 뽑은 통제 · 해제 시각, 그날 처음 켜진 악천후 모드 판단 시각(trigger_rule 규칙,
  출근 · 퇴근 목표 시각 기준), 그날 서울 호우 · 대설특보 발효 시각을 나란히 적는다.
  통제 시작 시각이 있는 날만 '통제 시작 - 같은 출퇴근 구간 모드 판단 시각'(분)을 계산하고, 모드가 늦거나 안 켜진 날도 함께 센다.
  해제 시각만 있는 공지로는 '얼마나 먼저'를 계산하지 않는다.
  Test 시즌 날도 들어가지만 모델을 다시 평가하는 것이 아니라 사례를 설명하는 표다.

한계
  공지된 통제만 들어간다. 작성 시각은 12시간제(오전 · 오후 없음)로 보여 날짜만 쓴다.
  도로 단위로 세며 방향 · 구간은 구분하지 않는다.

실행
  python src/analysis/notice_closure.py
결과
  outputs/tables/ljh/notice_closure/closure_events.csv · closure_roads.csv · closure_vuln_check.csv ·
    closure_vulnerable_rain.csv (취약 도로 6개: 통제 날 수 · 순위 · 대표 공지) · closure_timeline.csv
  logs/ljh/notice_closure/notice_closure.json
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

KST = timezone(timedelta(hours=9))
NOTICE_PATH = ROOT / "data" / "raw" / "topis_notice" / "notice_all.csv"
VULN_PATH = ROOT / "data" / "shared" / "train_dev" / "vulnerable_roads_train_dev.csv"
TABLE_DIR = ROOT / "outputs" / "tables" / "ljh" / "notice_closure"
LOG_PATH = ROOT / "logs" / "ljh" / "notice_closure" / "notice_closure.json"
STUDY_START, STUDY_END = pd.Timestamp("2022-10-01"), pd.Timestamp("2026-09-30")
N_ROADS = 90
TOP_N = 10
PERIOD_COLS = [("전체", "days", "notices"), ("연구 기간 이전", "days_pre", "notices_pre"),
               ("연구 기간", "days_study", "notices_study")]   # 동점은 그 기간 안의 공지 수로만 가른다

RAIN_RE = re.compile(r"침수|수위|호우|폭우|강우|홍수|범람")
SNOW_RE = re.compile(r"폭설|대설|강설|적설|결빙|빙판|제설|눈길")
CONTROL_RE = re.compile(r"통제|차단|진입\s*금지|운행\s*제한|우회")
EXCLUDE_DIV = {"202", "204", "0202", "0204"}
# 날씨 단어가 있어도 날씨 통제가 아닌 글 (집회 · 행사 · 쿨링로드 '강우 시 중지' · 공사 · 함몰 응급복구 등)
NONWEATHER_RE = re.compile(r"집회|행진|퍼레이드|축제|마라톤|행사|쿨링로드|클린로드|공사|구조개선|응급복구|포장|도색|점검")
SAME_EVENT_DAYS = 1
COUNTED_STAGES = {"통제", "해제"}   # 통제일은 실제 통제 · 해제 공지로만 센다 ('통제예정'만 있는 날은 세지 않는다)


def stage_of(title: str, body: str = "") -> str:
    """공지 단계: 예정 (제목에 '통제예정' · '예정(') · 해제 (제목에 '해제') · 통제 (나머지).
    제목만 본다. body 는 예전 호출과 맞추려고 받기만 하고 쓰지 않는다."""
    t = re.sub(r"\s+", "", str(title))
    if "통제예정" in t or "예정(" in t:
        return "예정"
    if "해제" in t:
        return "해제"
    return "통제"
TIME_RE = re.compile(r"(오전|오후)?\s*(\d{1,2})\s*시\s*(\d{1,2})\s*분|(오전|오후)?\s*(\d{1,2}):(\d{2})")


def weather_kind(text: str) -> str | None:
    """눈 단어가 있으면 눈, 비 단어가 있으면 비, 둘 다 없으면 None."""
    if SNOW_RE.search(text):
        return "snow"
    if RAIN_RE.search(text):
        return "rain"
    return None


def _key(text: object) -> str:
    return re.sub(r"[^0-9A-Za-z가-힣]", "", str(text)).casefold()


def match_roads(text: str, aliases: pd.DataFrame) -> pd.DataFrame:
    """별칭 사전으로 도로를 찾는다. 뒤에 구 · 동 · 역 · ○가가 붙으면 지명이라 세지 않는다 (예: 종로구)."""
    key = _key(text)
    hit = aliases["alias_key"].map(lambda a: re.search(re.escape(a) + r"(?![구동역]|\d+가)", key) is not None)
    found = aliases.loc[hit, ["road_id", "road_name", "alias_key"]].copy()
    if found.empty:
        return found
    found["n"] = found["alias_key"].str.len()
    return found.sort_values(["road_id", "n"], ascending=[True, False]).drop_duplicates("road_id")


def closure_roads(title: str, body: str, aliases: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """통제 대상 도로: 제목에 나온 도로를 먼저 쓴다. 제목에 없으면 본문에서 찾되,
    '우회' 바로 앞뒤(6글자 안)에만 나온 도로는 우회로라 뺀다."""
    t = match_roads(title, aliases)
    if not t.empty:
        return t, "title"
    found = match_roads(body, aliases)
    if found.empty:
        return found, "body"
    key = _key(body)
    keep = []
    for r in found.itertuples(index=False):
        spots = [m.start() for m in re.finditer(re.escape(r.alias_key), key)]
        detour = [("우회" in key[max(0, i - 6): i]) or ("우회" in key[i + len(r.alias_key): i + len(r.alias_key) + 6])
                  for i in spots]
        keep.append(not all(detour))
    return found[keep], "body"


def parse_times(text: str) -> list[dict]:
    """본문의 '9시 45분', '18:10', '오후 3시 20분' 을 찾아 시각과 역할(통제 시작 · 해제)을 붙인다."""
    out = []
    for m in TIME_RE.finditer(text):
        ampm = m.group(1) or m.group(4)
        h = int(m.group(2) or m.group(5))
        mi = int(m.group(3) or m.group(6))
        if h > 24 or mi > 59:
            continue
        if ampm == "오후" and h < 12:
            h += 12
        if ampm == "오전" and h == 12:
            h = 0
        after = text[m.end(): m.end() + 20]
        before = text[max(0, m.start() - 8): m.start()]
        role = "end" if re.search(r"해제|재개|까지", after) else ("start" if re.search(r"통제|부터|차단", after) else "unknown")
        if role == "unknown":   # '전면 통제 (15시 30분 부)' · '통제 해제(04시 00분 부)' 처럼 앞에 붙은 말로 가른다
            role = "end" if re.search(r"해제|재개", before) else ("start" if re.search(r"통제|차단", before) else "unknown")
        out.append({"time": f"{h:02d}:{mi:02d}", "role": role})
    return out


def load_aliases() -> pd.DataFrame:
    from crawling.naver_news import load_road_aliases
    a = load_road_aliases(ROOT)
    return a[["road_id", "road_name", "alias_key"]]


def closure_events(notices: pd.DataFrame, aliases: pd.DataFrame) -> pd.DataFrame:
    """날씨 통제 공지만 남기고 도로 · 시각을 붙인다 (공지 한 건 = 한 행).

    1차: 날씨 단어 + 통제 단어 + 도로 (날씨와 무관한 글은 뺀다).
    2차: 날씨 단어가 없는 통제 · 해제 공지라도, 제목의 도로가 같은 도로의 1차 공지 날짜 ±1일 안에 있으면 같은 사건으로 넣는다
         (예: '8월 10일 올림픽대로 본선 통제 해제'). 종류(비 · 눈)는 그 1차 공지를 따른다."""
    rows = _events(notices, aliases, mode="weather")
    first = pd.DataFrame(rows)
    if first.empty:
        return first
    anchors = first[["date", "kind", "road_ids"]].assign(road_id=lambda d: d["road_ids"].str.split("|")).explode("road_id")
    rows += _events(notices, aliases, mode="same_event", anchors=anchors[["date", "kind", "road_id"]])
    return pd.DataFrame(rows).sort_values(["date", "seq"]).reset_index(drop=True)


def _events(notices: pd.DataFrame, aliases: pd.DataFrame, mode: str, anchors: pd.DataFrame | None = None) -> list[dict]:
    rows = []
    for r in notices.itertuples(index=False):
        if str(r.div_code).zfill(4) in EXCLUDE_DIV:
            continue
        text = f"{r.title} {r.body_text if isinstance(r.body_text, str) else ''}"
        if not CONTROL_RE.search(text) or NONWEATHER_RE.search(text):
            continue
        kind = weather_kind(text)
        if mode == "weather" and kind is None:
            continue
        if mode == "same_event":
            if kind is not None:
                continue
            date = pd.Timestamp(str(r.create_date)[:10])
            title_roads = set(match_roads(str(r.title), aliases)["road_id"])
            near = anchors[((anchors["date"] - date).abs() <= pd.Timedelta(days=SAME_EVENT_DAYS))
                           & anchors["road_id"].isin(title_roads)]
            if near.empty:                       # 같은 도로의 날씨 통제 공지가 앞뒤 하루 안에 없으면 같은 사건이 아니다
                continue
            kind = near.iloc[0]["kind"]
        body = r.body_text if isinstance(r.body_text, str) else ""
        roads, source = closure_roads(str(r.title), body, aliases)
        if roads.empty:
            continue
        times = parse_times(text)
        date = pd.Timestamp(str(r.create_date)[:10])
        rows.append({"seq": r.seq, "date": date, "weekday": date.dayofweek < 5, "div_code": str(r.div_code).zfill(4),
                     "kind": kind, "road_ids": "|".join(roads["road_id"]), "road_names": "|".join(roads["road_name"]),
                     "road_source": source, "rule": mode, "stage": stage_of(str(r.title), body),
                     "start_times": "|".join(t["time"] for t in times if t["role"] == "start"),
                     "end_times": "|".join(t["time"] for t in times if t["role"] == "end"),
                     "period": "연구 기간 이전" if date < STUDY_START else ("연구 기간" if date <= STUDY_END else "이후"),
                     "title": r.title})
    return rows


def count_events(dates: pd.Series) -> int:
    """하루 안에 이어진 날은 한 사건으로 (밤을 넘긴 통제 → 다음 날 해제는 한 번)."""
    d = pd.Series(sorted(pd.to_datetime(dates).unique()))
    if d.empty:
        return 0
    return int((d.diff().dt.days.fillna(99) > SAME_EVENT_DAYS).sum())


def road_table(events: pd.DataFrame, roads: pd.DataFrame, vuln: pd.DataFrame) -> pd.DataFrame:
    """도로 x 비 · 눈: 통제 공지가 있던 날 수 (전체 · 연구 기간 이전 · 연구 기간) + 취약 도로 여부."""
    counted = events[events["stage"].isin(COUNTED_STAGES)] if "stage" in events else events
    e = counted.assign(road_id=counted["road_ids"].str.split("|")).explode("road_id")
    base = pd.MultiIndex.from_product([roads["road_id"], ["rain", "snow"]], names=["road_id", "kind"]).to_frame(index=False)
    g = e.groupby(["road_id", "kind"])
    pre, study = e[e["period"] == "연구 기간 이전"], e[e["period"] == "연구 기간"]
    t = pd.DataFrame({"notices": g["seq"].nunique(), "days": g["date"].nunique(),
                      "notices_pre": pre.groupby(["road_id", "kind"])["seq"].nunique(),
                      "notices_study": study.groupby(["road_id", "kind"])["seq"].nunique(),
                      "days_pre": e[e["period"] == "연구 기간 이전"].groupby(["road_id", "kind"])["date"].nunique(),
                      "days_study": e[e["period"] == "연구 기간"].groupby(["road_id", "kind"])["date"].nunique(),
                      "first_date": g["date"].min(), "last_date": g["date"].max()}).reset_index()
    ev_n = pd.concat({name: part.groupby(["road_id", "kind"])["date"].apply(count_events)
                      for name, part in [("events", e), ("events_pre", pre), ("events_study", study)]}, axis=1)
    t = t.merge(ev_n.reset_index(), on=["road_id", "kind"], how="left") if len(ev_n) else t
    t = base.merge(t, on=["road_id", "kind"], how="left")
    for c in ["events", "events_pre", "events_study"]:
        if c not in t:
            t[c] = 0
    for c in ["notices", "days", "days_pre", "days_study", "notices_pre", "notices_study",
              "events", "events_pre", "events_study"]:
        t[c] = pd.to_numeric(t[c], errors="coerce").fillna(0).astype(int)
    t = t.merge(roads, on="road_id", how="left", validate="many_to_one")
    v = vuln[vuln["is_vulnerable"].astype(bool)].assign(kind=lambda d: d["type"].map({"rain": "rain", "snow": "snow"}))
    v = v.groupby(["road_id", "kind"])["direction"].apply(lambda s: "·".join(sorted(s))).rename("vulnerable_dirs").reset_index()
    t = t.merge(v, on=["road_id", "kind"], how="left")
    t["vulnerable"] = t["vulnerable_dirs"].notna()
    return t.sort_values(["kind", "days", "notices", "road_name"], ascending=[True, False, False, True]).reset_index(drop=True)


def vuln_check(table: pd.DataFrame, n_roads: int = N_ROADS, top_n: int = TOP_N) -> pd.DataFrame:
    """통제 날 수 상위 top_n 도로에 취약 도로가 몇 개인지와 초기하분포 p (무작위로 top_n 개를 골랐을 때보다 많은가)."""
    from scipy.stats import hypergeom
    rows = []
    for kind in ["rain", "snow"]:
        k_tab = table[table["kind"] == kind]
        K = int(k_tab["vulnerable"].sum())
        for period, col, ncol in PERIOD_COLS:
            ranked = k_tab[k_tab[col] > 0].sort_values([col, ncol, "road_name"], ascending=[False, False, True])
            n = min(top_n, len(ranked))
            top = ranked.head(n)
            k = int(top["vulnerable"].sum())
            total_days = int(k_tab[col].sum())
            vuln_days = int(k_tab.loc[k_tab["vulnerable"], col].sum())
            rows.append({"kind": kind, "period": period, "roads_with_closure": len(ranked), "top_n": n,
                         "vulnerable_roads": K, "vulnerable_in_top": k,
                         "expected_random": round(n * K / n_roads, 2),
                         "p_hypergeom": float(hypergeom.sf(k - 1, n_roads, K, n)) if n and K else np.nan,
                         "road_days": total_days, "road_days_on_vulnerable": vuln_days,
                         "share_on_vulnerable": vuln_days / total_days if total_days else np.nan,
                         "share_if_random": K / n_roads,
                         "top_roads": " · ".join(f"{r.road_name}{'*' if r.vulnerable else ''}({getattr(r, col)}일"
                                                 f"/{getattr(r, col.replace('days', 'events'))}번)"
                                                 for r in top.itertuples())})
    return pd.DataFrame(rows)


def vulnerable_roads_table(table: pd.DataFrame, events: pd.DataFrame, kind: str = "rain") -> pd.DataFrame:
    """취약 도로마다: 기간별 통제 날 수 · 90개 중 순위(같으면 공동 순위) · 대표 공지 제목."""
    k_tab = table[table["kind"] == kind].copy()
    for period, col, _ in PERIOD_COLS:
        k_tab[f"rank_{col}"] = k_tab[col].rank(ascending=False, method="min").astype(int)
        k_tab.loc[k_tab[col] == 0, f"rank_{col}"] = pd.NA
    ev = events[(events["kind"] == kind) & (events["stage"].isin(COUNTED_STAGES) if "stage" in events else True)]
    ev = ev.assign(road_id=lambda d: d["road_ids"].str.split("|")).explode("road_id")
    ev = ev.sort_values(["period", "date"], key=lambda s: s.map({"연구 기간 이전": 0, "연구 기간": 1, "이후": 2})
                        if s.name == "period" else s)
    sample = ev.groupby("road_id").apply(lambda g: " / ".join(f"{d:%Y-%m-%d} {t}" for d, t in
                                                              zip(g["date"].head(2), g["title"].head(2))),
                                         include_groups=False).rename("sample_notices")
    out = k_tab[k_tab["vulnerable"]].merge(sample, on="road_id", how="left")
    cols = ["road_id", "road_name", "vulnerable_dirs", "events_pre", "days_pre", "rank_days_pre", "events", "days",
            "rank_days", "days_study", "rank_days_study", "sample_notices"]
    return out[cols].sort_values(["days_pre", "days"], ascending=False).reset_index(drop=True)


def timeline(events: pd.DataFrame) -> pd.DataFrame:
    """연구 기간 평일 통제 공지 날마다: 통제 · 해제 시각, 그날 처음 켜진 모드 판단 시각, 그날 특보 발효 시각."""
    from src.analysis import case_timeline as ct
    from src.io_utils import load_processed
    ev = events[(events["period"] == "연구 기간") & events["weekday"]]
    if ev.empty:
        return pd.DataFrame()
    m = ct.mode_hours("test")
    m = m[m["mode_on"]].assign(decide=lambda d: d["target_hour"] - d["horizon"],
                                block=lambda d: np.where(d["target_hour"] < 12, "출근", "퇴근"))
    w = load_processed("weather_warnings", include_test=True)
    w = w[w["kind"].isin(["rain", "snow"])].copy()
    w["effective_start"], w["end"] = pd.to_datetime(w["effective_start"]), pd.to_datetime(w["end"])
    rows = []
    for (date, kind), g in ev.groupby(["date", "kind"]):
        md = m[m["date"] == date]
        first = lambda b: (f"{int(md.loc[md['block'] == b, 'decide'].min()):02d}:00"  # noqa: E731
                           if (md["block"] == b).any() else "")
        day_end = date + pd.Timedelta(days=1)
        wd = w[(w["effective_start"] < day_end) & (w["end"] >= date) & (w["kind"] == kind)]
        starts = sorted({t for s in g["start_times"] for t in s.split("|") if t})
        ends = sorted({t for s in g["end_times"] for t in s.split("|") if t})
        start = starts[0] if starts else ""
        block = ("출근" if int(start[:2]) < 12 else "퇴근") if start else ""
        decide = first(block) if block else ""
        if not start:
            status, lead = "시작 시각 없음", np.nan
        elif not decide:
            status, lead = f"그날 {block} 구간에 모드 안 켜짐", np.nan
        else:
            lead = (int(start[:2]) * 60 + int(start[3:])) - int(decide[:2]) * 60
            status = "모드가 먼저" if lead > 0 else "모드가 늦음"
        rows.append({"date": date.date(), "kind": kind,
                     "roads": " · ".join(sorted({x for s in g["road_names"] for x in s.split("|")})),
                     "notices": len(g), "closure_start": starts[0] if starts else "", "closure_end": ends[-1] if ends else "",
                     "mode_first_am": first("출근"), "mode_first_pm": first("퇴근"),
                     "warning_start": wd["effective_start"].min().strftime("%m-%d %H:%M") if len(wd) else "",
                     "block": block, "mode_decide": decide, "lead_min": lead, "status": status,
                     "titles": " / ".join(g["title"].head(3))})
    return pd.DataFrame(rows)


def main() -> None:
    if not NOTICE_PATH.exists():
        raise FileNotFoundError(f"{NOTICE_PATH} 가 없습니다. 먼저 python crawling/topis_notice.py")
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    notices = pd.read_csv(NOTICE_PATH, encoding="utf-8-sig", dtype={"div_code": str})
    aliases = load_aliases()
    roads = pd.read_csv(ROOT / "config" / "roads.csv", encoding="utf-8-sig")[["road_id", "road_name", "function_type"]]
    vuln = pd.read_csv(VULN_PATH, encoding="utf-8-sig")
    ev = closure_events(notices, aliases)
    ev.to_csv(TABLE_DIR / "closure_events.csv", index=False, encoding="utf-8-sig")
    tab = road_table(ev, roads, vuln)
    tab.to_csv(TABLE_DIR / "closure_roads.csv", index=False, encoding="utf-8-sig")
    chk = vuln_check(tab)
    chk.to_csv(TABLE_DIR / "closure_vuln_check.csv", index=False, encoding="utf-8-sig")
    vt = vulnerable_roads_table(tab, ev, "rain")
    vt.to_csv(TABLE_DIR / "closure_vulnerable_rain.csv", index=False, encoding="utf-8-sig")
    tl = timeline(ev)
    tl.to_csv(TABLE_DIR / "closure_timeline.csv", index=False, encoding="utf-8-sig")
    summary = {"run_at": datetime.now(KST).isoformat(timespec="seconds"), "notices": len(notices),
               "notice_dates": [str(notices["create_date"].min())[:10], str(notices["create_date"].max())[:10]],
               "weather_closure_notices": len(ev), "by_kind": ev["kind"].value_counts().to_dict() if len(ev) else {},
               "by_period": ev["period"].value_counts().to_dict() if len(ev) else {},
               "by_stage": ev["stage"].value_counts().to_dict() if len(ev) else {},
               "timeline_days": len(tl), "vuln_check": chk.drop(columns=["top_roads"]).round(4).to_dict("records"),
               "note": "보충 분석(공식 결과 아님). 공지된 통제만 · 작성 시각은 12시간제로 보여 날짜만 사용"}
    LOG_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(chk.drop(columns=["top_roads"]).to_string(index=False))
    print(vt.drop(columns=["sample_notices"]).to_string(index=False))
    for r in chk.itertuples():
        print(f"[{r.kind} · {r.period}] {r.top_roads}")
    if len(tl):
        print(tl.drop(columns=["titles"]).to_string(index=False))


if __name__ == "__main__":
    main()
