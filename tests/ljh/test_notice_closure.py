"""[정희] TOPIS 공지 수집 · 날씨 통제 분석의 순수 함수 테스트 (네트워크 · 원본 파일 없이)."""
import pandas as pd
import pytest

from crawling.topis_notice import html_to_text, to_rows
from src.analysis import notice_closure as nc


def test_html_to_text_strips_tags_and_entities():
    raw = "<p>동부간선&nbsp;<b>전면 통제</b><br>09:45분 부로 해제</p>"
    assert html_to_text(raw) == "동부간선 전면 통제 09:45분 부로 해제"
    assert html_to_text(None) == ""


def test_to_rows_keeps_needed_columns():
    payload = {"rows": [{"bdwrSeq": "6405", "bdwrDivCd": "0201", "bdwrTtlNm": " 성수대교 통제 ",
                         "bdwrCts": "<p>본문</p>", "createDate": "2026-12-11 03:00:00",
                         "updateDate": None, "iqurNcnt": 269, "apndFileNm": None}]}
    row = to_rows(payload)[0]
    assert row["seq"] == 6405 and row["div_name"] == "통제안내"
    assert row["title"] == "성수대교 통제" and row["body_text"] == "본문" and row["has_file"] is False


@pytest.mark.parametrize("text,kind", [("도로침수로 전면 통제", "rain"), ("수위상승으로 통제 예정", "rain"),
                                       ("결빙 구간 통제", "snow"), ("도로포장공사 통제", None)])
def test_weather_kind(text, kind):
    assert nc.weather_kind(text) == kind


def _aliases():
    a = pd.DataFrame({"road_id": ["R1", "R2", "R2"], "road_name": ["종로", "동부간선도로", "동부간선도로"],
                      "alias": ["종로", "동부간선도로", "동부간선"]})
    a["alias_key"] = a["alias"].map(nc._key)
    return a


def test_match_roads_skips_place_names():
    assert nc.match_roads("종로구 일대 동부간선 통제", _aliases())["road_id"].tolist() == ["R2"]
    assert nc.match_roads("종로3가 행사", _aliases()).empty
    assert nc.match_roads("종로 전면 통제", _aliases())["road_id"].tolist() == ["R1"]


def test_parse_times_roles():
    t = nc.parse_times("오후 3시 20분부터 통제, 18:10분부로 동부간선 전면 통제해제")
    assert t == [{"time": "15:20", "role": "start"}, {"time": "18:10", "role": "end"}]
    assert nc.parse_times("09:45분 부로 해제되었습니다")[0] == {"time": "09:45", "role": "end"}
    assert nc.parse_times("2026.07.18 날짜만") == []


def test_closure_events_filters_bus_and_non_weather():
    notices = pd.DataFrame({
        "seq": [1, 2, 3], "div_code": ["0205", "0202", "0201"],
        "title": ["동부간선 도로침수 - 전면 통제", "동부간선 침수로 버스 우회", "동부간선 포장공사 통제"],
        "body_text": ["18:10분부로 통제해제", "", ""],
        "create_date": ["2022-08-08 06:51:41", "2022-08-08 07:00:00", "2026-06-24 04:34:36"]})
    ev = nc.closure_events(notices, _aliases())
    assert ev["seq"].tolist() == [1]
    assert ev.loc[0, "kind"] == "rain" and ev.loc[0, "period"] == "연구 기간 이전"
    assert ev.loc[0, "road_ids"] == "R2" and ev.loc[0, "end_times"] == "18:10"


def test_vuln_check_counts_overlap_and_p():
    roads = pd.DataFrame({"road_id": ["R1", "R2", "R3", "R4"], "road_name": ["가", "나", "다", "라"],
                          "function_type": ["도시고속도로"] * 4})
    vuln = pd.DataFrame({"type": ["rain"], "road_id": ["R1"], "direction": ["상행"], "is_vulnerable": [True]})
    ev = pd.DataFrame({"seq": [1, 2, 3], "date": pd.to_datetime(["2020-07-01", "2020-07-02", "2023-07-01"]),
                       "kind": ["rain"] * 3, "road_ids": ["R1", "R1", "R2"],
                       "period": ["연구 기간 이전", "연구 기간 이전", "연구 기간"]})
    tab = nc.road_table(ev, roads, vuln)
    chk = nc.vuln_check(tab, n_roads=4, top_n=2).set_index(["kind", "period"])
    row = chk.loc[("rain", "전체")]
    assert row["top_n"] == 2 and row["vulnerable_in_top"] == 1
    assert row["p_hypergeom"] == pytest.approx(0.5)        # 4개 중 취약 1개, 2개를 뽑아 1개 이상일 확률
    assert row["share_on_vulnerable"] == pytest.approx(2 / 3)
    assert chk.loc[("rain", "연구 기간 이전"), "vulnerable_in_top"] == 1


def test_closure_roads_title_first_and_detour_excluded():
    a = _aliases()
    roads, src = nc.closure_roads("동부간선 도로침수 - 전면 통제", "종로 방면으로 우회 바랍니다", a)
    assert src == "title" and roads["road_id"].tolist() == ["R2"]
    roads, src = nc.closure_roads("도로침수 전면 통제", "동부간선 침수. 종로로 우회 바랍니다", a)
    assert src == "body" and roads["road_id"].tolist() == ["R2"]     # 종로는 우회로라 빠진다


def test_rank_ties_use_only_same_period_notices():
    roads = pd.DataFrame({"road_id": ["R1", "R2", "R3"], "road_name": ["가", "나", "다"], "function_type": ["x"] * 3})
    vuln = pd.DataFrame({"type": ["rain"], "road_id": ["R2"], "direction": ["하행"], "is_vulnerable": [True]})
    # 이전 기간: R1 · R2 모두 1일 1건으로 동점. R1 은 연구 기간 공지가 많지만 이전 기간 순위에 영향을 주면 안 된다
    ev = pd.DataFrame({"seq": [1, 2, 3, 4, 5], "date": pd.to_datetime(["2020-07-01", "2020-07-01", "2023-07-01",
                                                                         "2023-07-02", "2023-07-03"]),
                       "kind": ["rain"] * 5, "road_ids": ["R1", "R2", "R1", "R1", "R1"],
                       "period": ["연구 기간 이전"] * 2 + ["연구 기간"] * 3, "title": ["통제"] * 5})
    tab = nc.road_table(ev, roads, vuln)
    chk = nc.vuln_check(tab, n_roads=3, top_n=1).set_index(["kind", "period"])
    assert chk.loc[("rain", "연구 기간 이전"), "top_roads"] == "가(1일/1번)"    # 동점이면 이름순, 나중 공지 수는 안 씀
    vt = nc.vulnerable_roads_table(tab, ev, "rain")
    assert vt.loc[0, "road_name"] == "나" and vt.loc[0, "rank_days_pre"] == 1


def test_closure_events_excludes_nonweather_and_adds_same_event_release():
    notices = pd.DataFrame({
        "seq": [1, 2, 3, 4], "div_code": ["0205", "0201", "0201", "0201"],
        "title": ["동부간선 도로침수 - 전면 통제", "동부간선 본선 통제 해제", "종로 집회 통제", "동부간선 통제 해제"],
        "body_text": ["", "21:45부로 통제가 해제되었습니다", "강우 시 일정 변경", ""],
        "create_date": ["2022-08-08 06:51:41", "2022-08-09 09:00:00", "2022-08-08 01:00:00", "2022-09-20 01:00:00"]})
    ev = nc.closure_events(notices, _aliases())
    assert ev["seq"].tolist() == [1, 2]                 # 집회(3)는 빼고, 하루 뒤 해제(2)는 넣고, 먼 날(4)은 뺀다
    assert ev.set_index("seq").loc[2, "rule"] == "same_event" and ev.set_index("seq").loc[2, "kind"] == "rain"


def test_parse_times_uses_words_before_time():
    assert nc.parse_times("가양대교~동작대교 - 전면 통제 (15시 30분 부)") == [{"time": "15:30", "role": "start"}]
    assert nc.parse_times("가양대교~동작대교 - 통제 해제(04시 00분 부)") == [{"time": "04:00", "role": "end"}]


def test_same_event_requires_same_road():
    notices = pd.DataFrame({
        "seq": [1, 2], "div_code": ["0205", "0201"],
        "title": ["동부간선 도로침수 - 전면 통제", "종로 통제 해제"], "body_text": ["", ""],
        "create_date": ["2022-08-08 06:51:41", "2022-08-09 09:00:00"]})
    assert nc.closure_events(notices, _aliases())["seq"].tolist() == [1]   # 다른 도로(종로)라 같은 사건이 아니다


@pytest.mark.parametrize("title,stage", [("동부간선 월계1교 통제예정(침수위험) - 우회요망", "예정"),
                                         ("동부간선 성수~수락 도로침수 예상으로 진입램프 - 전면 통제", "통제"),
                                         ("올림픽대로 가양대교~동작대교 - 통제 해제(04시 00분 부)", "해제"),
                                         ("통제해제 현황 안내", "해제")])
def test_stage_of(title, stage):
    assert nc.stage_of(title) == stage


def test_planned_only_day_is_not_counted():
    roads = pd.DataFrame({"road_id": ["R1"], "road_name": ["가"], "function_type": ["x"]})
    vuln = pd.DataFrame({"type": ["rain"], "road_id": ["R1"], "direction": ["상행"], "is_vulnerable": [True]})
    ev = pd.DataFrame({"seq": [1, 2], "date": pd.to_datetime(["2022-08-03", "2022-08-08"]), "kind": ["rain"] * 2,
                       "road_ids": ["R1", "R1"], "period": ["연구 기간 이전"] * 2, "stage": ["예정", "통제"],
                       "title": ["예정", "통제"]})
    tab = nc.road_table(ev, roads, vuln)
    assert tab.loc[tab["kind"] == "rain", "days"].item() == 1


def test_count_events_merges_next_day():
    d = pd.Series(pd.to_datetime(["2022-08-09", "2022-08-10", "2022-08-11", "2022-08-12", "2022-09-06"]))
    assert nc.count_events(d) == 2
    assert nc.count_events(pd.Series([], dtype="datetime64[ns]")) == 0
