"""[정희] 발표 전 보완(결측 확인 · 비 반복 도로 근거)의 순수 함수 테스트 (원본 파일 없이)."""
import pandas as pd

from src.analysis import presentation_supplement as ps


def _cong():
    return pd.DataFrame({
        "date": pd.to_datetime(["2024-07-18"] * 4 + ["2024-07-19"] * 4),
        "hour": [8, 8, 9, 9] * 2,
        "model_set": ["train"] * 8,
        "road_id": ["R006", "R005"] * 4,
        "direction": ["상행"] * 8,
        "function_type": ["도시고속도로"] * 8,
        "weather_group": ["악천후"] * 4 + ["맑음"] * 4,
        "missing_length_ratio": [1.0, 0.2, 0.9, 0.0, 0.0, 0.0, 0.0, 0.6],
        "is_congested": pd.array([pd.NA, pd.NA, pd.NA, 0, 0, 0, 0, pd.NA], dtype="Int8"),
    })


def test_missing_by_weather_counts_blank_and_label_blank():
    s = ps.missing_by_weather(_cong())
    bad = s[(s.function_type == "전체") & (s.weather_group == "악천후")].iloc[0]
    assert bad["rows"] == 4 and bad["blank_rows"] == 2 and bad["label_blank_rows"] == 3
    assert bad["share_any_missing"] == 0.75


def test_missing_lift_compares_bad_to_clear():
    lift = ps.missing_lift(ps.missing_by_weather(_cong()))
    row = lift[lift.function_type == "전체"].iloc[0]
    assert row["bad_share_blank"] == 0.5 and row["clear_share_blank"] == 0.25 and row["lift_blank"] == 2.0


def test_missing_road_days_matches_notice_on_same_day_and_road():
    events = pd.DataFrame({
        "date": ["2024-07-18", "2024-07-18"], "road_ids": ["R005|R006", "R006"],
        "stage": ["예정", "통제"], "title": ["통제예정", "동부간선 전면 통제"],
    })
    days = ps.missing_road_days(_cong(), events, pd.Series({"R006": "동부간선도로", "R005": "내부순환로"}))
    r006 = days[days.road_id == "R006"].iloc[0]
    assert r006["hours"] == "8 · 9" and r006["notice_closure"] and r006["bad_weather"]
    assert r006["notice_titles"] == "동부간선 전면 통제"  # 예정 공지는 통제 기록으로 세지 않는다
    r005 = days[days.road_id == "R005"].iloc[0]
    assert not r005["notice_closure"] and not r005["bad_weather"]


def test_explode_notice_roads_splits_pipe():
    ev = ps.explode_notice_roads(pd.DataFrame({"date": ["2022-07-13"], "road_ids": ["R005|R006"],
                                               "stage": ["통제"], "title": ["t"]}))
    assert ev["road_id"].tolist() == ["R005", "R006"]


def test_q2_rain_evidence_keeps_roads_with_any_source():
    vuln = pd.DataFrame({
        "type": ["rain"] * 4 + ["snow"],
        "road_id": ["R006", "R006", "R005", "R099", "R099"],
        "direction": ["상행", "하행", "상행", "상행", "상행"],
        "hit_share": [0.3, 0.5, 0.4, 0.1, 0.9],
        "median_event_ratio": [1.05, 1.10, 1.08, 1.01, 1.2],
        "is_vulnerable": [False, True, False, False, True],
    })
    closure = pd.DataFrame({"road_id": ["R006"], "kind": ["rain"], "days": [7], "days_pre": [5],
                            "days_study": [2], "events": [7]})
    news = pd.DataFrame({"road_id": ["R005", "R005"], "article_id": ["a", "a"],
                         "event_date": ["2024-07-18", "2024-07-17"]})
    roads = pd.DataFrame({"road_id": ["R005", "R006", "R099"], "road_name": ["내부순환로", "동부간선도로", "x"],
                          "function_type": ["도시고속도로"] * 3})
    out = ps.q2_rain_evidence(vuln, closure, news, pd.DataFrame(), roads)
    assert out["road_id"].tolist() == ["R006", "R005"]  # 비 근거가 없는 R099(눈만 취약)는 빠진다
    r006 = out.iloc[0]
    assert r006["vulnerable_dirs"] == "하행" and r006["notice_days"] == 7 and r006["sources"] == 2
    r005 = out.iloc[1]
    assert r005["news_articles"] == 1 and r005["news_days"] == 2 and not r005["vulnerable"]
