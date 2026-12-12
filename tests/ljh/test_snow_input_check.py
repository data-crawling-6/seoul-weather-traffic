"""snow_input_check (신적설 입력 처리 E12)의 원본 → 입력 변환 검증. 데이터 파일을 읽지 않는다."""
import numpy as np
import pandas as pd
import pytest

from src.analysis import snow_input_check as s


def raw():
    """2025-02-06 15~21시와 같은 모양: 적설은 매시간, 3시간 신적설은 18 · 21시에만"""
    tm = pd.date_range("2025-02-06 15:00", periods=7, freq="h").strftime("%Y-%m-%d %H:%M")
    return pd.DataFrame({"tm": tm,
                         "dsnw": [np.nan, 0.8, 3.3, 3.1, 3.0, 2.9, np.nan],
                         "hr3Fhsc": [np.nan, np.nan, np.nan, 3.3, np.nan, np.nan, np.nan]})


def test_old_rule_matches_weather_py():
    h = s.snow_hourly(raw())
    # weather.py 규칙: 빈칸은 모두 0
    assert h["new_snow_3h_old"].tolist() == [0, 0, 0, 3.3, 0, 0, 0]


def test_last_report_carries_two_hours_only():
    h = s.snow_hourly(raw())
    # 15 · 18 · 21시는 기록 시각 (빈칸 = 0), 그 사이는 앞 기록값
    assert h["new_snow_3h_last"].tolist() == [0, 0, 0, 3.3, 3.3, 3.3, 0]
    assert h["snow_report_age_h"].tolist() == [0, 1, 2, 0, 1, 2, 0]


def test_depth_increase_never_negative():
    h = s.snow_hourly(raw())
    assert h["snow_inc_1h"].round(6).tolist()[1:] == [0.8, 2.5, 0, 0, 0, 0]
    assert h["snow_inc_3h"].round(6).tolist()[3:] == [3.1, 2.2, 0, 0]
    assert (h[["snow_inc_1h", "snow_inc_3h"]].fillna(0) >= 0).all().all()


def test_missing_hours_are_reindexed():
    r = raw().drop(index=2)                     # 17시 행이 빠진 원본
    h = s.snow_hourly(r)
    assert len(h) == 7 and h.index[2] == pd.Timestamp("2025-02-06 17:00")


def features(new_snow):
    return pd.DataFrame({"date": ["2025-02-06"] * 2, "t_hour": [17, 18], "new_snow_3h_cm": new_snow})


def test_add_snow_uses_issue_time_and_checks_alignment():
    out, info = s.add_snow(features([0.0, 3.3]), s.snow_hourly(raw()))
    assert out["snow_inc_1h"].round(6).tolist() == [2.5, 0.0]   # 17시: 0.8 → 3.3, 18시: 줄어듦 → 0
    assert out["snow_inc_3h"].round(6).tolist()[1] == 3.1        # 18시: 15시(빈칸 = 0) → 3.1
    assert out["new_snow_3h_last"].tolist() == [0, 3.3]
    assert info["old_rule_matches"] is True


def test_add_snow_rejects_misaligned_input():
    with pytest.raises(ValueError, match="다릅니다"):
        s.add_snow(features([3.3, 0.0]), s.snow_hourly(raw()))
