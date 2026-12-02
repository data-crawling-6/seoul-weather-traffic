"""case_timeline.py: Test 잠금 확인, 정체 시작 · 미리 알림 판정"""
import numpy as np
import pandas as pd
import pytest

from src.analysis import case_timeline as ct


def test_test_mode_needs_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(ct, "LOCK_PATH", tmp_path / "test_opened.json")
    with pytest.raises(RuntimeError):
        ct._check_mode("test")
    ct._check_mode("practice")      # 연습은 잠금과 상관없음


def _cells():
    rows = []
    # 도로 R1: 18시 안 막힘 → 19시 막힘 (정체 시작 19시). 19시를 3시간 전 경보는 안 했고 1시간 전에만 경보
    # 도로 R2: 18시부터 막힘 (첫 목표 시각이 시작), 19시도 막힘 (시작 아님). 3시간 전 경보
    y = {("R1", 18): 0, ("R1", 19): 1, ("R2", 18): 1, ("R2", 19): 1}
    alert = {("R1", 19, 3): False, ("R1", 19, 1): True, ("R2", 18, 3): True, ("R2", 18, 1): True}
    for (road, th), yy in y.items():
        for h in [1, 3]:
            a = alert.get((road, th, h), False)
            rows.append({"date": pd.Timestamp("2024-11-27"), "target_hour": th, "horizon": h, "road_id": road,
                         "direction": "상행", "road_name": road, "block": "퇴근", "y": yy,
                         "b_alert_특보와 같은 경보량": a, "b_alert_재현율 80%": a, "b_alert_모드 조합": a,
                         "warn_alert": True, "mode_on": h == 3, "a_flag": False})
    return pd.DataFrame(rows)


def test_congestion_starts_and_lead():
    s = ct.congestion_starts(_cells()).set_index("road_id")
    assert list(s.index) == ["R1", "R2"] or sorted(s.index) == ["R1", "R2"]
    assert s.loc["R1", "target_hour"] == 19 and s.loc["R2", "target_hour"] == 18
    assert s.loc["R1", "특보와 같은 경보량_lead"] == "1시간 전"
    assert s.loc["R2", "특보와 같은 경보량_lead"] == "3시간 전"
    assert (s["특보_lead"] == "3시간 전").all()
    assert (s["A_lead"] == "놓침").all()
