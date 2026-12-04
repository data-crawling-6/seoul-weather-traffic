"""[민주] 설명용 분석 테스트 - src/analysis/no_state_check.py

- '직전 상태 뺌' 입력에는 직전 비율, 빈값 표시, 서울 전체와 같은 유형 비율이 하나도 없다
- 두 묶음 모두 날씨 없음 -> +날씨 -> +예보 순서로 하나씩만 더한다
- 직전 상태를 뺀 입력도 CatBoost 입력 표로 만들 수 있다
"""
from __future__ import annotations

import unittest

from src.analysis import no_state_check as ns
from src.analysis import prediction as p
from tests.kmj.test_prediction import fake


class TestNoState(unittest.TestCase):
    def test_no_recent_state(self):
        for feats in ns.SETS["직전 상태 뺌"].values():
            self.assertFalse(set(feats) & set(p.RECENT))

    def test_each_step_only_adds(self):
        for stages in ns.SETS.values():
            a, b, c = stages.values()
            self.assertEqual(b[:len(a)], a)
            self.assertEqual(c[:len(b)], b)
        self.assertEqual(ns.SETS["직전 상태 포함"]["+예보"], p.FEATURES_5)

    def test_frame_without_state(self):
        x = fake()
        frame = p.catboost_frame(x, ns.NO_STATE)
        self.assertEqual(list(frame.columns), ns.NO_STATE)


if __name__ == "__main__":
    unittest.main()
