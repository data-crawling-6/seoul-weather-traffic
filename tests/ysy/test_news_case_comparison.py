from __future__ import annotations

import unittest

import pandas as pd

from src.analysis.news_case_comparison import _prediction_summary


class NewsCaseComparisonTest(unittest.TestCase):
    def test_prediction_summary_uses_direction_median_without_test_data(self) -> None:
        source = pd.DataFrame({
            "date": ["2024-11-27", "2024-11-27", "2024-11-27"],
            "target_hour": [20, 20, 20],
            "horizon": [1, 1, 3],
            "t_hour": [19, 19, 17],
            "road_id": ["R075", "R075", "R075"],
            "direction": ["상행", "하행", "상행"],
            "actual_delay_min": [2.0, 4.0, 3.0],
            "pred_delay_min": [1.0, 5.0, 2.0],
            "abs_error_min": [1.0, 1.0, 1.0],
        })
        result = _prediction_summary(source)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.loc[0, "h1_prediction_directions"], 2)
        self.assertEqual(result.loc[0, "h1_predicted_delay_min_median"], 3.0)
        self.assertEqual(result.loc[0, "h3_t_hour"], 17)


if __name__ == "__main__":
    unittest.main()
