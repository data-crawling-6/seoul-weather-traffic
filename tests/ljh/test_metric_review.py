"""평균 오차와 큰 지연 포착 지표 (B 보충)

- MAE · 90% 오차는 분 단위 (비율 차이 × 평소 통행시간)
- 큰 지연 포착은 실제 1.3배 이상 가운데 예측도 1.3배 이상인 비율
- 덜 예측한 분은 실제 1.3배 이상 행에서만
"""
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.analysis import metric_review as M  # noqa: E402


class MetricReviewTest(unittest.TestCase):
    def test_metrics(self):
        g = pd.DataFrame({"y_ratio": [1.0, 1.5, 2.0, 1.0], "pred": [1.0, 1.4, 1.5, 1.4],
                          "prior_target_s": [600.0, 600.0, 600.0, 600.0]})
        m = M.metrics(g, "pred")
        self.assertAlmostEqual(m["mae_min"], (0 + 1 + 5 + 4) / 4)
        self.assertEqual(m["big_rows"], 2)
        self.assertAlmostEqual(m["big_recall"], 1.0)
        self.assertAlmostEqual(m["big_precision"], 2 / 3)
        self.assertAlmostEqual(m["big_under_min"], (1 + 5) / 2)


if __name__ == "__main__":
    unittest.main()
