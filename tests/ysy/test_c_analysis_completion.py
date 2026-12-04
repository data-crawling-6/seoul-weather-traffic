"""[서연] C파트 보완 분석 규칙 테스트."""
from __future__ import annotations

import inspect
import unittest

from src.analysis.c_analysis_completion import (
    _hc3_fit,
    analyze_vulnerable_road_heating,
    analyze_weather_adjusted_relationships,
    installation_road_token,
    match_clear_anomalies_to_news,
)


class CAnalysisCompletionTest(unittest.TestCase):
    def test_heating_road_token_keeps_side_road_distinct(self) -> None:
        self.assertEqual(installation_road_token("자하문로(자하문로 312 ~ 312-52)"), "자하문로")
        self.assertEqual(installation_road_token("종암로23길 52 ~ 종암로25길 14"), "종암로23길")
        self.assertNotEqual(installation_road_token("종암로23길 52"), "종암로")

    def test_weather_analysis_excludes_test_and_uses_hc3(self) -> None:
        source = inspect.getsource(analyze_weather_adjusted_relationships)
        self.assertIn('{"train", "eval", "dev"}', source)
        self.assertIn("HC3", source)
        self.assertIn("road_id", source)
        self.assertIn("traffic_volume_change_pct", inspect.getsource(_hc3_fit))

    def test_heating_analysis_uses_snow_vulnerable_arterials(self) -> None:
        source = inspect.getsource(analyze_vulnerable_road_heating)
        self.assertIn('vulnerable["type"].eq("snow")', source)
        self.assertIn('vulnerable["function_type"].eq("주간선도로")', source)
        self.assertIn("installed_road_name", source)


    def test_clear_anomaly_news_match_uses_date_and_road(self) -> None:
        source = inspect.getsource(match_clear_anomalies_to_news)
        self.assertIn('["date", "road_id"]', source)
        self.assertIn('test_excluded', source)
        self.assertIn('인과관계를 뜻하지 않음', source)


if __name__ == "__main__":
    unittest.main()
