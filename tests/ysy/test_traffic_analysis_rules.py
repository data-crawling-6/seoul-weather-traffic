"""[서연] 노션 확정 분석 규칙의 회귀 테스트."""
from __future__ import annotations

import inspect
import unittest

import numpy as np
import pandas as pd

from src.analysis.traffic_analysis import (
    analyze_hotspots_anomalies,
    analyze_travel_time_curves,
    build_weather_mode_prototype,
    attach_prediction_horizons,
    cluster_roads,
    prepare_weather_mode_rows,
    validate_relationships,
    weather_mode_delay_band,
)


class TrafficAnalysisRuleTest(unittest.TestCase):
    def test_kmeans_records_elbow_and_silhouette(self) -> None:
        columns = [
            "median_change_pct", "change_iqr", "decrease_share",
            "morning_median", "evening_median",
        ]
        values = np.r_[np.arange(4), np.arange(10, 14)]
        train = pd.DataFrame({
            "model_set": "train",
            "road_id": [f"R{i:03d}" for i in range(8)],
            "road_name": [f"도로{i}" for i in range(8)],
            "rain_median": 0.0,
            "snow_median": 0.0,
            "valid_road_hours": 10,
            **{column: values for column in columns},
        })
        dev = train.assign(model_set="dev")
        *_, report = cluster_roads(train, dev)
        self.assertEqual(set(report["elbow_inertias"]), set(report["silhouette_scores"]))
        self.assertTrue(all(value >= 0 for value in report["elbow_inertias"].values()))

    def test_spatial_and_anomaly_rules_exclude_test_and_future_baseline(self) -> None:
        source = inspect.getsource(analyze_hotspots_anomalies)
        self.assertIn("include_test=False", source)
        self.assertIn("r=500.0", source)
        self.assertIn("q_bh", source)
        self.assertIn("prior_tt_s", source)
        self.assertIn('clear["event_id"].isna()', source)
        self.assertIn('clear["impact"].isna()', source)
        self.assertNotIn("9999", source)

    def test_waterlevel_accepts_project_summer_season_codes(self) -> None:
        source = inspect.getsource(validate_relationships)
        self.assertIn(r"S\d{4}", source)
        self.assertIn("waterlevel_hourly_train_dev.csv", source)

    def test_travel_curve_clustering_uses_notion_rules(self) -> None:
        source = inspect.getsource(analyze_travel_time_curves)
        self.assertIn("include_test=False", source)
        self.assertIn('k = 3 if 3 in models', source)
        self.assertIn('[\"all\", \"snow\", \"rain\"]', source)
        self.assertIn("baseline_travel_time_s", source)
        self.assertIn("travel_time_ratio", source)
        self.assertIn("road_id", source)
        self.assertIn("direction", source)
        self.assertIn("traffic_change_pct_median", source)
        self.assertIn('candidate["min_size"] >= 5', source)
        self.assertIn("소군집으로 제외", source)
        self.assertIn("dev_agreement_rate", source)
        self.assertIn("불안정_해석보류", source)

    def test_weather_mode_delay_bands_follow_notion_thresholds(self) -> None:
        self.assertEqual(weather_mode_delay_band(15)[0], "15분 이상")
        self.assertEqual(weather_mode_delay_band(8)[0], "8~15분")
        self.assertEqual(weather_mode_delay_band(7.9)[0], "8분 미만")

    def test_weather_mode_prototype_is_offline_and_uses_final_test_predictions(self) -> None:
        source = inspect.getsource(build_weather_mode_prototype)
        self.assertIn("tiles=None", source)
        self.assertIn("World_Street_Map", source)
        self.assertIn("seoul_municipalities_2015.geojson", source)
        self.assertIn('name="서울 자치구 (파스텔)"', source)
        self.assertIn('"fillOpacity": 0.52', source)
        self.assertIn('name="자치구 이름"', source)
        self.assertIn('name="자치구 이름", show=True, control=False', source)
        self.assertIn('"15분 이상": ("delay-high", 450)', source)
        self.assertIn("pane=pane_name", source)
        self.assertIn('"road-labels", z_index=640, pointer_events=True', source)
        self.assertIn('"road-interaction", z_index=620', source)
        self.assertIn('"road-hover-inner", z_index=630', source)
        self.assertIn('"color": "#F8FAFC", "weight": 8', source)
        self.assertIn("hoverInner.setStyle({{", source)
        self.assertIn("color: hoverColor, weight: 10, opacity: 1.0", source)
        self.assertIn("color: '#000000', weight: 20", source)
        self.assertIn("dashArray: null", source)
        self.assertIn('aliases=["도로", "방향", "예상 지연시간(분)"]', source)
        self.assertNotIn("예상 지연수준(분)", source)
        self.assertIn("지연 구간", source)
        self.assertIn("layer.bindPopup", source)
        self.assertNotIn("popup=folium.GeoJsonPopup", source)
        self.assertIn('class_name=f"road-label-marker road-label-min-', source)
        self.assertIn("updateRoadLabelVisibility", source)
        self.assertIn("road-label-min-", source)
        self.assertIn("label_index < 40", source)
        self.assertIn("label_index < 80", source)
        self.assertIn("max_native_zoom=13", source)
        self.assertIn("max_zoom=15", source)
        self.assertIn("tooltip=folium.Tooltip", source)
        self.assertIn("navigator.geolocation.getCurrentPosition", source)
        self.assertIn("distance > 2000", source)
        self.assertIn("지도에서 선택", source)
        self.assertIn("위치는 저장하지 않습니다", source)
        self.assertIn("상대적으로 원활한 주변 도로", source)
        self.assertIn("installNearbyPanel", source)
        self.assertIn("map-band-filters", source)
        self.assertIn("data-delay-filter", source)
        self.assertIn("applyBandVisibility", source)
        self.assertIn("isBandEnabled", source)
        self.assertNotIn("map.addControl(new NearbyControl())", source)
        self.assertIn("position: 'bottomleft'", source)
        self.assertIn("road-guide-toggle", source)
        self.assertIn("aria-expanded", source)
        self.assertIn("시간·위치·도로 상태 보기", source)
        self.assertIn("1시간 후", source)
        self.assertIn("3시간 후", source)
        self.assertIn("prediction_test_holdout.parquet", source)
        self.assertIn('mode_hours("test")', source)
        self.assertIn('"mode_on": bool(trigger_event["mode_on"])', source)
        self.assertNotIn('"mode_on": True', source)
        self.assertNotIn('event_predictions.get("weather_kind"', source)
        self.assertIn('event_date or "2026-01-23"', source)
        self.assertIn("target_hour or 20", source)
        self.assertIn("시간을 선택하면 도로별 예상 지연시간이 표시됩니다.", source)
        self.assertNotIn("현재는 분석 기준값", source)
        self.assertNotIn("A의 Dev 예측값", source)
        self.assertIn("예상 지연시간 ' + minuteNumberText(item.extraMinutes)", source)
        self.assertIn("data-time-mode=\"1h\"", source)
        self.assertIn("data-time-mode=\"3h\"", source)
        self.assertIn('dynamic_fields = ["map_color"] + prediction_fields', source)
        self.assertIn("updateRoadContent", source)
        self.assertIn("boundPopup.setContent(popupHtml)", source)
        self.assertIn("map._popup.setContent(popupHtml)", source)
        self.assertIn("map._popup.update()", source)
        self.assertIn("window.updateWeatherRoadContent = updateRoadContent", source)
        self.assertIn("window.updateWeatherRoadContent(layer)", source)
        self.assertIn("preserveCurrentValues", source)
        self.assertIn("applyActiveProperties", source)
        self.assertIn("properties[field] = activeValues[field]", source)
        self.assertIn("layer.setTooltipContent(tooltipHtml)", source)
        self.assertIn("setForecastTime('current')", source)
        self.assertIn("weatherRoadLabelMarkers", source)
        self.assertIn("label_registration", source)
        self.assertIn(".feature = {{properties:", source)
        self.assertIn('for band in ["8분 미만", "8~15분", "15분 이상"]', source)
        self.assertIn("width:270px", source)
        self.assertIn("padding:0 16px 16px", source)
        self.assertIn("서울 도로 기상 대응 현황", source)
        self.assertIn("예상 지연시간 기반 도로 상태 안내", source)
        self.assertNotIn("우선 대응 순위", source)
        self.assertNotIn("<b>도로 ID</b>", source)
        self.assertIn("width:calc(100% + 20px)", source)
        self.assertIn("margin:10px -10px 12px", source)
        self.assertIn("border-top:1px solid #94a3b8", source)
        self.assertIn("font-size:18px", source)
        self.assertIn("평소 통행시간(분)", source)
        self.assertIn("예상 통행시간(분)", source)
        self.assertIn("예상 지연시간(분)", source)
        self.assertIn("minuteNumberText", source)
        self.assertIn('return Number.isInteger(rounded) ? String(rounded) : rounded.toFixed(1)', source)
        self.assertIn('mapped["baseline_minutes"] + mapped["extra_minutes"]', source)
        self.assertIn('mapped[f"prediction_{horizon}h_baseline_minutes"]', source)
        self.assertIn("? '평소 패턴 참고값'", source)
        self.assertIn('data-time-mode="current">평소 패턴</button>', source)
        self.assertNotIn('data-time-mode="current">현재</button>', source)
        self.assertNotIn("현재 분석 기준", source)
        self.assertIn("timeout: 3000", source)
        self.assertIn("maximumAge: 600000", source)
        self.assertIn("leaflet-popup-close-button", source)
        self.assertIn("top:10px;right:25px", source)
        self.assertIn("font-size:35px;line-height:32px", source)
        self.assertIn("margin-left:20px;margin-right:20px", source)
        self.assertNotIn('aliases=["자치구"]', source)
        self.assertIn('"model_set": "test"', source)
        self.assertIn('model_set="dev"', source)
        self.assertNotIn("OpenStreetMap", source)
        self.assertNotIn("CartoDB", source)

    def test_weather_mode_rows_use_train_dev_only_and_rank_vulnerable_roads(self) -> None:
        profiles = pd.DataFrame({
            "weather_scope": ["snow", "snow"],
            "model_set": ["dev", "dev"],
            "road_id": ["R001", "R002"],
            "road_name": ["도로1", "도로2"],
            "direction": ["상행", "하행"],
            "hour": [18, 18],
            "travel_time_ratio_median": [1.5, 1.1],
        })
        baselines = pd.DataFrame({
            "split": ["dev", "dev", "holdout"],
            "road_id": ["R001", "R002", "R001"],
            "direction": ["상행", "하행", "상행"],
            "hour": [18, 18, 18],
            "baseline_travel_time_s": [1800.0, 600.0, 99999.0],
        })
        vulnerable = pd.DataFrame({
            "type": ["snow", "snow"],
            "road_id": ["R001", "R002"],
            "direction": ["상행", "하행"],
            "hit_share": [0.8, 0.2],
            "median_event_ratio": [1.5, 1.1],
            "is_vulnerable": [True, False],
        })
        result = prepare_weather_mode_rows(
            profiles,
            baselines,
            vulnerable,
            weather_scope="snow",
            model_set="dev",
            target_hour=18,
        )
        first = result.set_index("road_id").loc["R001"]
        self.assertAlmostEqual(first["extra_minutes"], 15.0)
        self.assertEqual(first["delay_band"], "15분 이상")
        self.assertEqual(first["priority_rank"], 1)
        self.assertEqual(first["baseline_travel_time_s"], 1800.0)

    def test_weather_mode_attaches_same_base_hour_test_predictions(self) -> None:
        roads = pd.DataFrame({
            "road_id": ["R001"], "direction": ["상행"], "extra_minutes": [2.0],
        })
        predictions = pd.DataFrame({
            "date": ["2025-09-19", "2025-09-19", "2025-09-19"],
            "target_hour": [18, 20, 19],
            "horizon": [1, 3, 1],
            "t_hour": [17, 17, 18],
            "road_id": ["R001", "R001", "R001"],
            "direction": ["상행", "상행", "상행"],
            "prior_tt_min": [10.0, 10.0, 10.0],
            "pred_delay_min": [3.0, 9.0, 99.0],
        })
        result = attach_prediction_horizons(
            roads, predictions, event_date=pd.Timestamp("2025-09-19"), base_hour=17,
        ).iloc[0]
        self.assertEqual(result["prediction_1h_target_hour"], 18)
        self.assertEqual(result["prediction_3h_target_hour"], 20)
        self.assertEqual(result["prediction_1h_extra_minutes"], 3.0)
        self.assertEqual(result["prediction_3h_extra_minutes"], 9.0)
        self.assertEqual(result["prediction_3h_delay_band"], "8~15분")


if __name__ == "__main__":
    unittest.main()
