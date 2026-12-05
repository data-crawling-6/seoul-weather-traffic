"""발표용 악천후 교통 예측·실제 사례 비교 지도.

기존 사용자용 지도와 분리해 Test 사례의 예측값과 실제값을 좌우 지도에
동시에 보여 준다. 화면에는 발표에 필요한 핵심 정보만 남기고, 도로 hover와
두 지도 이동·확대만 동기화한다.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

SCENARIOS = {
    "accurate": {
        "date": "2025-12-04",
        "t_hour": 15,
        "target_hour": 18,
        "horizon": 3,
        "button": "18시",
        "status": "비교적 정확",
        "status_class": "accurate",
        "description": "15시 예측과 18시 실제 통행시간을 비교한 결과, 두 값의 차이는 작았습니다.",
        "insight": "18시에는 실제 통행시간 변화와 3시간 전 예측의 차이가 작았습니다.",
    },
    "missed": {
        "date": "2025-12-04",
        "t_hour": 17,
        "target_hour": 20,
        "horizon": 3,
        "button": "20시",
        "status": "큰 지연 미탐지",
        "status_class": "missed",
        "description": "17시 예측과 20시 실제 통행시간을 비교한 결과, 이후 급증한 정체를 예측이 충분히 반영하지 못했습니다.",
        "insight": "17시에는 교통이 정상에 가까웠지만 이후 정체가 급격히 발생해 큰 지연을 낮게 예측했습니다.",
    },
}

DISTRICT_NAMES = {
    "11110": "종로구", "11140": "중구", "11170": "용산구",
    "11200": "성동구", "11215": "광진구", "11230": "동대문구",
    "11260": "중랑구", "11290": "성북구", "11305": "강북구",
    "11320": "도봉구", "11350": "노원구", "11380": "은평구",
    "11410": "서대문구", "11440": "마포구", "11470": "양천구",
    "11500": "강서구", "11530": "구로구", "11545": "금천구",
    "11560": "영등포구", "11590": "동작구", "11620": "관악구",
    "11650": "서초구", "11680": "강남구", "11710": "송파구",
    "11740": "강동구",
}

PASTELS = [
    "#FADADD", "#FCE1C3", "#FFF1B8", "#E3F2C1", "#CDECCF",
    "#CBEFE8", "#CDE8F6", "#D9E1FA", "#E4D7F5", "#F0D5ED",
    "#F7D6E0", "#F9E2CC", "#F6EDC7", "#DDEDC8", "#CFE7D5",
    "#D1ECEB", "#D6E9F5", "#DBE0F2", "#E7DAEF", "#F1D9E6",
    "#F6DFD6", "#E8E3C8", "#D9E8CF", "#D3E5E1", "#DEE0EE",
]


def display_number(value: float | int | None) -> str:
    """정수는 소수점 없이, 나머지는 소수점 첫째 자리까지 표시한다."""
    if value is None or pd.isna(value):
        return "-"
    rounded = round(float(value), 1)
    return str(int(rounded)) if rounded.is_integer() else f"{rounded:.1f}"


def delay_band(value: float | int | None) -> tuple[str, str]:
    """기존 서비스와 같은 지연 구간·색상을 반환한다."""
    if value is None or pd.isna(value):
        return "자료 없음", "#94A3B8"
    value = float(value)
    if value >= 15:
        return "15분 이상", "#C93434"
    if value >= 8:
        return "8~15분", "#F2A900"
    return "8분 미만", "#18A957"


def select_case_rows(predictions: pd.DataFrame) -> pd.DataFrame:
    """발표에 사용할 폭설 18시·20시의 3시간 전 예측만 선택한다."""
    required = {
        "date", "t_hour", "target_hour", "horizon", "road_id", "road_name",
        "direction", "prior_tt_min", "actual_ratio", "pred_ratio",
        "actual_delay_min", "pred_delay_min", "abs_error_min",
    }
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"사례 예측표 필수 열 누락: {sorted(missing)}")

    data = predictions.copy()
    data["date"] = pd.to_datetime(data["date"], errors="raise")
    selected_parts = []
    for key, spec in SCENARIOS.items():
        part = data.loc[
            data["date"].eq(pd.Timestamp(spec["date"]))
            & pd.to_numeric(data["t_hour"], errors="coerce").eq(spec["t_hour"])
            & pd.to_numeric(data["target_hour"], errors="coerce").eq(spec["target_hour"])
            & pd.to_numeric(data["horizon"], errors="coerce").eq(spec["horizon"])
        ].copy()
        if len(part) != 180:
            raise ValueError(f"{key} 사례 도로·방향은 180행이어야 합니다: {len(part)}")
        if part.duplicated(["road_id", "direction"]).any():
            raise ValueError(f"{key} 사례의 도로·방향 키가 중복됩니다.")
        part["scenario"] = key
        selected_parts.append(part)
    return pd.concat(selected_parts, ignore_index=True)


def _latest_one(directory: Path, pattern: str) -> Path:
    paths = sorted(directory.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"파일을 찾지 못했습니다: {directory / pattern}")
    return paths[-1]


def _prepare_districts(path: Path) -> tuple[gpd.GeoDataFrame, list[dict]]:
    districts = gpd.read_file(path)
    if districts.crs is None:
        districts = districts.set_crs(4326)
    districts = districts.to_crs(4326)
    if len(districts) != 25 or "SIG_CD" not in districts.columns:
        raise ValueError("서울 자치구 경계는 SIG_CD를 포함한 25개 행이어야 합니다.")
    districts["district_name"] = districts["SIG_CD"].astype(str).map(DISTRICT_NAMES)
    if districts["district_name"].isna().any():
        raise ValueError("서울 자치구 코드와 이름을 연결하지 못했습니다.")
    districts["pastel_color"] = PASTELS

    points = districts.to_crs(5179).copy()
    points["geometry"] = points.geometry.representative_point()
    points = points.to_crs(4326)
    labels = [
        {"name": row.district_name, "lat": row.geometry.y, "lon": row.geometry.x}
        for row in points.itertuples()
    ]
    return districts, labels


def _prepare_map_data(root: Path, selected: pd.DataFrame) -> tuple[gpd.GeoDataFrame, list[dict]]:
    mapping_path = root / "data/derived/topis_weather/link_hourly_20261122_v02.parquet"
    geometry_path = _latest_one(
        root / "data/derived/road_lines", "road_lines_*_(성공).geojson"
    )
    # 날짜·시간 필터를 사용해 49백만 행 전체를 읽지 않고 안정 링크 매핑 1,753행만 읽는다.
    mapping = pd.read_parquet(
        mapping_path,
        columns=["link_id", "road_id", "road_name", "direction"],
        filters=[("date", "==", pd.Timestamp("2022-12-21")), ("hour", "==", 8)],
    ).drop_duplicates()
    if len(mapping) != 1753:
        raise ValueError(f"안정 링크 매핑은 1,753행이어야 합니다: {len(mapping)}")

    links = gpd.read_file(geometry_path)
    if links.crs is None:
        raise ValueError("도로 선형 좌표계가 없습니다.")
    links["link_id"] = links["link_id"].astype(str)
    mapping["link_id"] = mapping["link_id"].astype(str)
    mapping["road_id"] = mapping["road_id"].astype("string")
    mapping["direction"] = mapping["direction"].astype("string")

    values = selected.pivot(
        index=["road_id", "road_name", "direction"],
        columns="scenario",
        values=[
            "prior_tt_min", "actual_ratio", "pred_ratio", "actual_delay_min",
            "pred_delay_min", "abs_error_min",
        ],
    )
    values.columns = [f"{scenario}_{metric}" for metric, scenario in values.columns]
    values = values.reset_index()
    values["road_id"] = values["road_id"].astype("string")
    values["direction"] = values["direction"].astype("string")

    mapped = links[["link_id", "geometry"]].merge(mapping, on="link_id", how="inner")
    mapped = mapped.merge(
        values.drop(columns="road_name"),
        on=["road_id", "direction"],
        how="inner",
        validate="many_to_one",
    )
    mapped = gpd.GeoDataFrame(mapped, geometry="geometry", crs=links.crs).to_crs(4326)
    if mapped.empty or mapped["road_id"].nunique() != 90:
        raise ValueError("사례 비교 지도에 90개 도로를 모두 연결하지 못했습니다.")

    road_lines = mapped.dissolve(by=["road_id", "road_name", "direction"], as_index=False)
    points = road_lines.to_crs(5179).copy()
    points["geometry"] = points.geometry.representative_point()
    points = points.to_crs(4326)
    label_rows = []
    for row in points.itertuples():
        item = {
            "key": f"{row.road_id}|{row.direction}",
            "name": row.road_name,
            "direction": row.direction,
            "lat": row.geometry.y,
            "lon": row.geometry.x,
        }
        for scenario in SCENARIOS:
            pred_score = float(getattr(row, f"{scenario}_pred_delay_min"))
            actual_score = float(getattr(row, f"{scenario}_actual_delay_min"))
            item[f"{scenario}_pred_score"] = pred_score
            item[f"{scenario}_actual_score"] = actual_score
            item[f"{scenario}_score"] = max(pred_score, actual_score)
        label_rows.append(item)
    return mapped, label_rows


def _scenario_summaries(summary: pd.DataFrame) -> dict[str, dict]:
    summaries: dict[str, dict] = {}
    for key, spec in SCENARIOS.items():
        rows = summary.loc[
            summary["case"].astype(str).str.startswith(spec["date"])
            & pd.to_numeric(summary["t_hour"], errors="coerce").eq(spec["t_hour"])
            & pd.to_numeric(summary["target_hour"], errors="coerce").eq(spec["target_hour"])
            & pd.to_numeric(summary["horizon"], errors="coerce").eq(spec["horizon"])
        ]
        if len(rows) != 1:
            raise ValueError(f"{key} 사례 요약은 한 행이어야 합니다: {len(rows)}")
        row = rows.iloc[0]
        summaries[key] = {
            **spec,
            "actual_ratio": float(row["actual_ratio_mean"]),
            "pred_ratio": float(row["pred_ratio_mean"]),
            "error_pct": float(row["total_error_pct"]),
            "mae_min": float(row["mae_min"]),
            "roads": int(row["roads"]),
        }
    return summaries


def _safe_geojson(frame: gpd.GeoDataFrame, columns: list[str]) -> dict:
    data = frame[columns + ["geometry"]].copy()
    for column in columns:
        if pd.api.types.is_numeric_dtype(data[column]):
            data[column] = data[column].replace([np.inf, -np.inf], np.nan)
    return json.loads(data.to_json(drop_id=True, na="null"))


def build_html(
    road_geojson: dict,
    district_geojson: dict,
    district_labels: list[dict],
    road_labels: list[dict],
    summaries: dict[str, dict],
    bounds: list[float],
) -> str:
    payload = {
        "roads": road_geojson,
        "districts": district_geojson,
        "districtLabels": district_labels,
        "roadLabels": road_labels,
        "summaries": summaries,
        "bounds": bounds,
    }
    data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f'''<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>서울 악천후 교통 예측 사례 비교</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.css">
  <style>
    :root{{--ink:#0f172a;--muted:#64748b;--line:#94a3b8;--brand:#0f766e;
      --green:#18a957;--orange:#f2a900;--red:#c93434;--card:#fff;--radius:12px}}
    *{{box-sizing:border-box}}
    html,body{{height:100%;margin:0}}
    body{{font-family:"Pretendard","Noto Sans KR",Arial,sans-serif;color:var(--ink);
      background:#e2e8f0;overflow:hidden}}
    button{{font:inherit}}
    .app{{height:100%;display:grid;grid-template-rows:auto minmax(0,1fr);gap:12px;padding:16px}}
    .top-card,.map-card{{background:rgba(255,255,255,.97);border-radius:var(--radius);
      box-shadow:0 4px 18px rgba(15,23,42,.14)}}
    .top-card{{padding:14px 18px;display:grid;grid-template-columns:minmax(320px,1fr) auto;gap:16px;align-items:center}}
    .eyebrow{{font-size:13px;font-weight:700;color:var(--brand);margin-bottom:3px}}
    h1{{font-size:22px;line-height:1.3;margin:0 0 4px}}
    .sub{{font-size:14px;color:#475569}}
    .case-tabs{{width:250px;display:flex;gap:8px;align-items:center}}
    .case-tab{{flex:1;min-width:0;border:1px solid #cbd5e1;border-radius:8px;padding:9px 14px;background:#f8fafc;
      color:#475569;font-size:16px;font-weight:700;text-align:center;cursor:pointer;white-space:nowrap}}
    .case-tab.active{{background:var(--brand);border-color:var(--brand);color:#fff}}
    .metrics{{grid-column:1/-1;display:flex;align-items:center;gap:18px;padding-top:11px;
      border-top:1px solid #94a3b8;min-width:0}}
    .metric-main{{font-size:20px;font-weight:800;white-space:nowrap}}
    .metric-main .arrow{{color:#64748b;margin:0 6px}}
    .metric{{font-size:14px;color:#475569;white-space:nowrap}}
    .metric strong{{color:var(--ink);font-size:16px}}
    .status-tools{{margin-left:auto;display:flex;align-items:center;white-space:nowrap}}
    .maps{{display:grid;grid-template-columns:1fr 1fr;gap:12px;min-height:0}}
    .map-card{{position:relative;overflow:hidden;border:1px solid rgba(148,163,184,.75)}}
    .map-title{{position:absolute;top:12px;left:50%;transform:translateX(-50%);z-index:900;
      min-width:190px;text-align:center;background:rgba(255,255,255,.96);border:1px solid #cbd5e1;
      border-radius:9px;padding:8px 13px;box-shadow:0 2px 9px rgba(15,23,42,.18)}}
    .map-title b{{display:block;font-size:16px}}
    .map-title span{{font-size:12px;color:#64748b}}
    .map{{width:100%;height:100%;min-height:390px;background:#f1f5f9}}
    .legend{{display:flex;gap:14px;align-items:center;white-space:nowrap;font-size:13px;color:#475569}}
    .legend-item{{display:flex;align-items:center;gap:5px}}
    .swatch{{width:22px;height:6px;border-radius:5px;display:inline-block}}
    .district-label{{position:relative;transform:translate(-50%,-50%);font-size:11px;font-weight:800;color:#334155;white-space:nowrap;
      text-shadow:-2px -2px 0 #fff,2px -2px 0 #fff,-2px 2px 0 #fff,2px 2px 0 #fff,0 0 4px #fff}}
    .road-label{{position:relative;z-index:2;transform:translate(-50%,-125%);font-size:11px;font-weight:800;color:#1e293b;white-space:nowrap;background:#fff;
      border:2px solid var(--label-color,#18a957);border-radius:5px;padding:2px 5px;
      box-shadow:0 2px 5px rgba(15,23,42,.38)}}
    .road-tooltip{{font-size:13px;line-height:1.55;min-width:170px}}
    .road-tooltip b{{font-size:14px}}
    .leaflet-tooltip{{border:0;border-radius:8px;box-shadow:0 3px 12px rgba(15,23,42,.24);padding:8px 10px}}
    .leaflet-control-attribution{{font-size:10px}}
    @media(max-width:900px){{body{{overflow:auto}}.app{{height:auto;min-height:100%;padding:10px}}
      .top-card{{grid-template-columns:1fr}}.case-tabs{{justify-content:flex-start;flex-wrap:wrap}}
      .metrics{{flex-wrap:wrap;gap:8px 14px}}.status-tools{{margin-left:0;flex-wrap:wrap;gap:9px 14px}}.maps{{grid-template-columns:1fr}}
      .map{{height:520px}}}}
  </style>
</head>
<body>
<main class="app">
  <section class="top-card" aria-label="사례 요약">
    <div><h1 id="case-title"></h1><div class="sub" id="case-description"></div></div>
    <div class="case-tabs" id="case-tabs"></div>
    <div class="metrics">
      <div class="metric-main"><span id="pred-ratio"></span><span class="arrow">→</span><span id="actual-ratio"></span></div>
      <div class="metric">실제보다 <strong id="error-pct"></strong></div>
      <div class="metric">도로별 평균 오차 <strong id="mae"></strong></div>
      <div class="status-tools">
        <div class="legend" aria-label="지연시간 범례">
          <span class="legend-item"><i class="swatch" style="background:#18a957"></i>8분 미만</span>
          <span class="legend-item"><i class="swatch" style="background:#f2a900"></i>8~15분</span>
          <span class="legend-item"><i class="swatch" style="background:#c93434"></i>15분 이상</span>
        </div>
      </div>
    </div>
  </section>
  <section class="maps" aria-label="예측과 실제 지도 비교">
    <article class="map-card"><div class="map-title"><b>3시간 전 예측</b><span id="pred-time"></span></div><div id="pred-map" class="map"></div></article>
    <article class="map-card"><div class="map-title"><b>실제 교통상황</b><span id="actual-time"></span></div><div id="actual-map" class="map"></div></article>
  </section>
</main>
<script src="https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.js"></script>
<script>
const DATA={data_json};
const COLORS={{low:'#18a957',medium:'#f2a900',high:'#c93434',missing:'#94a3b8'}};
const maps={{pred:L.map('pred-map',{{zoomControl:true,preferCanvas:true,maxZoom:15}}),actual:L.map('actual-map',{{zoomControl:true,preferCanvas:true,maxZoom:15}})}};
const roadGroups={{pred:{{}},actual:{{}}}}; const roadLayers={{pred:[],actual:[]}}; const labelLayers={{pred:L.layerGroup(),actual:L.layerGroup()}};
let scenario='missed', syncing=false, highlighted=null;
function fmt(v){{if(v===null||v===undefined||Number.isNaN(Number(v)))return '-';const n=Math.round(Number(v)*10)/10;return Number.isInteger(n)?String(n):n.toFixed(1)}}
function band(v){{v=Number(v);if(!Number.isFinite(v))return ['자료 없음',COLORS.missing];if(v>=15)return ['15분 이상',COLORS.high];if(v>=8)return ['8~15분',COLORS.medium];return ['8분 미만',COLORS.low]}}
function mapValue(feature,kind){{return feature.properties[scenario+'_'+(kind==='pred'?'pred_delay_min':'actual_delay_min')]}}
function roadKey(p){{return p.road_id+'|'+p.direction}}
function baseStyle(feature,kind){{const b=band(mapValue(feature,kind));return{{color:b[1],weight:5,opacity:1,lineCap:'round',lineJoin:'round'}}}}
function predictedText(v){{const n=Number(v);if(!Number.isFinite(n))return '자료 없음';return n<0?`평소보다 ${{fmt(Math.abs(n))}}분 단축 예상`:`평소보다 ${{fmt(n)}}분 지연 예상`}}
function actualText(v){{const n=Number(v);if(!Number.isFinite(n))return '자료 없음';return n<0?`평소보다 ${{fmt(Math.abs(n))}}분 단축`:`평소보다 ${{fmt(n)}}분 지연`}}
function differenceText(pred,actual){{const diff=Number(pred)-Number(actual);if(!Number.isFinite(diff))return '자료 없음';return diff<0?`실제보다 ${{fmt(Math.abs(diff))}}분 적게 예측`:diff>0?`실제보다 ${{fmt(diff)}}분 많이 예측`:'실제와 같음'}}
function tooltipHtml(p){{const pred=p[scenario+'_pred_delay_min'],actual=p[scenario+'_actual_delay_min'];return `<div class="road-tooltip"><b>${{p.road_name}} · ${{p.direction}}</b><br>예상 결과: ${{predictedText(pred)}}<br>실제 결과: ${{actualText(actual)}}<br>예측 차이: ${{differenceText(pred,actual)}}</div>`}}
function addBase(map){{L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{{z}}/{{y}}/{{x}}',{{attribution:'Tiles &copy; Esri',maxNativeZoom:13,maxZoom:15,opacity:.72}}).addTo(map);
  L.geoJSON(DATA.districts,{{style:f=>({{fillColor:f.properties.pastel_color,fillOpacity:.48,color:'#475569',weight:1.8,opacity:.88}}),interactive:false}}).addTo(map);
  const districtPane=map.createPane('districtLabels');districtPane.style.zIndex=760;districtPane.style.pointerEvents='none';
  DATA.districtLabels.forEach(d=>L.marker([d.lat,d.lon],{{pane:'districtLabels',interactive:false,icon:L.divIcon({{className:'',html:`<div class="district-label">${{d.name}}</div>`,iconSize:null}})}}).addTo(map));
  map.createPane('roadCasing').style.zIndex=440;map.createPane('roads').style.zIndex=450;map.createPane('roadHighlight').style.zIndex=620;map.createPane('roadLabels').style.zIndex=800;
  L.geoJSON(DATA.roads,{{pane:'roadCasing',style:{{color:'#fff',weight:8,opacity:.95,lineCap:'round',lineJoin:'round'}},interactive:false}}).addTo(map);
}}
function clearHighlight(){{if(!highlighted)return;Object.values(maps).forEach(m=>m.getPane('roadHighlight')&&(m.getPane('roadHighlight').innerHTML=''));highlighted=null}}
function highlight(key){{clearHighlight();highlighted=key;['pred','actual'].forEach(kind=>{{const features=(roadGroups[kind][key]||[]).map(x=>x.feature);features.forEach(f=>{{L.geoJSON(f,{{pane:'roadHighlight',style:{{color:'#111827',weight:11,opacity:1,lineCap:'round',lineJoin:'round'}},interactive:false}}).addTo(maps[kind]);L.geoJSON(f,{{pane:'roadHighlight',style:baseStyle(f,kind),interactive:false}}).addTo(maps[kind])}})}})}}
function addRoads(kind){{const layer=L.geoJSON(DATA.roads,{{pane:'roads',style:f=>baseStyle(f,kind),onEachFeature:(feature,l)=>{{const key=roadKey(feature.properties);(roadGroups[kind][key]??=[]).push(l);l.bindTooltip(()=>tooltipHtml(feature.properties),{{sticky:true,direction:'top',opacity:.98}});l.on('mouseover',()=>highlight(key));l.on('mouseout',clearHighlight)}}}}).addTo(maps[kind]);roadLayers[kind].push(layer)}}
function updateRoadStyles(){{['pred','actual'].forEach(kind=>roadLayers[kind].forEach(layer=>layer.setStyle(f=>baseStyle(f,kind))));clearHighlight();updateLabels()}}
function labelLimit(z){{if(z<=10)return 0;if(z===11)return 10;if(z===12)return 20;if(z===13)return 40;return 90}}
function updateLabels(){{['pred','actual'].forEach(kind=>{{labelLayers[kind].clearLayers();const map=maps[kind],limit=labelLimit(map.getZoom());if(!limit)return;const sorted=[...DATA.roadLabels].sort((a,b)=>b[scenario+'_score']-a[scenario+'_score']).slice(0,limit);sorted.forEach(d=>{{const value=d[scenario+'_'+kind+'_score'];const color=band(value)[1];L.marker([d.lat,d.lon],{{pane:'roadLabels',interactive:false,icon:L.divIcon({{className:'',html:`<div class="road-label" style="--label-color:${{color}}">${{d.name}} · ${{d.direction}}</div>`,iconSize:null}})}}).addTo(labelLayers[kind])}});labelLayers[kind].addTo(map)}})}}
function setScenario(key){{scenario=key;const s=DATA.summaries[key];document.querySelectorAll('.case-tab').forEach(b=>b.classList.toggle('active',b.dataset.key===key));document.getElementById('case-title').textContent=`${{s.date.replaceAll('-','.')}} · ${{s.t_hour}}시 예측과 ${{s.target_hour}}시 실제 결과 비교`;document.getElementById('case-description').textContent=s.description;document.getElementById('pred-ratio').textContent=`예측: 평소 통행시간의 ${{s.pred_ratio.toFixed(2)}}배`;document.getElementById('actual-ratio').textContent=`실제: 평소 통행시간의 ${{s.actual_ratio.toFixed(2)}}배`;document.getElementById('error-pct').textContent=`${{Math.abs(s.error_pct).toFixed(1)}}% 낮게 예측`;document.getElementById('mae').textContent=`${{fmt(s.mae_min)}}분`;document.getElementById('pred-time').textContent=`${{s.t_hour}}시 기준 → ${{s.target_hour}}시`;document.getElementById('actual-time').textContent=`${{s.target_hour}}시 관측`;updateRoadStyles()}}
Object.entries(DATA.summaries).forEach(([key,s])=>{{const b=document.createElement('button');b.type='button';b.className='case-tab';b.dataset.key=key;b.textContent=s.button;b.addEventListener('click',()=>setScenario(key));document.getElementById('case-tabs').appendChild(b)}});
Object.values(maps).forEach(addBase);addRoads('pred');addRoads('actual');
const bounds=L.latLngBounds([[DATA.bounds[1],DATA.bounds[0]],[DATA.bounds[3],DATA.bounds[2]]]);maps.pred.fitBounds(bounds,{{padding:[16,16]}});maps.actual.fitBounds(bounds,{{padding:[16,16]}});
function sync(source,target){{source.on('move',()=>{{if(syncing)return;syncing=true;target.setView(source.getCenter(),source.getZoom(),{{animate:false}});syncing=false}});source.on('zoomend',updateLabels)}}sync(maps.pred,maps.actual);sync(maps.actual,maps.pred);
setScenario('missed');setTimeout(()=>{{maps.pred.invalidateSize();maps.actual.invalidateSize();updateLabels()}},80);
</script>
</body></html>'''


def run(root: Path = ROOT) -> dict:
    prediction_path = root / "data/shared/holdout/prediction_test_holdout.parquet"
    summary_path = root / "outputs/tables/kmj/case_test_summary.csv"
    district_path = root / "data/shared/reference/seoul_municipalities_2015.geojson"
    for path in [prediction_path, summary_path, district_path]:
        if not path.exists():
            raise FileNotFoundError(path)

    selected = select_case_rows(pd.read_parquet(prediction_path))
    summaries = _scenario_summaries(pd.read_csv(summary_path, encoding="utf-8-sig"))
    roads, road_labels = _prepare_map_data(root, selected)
    districts, district_labels = _prepare_districts(district_path)

    numeric_fields = [
        f"{scenario}_{metric}"
        for scenario in SCENARIOS
        for metric in [
            "prior_tt_min", "actual_ratio", "pred_ratio", "actual_delay_min",
            "pred_delay_min", "abs_error_min",
        ]
    ]
    road_fields = ["road_id", "road_name", "direction"] + numeric_fields
    roads_geojson = _safe_geojson(roads, road_fields)
    district_geojson = _safe_geojson(
        districts, ["SIG_CD", "district_name", "pastel_color"]
    )
    bounds = [float(value) for value in roads.total_bounds]
    html = build_html(
        roads_geojson, district_geojson, district_labels, road_labels, summaries, bounds
    )

    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%f") + "_(성공)_v01"
    figure_dir = root / "outputs/figures/ysy"
    table_dir = root / "outputs/tables/ysy"
    log_dir = root / "logs/ysy/traffic_analysis"
    for directory in [figure_dir, table_dir, log_dir]:
        directory.mkdir(parents=True, exist_ok=True)
    paths = {
        "html": figure_dir / f"case_comparison_{stamp}.html",
        "roads": table_dir / f"ysy_case_comparison_roads_{stamp}.csv",
        "log": log_dir / f"case_comparison_{stamp}.json",
    }
    paths["html"].write_text(html, encoding="utf-8")
    selected.to_csv(paths["roads"], index=False, encoding="utf-8-sig")
    result = {
        "status": "성공",
        "purpose": "발표용 과거 사례의 3시간 전 예측과 실제 교통상황 비교",
        "default_case": "2025-12-04 17시 예측 → 20시 결과",
        "cases": summaries,
        "roads_per_case": 180,
        "mapped_links": int(len(roads)),
        "test_reopened": False,
        "inputs": {
            "predictions": str(prediction_path),
            "summary": str(summary_path),
        },
        "outputs": {name: str(path) for name, path in paths.items()},
    }
    paths["log"].write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    print(json.dumps(run(args.root), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
