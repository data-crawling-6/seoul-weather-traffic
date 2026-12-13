# 악천후 모드: 눈 · 비 오는 날 서울 도로 지연 예측

> 2026 데이터크롤링 프로젝트 · 사회문제 해결 유형
> 제출: 2026년 12월 16일(수) 오전 11시 · 발표: 같은 날 12:00~15:30 (북608호, 팀당 15분)

## 한 줄 요약

눈 · 비 오는 날 서울 도로는 해마다 반복해서 마비되지만, 기존 교통혼잡예보는 "어느 도로가 몇 시에 얼마나 느려지는지"를 미리 알려 주지 않는다.
과거 악천후 날의 TOPIS 통행속도 · 기상 · 교통량 데이터로 도로별 지연을 예측하고, TOPIS 교통혼잡예보에 **"악천후 모드"**(도로별 예상 지연 안내)를 더하자고 제안한다.

**검증 질문**: 2025년 12월 4일 퇴근대란을 오후 3시에 미리 알릴 수 있었나? (+ 2026년 7월 14~15일 집중호우)

## 팀 · 역할

| 담당 | 맡는 질문 | 동적 크롤링 | 핵심 분석 |
| --- | --- | --- | --- |
| **A · 예측** | 몇 시간 뒤 각 도로가 평소보다 얼마나 늦어지나? | TOPIS 통행속도 (과제 필수) | 선형회귀 → CatBoost 단계별 실험, 시계열 교차검증, SHAP |
| **B · 날씨와 경보** | 어떤 날씨 조건에서 느려지고, 언제 막히기 시작하나? | 기상특보(대설 · 호우) · 관측 | 정체 경보(로지스틱 · 결정트리), 연관성 분석, 생존분석 |
| **C · 교통량과 공간** | 어느 도로가 취약하고, 보도된 정체와 어떻게 겹치나? | TOPIS 지점별 월간 교통량 · 네이버 뉴스(폭설 · 폭우) | 통행시간 표 · 교통량 매핑, K-means → DTW, Folium 지도 |

자세한 기획 · 역할 · 일정은 팀 노션 페이지를 본다.

## 폴더 구조

```
seoul-weather-traffic/
├── README.md
├── requirements.txt        # 필요한 패키지
├── pytest.ini              # 테스트 설정 (python -m pytest tests)
├── .gitignore
├── .github/workflows/      # 자동 실행 (topis_forecast.yml: TOPIS 예보 수집)
├── api_keys.example.txt    # 키 이름만 적은 견본 (진짜 api_keys.txt는 올리지 않음)
│
├── config/                 # 팀 공통 규칙 · 기준표 (사람이 정하고 코드가 읽는다)
│   ├── periods.yaml        # 연구 기간 · Train/Dev/Test · 출퇴근 시간 · 휴가철 · 날씨 · 정체 기준값
│   ├── roads.csv           # 분석 도로 90개
│   ├── road_aliases.csv    # 뉴스에서 쓰는 도로 별칭
│   ├── topis_gaps.csv      # TOPIS 수집 시스템 공백 41시간
│   └── columns.md          # 공통 열 이름 · 단위 설명서 (사람이 읽는 문서)
│
├── crawling/               # 수집 코드 (담당은 아래 「코드 담당표」)
├── src/                    # 전처리 · 계산 · 분석 코드, 데이터 흐름 순서로 나눔 (담당은 아래 「코드 담당표」)
│   ├── io_utils.py         # 공통 읽기 함수
│   ├── clean/              # 1. 원본 정리 (날씨 · 예보 AWS · 특보)
│   ├── join/               # 2. 자료끼리 합치기 (TOPIS + 날씨, 교통량 지점 ↔ 도로)
│   ├── labels/             # 3. 정답 (평소값 · 정체 정답, 예측 입력에 쓰지 않음)
│   ├── features/           # 4. 예측 입력 (입력용 평소값 · 입력 변수)
│   └── analysis/           # 5. 분석 (교통량 변화 · 군집 · 지도 · 뉴스)
│
├── tests/                  # 코드 테스트, 담당자별 폴더 (kmj/ · ljh/ · ysy/)
│
├── notebooks/              # 분석 (폴더 번호 = 단계, 이니셜 = 담당) · 작성 방법은 아래 「노트북 작성 방법」
│   ├── 00_collect/         # 수집 기록 (담당자별 1개)
│   │   ├── kmj_collect.ipynb
│   │   ├── ljh_collect.ipynb
│   │   └── ysy_collect.ipynb
│   ├── 01_shared/          # 공통 표 만들기
│   │   ├── kmj_topis_check.ipynb
│   │   ├── ljh_weather_events.ipynb
│   │   ├── ysy_travel_time.ipynb
│   │   ├── ysy_volume_road_mapping.ipynb
│   │   └── kmj_vacation_peak.ipynb
│   ├── 02_analysis/        # 분석 · 모델
│   │   ├── ljh_comparison.ipynb
│   │   ├── kmj_prediction.ipynb
│   │   ├── ljh_alert_survival.ipynb
│   │   ├── ljh_comparison_test.ipynb · ljh_alert_survival_test.ipynb   # 12/5 Test 사본
│   │   ├── ljh_combined.ipynb       # A + B 통합 평가 · 10% 미달 원인 · SHAP Test
│   │   ├── ljh_b_checks.ipynb       # B Test 확인 · 빠진 확인 · 도로별 강수
│   │   └── ysy_clustering.ipynb
│   └── 03_case/            # 사례 검증
│       └── ljh_case.ipynb           # 사례 날 타임라인 (연습 · Test) · 2022-08-08 범위 밖 사례
│
├── data/
│   ├── raw/                # 원본 (깃에 올리지 않음). 팀 공유 드라이브에서 받아 여기에 푼다. 모든 코드는 이 아래만 읽는다
│   │   ├── topis_speed/    # A: TOPIS 통행속도 월별 YYYY-MM.csv 50개 · topis_manifest.csv
│   │   ├── topis_traffic_volume/ # C: TOPIS 교통량 원본 xlsx 26개 (YYYY-MM.xlsx)
│   │   ├── link_coords/    # C: 링크 좌표 원본 (20261123T213044 최종본)
│   │   ├── road_links/     # C: 서울특별시 교통소통 표준링크 매핑정보_20250306.xlsx (열린데이터광장, `ysy_volume_road_mapping` 노트북이 읽음)
│   │   ├── naver_news/     # C: 뉴스 기사 원문 7개
│   │   ├── asos/           # B: ASOS 서울(108) 월별 csv
│   │   ├── kma_warning/    # B: 특보 목록 · 통보문 본문
│   │   ├── kma_fcst/       # B: 과거 단기예보 격자
│   │   ├── kma_aws/        # B: 구별 AWS 시간자료
│   │   ├── hanriver_level/ # B: 한강 수위 10분 자료 (홍수통제소 HRFCO)
│   │   └── seoul_road_heating/ # B: 자치구별 도로 열선 설치 현황
│   ├── derived/            # 원본으로 만든 결과 (깃에 올리지 않음, 커서 팀 공유 드라이브로 나눔)
│   │   ├── topis_weather/  # C: TOPIS + 날씨 결합표. 통행시간 v04 = 연구 기간용 (평소값 · 분석) · v05 = v04 + 10월 (교통량 비교용) · 링크 기본표 v02 · B 24시간 도로 표 `road_hourly_24h_*_v01`
│   │   ├── topis_traffic_volume/ # C: 교통량 정리 parquet (train · eval) · 교통량 + 악천후일 결합 CSV
│   │   ├── road_lines/     # C: 도로 선 geojson (링크 좌표로 만듦)
│   │   ├── seoul_road_heating/ # B: 도로 열선 원본을 UTF-8로 바꾼 복사본 (원본은 CP949)
│   │   └── naver_news/     # C: 뉴스 분류 결과 (기사 · 검수 · 사건 연결 · 통제 도로 후보)
│   ├── shared/             # 팀 공통 작은 표 (깃에 올림): 날씨 · 평소값 · 정체 정답 · 입력 변수
│   │   ├── train_dev/      # Train + Dev (겨울 2022~23 · 2023~24 · 2024~25 / 여름 2023 · 2024 · 2025). 둘은 model_set 열로 나눈다
│   │   ├── holdout/        # Test 시즌 (겨울 2025~26 / 여름 2026, model_set = test) · 발표 직전까지 열지 않기
│   │   ├── traffic_volume_direction_map.csv # 교통량 지점 방향 ↔ TOPIS 도로 방향
│   │   └── waterlevel_stations.csv          # 한강 수위 관측소 목록
│   └── sample/             # 작은 샘플 (코드 테스트용)
│
├── outputs/
│   ├── figures/            # 그래프, 사람별 폴더 (ljh/ · ysy/)
│   └── tables/             # 표, 사람별 폴더 (ljh/ · kmj/ · ysy/). 바로 아래에는 공용 입력표만 (stable_links_* · topis_weather_merge_summary_*, 자동 수집이 읽으니 옮기지 않기)
│
└── logs/                   # 크롤링 실행 로그 (발표 증거용)
    ├── kmj/                # A 실행 기록. 코드 이름 폴더마다 (topis_speed/ · topis_forecast/ · prior_baseline/ · features/), 화면 캡처도 그 폴더에
    ├── ljh/                # B 실행 기록. 코드 이름 폴더마다 (kma_apihub/ · kma_asos/ · kma_warning/ · hrfco_waterlevel/ · road_baseline/ · link_baseline/ · volume_direction/ · hourly_24h/ · vulnerable_roads/ · alert_model/ · trigger_rule/)
    └── ysy/                # C 실행 기록. 코드 이름 폴더마다 (실행마다 시각 · 성공 여부가 붙은 파일)
        ├── link_coords/
        ├── naver_news/
        ├── topis_weather_merge/
        ├── traffic_analysis/
        ├── traffic_volume/
        └── volume_road_mapping/
```


### 코드 담당표

폴더는 사람이 아니라 하는 일로 나누고, 담당은 이 표에 적는다. 이름순으로 보면 같은 작업끼리 모인다.

**crawling/ (수집)**

| 파일 | 담당 | 수집하는 것 | 저장 위치 |
| --- | --- | --- | --- |
| `topis_speed.py` | A 민주 | TOPIS 통행속도 (Selenium) | `data/raw/topis_speed/` |
| `topis_forecast.py` | A 민주 | TOPIS 혼잡예보, 매일 06시 자동 (GitHub Actions) | `data-collect` 브랜치 |
| `kma_asos.py` | B 정희 | 기상청 ASOS 서울 관측 (공공데이터포털 API) | `data/raw/asos/` |
| `kma_apihub.py` | B 정희 | 과거 단기예보 · 구별 AWS (기상청 API허브). `--part oos2022`는 새 기간 2022-08 평일 | `data/raw/kma_fcst/`, `kma_aws/` |
| `kma_warning.py` | B 정희 | 기상특보 목록 · 통보문 (Selenium) | `data/raw/kma_warning/` |
| `hrfco_waterlevel.py` | B 정희 | 한강 수위 (한강홍수통제소 API) | `data/raw/hanriver_level/` |
| `topis_notice.py` | B 정희 | TOPIS 공지사항 (화면 뒤 데이터 요청을 requests로 직접 호출, 2015-10~) | `data/raw/topis_notice/` |
| `traffic_volume.py` | C 서연 | TOPIS 월별 교통량 xlsx (Selenium) | `data/raw/topis_traffic_volume/` |
| `link_coords.py` | C 서연 | 링크 좌표 (서울시 API) · 도로 선 만들기 | `data/raw/link_coords/`, `data/derived/road_lines/` |
| `naver_news.py` | C 서연 | 네이버 뉴스 (Selenium) · 분류 | `data/raw/naver_news/`, `data/derived/naver_news/` |

**src/ (전처리 · 계산 · 분석)**

| 파일 | 담당 | 하는 일 |
| --- | --- | --- |
| `io_utils.py` | 공통 | 데이터 위치, TOPIS 읽기, Train · Dev · Test 붙이기(`add_model_set`), 공통 표 읽기(`load_processed`), 날씨 판정 붙이기 |
| `clean/weather.py` | B 정희 | 시간별 날씨 표, 눈 · 비 사건, 연구 기간, 악천후일 · 비교일 90일 |
| `clean/weather_seoul.py` | B 정희 | 예보 · AWS를 서울 전체 값(평균 · 최대 · 권역)으로 |
| `clean/warnings_seoul.py` | B 정희 | 특보 통보문 → 서울 특보 상태 |
| `join/volume_direction.py` | B 정희 | 교통량 지점에 TOPIS 상행 · 하행 붙이기 |
| `join/topis_weather_merge.py` | C 서연 | TOPIS + 날씨 결합표 (도로 통행시간 v04 · v05, 링크 v02) |
| `join/volume_road_mapping/` | C 서연 | 교통량 지점 ↔ TOPIS 도로 · 링크 연결. 단계별 모듈: `audit` ① 입력 점검 · `candidates` ② 후보 · `review` ③ 검토 · `official` ④ 공식 매핑 · `checks` ⑤ 사후 점검 · `history` 좌표 이력 · `common` 공통 · `candidate_diagnostics` 후보 진단. 실행: `python -m src.join.volume_road_mapping <명령>` |
| `labels/road_baseline.py` | B 정희 | 도로 · 방향 평소 통행시간, 정체 기준 후보 비교 |
| `labels/link_baseline.py` | B 정희 | 링크 평소값, 정체 길이 비율 → 정체 정답(`is_congested`) |
| `features/prior_baseline.py` | A 민주 | 예측 입력용 평소값 (그날 이전 28일) |
| `features/features.py` | A 민주 | 예측 모델 입력 변수 표 |
| `analysis/hourly_24h.py` | B 정희 | 24시간 · 주말 도로 표 (평일 · 토 · 일 따로 평소값, 비율 · 정체). 24시간 비교 · 생존분석 입력 → `data/derived/topis_weather/road_hourly_24h_*_v01.parquet` |
| `analysis/vulnerable_roads.py` | B 정희 | 반복 취약 도로 목록 (눈 · 비 따로, 최소 비율은 Dev로) → `data/shared/train_dev/vulnerable_roads_train_dev.csv` (C 지도 · 열선 · 제설 우선 구간) |
| `analysis/alert_model.py` | B 정희 | 정체 경보 모델 (특보 기준선 · 로지스틱 · 결정트리, 1 · 3시간 전)과 경보 기준 (Dev 재현율 80%) → `outputs/tables/ljh/alert/` |
| `analysis/trigger_rule.py` | B 정희 | 악천후 모드 발동 기준 (예보 · 지금 관측으로 서울 전체 모드 켜기) → `data/shared/train_dev/trigger_hours_train_dev.csv` (C 지도 · 시제품) |
| `analysis/traffic_analysis.py` | C 서연 | 교통량 변화 · 군집(K-means · DTW) · 지도 · 뉴스 연결 |
| `analysis/c_analysis_completion.py` | C 서연 | 보완 분석: 날씨 조건 연관성 · 취약 간선도로 열선 비교 (Train · Dev, 인과 해석 안 함) |
| `analysis/news_case_comparison.py` | C 서연 | 대표 뉴스 사례와 C 교통 결과 · A Dev 예측을 한 표로 |
| `analysis/case_comparison_map.py` | C 서연 | 발표용 사례 지도: Test 사례의 예측값과 실제값을 좌우 지도로 |
| `analysis/prediction_share.py` | A 민주 | 팀에 넘기는 도로별 Dev · Test 예측 표 → `data/shared/*/prediction_*.parquet` |
| `analysis/final_eval.py` | A 민주 | 예측 최종 평가. Test는 `--open-test`로 한 번만 연다 (잠금 `logs/kmj/final/test_opened.json`) |
| `analysis/shap_values.py` | A 민주 | 최종 예측 모델 SHAP (Train 학습, Dev 계산) |
| `analysis/failure_analysis.py` | A 민주 | 예측 실패 분석 (Dev, Test를 연 뒤 `--test`로 한 번) |
| `analysis/case_check.py` | A 민주 | 사례 날(2025-12-04 · 2026-07-14) 그 시각에 예측했다면 |
| `analysis/no_state_check.py` | A 민주 | 설명용: 직전 교통 상태를 빼면 날씨 효과가 얼마나 되나 (Test 뒤 탐색, 판정 아님) |
| `analysis/oos_predict.py` · `oos_failure.py` | A 민주 | 범위 밖 사례 2022-08-08 예측 · 실패 분석 |
| `analysis/topis_compare.py` | A 민주 (비교 B) | TOPIS 혼잡예보 vs 실제 통행시간 (평일 11/30 ~ 12/11) |
| `analysis/combined_eval.py` | B 정희 | 예측(A) + 경보(B) 통합 평가 (Dev, Test를 연 뒤 `--test`) |
| `analysis/case_timeline.py` | B 정희 | 사례 날 무엇이 언제 울렸나 (악천후 모드 · 경보 · 특보) |
| `analysis/oos_case.py` · `oos_case_figure.py` · `combined_oos_ab.py` | B 정희 | 범위 밖 사례 2022-08-08 (모드 · 경보, A 예측과 비교) |
| `analysis/b_test_check.py` · `shap_test_check.py` | B 정희 | B 판정 · SHAP 방향을 Test에서 확인 (Test를 연 뒤 한 번) |
| `analysis/b_gap_check.py` · `aws_local_check.py` | B 정희 | 빠진 확인 (Q1 Test · 사고 의심 시간 · 어는비 등), 도로별 구 강수 (설명용) |
| `analysis/why_below10.py` · `why10_lgbm_check.py` · `why10_test.py` | B 정희 | 날씨 효과 10% 미달 원인 (Dev, LightGBM 확인, Test 보충) |
| `analysis/vulnerable_a_error.py` | B 정희 | 반복 취약 도로에서 A가 덜 예측하나 (Dev · Test) |
| `analysis/delay_local.py` · `delay_validation(_fit).py` · `delay_hybrid(_fit).py` | B 정희 | Test 이후 경보 추가 탐색 E0~E11 (Train · Dev만, 공식 결과 아님). 실행 순서는 각 파일 맨 위 |
| `analysis/snow_input_check.py` | B 정희 | 신적설 입력 처리 확인 E12: 3시간마다만 기록되는 신적설 대신 최근 기록값 · 적설 증가량 (Dev, 공식 결과 아님) |
| `analysis/oos_summer2022.py` · `oos_summer2022_alert.py` | B 정희 | 새 기간 2022-08 평일: A 날씨 효과 다시 재기 · 경보 E0 vs E1 (기준은 돌리기 전에 정함, Test 이후 보충) |
| `analysis/notice_closure.py` | B 정희 | TOPIS 공지로 본 날씨 통제 도로: ① 반복 취약 도로 vs 공식 통제 기록 ② 모드 · 특보 · 통제 순서 (보충, 공식 결과 아님) |
| `analysis/presentation_supplement.py` | B 정희 | 발표 전 보완: 통제로 빈 속도(결측) 확인 · 비 반복 도로 근거 한 표(취약 · 공지 · 뉴스). 정리는 `outputs/reports/ljh/supplement/presentation_supplement_v1.md` (보충, 공식 결과 아님) |
| `analysis/trigger_window.py` | B 정희 | 악천후 모드가 같은 출퇴근 구간의 뒤 시각 예보도 보게 하면 시작을 더 잡나 (Train · Dev · 2022-08, 보충, 공식 결과 아님) |
| `analysis/presentation_figures.py` | B 정희 | 발표용 그림 4개: 평일 24시간 히트맵, 반복 취약 도로 Train · Dev · Test, 강도 × 도로 유형, 비 · 눈 시작 전후 곡선(Test 사건 포함, 부트스트랩 띠) → `outputs/figures/ljh/presentation/` (보충, 공식 결과 아님) |
| `analysis/presentation_onset.py` | B 정희 | 발표 전 보완 4 · 5: 반복 취약 도로 vs 나머지의 비 · 눈 시작 전후 곡선, 시작 → 지연 정점 시차 · 오르는 속도 → `outputs/tables/ljh/presentation/`. 정리는 `outputs/reports/ljh/supplement/presentation_supplement2_v1.md` (보충, 공식 결과 아님) |
| `analysis/metric_review.py` | B 정희 | 평균 오차와 큰 지연 포착 · 90% 오차를 한 표로 (Dev 새 계산 + Test · 2022-08 기존 표, 보충, 공식 결과 아님) |

## 실행 순서

0. **수집 기록** (`notebooks/00_collect/`): 수집이 끝나면 담당자별로 핵심 코드 · 로그 · 화면 · 결과 · 실패 기록을 정리
1. **수집** (`crawling/`): TOPIS 통행속도(A), 기상특보 · ASOS · 예보 · AWS · 한강 수위(B), 뉴스 · 교통량(TOPIS 월별 파일) · 링크 좌표(C)
2. **공통 표 만들기** (`notebooks/01_shared/`): 악천후 사건 · 연구 기간(B) → 도로 통행시간 표(C) → 교통량 매핑(C)
3. **분석 · 모델** (`notebooks/02_analysis/`): 비교 분석 · 경보 · 생존분석(B), 예측(A), 군집(C)
4. **사례 검증** (`notebooks/03_case/`): 2025-12-04 폭설 · 2026-07-14~15 집중호우 · 2022-08-08 범위 밖 사례 (B)
5. **최종 평가** (12/5, 한 번): `python src/analysis/final_eval.py --open-test`(A)가 Test를 열고 잠금 파일을 남긴다. 이후 B · A의 Test 확인(`combined_eval.py --test`, `b_test_check.py`, `failure_analysis.py --test` 등)은 Dev에서 정한 모델 · 기준을 그대로 쓴다
6. **Test 이후 보충 · 추가 탐색**: 이유 분석(`why10_test.py`, `vulnerable_a_error.py`), 경보 추가 탐색 E0~E11(`delay_*.py`, Train · Dev만), 혼잡예보 비교(`topis_compare.py`), 공지로 본 날씨 통제(`topis_notice.py` → `notice_closure.py`), 새 기간 2022-08 추가 검증(`oos_summer2022.py` → `oos_summer2022_alert.py`), 발표 전 보완(`presentation_supplement.py`: 결측 확인 · 비 반복 도로 근거), 악천후 모드 뒤 시각 예보(`trigger_window.py`), 평균 오차 · 큰 지연 지표 한 표(`metric_review.py`). 원본을 다시 받았거나 입력이 바뀌었으면 `python src/analysis/oos_summer2022.py --refit`으로 A 예측 사본을 다시 만든다(기본 실행은 있던 사본을 다시 쓴다). 공식 결과는 바꾸지 않는다

## 결과 요약

자세한 숫자 · 근거 파일은 팀 노션 '분석 결과 · 해결안'에 있다. Test는 2025~26 겨울 · 2026 여름, 2026-12-05에 한 번 열었다.

| 질문 | Test 결과 |
| --- | --- |
| 얼마나 느려지나 (Q1) | 평일 출퇴근 중앙값: 강한 비는 평소보다 약 2%, 많은 눈은 약 6% 느렸다. 평균은 조금이지만 일부 도시고속도로는 크게 느려진다 |
| 어디서 반복되나 (Q2) | 반복 취약 도로 · 방향(비 9 · 눈 8개)이 Test에서도 다시 상위 20%에 들었다 (lift 3.4 · 2.7, 순열 p < 0.001) |
| 언제 피해가 큰가 (Q3) | 평일 비는 출퇴근이 밤보다 더 느려진다 (Test +0.025). 눈은 보류 |
| 예측 (Q5, A) | 날씨 · 예보를 더한 효과는 악천후 3시간 전 오차 -2.8%로 목표(-10%)에 못 미쳤다. 모델 자체는 악천후 3시간 전 평균절대오차가 평소값보다 약 17% 작다(1.95분 → 1.62분) |
| 경보 (Q5, B) | 악천후 큰 지연(1.3배 이상) 1시간 전 알림: A만 24% → A + B 41%, 같은 양의 특보는 21%. 악천후 모드는 악천후 출퇴근의 91%를 미리 켰다 |
| 사례 | 2025-12-04 · 2026-07-14 모두 악천후 모드가 첫 정체 3시간 전(15시)에 켜졌다. 12/4 20시 큰 눈은 A 예측이 놓쳤다 |

**Test 이후 추가 탐색 (Dev, 공식 결과 아님)**: 같은 시간대별 경보 수에서 큰 지연 전용 분류기(E1)로 포착률 1시간 전 64.7% → 70.3%, 3시간 전 31.6% → 36.3%. 지역 기상 · 계절 분리 · 하이브리드는 같은 경보 수에서 효과가 없었다.

**2022년 8월 평일 22일 추가 검증 (공식 Test 이후, 연구 기간 밖 자료)**: 날짜 · 목표 시각 · 시차마다 경보 수를 E0와 같게 고정하면 E1은 악천후 큰 지연 404건 중 1시간 전 61.1% → 65.6%(+18건), 3시간 전 24.3% → 26.7%(+10건)를 잡았다. 이미 사례로 본 8/8~8/12를 빼도 +6.8%p · +3.4%p로 방향이 같았고(남은 악천후 4일 · 사건 3개), 맑은 날 3시간 전은 25.9% → 23.3%로 줄었다. 공식 Test의 24% → 41%는 A만과 A + B의 비교이고, 8월의 61.1% → 65.6%는 같은 경보 수에서 E0와 E1의 비교다. 같은 기간 A의 날씨 효과(악천후 3시간 전 MAE, 5단계 vs 3단계)는 8월 전체 +2.95%, 8/8~8/12 제외 -4.91%로 목표에 못 미쳤다. 근거 `outputs/tables/ljh/oos_summer2022/`

목표 미달의 원인 · 시도한 방안 · 남은 방안은 `outputs/reports/ljh/why10/goal_gap_plan_v1.md`에 모았다.

**알려진 한계 (코드는 보고한 숫자와 같게 그대로 둔다)**

- `src/clean/weather.py`는 3시간 신적설 결측을 0으로 채운다. 3시간마다만 기록되는 값이라, 2025-02-06처럼 눈이 쌓이는 중에도 0이 들어간 시간이 있다. 고치면 입력 · 모델 · Test 평가를 모두 다시 해야 해서 후속 과제로 둔다
- `src/analysis/prediction_share.py`는 공유 예측표를 소수점 넷째 자리로 반올림해 저장한다. 이 때문에 Test 예측 6행의 큰 지연(1.3배) 판정이 원래 정밀도와 다르다
- 악천후 모드는 목표 시각의 예보만 본다. 2025-02-06 15시에는 19 · 20시 눈 예보가 있었지만 18시 모드가 켜지지 않았다
- 눈 사건이 적고(Test 눈 사건 4개), 하천변 도로 통제는 속도가 비어 정답에서 빠진다
- `src/analysis/notice_closure.py`는 C의 도로 별칭 사전으로 공지에서 도로를 찾고, 이름 뒤에 구 · 동 · 역 · ○가가 붙으면 지명으로 보고 뺀다. 날씨 관련 공지 244건에서는 잘못 빠진 도로가 없었지만, 공지 전체에서는 "강변북로 구리방향" · "북부간선도로 동부간선도로"처럼 도로가 잘못 빠지는 경우가 있다. 공지 전체를 분석할 때는 규칙을 보완해야 한다

## 데이터 기준

| 항목 | 기준 |
| --- | --- |
| 학습 (3년) | 겨울 2022~23 · 2023~24 · 2024~25 / 여름 2023 · 2024 · 2025 |
| 평가 (한 번만) | 겨울 2025~26 (12/4 포함) / 여름 2026 |
| 연구 기간 | 겨울 11/27 ~ 3/10 · 여름 5/9 ~ 9/23 (학습 3년 첫 · 마지막 사건 평균, `config/periods.yaml`) |
| 분석 단위 | 모델 · 군집은 도로 × 방향 (도시고속 11 + 주간선 79 = 90개 × 2방향), 지도는 구간(링크ID) |
| 공통 형식 | 링크ID × 날짜 × 시간 (열 이름은 `config/columns.md`) |
| 평가 시간 | 평일 출근 07~09시 · 퇴근 17~20시 → TOPIS 열 "~08 · ~09시" / "~18 · ~19 · ~20시" |
| 시간 기준 | 끝 시각 기준: TOPIS "~08시" = 07:00~08:00 평균, ASOS 08시 강수량 = 07:00~08:00 누적 → 같은 시각끼리 붙인다. TOPIS "~24시"는 다음 날 00시 |

## 노트북 작성 방법

### 노트북 이름 (폴더 번호 = 단계, 이니셜 = 담당)

`notebooks/단계폴더/이니셜_내용.ipynb` (예: `notebooks/01_shared/ljh_weather_events.ipynb`). 이니셜은 `ljh` 이정희(B 날씨와 경보) · `ysy` 양서연(C 교통량과 공간) · `kmj` 강민주(A 예측) · `all` 함께. 단계 폴더 이름순으로 정렬하면 작업 순서가 된다. 노트북은 저장소 루트를 `README.md`와 `.git`이 있는 폴더로 찾으므로 폴더 깊이와 상관없이 실행된다.

| 폴더 | 단계 | 언제 | 노트북 |
| --- | --- | --- | --- |
| `00_collect/` | 수집 기록: 어떻게 받았나 | ~ 11/25 | `kmj_collect` · `ljh_collect` · `ysy_collect` |
| `01_shared/` | 공통 표 만들기: 원본을 다듬어 셋이 같이 쓰는 표로 | ~ 11/25 (동결) | `kmj_topis_check` → `ljh_weather_events` → `ysy_travel_time` → `ysy_volume_road_mapping` → `kmj_vacation_peak` |
| `02_analysis/` | 분석 · 모델 | 11/26 ~ 12/2 | `ljh_comparison` · `kmj_prediction` · `ljh_alert_survival` · `ysy_clustering` · `ljh_combined` · `ljh_b_checks` (Test 사본: `*_test`) · `ljh_supplement` (Test 이후 보충: TOPIS 공지 · 2022-08 추가 검증) |
| `03_case/` | 사례 검증 | 12/3 ~ 12/9 | `ljh_case` |

- 뒤 폴더는 앞 폴더의 결과를 읽는다 (`02_analysis`는 `01_shared`의 공통 표, `03_case`는 `02_analysis` 결과).
- `01_shared` 안은 화살표 순서로 이어진다: TOPIS 원본 확인 → 악천후 사건 · 연구 기간 → 도로 통행시간 표 → 교통량 매핑 → 휴가 절정 주간. 다른 폴더 안은 순서 차이가 없다.
- 데이터를 받거나 만드는 셀은 처음 셀의 `RUN_BUILD = False`(기본)일 때 건너뛰고, 이미 만든 결과만 읽어서 보여 준다 (`ysy_travel_time` · `ysy_volume_road_mapping`). 다시 만들 때만 `True`로 바꾼다.

### .py와 노트북 나누기

| 무엇 | 어디에 | 왜 |
| --- | --- | --- |
| 수집 본체 (오래 도는 것) | `crawling/*.py`, 터미널에서 실행 | 1시간씩 도는 수집이 노트북 커널과 함께 끊기지 않게, 이어받기 · 재시도 옵션을 쓰려고 |
| 여러 명이 쓰는 전처리 · 계산 | `src/<단계>/*.py` | 한 곳만 고치면 모두에게 반영되게 |
| 수집 기록 · 확인 · 분석 · 모델 · 그래프 | `notebooks/<단계>/*.ipynb` | 과정과 결과를 한눈에 보고 PPT 근거로 쓰려고 |

- 처음 해 보는 전처리는 노트북에서 먼저 짜도 된다. 다른 사람도 쓰게 되면 `src/`로 옮긴다.
- **Train · Dev · Test는 폴더가 아니라 `model_set` 열로 고른다.** 규칙은 `config/periods.yaml`의 `model_sets` 한 곳. 읽을 때 `src.io_utils.load_processed("weather_hourly")`(Test 빼고) 또는 `add_model_set(df)`로 붙이고, 마지막 평가 때만 `include_test=True`로 연다.
- `data/shared/` 공통 표는 **.py로만 만든다**. 노트북은 읽기만 하고, 노트북에서 만든 그래프 · 표는 `outputs/`에 저장한다.

### 수집 기록 노트북 `00_collect/이니셜_collect.ipynb` (담당자별 1개)

노트북은 .py를 **실행하지 않고 읽기만** 한다 (다시 실행해도 데이터를 다시 받거나 덮어쓰지 않는다). 예시는 `notebooks/00_collect/ljh_collect.ipynb`. 복사해서 이름과 자료만 바꿔 쓴다.

```
맨 위   자료 목록 표 (자료 · 방법 · 코드 파일)
        준비 셀: show_func · log_summary · show_table 함수
자료마다 (1, 2, 3 …)
  ① 출처 · 흐름 · 실행한 명령어 · 어려웠던 점 한두 줄
  ② 핵심 코드: 함수마다 '하는 일 · 동적 페이지라서 한 처리' 설명 표 + show_func로 원문 보여 주기
  ③ 실행 화면: logs/이니셜/코드이름/ 전후 캡처 (Selenium 자료)
  ④ 실행 로그 요약: 기간 · 건수 · WARNING/ERROR 수
  ⑤ 결과 표: 행 수 · 기간 · 결측 · 앞 몇 줄
마지막  실패 · 재시도 모아 보기: 로그의 WARNING/ERROR를 종류별로 세기 + 문제 → 원인 → 해결 → 결과 표
        정리: 결과 파일 · 건수
```

- **핵심 코드 설명은 PPT 필수 항목**(공지 3번)이다. ②의 설명 표를 그대로 PPT에 옮긴다.
- 코드는 노트북에 복사하지 않고 `show_func("crawling/xxx.py", "함수명")`으로 원문을 띄운다 (.py를 고쳐도 노트북과 안 어긋남).
- 실제 실행 장면을 남기고 싶으면 짧은 시험 실행만 셀로 넣는다: `!python ../crawling/xxx.py --test`

### 로그 규칙 (실패 · 재시도 기록)

1. 로그는 **이어 쓰기** (`logging` `mode="a"`). 덮어쓰지 않아야 처음 실패부터 해결까지 순서대로 남는다.
2. 재시도는 `WARNING`, 끝내 실패하거나 멈추면 `ERROR`. 예: `2024-11 시도 2/3 실패: 403 ...`
3. 끝까지 실패한 건은 마지막에 "실패 N건"으로 남기고, 다시 실행해서 몇 건이 채워졌는지도 남긴다.
4. 인증키는 `***`로 가린다 (오류 메시지에 요청 주소가 통째로 찍힌다).
5. 고친 뒤에도 실패 로그는 지우지 않는다 (PPT 5번 · 어려웠던 점의 증거).

### 커밋 전

- **Kernel → Restart & Run All** 후 결과까지 저장해서 커밋한다. 출력이 비어 있는 노트북은 기록이 아니다.
- 출력은 짧게: 전체 DataFrame 대신 `head()` · 요약, 긴 로그는 끝부분만.
- 노트북은 자기 것만 고친다 (.ipynb는 merge 충돌을 풀기 어렵다).

## 규칙

- **인증키는 올리지 않는다.** `api_keys.txt`는 `.gitignore`에 들어 있다. 새로 받으면 `api_keys.example.txt`에 키 이름만 추가한다.
- **원본 데이터는 올리지 않는다.** 깃허브는 100MB 넘는 파일을 거부한다. 원본은 팀 드라이브, 공통 표는 `data/shared/`에 CSV로 저장한다 (50MB가 넘으면 parquet).
- **노트북은 자기 것만 고친다.** 같이 쓰는 함수는 `src/`에 `.py`로 만든다.
- **`config/`는 팀의 약속이다.** 바꾸면 모두에게 알린다.
- **크롤링할 때마다 `logs/`에 기록한다.** 수집 시각, 받은 파일 수, 실패 · 재시도를 남긴다 (PPT 근거).


