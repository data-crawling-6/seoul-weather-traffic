"""
범위 밖 사례(2022-08-08 강남 침수) 예측용 날씨 표 (B 담당)

A가 2022-08-08 · 08-09 출퇴근을 연구 기간 밖 사례로 예측할 때 쓰는 날씨 입력을, Train · Dev · Test 표와
같은 열로 따로 만든다. Train · Dev · Test 표는 건드리지 않는다.

받는 것 (이미 받은 것은 건너뛴다)
  ASOS 서울(108) 2022-07 · 08     → data/raw/asos_oos/        (data/raw/asos 에 넣으면 사건 번호가 앞에서부터 다시 매겨져서 따로 둔다)
  AWS 서울 29개 지점 · 단기예보   → data/raw/kma_aws, data/raw/kma_fcst (파일 이름에 시각이 있어 섞여도 됨. 기존 정리에서는 split 이 없어 빠진다)
  한강 수위 2022-08 (서울 관측소) → data/raw/hanriver_level (기존 정리에서는 2022년이 빠진다)
  기상특보는 Selenium이라 따로 받는다:
    python crawling/kma_warning.py --start 2022-07-25 --end 2022-08-12 --raw-dir data/raw/kma_warning_oos

실행
  python crawling/oos_weather.py --dry-run   # 호출 수만
  python crawling/oos_weather.py             # 받고 정리
  python crawling/oos_weather.py --parse     # 정리만

결과 (data/shared/oos/, 열은 train_dev 표와 같다. split 열 값은 oos)
  weather_hourly_oos.csv    ASOS 시간 표 + 비 · 눈 사건 · 영향 시간 · 특보 상태 (2022-07-01 ~ 08-31)
  weather_events_oos.csv    비 · 눈 사건 (event_id 는 이 표 안에서만 이어지는 번호)
  weather_warnings_oos.csv  서울 특보 구간
  waterlevel_hourly_oos.csv 수위 시간 표 (2022-08)
  aws_hourly_oos.csv · fcst_oos.csv          지점 · 권역 원본 표
  aws_seoul_oos.csv · fcst_seoul_oos.csv     서울 전체로 모은 표 (src/clean/weather_seoul.py 와 같은 규칙)
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crawling import hrfco_waterlevel as HR  # noqa: E402
from crawling import kma_apihub as KA  # noqa: E402
from crawling import kma_asos as KS  # noqa: E402

OOS_DAYS = [pd.Timestamp("2022-08-08"), pd.Timestamp("2022-08-09")]   # 8/8 퇴근 침수, 8/9 출근까지
ASOS_MONTHS = [(2022, 7), (2022, 8)]   # 3시간 변화 · 사건 묶기에 앞쪽 여유
WL_MONTHS = [(2022, 8)]
ASOS_DIR = ROOT / "data" / "raw" / "asos_oos"
WARN_DIR = ROOT / "data" / "raw" / "kma_warning_oos"
OUT_DIR = ROOT / "data" / "shared" / "oos"
SPLIT = "oos"
log = KA.log


def need_aws() -> list[pd.Timestamp]:
    return sorted({t for d in OOS_DAYS for t in KA.aws_times(d)})


def need_fcst() -> list[tuple]:
    return sorted({(b, t, v) for d in OOS_DAYS for b, t in KA.fcst_pairs(d) for v in KA.FCST_VARS})


def wl_codes() -> list[str]:
    st = pd.read_csv(ROOT / "data" / "shared" / "waterlevel_stations.csv", dtype={"wlobscd": str})
    return st["wlobscd"].tolist()


# ---------------------------------------------------------------- 받기
def collect(dry_run: bool = False) -> None:
    asos_todo = [(y, m) for y, m in ASOS_MONTHS if not (ASOS_DIR / f"asos_{KS.STATION}_{y}{m:02d}.csv").exists()]
    aws_todo = [t for t in need_aws() if not (KA.AWS_DIR / f"aws_{t:%Y%m%d%H}.txt").exists()]
    fcst_todo = [(b, t, v) for b, t, v in need_fcst()
                 if not (KA.FCST_DIR / f"fcst_{b:%Y%m%d%H}_{t:%Y%m%d%H}_{v}.json").exists()]
    wl_todo = [(c, y, m) for c in wl_codes() for y, m in WL_MONTHS if not HR.raw_path(c, y, m).exists()]
    log.info("=== 범위 밖 사례 %s: ASOS %d개월 · AWS %d시각 · 예보 %d건 · 수위 %d건 남음 ===",
             ", ".join(f"{d:%Y-%m-%d}" for d in OOS_DAYS), len(asos_todo), len(aws_todo), len(fcst_todo), len(wl_todo))
    if dry_run:
        return

    if asos_todo:
        key = KS.load_key()
        ASOS_DIR.mkdir(parents=True, exist_ok=True)
        for y, m in asos_todo:
            df, expected = KS.fetch_month(key, y, m)
            df.to_csv(ASOS_DIR / f"asos_{KS.STATION}_{y}{m:02d}.csv", index=False, encoding="utf-8-sig")
            log.info("ASOS %d-%02d: %d행 (예상 %d행)", y, m, len(df), expected)
            time.sleep(0.5)

    if aws_todo or fcst_todo:
        key = KA.load_key()
        calls, today = KA.load_calls()
        KA.AWS_DIR.mkdir(parents=True, exist_ok=True)
        KA.FCST_DIR.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        try:
            if fcst_todo:
                KA.run_jobs("예보", fcst_todo, lambda s, j: KA.fetch_grid(s, key, *j, calls, today), 1, t0)
            if aws_todo:
                KA.run_jobs("AWS", aws_todo, lambda s, t: KA.fetch_aws(s, key, t, calls, today), 1, t0)
        finally:
            KA.CALLS_PATH.write_text(json.dumps(calls, ensure_ascii=False, indent=1), encoding="utf-8")

    if wl_todo:
        key = HR.load_key()
        for c, y, m in wl_todo:
            try:
                n = HR.fetch_month(key, c, y, m)
                log.info("수위 %s %d-%02d: %d건", c, y, m, n)
            except HR.AuthError as e:
                log.error("수위 인증 오류로 멈춥니다: %s (api_keys.txt 의 HRFCO_KEY, 등록 IP 확인)",
                          str(e).replace(key, "***")[:200])
                break
            except Exception as e:  # noqa: BLE001
                log.warning("수위 %s %d-%02d 실패 (다시 실행하면 이어 받음): %s", c, y, m, str(e).replace(key, "***")[:200])
            time.sleep(0.2)


# ---------------------------------------------------------------- 정리
def weather_tables(asos_dir: Path = ASOS_DIR, warn_dir: Path = WARN_DIR):
    """ASOS 원본 → (시간 표, 사건 표, 특보 구간). Train · Dev 와 같은 함수로 만든다."""
    from src.clean import warnings_seoul as WR
    from src.clean import weather as W

    th = W.apply_yaml_thresholds(dict(W.THRESHOLDS))
    raw = W.add_season(W.load_asos([asos_dir]))
    hourly, ev = W.extract_events(raw, th)
    hourly = W.mark_impact(hourly, ev, th)
    hourly["split"] = SPLIT
    hourly["in_period"] = False   # 연구 기간 밖
    ev["split"] = SPLIT
    eps = None
    res = WR.build(hourly["datetime"], raw_dir=warn_dir)
    if res is None:
        log.warning("특보 원본(%s)이 없어 특보 열 없이 정리합니다. crawling/kma_warning.py --raw-dir 로 먼저 받으세요.",
                    warn_dir)
    else:
        state, _, eps = res
        hourly = hourly.merge(state, on="datetime", how="left")
        eps["season"] = eps["effective_start"].map(W.season_of)
        eps["split"] = SPLIT
    cols = W.HOURLY_COLS + [c for c in hourly.columns if c.startswith("warn_")]
    return hourly[cols], ev, eps


def waterlevel_table() -> pd.DataFrame:
    stations = pd.read_csv(ROOT / "data" / "shared" / "waterlevel_stations.csv", dtype={"wlobscd": str})
    frames = []
    for c in stations["wlobscd"]:
        for y, m in WL_MONTHS:
            p = HR.raw_path(c, y, m)
            if p.exists():
                content = json.loads(p.read_text(encoding="utf-8")).get("content") or []
                if content:
                    frames.append(pd.DataFrame(content))
    if not frames:
        return pd.DataFrame()
    h = HR.to_hourly(pd.concat(frames, ignore_index=True), stations)
    return h.drop(columns=["split"])


def apihub_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    aws = []
    for t in need_aws():
        p = KA.AWS_DIR / f"aws_{t:%Y%m%d%H}.txt"
        if not p.exists():
            continue
        df = KA.parse_aws_text(p.read_text(encoding="utf-8"))
        if df is None:
            log.warning("AWS %s: 열 이름을 못 찾음", p.name)
            continue
        df = df[df["STN"].isin(KA.SEOUL_STNS)].copy()
        df.insert(0, "datetime", t)
        aws.append(df)
    rows = []
    for b, t, v in need_fcst():
        p = KA.FCST_DIR / f"fcst_{b:%Y%m%d%H}_{t:%Y%m%d%H}_{v}.json"
        if not p.exists():
            continue
        j = json.loads(p.read_text(encoding="utf-8"))
        for region, val in j["values"].items():
            rows.append({"base": b, "fcst": t, "lead_h": int((t - b) / pd.Timedelta(hours=1)),
                         "region": region, "var": v, "value": val})
    a = pd.concat(aws, ignore_index=True) if aws else pd.DataFrame()
    f = (pd.DataFrame(rows).pivot_table(index=["base", "fcst", "lead_h", "region"], columns="var",
                                        values="value", aggfunc="first").reset_index()
         if rows else pd.DataFrame())
    if len(f):
        f.columns.name = None
    return a, f


def parse_all() -> None:
    from src.clean import weather_seoul as WS

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    def save(df: pd.DataFrame, name: str) -> None:
        path = OUT_DIR / f"{name}_{SPLIT}.csv"
        df.to_csv(path, index=False, encoding="utf-8-sig")
        log.info("저장: %s (%d행)", path.relative_to(ROOT), len(df))

    if any(ASOS_DIR.glob("*.csv")):
        hourly, ev, eps = weather_tables()
        save(hourly, "weather_hourly")
        save(ev, "weather_events")
        if eps is not None:
            save(eps, "weather_warnings")
    else:
        log.warning("ASOS 원본(%s)이 없습니다.", ASOS_DIR.relative_to(ROOT))

    wl = waterlevel_table()
    if len(wl):
        save(wl, "waterlevel_hourly")
    a, f = apihub_tables()
    # Train · Dev 와 같게: 지점 · 권역 표를 csv로 저장하고 다시 읽은 값으로 서울 전체 표를 만든다 (숫자 형식 맞추기)
    if len(a):
        save(a, "aws_hourly")
        save(WS.aws_seoul(pd.read_csv(OUT_DIR / f"aws_hourly_{SPLIT}.csv")).round(3), "aws_seoul")
    if len(f):
        save(f, "fcst")
        save(WS.fcst_seoul(pd.read_csv(OUT_DIR / f"fcst_{SPLIT}.csv")).round(3), "fcst_seoul")
    check()


def check() -> None:
    """8/8 · 8/9 출퇴근 시각이 다 있는지, 빈값이 얼마나 되는지 화면에 보여 준다."""
    want = [d + pd.Timedelta(hours=h) for d in OOS_DAYS for h in KA.COMMUTE_TARGETS]
    for name, col in [("weather_hourly", "datetime"), ("aws_seoul", "datetime"), ("fcst_seoul", "fcst")]:
        path = OUT_DIR / f"{name}_{SPLIT}.csv"
        if not path.exists():
            log.warning("확인: %s 없음", path.name)
            continue
        d = pd.read_csv(path, encoding="utf-8-sig")
        have = set(pd.to_datetime(d[col]))
        miss = [t for t in want if t not in have]
        log.info("확인: %s 출퇴근 %d시각 중 빠짐 %d%s", name, len(want), len(miss),
                 f" ({', '.join(f'{t:%m-%d %H}시' for t in miss)})" if miss else "")
    p = OUT_DIR / f"fcst_seoul_{SPLIT}.csv"
    if p.exists():
        f = pd.read_csv(p, encoding="utf-8-sig")
        log.info("확인: 예보 -99(결측) 권역이 있는 행 %d / %d", int((f["pty_missing_regions"] > 0).sum()), len(f))
    p = OUT_DIR / f"weather_hourly_{SPLIT}.csv"
    if p.exists():
        h = pd.read_csv(p, encoding="utf-8-sig", parse_dates=["datetime"])
        day = h[h["datetime"].dt.date == OOS_DAYS[0].date()]
        log.info("확인: 2022-08-08 하루 강수 %.1fmm, 시간 최대 %.1fmm, 영향 시간 %d시간 (%s)",
                 day["precip_mm"].sum(), day["precip_mm"].max(), int((day["impact"].fillna("") != "").sum()),
                 ", ".join(sorted(set(day["impact"].dropna()) - {""})) or "-")


def main():
    ap = argparse.ArgumentParser(description="범위 밖 사례(2022-08-08) 날씨 수집 · 정리")
    ap.add_argument("--dry-run", action="store_true", help="남은 호출 수만 보기")
    ap.add_argument("--parse", action="store_true", help="받은 원본을 표로 정리만")
    a = ap.parse_args()
    KA.setup_log()
    if not a.parse:
        collect(a.dry_run)
    if not a.dry_run:
        parse_all()


if __name__ == "__main__":
    main()
