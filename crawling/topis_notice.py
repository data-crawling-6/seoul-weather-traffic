"""[정희] TOPIS 공지사항 수집: 화면 뒤 데이터 요청(XHR)을 찾아 직접 호출한다.

왜 이 방식인가
  공지사항 목록(https://topis.seoul.go.kr/notice/openNoticeList.do)은 처음 받은 HTML 에 글이 없다.
  화면의 자바스크립트가 /notice/selectNoticeList.do 로 쪽 번호 · 검색어를 POST 로 보내 JSON 을 받아 목록을 그린다.
  그래서 브라우저(Selenium)를 띄우지 않고, 같은 요청을 requests 로 보내 글 목록 JSON 을 그대로 받는다.
  (C 의 네이버 뉴스 · B 의 기상특보는 Selenium 으로 화면을 조작했다. 이 수집은 그와 다른 방식이다.)

받는 것
  글 번호 · 구분 코드 · 제목 · 본문(HTML → 글자) · 작성일 · 수정일 · 조회수.
  작성일의 시각은 오전 · 오후 표시가 없는 12시간제로 보인다(모든 글의 시각이 12시 이하).
  그래서 날짜만 믿고, 통제 시각은 본문 글에서 뽑는다 (src/analysis/notice_closure.py).

예의
  요청 사이 1초 쉼, 동시 요청 없음, 실패는 3번까지 다시 시도하고 로그에 남긴다.

실행
  python crawling/topis_notice.py                # 전체 (100건씩 약 39쪽)
  python crawling/topis_notice.py --max-pages 2  # 시험
결과
  data/raw/topis_notice/notice_all.csv           (원본은 Git 에 올리지 않는다)
  logs/ljh/topis_notice/topis_notice.log · topis_notice.json
"""
from __future__ import annotations

import argparse
import html
import json
import logging
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

sys.stdout.reconfigure(encoding="utf-8")

BASE = "https://topis.seoul.go.kr"
PAGE_URL = BASE + "/notice/openNoticeList.do"
LIST_URL = BASE + "/notice/selectNoticeList.do"
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "raw" / "topis_notice"
LOG_DIR = ROOT / "logs" / "ljh" / "topis_notice"
KST = timezone(timedelta(hours=9))
PER_PAGE = 100
SLEEP = 1.0
RETRIES = 3
# 화면 탭 순서로 붙인 이름 (코드 → 이름은 화면에서 확인한 0201 통제안내 · 0202 버스안내 · 0205 기타안내 외에는 추정)
DIV_NAME = {"0201": "통제안내", "0202": "버스안내", "0203": "정책안내", "0204": "기상안내", "0205": "기타안내"}
FORM = {"blbdDivCd": "02", "bdwrDivCd": "", "bdwrSeq": "", "boardSearch": "", "category": "sTtl",
        "jsFunction": "fn_getNoticeList", "pageIndex": "1", "pageSize": "5", "recordPerPage": str(PER_PAGE),
        "tabGubun": "A"}
HEADERS = {"User-Agent": "Mozilla/5.0 (class project data-crawling-6; contact via GitHub)",
           "X-Requested-With": "XMLHttpRequest", "Referer": PAGE_URL,
           "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8"}

log = logging.getLogger("topis_notice")


def html_to_text(raw: object) -> str:
    """본문 HTML 을 한 줄 글자로. 줄바꿈 태그는 공백으로, 나머지 태그는 지운다."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    text = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</li>|</tr>", " ", str(raw))
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text).replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()


def to_rows(payload: dict) -> list[dict]:
    """selectNoticeList.do 응답(JSON)의 rows 를 저장할 열로 바꾼다."""
    rows = []
    for r in payload.get("rows") or []:
        code = str(r.get("bdwrDivCd") or "")
        rows.append({"seq": int(r["bdwrSeq"]), "div_code": code, "div_name": DIV_NAME.get(code, ""),
                     "title": str(r.get("bdwrTtlNm") or "").strip(), "body_text": html_to_text(r.get("bdwrCts")),
                     "create_date": r.get("createDate"), "update_date": r.get("updateDate"),
                     "views": r.get("iqurNcnt"), "has_file": bool(r.get("apndFileNm"))})
    return rows


def fetch_page(session: requests.Session, page: int) -> dict:
    last = None
    for attempt in range(1, RETRIES + 1):
        try:
            res = session.post(LIST_URL, data={**FORM, "pageIndex": str(page)}, headers=HEADERS, timeout=30)
            res.raise_for_status()
            payload = res.json()
            if "rows" not in payload:
                raise ValueError(f"rows 가 없는 응답: {list(payload)[:5]}")
            return payload
        except Exception as exc:  # noqa: BLE001 - 어떤 실패든 기록하고 다시 시도
            last = exc
            log.warning("  재시도 %d/%d (쪽 %d): %s", attempt, RETRIES, page, exc)
            time.sleep(SLEEP * 2 * attempt)
    raise RuntimeError(f"쪽 {page} 실패: {last}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-pages", type=int, default=None, help="시험용: 앞 몇 쪽만")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(LOG_DIR / "topis_notice.log", encoding="utf-8"),
                                  logging.StreamHandler(sys.stdout)])
    started = time.time()
    session = requests.Session()
    session.get(PAGE_URL, headers={"User-Agent": HEADERS["User-Agent"]}, timeout=30)  # 쿠키 · 세션 받기
    first = fetch_page(session, 1)
    total = int(first.get("TotalRows") or 0)
    pages = max(1, -(-total // PER_PAGE))
    if args.max_pages:
        pages = min(pages, args.max_pages)
    log.info("=== TOPIS 공지사항: 전체 %d건 · %d건씩 %d쪽 ===", total, PER_PAGE, pages)
    rows, failed = to_rows(first), []
    for page in range(2, pages + 1):
        time.sleep(SLEEP)
        try:
            got = to_rows(fetch_page(session, page))
        except RuntimeError as exc:
            failed.append(page)
            log.error("  %s", exc)
            continue
        rows.extend(got)
        log.info("  쪽 %d/%d: %d건 (누적 %d)", page, pages, len(got), len(rows))
    df = pd.DataFrame(rows)
    before = len(df)
    df = df.drop_duplicates("seq").sort_values("seq", ascending=False)   # 받는 사이 새 글이 올라와 밀린 글은 한 번만
    out = OUT_DIR / "notice_all.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    summary = {"run_at": datetime.now(KST).isoformat(timespec="seconds"), "total_rows_reported": total,
               "pages": pages, "rows_saved": len(df), "duplicates_dropped": before - len(df), "failed_pages": failed,
               "date_min": str(df["create_date"].min()) if len(df) else None,
               "date_max": str(df["create_date"].max()) if len(df) else None,
               "by_div": df["div_code"].value_counts().to_dict() if len(df) else {},
               "seconds": round(time.time() - started, 1), "output": str(out.relative_to(ROOT))}
    (LOG_DIR / "topis_notice.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("저장 %s: %d건 (중복 %d건 제외, 실패 쪽 %s)", out.name, len(df), before - len(df), failed or "없음")
    if failed:
        log.warning("실패한 쪽이 있습니다. 같은 명령을 다시 실행하세요.")


if __name__ == "__main__":
    main()
