"""[민주] 실시간 속도 수집 테스트 — crawling/realtime_speed.py

실제 API는 부르지 않고 가짜 응답으로 확인한다.
"""
from __future__ import annotations

import gzip
import json
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "crawling"))

import realtime_speed as rs  # noqa: E402

KEY = "SECRETKEY123"


def xml(spd="42.5", trv="87", code="INFO-000") -> bytes:
    return (f"<TrafficInfo><RESULT><CODE>{code}</CODE></RESULT>"
            f"<row><link_id>1</link_id><prcs_spd>{spd}</prcs_spd><prcs_trv_time>{trv}</prcs_trv_time></row>"
            "</TrafficInfo>").encode()


class Resp:
    def __init__(self, content: bytes, status: int = 200):
        self.content, self.status_code = content, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")


class FakeSession:
    """fail_once 에 든 링크는 처음 한 번만 연결 오류 (오류 문구에 주소와 키가 들어가게)
    html 에 든 링크는 XML이 아닌 오류 페이지(키가 들어 있는)를 준다"""

    def __init__(self, fail_once=(), fail_always=(), html=()):
        self.fail_once, self.fail_always, self.html, self.calls = set(fail_once), set(fail_always), set(html), []

    def get(self, url, timeout):
        link_id = url.rsplit("/", 1)[-1]
        self.calls.append(link_id)
        if link_id in self.fail_always or link_id in self.fail_once:
            self.fail_once.discard(link_id)
            raise requests.ConnectionError(f"failed {url}")
        if link_id in self.html:
            return Resp(f"<html><body>Service Unavailable<br>{url}</body>".encode(), 200)
        return Resp(xml(trv=str(len(link_id))))


def links(n=4, road="R001"):
    return [{"link_id": f"10{i}", "road_id": road, "road_name": "도로", "direction": "상행"} for i in range(n)]


class TestRealtimeSpeed(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(rs.parse(xml()), {"code": "INFO-000", "prcs_spd": "42.5", "prcs_trv_time": "87"})

    def test_hour_end_matches_topis(self):
        # 07:20 호출은 07~08시 칸(TOPIS "~08시")
        self.assertEqual(rs.hour_end(datetime(2026, 12, 1, 7, 20)), 8)
        self.assertEqual(rs.hour_end(datetime(2026, 12, 1, 19, 45)), 20)

    def test_error_does_not_leak_key(self):
        row = rs.fetch(FakeSession(fail_always={"100"}), KEY, links(1)[0])
        self.assertEqual(row["code"], "EXC:ConnectionError")
        self.assertNotIn(KEY, json.dumps(row, ensure_ascii=False))

    def test_retry_failed_links_once(self):
        s = FakeSession(fail_once={"101"}, fail_always={"103"})
        rows = rs.collect(s, KEY, links(4))
        self.assertEqual([r["code"] for r in rows], ["INFO-000", "INFO-000", "INFO-000", "EXC:ConnectionError"])
        self.assertEqual(s.calls.count("101"), 2)
        self.assertEqual(s.calls.count("100"), 1)

    def test_road_sum_blank_when_link_missing(self):
        rows = rs.collect(FakeSession(fail_always={"103"}), KEY, links(4, "R001")) + \
            rs.collect(FakeSession(), KEY, links(2, "R002"))
        roads = {r["road_id"]: r for r in rs.road_summary(rows)}
        self.assertEqual(roads["R001"]["trv_time_s"], "")
        self.assertEqual(roads["R001"]["n_ok"], 3)
        self.assertEqual(roads["R002"]["trv_time_s"], 6.0)  # 링크 id 길이 3 x 2개

    def test_save_never_overwrites(self):
        rows = rs.collect(FakeSession(), KEY, links(2))
        started = datetime(2026, 12, 1, 7, 20, tzinfo=rs.KST)
        with tempfile.TemporaryDirectory() as d:
            p = rs.save(Path(d), started, rows, 1.0)
            summary = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual((summary["links"], summary["links_ok"], summary["hour_end"]), (2, 2, 8))
            with gzip.open(Path(d) / "2026-12-01" / "0720_link.csv.gz", "rt", encoding="utf-8") as f:
                self.assertEqual(f.readline().strip().split(","), rs.LINK_COLS)
            with self.assertRaises(FileExistsError):
                rs.save(Path(d), started, rows, 1.0)

    def test_bad_response_keeps_sample_without_key(self):
        rows = rs.collect(FakeSession(html={"101"}), KEY, links(3))
        bad = rows[1]
        self.assertEqual(bad["code"], "EXC:ParseError")
        self.assertEqual(bad["http_status"], 200)
        self.assertIn("Service Unavailable", bad["sample"])
        self.assertNotIn(KEY, bad["sample"])
        with tempfile.TemporaryDirectory() as d:
            p = rs.save(Path(d), datetime(2026, 12, 1, 18, 20, tzinfo=rs.KST), rows, 1.0)
            summary = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(summary["errors_file"], "1820_errors.json")
            self.assertEqual(summary["http_status"], {"200": 3})
            text = (Path(d) / "2026-12-01" / "1820_errors.json").read_text(encoding="utf-8")
            report = json.loads(text)
            self.assertEqual(report["EXC:ParseError | HTTP 200"]["n"], 1)
            self.assertNotIn(KEY, text)

    def test_no_errors_file_when_all_ok(self):
        with tempfile.TemporaryDirectory() as d:
            p = rs.save(Path(d), datetime(2026, 12, 1, 7, 20, tzinfo=rs.KST), rs.collect(FakeSession(), KEY, links(2)), 1.0)
            self.assertIsNone(json.loads(p.read_text(encoding="utf-8"))["errors_file"])
            self.assertFalse((Path(d) / "2026-12-01" / "0720_errors.json").exists())

    def test_deadline_stops_new_calls_but_keeps_rows(self):
        s = FakeSession()
        rows = rs.collect(s, KEY, links(4), deadline=0.0)   # 이미 지난 마감
        self.assertEqual(s.calls, [])
        self.assertEqual({r["code"] for r in rows}, {"SKIP:deadline"})
        self.assertEqual(len(rows), 4)

    def test_stable_links_count(self):
        all_links = rs.load_links()
        self.assertEqual(len(all_links), 1753)
        self.assertEqual(len({l["link_id"] for l in all_links}), 1753)

    def test_gaps_file_is_valid(self):
        import csv as _csv
        slots = {"07:20": 8, "07:45": 8, "08:20": 9, "08:45": 9,
                 "17:20": 18, "17:45": 18, "18:20": 19, "18:45": 19, "19:20": 20, "19:45": 20}
        with (ROOT / "config" / "realtime_gaps.csv").open(encoding="utf-8") as f:
            rows = list(_csv.DictReader(f))
        self.assertTrue(rows)
        self.assertEqual(len({(r["date"], r["slot"]) for r in rows}), len(rows))
        for r in rows:
            self.assertEqual(int(r["hour_end"]), slots[r["slot"]])
            self.assertLess(datetime.strptime(r["date"], "%Y-%m-%d").weekday(), 5)
            self.assertIn(r["status"], {"not_run", "failed", "cancelled"})


if __name__ == "__main__":
    unittest.main()
