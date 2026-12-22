"""北京时间对齐、跨班交接、空盘与 SMTP 重试。全程离线。"""
import json
import os
from pathlib import Path
import smtplib
import subprocess
import tempfile
import unittest
from datetime import datetime
from unittest.mock import patch

from jclq_model import cloud_monitor as monitor
from jclq_model.cloud_clock import final_due, next_scan, scheduled_minutes, record_scan, recent_moves, movement_report
from jclq_model.publish import publish


def at(t, date="2026-12-22"):
    return datetime.fromisoformat(f"{date}T{t}").replace(tzinfo=monitor.CST)


def state(t, key="A"):
    return {"scan_time_cst": f"2026-12-22 {t}:00 CST", "strict": {"signature": "PASS"},
            "matches": {key: {"league": "NBA", "cutoff_cst": "21:36"}}, "n_on_sale": 1}


class ScanClock(unittest.TestCase):
    def test_intraday_windows(self):
        now = at("20:00")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "intraday.jsonl"
            path.write_text("".join(json.dumps({"ts": now.timestamp() - age*60, "code": "A",
                                                "ext_sp": line, "ext_tot": None}) + "\n"
                                    for age, line in [(15, -3), (20, -8), (60, -1), (169, -2)]))
            result = movement_report(recent_moves(path, now)["A"], -2, 195.5)
            self.assertEqual(result["15"]["ext_sp"], 1)
            self.assertEqual(result["15"]["ext_sp_per_hour"], 4)
            self.assertEqual(result["60"]["ext_sp"], -1)
            self.assertNotIn("180", result)
            self.assertNotIn("ext_tot", result["15"])

    def test_alignment(self):
        for stamp, expected in [("13:40:29", "13:50"), ("20:42", "20:46"), ("20:46", "20:49"),
                                ("21:07:55", "21:10"), ("21:10", "21:13"), ("21:34", "21:36"),
                                ("21:36", "21:40")]:
            self.assertEqual(next_scan(at(stamp)), at(expected))

    def test_weekend(self):
        sat = "2026-12-19"
        self.assertEqual(next_scan(at("21:44", sat)), at("21:46", sat))
        self.assertFalse(final_due(at("21:10", sat), None))
        self.assertTrue(final_due(at("22:10", sat), None))
        self.assertFalse(final_due(at("22:36", sat), None))

    def test_scheduled(self):
        self.assertEqual(scheduled_minutes(at("03:00")), 0)
        self.assertEqual(scheduled_minutes(at("10:47")), 265)
        self.assertGreaterEqual(scheduled_minutes(at("20:25")), 71)
        self.assertEqual(scheduled_minutes(at("21:36")), 0)

    def test_today_over_overnight(self):
        games = {"a": {"league": "NBL", "cutoff_cst": "12-22 21:36"},
                 "b": {"league": "NBA", "cutoff_cst": "12-23 08:00"}}
        self.assertEqual(monitor.compute_minutes_to_today_cutoff(games, at("21:10")), 26)

    def test_fresh_slate_and_empty_slate(self):
        prev = state("21:09")
        self.assertEqual(monitor.diff_monitor_states(None, prev, buy_only=True), ([], ""))
        curr = state("21:10", "B")
        self.assertTrue(monitor.diff_monitor_states(prev, curr, buy_only=True)[0])
        empty = {**state("21:13"), "matches": {}, "n_on_sale": 0}
        self.assertFalse(monitor.diff_monitor_states(curr, empty, buy_only=True)[0])
        self.assertFalse(monitor.diff_monitor_states(empty, state("21:16"), buy_only=True)[0])
        self.assertTrue(monitor.diff_monitor_states(None, empty, buy_only=True)[0])
        self.assertFalse(monitor.diff_monitor_states(None, state("21:37"), buy_only=True)[0])

    def test_failure_never_overwrites_snapshot_or_creates_extra_alerts(self):
        prev = state("18:10")
        with tempfile.TemporaryDirectory() as d, patch.object(monitor, "STATE_JSON", Path(d) / "saved.json"), \
                patch.object(monitor, "send_monitor_email", side_effect=[False, True]) as send:
            baseline, result = monitor._unavailable(at("19:00"), prev, True)
            self.assertFalse(send.called)
            baseline, result = monitor._unavailable(at("21:10"), baseline, True)
            self.assertTrue(result["mail_failed"])
            self.assertFalse(monitor.STATE_JSON.exists())
            baseline, result = monitor._unavailable(at("21:13"), baseline, True)
            self.assertTrue(result["email_sent"])
            self.assertEqual(json.loads(monitor.STATE_JSON.read_text())["matches"], prev["matches"])
            monitor._unavailable(at("21:16"), baseline, True)
            self.assertEqual(send.call_count, 2)

    def test_no_stale_single_permissions(self):
        with tempfile.TemporaryDirectory() as d, patch.object(monitor.requests, "get") as get:
            path = Path(d) / "cpbao_single_SF.html"
            path.write_text('mk="stale"')
            get.return_value.content = b" " * 2500
            get.return_value.status_code = 503
            monitor._download_cpbao_snapshots(Path(d))
            self.assertEqual(path.read_bytes(), b"")

    @patch("builtins.print")
    def test_smtp_rejections(self, _output):
        with patch.dict(os.environ, {"SMTP_HOST": "localhost", "SMTP_PORT": "465", "SMTP_USER": "test",
                                      "NOTIFY_EMAIL": "local@example.invalid", "SMTP_PASS": "dummy"}), \
                patch.object(monitor.smtplib, "SMTP_SSL") as smtp:
            client = smtp.return_value.__enter__.return_value
            client.sendmail.side_effect = [{"local": (550, b"refused")}, smtplib.SMTPException(), {}]
            self.assertFalse(monitor.send_monitor_email("1", "a", "a"))
            self.assertFalse(monitor.send_monitor_email("2", "b", "b"))
            self.assertTrue(monitor.send_monitor_email("3", "c", "c"))

    def test_health(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "log.json"
            record_scan(p, at("20:10"), {"n_on_sale": 0})
            record_scan(p, at("20:20"), {"error": "failure"})
            doc = json.loads(p.read_text())
            self.assertEqual([r["status"] for r in doc["scans"]], ["ok", "failed"])
            record_scan(p, at("00:00", "2026-12-23"), {})
            self.assertEqual(len(json.loads(p.read_text())["scans"]), 1)

    def test_empty_scan_with_models(self):
        with tempfile.TemporaryDirectory() as d, patch.object(monitor, "STATE_JSON", Path(d) / "state.json"), \
                patch.object(monitor, "STATE_DIR", Path(d)), \
                patch.object(monitor, "fetch_jclq_live_dual_source", return_value=([], {}, "test")), \
                patch.object(monitor, "archive_jclq_rows_to_history"), patch.object(monitor, "prune_intraday_snapshots"), \
                patch.object(monitor, "fetch_espn_live_nba", return_value={}), \
                patch.object(monitor, "fetch_multibook_nba_consensus", return_value={}), \
                patch.object(monitor, "fetch_live_nba_injuries", return_value={}), \
                patch.object(monitor, "fetch_500_euro_asian_consensus", return_value={}), \
                patch.object(monitor, "send_monitor_email", return_value=True):
            curr, summary = monitor._execute_single_scan_with_models(
                min_odds=1.70, leagues_cfg={}, aliases_cfg={}, suite=None, calibrator=None,
                final_states=None, final_lg_state=None, player_profiles={}, today_et="",
                prev_state=None, slate_html_path="mock", single_html_dir="mock", force_notify=False,
                buy_only=True,
            )
            self.assertEqual(curr["n_on_sale"], 0)
            self.assertFalse(summary.get("error"))


class Publish(unittest.TestCase):
    def test_pending_commit_and_no_force(self):
        with tempfile.TemporaryDirectory() as d, patch.object(subprocess, "run") as run:
            def answer(cmd, **kw):
                return subprocess.CompletedProcess(cmd, 0, stdout=b"commit\n" if cmd[1] == "rev-list" else b"")
            run.side_effect = answer
            self.assertTrue(publish("retry", Path(d)))
            self.assertIn(["git", "push", "origin", "HEAD:main"], [c.args[0] for c in run.call_args_list])

    @patch("builtins.print")
    def test_unexpected_file_stops_publish(self, _output):
        with tempfile.TemporaryDirectory() as d, patch.object(subprocess, "run") as run:
            run.return_value.stdout = b".env\0"
            self.assertFalse(publish("unexpected", Path(d)))
            self.assertEqual(run.call_count, 1)


if __name__ == "__main__":
    unittest.main()
