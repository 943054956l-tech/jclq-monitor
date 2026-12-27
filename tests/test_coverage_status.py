from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import requests

from jclq_model import official
from jclq_model.cloud_clock import record_scan, resume_at

NOW = datetime(2026, 12, 26, 16, 0, 12, tzinfo=official.CST)
EMPTY = {"vtoolsConfig": {"offLineSaleStatus": "0"}}


class Coverage(unittest.TestCase):
    @patch.object(official, "_request")
    def test_empty_is_authoritative(self, get):
        get.return_value = EMPTY
        self.assertEqual(official.fetch_board(NOW), {})
        get.assert_called_once()

    @patch.object(official, "_request")
    def test_fallback_requires_a_real_board(self, get):
        error = requests.HTTPError(response=requests.Response())
        error.response.status_code = 567
        get.side_effect = [error, EMPTY]
        health = {}
        self.assertEqual(official.fetch_board(NOW, health=health), {})
        self.assertTrue(get.call_args.args[0].startswith("uniform/"))
        self.assertEqual(get.call_args.args[1], {"channel": "c"})
        self.assertEqual(health["official_requests"], {"jc": 567, "uniform": "empty"})
        get.side_effect = [error, {}]
        self.assertIsNone(official.fetch_board(NOW))
        error.response.status_code = 429
        get.reset_mock()
        get.side_effect = [error, EMPTY]
        self.assertIsNone(official.fetch_board(NOW))
        get.assert_called_once()

    def test_degraded_slot_is_complete_and_does_not_retrigger(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "health.json"
            report = record_scan(path, NOW, {"n_on_sale": 3, "coverage": {"official": 0, "external_spread": 2},
                                 "source_health": {"injury_unknown": 1, "official": "unavailable"}})
            self.assertEqual(report["status"], "degraded")
            self.assertEqual(report["gaps"], ["official", "external_spread", "injuries"])
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["last"], report)
            self.assertEqual(resume_at(path, NOW), NOW.replace(minute=10, second=0))


if __name__ == "__main__":
    unittest.main()
