"""分市场补源、独赢与切源前后移动量校验。全程只使用临时目录。"""
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from jclq_model import market_monitor as mm
from jclq_model.cloud_clock import movement_report, recent_moves
from jclq_model.ticket_optimizer import MatchMarketContext


class SourceTransition(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = root / "snapshots.jsonl"
        self.enterContext(patch.object(mm, "ARCHIVE_DIR", root))
        self.enterContext(patch.object(mm, "INTRADAY_JSONL", self.path))
        self.ctx = MatchMarketContext("A", "BBL", "客", "主", "", "", data_verified=False)
        self.now = datetime(2026, 12, 26, 12, tzinfo=timezone.utc)

    def add(self, **values):
        mm.enrich_context_with_euro_asia(self.ctx, "A", values, {})

    def record(self, age, spread, total, **sources):
        return mm.record_and_compute_intraday_steam(
            "A", -4 - age / 60, 170., spread, total, self.now - timedelta(minutes=age), **sources)

    def test_mixed_and_legacy_history(self):
        self.record(180, -9, 182)
        self.record(60, -4, 172, ext_sp_source="500", ext_tot_source="dxvs")
        self.record(15, -3, 171, ext_sp_source="dxvs", ext_tot_source="500")
        live = dict(ext_sp_source="500", ext_tot_source="500", ext_wp_source="dxvs")
        last = self.record(0, -4.5, 173, **live)
        self.assertEqual(last["late_sp_steam"], -0.5)
        self.assertEqual(last["late_tot_steam"], 2)
        self.assertEqual(last["late_jclq_sp_move"], 3)
        moves = movement_report(recent_moves(self.path, self.now)["A"], -4.5, 173, **live)
        self.assertNotIn("ext_sp", moves["180"])
        self.assertNotIn("ext_tot", moves["180"])
        self.assertNotIn("ext_sp", moves["15"])
        self.assertEqual(moves["15"]["ext_tot_per_hour"], 8)
        self.assertNotIn("ext_tot", moves["60"])
        self.assertEqual(moves["60"]["ext_sp"], -.5)

    def test_no_cross_source_steam(self):
        self.record(20, -10, 192, ext_sp_source="US", ext_tot_source="US")
        last = self.record(0, -5, 180, ext_sp_source="dxvs", ext_tot_source="500")
        self.assertIsNone(last["late_sp_steam"])
        self.assertIsNone(last["late_tot_steam"])

    def test_wp_alone_no_fabricated_spread(self):
        self.add(ext_h_wp=.73, n_wp_books=2)
        self.assertEqual((self.ctx.ext_wp_source, self.ctx.ext_home_win_prob), ("500", .73))
        self.assertEqual((self.ctx.ext_n_books, self.ctx.ext_n_wp_books), (0, 2))
        self.assertFalse(self.ctx.data_verified)
        self.assertFalse(self.path.exists())

    def test_partial_prices_independent_counts_and_sources(self):
        self.add(fair_tot_now=171, n_tot_books=6, tot_source="dxvs")
        self.assertEqual(self.ctx.ext_n_books, 0)
        self.add(fair_sp_now=0, n_sp_books=1, sp_move=4, fair_tot_now=180, ext_h_wp=.5)
        self.assertEqual((self.ctx.ext_fair_spread_home, self.ctx.ext_n_books), (0, 1))
        self.assertEqual((self.ctx.ext_fair_total, self.ctx.ext_n_tot_books), (171, 6))
        self.assertIsNone(self.ctx.ext_spread_move)
        row = json.loads(self.path.read_text(encoding="utf-8").splitlines()[-1])
        self.assertEqual([row[k] for k in ("ext_sp_source", "ext_tot_source", "ext_wp_source")],
                         ["500", "dxvs", "500"])
        self.assertFalse(self.ctx.data_verified)

    def test_nba_primary_preserved(self):
        c = self.ctx
        c.league, c.ext_source, c.ext_sp_source = "NBA", "US primary", "US"
        c.ext_n_books, c.ext_fair_spread_home, c.ext_home_win_prob = 5, -8, .75
        c.late_spread_steam = 1.5
        self.add(fair_sp_now=-5, n_sp_books=2, fair_tot_now=201., ext_h_wp=.60)
        self.assertEqual((c.ext_n_books, c.ext_source, c.ext_sp_source), (5, "US primary", "US"))
        self.assertEqual((c.ext_fair_spread_home, c.late_spread_steam, c.ext_home_win_prob), (-8, 1.5, .75))
        self.assertEqual((c.ext_fair_total, c.ext_tot_source), (201., "500"))

    def test_invalid_quotes_ignored(self):
        self.add(fair_sp_now=float("nan"), fair_tot_now=0, ext_h_wp=float("inf"))
        self.assertIsNone(self.ctx.ext_fair_spread_home)
        self.assertIsNone(self.ctx.ext_fair_total)
        self.assertIsNone(self.ctx.ext_home_win_prob)
        self.assertFalse(self.path.exists())

    def test_500_moneyline_count(self):
        def quote(book):
            return (f'<tr><td><input type="checkbox" value="{book}"></td><td>外庄</td>'
                    + '<td></td>' * 7 + '</tr><tr><td>2.44</td><td>1.51</td>'
                    + '<td></td>' * 3 + '</tr>')
        prob, count = mm._parse_500_moneylines(quote(1) + quote(33) + quote(33) + quote(25))
        self.assertEqual(count, 2)
        self.assertGreater(prob, .5)


if __name__ == "__main__":
    unittest.main()
