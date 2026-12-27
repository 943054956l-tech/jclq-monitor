"""Offline tests. No odds, mail or account services are called."""
from copy import deepcopy
from datetime import datetime, timedelta
from email.utils import format_datetime
from unittest import TestCase, main
from unittest.mock import Mock, patch

from jclq_model import dx_feed as dx
from jclq_model import official

NOW = datetime(2026, 12, 27, 12, tzinfo=dx.CST)
TIP = NOW + timedelta(hours=7)
ROW = dict(code="周日303", mk="20261227-303", league="ACB", tip_utc=TIP,
           away_cn="曼雷萨", home_cn="约文图特", single_allowed_markets=["SF"])
GAME = dict(id=10, number="周日303", date="2026-12-27", league="西篮甲", time=int(TIP.timestamp()*1000),
            away="曼雷萨", home="尤文图特", homeId=2, awayId=8, leagueId=1, sellStatus=1, markets=[])
BOOK = dict(id="2", name="A", current=["0.86", "-4.5", "0.92"], opening=["0.9", "-4.5", "0.9"], summary=False)


class Backup(TestCase):
    def test_index_identity(self):
        self.assertTrue(dx.same_game(ROW, GAME))
        for bad in (dict(away="尤文图特", home="曼雷萨"), dict(date="2026-12-20"), dict(league="德篮甲"),
                    dict(time=GAME["time"]+60000), dict(number="周日302"), dict(away="曼雷萨二队")):
            self.assertFalse(dx.same_game(ROW, dict(GAME, **bad)))
        with patch.object(dx, "page_data") as decode:
            feed = dict(sport="basketball", matches=[GAME], updatedAt=int(NOW.timestamp()*1000))
            decode.return_value = feed
            self.assertEqual(dx.index_page(None, NOW), {ROW["code"]: GAME})
            decode.return_value = dict(feed, updatedAt=GAME["time"])
            self.assertFalse(dx.index_page(None, TIP))
            decode.return_value = feed
            feed["matches"] = [GAME, GAME]
            self.assertFalse(dx.index_page(None, NOW))
            with self.assertRaises(ValueError):
                dx.index_page(None, NOW+timedelta(minutes=4))

    def test_directions_exclusions_and_market_sizes(self):
        ignored = [dict(BOOK, id="16", name="竞彩官方"), dict(BOOK, id="3", name="最低值", summary=True),
                   dict(BOOK, id="4", name="B", current=["nan", 2, 3])]
        out = dx.consensus([BOOK] + ignored, "handicap")
        self.assertEqual(out["n_sp_books"], 1)
        self.assertEqual(out["fair_sp_now"], round(dx.odds_to_fair_spread_home(-4.5, 1.92, 1.86), 2))
        self.assertEqual(out["open_sp"], -4.5)
        self.assertEqual(dx.consensus([BOOK, BOOK], "handicap"), {})
        self.assertEqual(dx.consensus([BOOK], "goals"), {})
        total = dx.consensus([dict(BOOK, current=["0.86", "185", "0.92"], opening=[])], "goals")
        self.assertEqual(total["fair_tot_now"], round(dx.odds_to_fair_total(185, 1.86, 1.92), 2))
        self.assertIsNone(total["tot_move"])
        wp = dx.consensus([dict(BOOK, current=["3.50", "1.25"])], "europe")
        self.assertGreater(wp["ext_h_wp"], .7)
        self.assertEqual(wp["n_wp_books"], 1)

    def test_wrong_match_or_live_or_reversed_columns(self):
        soup = dx.BeautifulSoup("<table class=bk-odds-table><thead><tr><th>主队</th><th>让分</th>"
                                "<th>客队</th></tr></thead></table>", "html.parser")
        data = dict(GAME, tab="handicap", status="未开赛", companies=[BOOK])
        with patch.object(dx, "page_data", return_value=data):
            with self.assertRaisesRegex(ValueError, "column"):
                dx.parse_detail(soup, GAME, "handicap", ROW, NOW)
            for field, wrong in (("status", "进行中"), ("homeId", 5), ("away", "其他队"), ("tab", "goals")):
                with patch.object(dx, "page_data", return_value={**data, field: wrong}):
                    with self.assertRaisesRegex(ValueError, "identity"):
                        dx.parse_detail(soup, GAME, "handicap", ROW, NOW)

    def test_only_missing_market_and_no_clearance(self):
        primary = {ROW["code"]: dict(fair_sp_now=-7, fair_tot_now=171, fundamentals={"source": "primary"})}
        copy = deepcopy(primary)
        with patch.object(dx, "read_page") as page, patch.object(dx, "index_page", return_value={ROW["code"]: GAME}), \
                patch.object(dx.time, "sleep"), patch.object(dx, "parse_detail", return_value=dict(
                    ext_h_wp=.75, wp_source="dxvs", n_wp_books=6)):
            out, checks = dx.supplement([ROW], primary, {ROW["code"]}, {})
        self.assertEqual(page.call_count, 2)
        self.assertTrue(page.call_args.args[1].endswith("?tab=europe"))
        self.assertEqual(primary, copy)
        self.assertEqual(out[ROW["code"]]["fair_sp_now"], -7)
        self.assertEqual(out[ROW["code"]]["wp_source"], "dxvs")
        row = dict(ROW, third_party_comparison=checks[ROW["code"]])
        self.assertTrue(official.confirm_markets(row, None))
        self.assertFalse(row["single_allowed_markets"])
        self.assertEqual(row["official_status"], "unknown")

    def test_throttle_stops_and_preserves_primary(self):
        s = Mock()
        s.get.return_value.status_code = 429
        stop = dx.Event()
        with self.assertRaises(ValueError):
            dx.read_page(s, "/preview/basketball", stop)
        self.assertTrue(stop.is_set())
        s.get.return_value.status_code = 200
        s.get.return_value.headers = {"Date": format_datetime(NOW), "Age": "900"}
        with self.assertRaises(ValueError):
            dx.read_page(s, "/preview/basketball", stop)
        with patch.object(dx, "read_page", side_effect=ValueError("HTTP_429")):
            original = {"1": {"fair_tot_now": 178.5}}
            out, _ = dx.supplement([ROW], original, {ROW["code"]}, {})
            self.assertEqual(out, original)


if __name__ == "__main__":
    main()
