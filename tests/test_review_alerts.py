"""使用临时目录验证通知复盘，禁止依赖网络和现有赛果。"""

import json
import tempfile
import unittest
from pathlib import Path

from jclq_model.review_alerts import record_and_review


class ReviewTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.master = self.root / "nba_master.csv"
        self.path = self.root / "alert_results.json"
        self.leg = dict(code="301", matchup="甲@乙", market="RFSF", pick_code="RFSF_AWAY",
                        line=-4.5, sp=1.72, single_allowed=False)
        self.anchor = dict(code="302", matchup="丙@丁", market="SF", pick_code="SF_HOME", sp=1.35)
        self.state = dict(
            scan_time_cst="2026-12-22 18:00:00 CST",
            strict={"signature": "PASS"},
            matches={
                "a": dict(mk="a", code="301", matchup="甲@乙", league="NBA", away_abbr="A",
                          home_abbr="B", tipoff_utc="2026-12-23T00:00:00Z", event_id="17"),
                "b": dict(mk="b", code="302", matchup="丙@丁", league="NBA", away_abbr="C",
                          home_abbr="D", tipoff_utc="2026-12-23T01:30:00Z"),
            },
            buy_watchlist=dict(ready_single_legs=[self.leg], safe_ml_anchors=[self.anchor],
                               plan_b_anchor_pairs=[dict(leg1_code="301", leg1_matchup="甲@乙",
                                                         leg2_code="302", leg2_matchup="丙@丁")]),
        )
        self.row = "17,A,B,2026-12-23T00:00:00+00:00,100,104\n"
        self.second = "18,C,D,2026-12-23T01:30:00Z,115,102\n"

    def run_review(self, sent=False, official=None):
        return record_and_review(self.state, sent, self.root, self.master, official_results=official)

    def next_day(self, games, official=None):
        self.state["scan_time_cst"] = "2026-12-23 14:00:00 CST"
        self.master.write_text("event_id,away_team,home_team,tipoff_utc,away_pts,home_pts\n" + games,
                               encoding="utf-8")
        return self.run_review(official=official)

    def alerts(self):
        return json.loads(self.path.read_text(encoding="utf-8"))["alerts"]

    def test_only_notified_retry_and_partial_pair(self):
        self.run_review()
        self.assertFalse(self.path.exists())
        self.run_review(True)
        self.state["scan_time_cst"] = "2026-12-22 21:10:00 CST"
        self.run_review(True)
        self.assertEqual([a["kind"] for a in self.alerts()], ["一缺一", "B首选"])
        self.leg["line"] = -1.5
        self.assertIn("100-104 红", self.next_day(self.row))
        self.assertEqual([a["result"] for a in self.alerts()], ["红", "待核"])
        self.assertIn("B首选", self.next_day(self.second))
        self.assertEqual([a["result"] for a in self.alerts()], ["红", "黑"])
        self.assertIsNone(self.run_review())

    def test_mismatches_and_ambiguous_final_stay_pending(self):
        self.state["strict"] = dict(signature="SINGLE", legs=[self.leg])
        self.run_review(True)
        for rows in (self.row.replace("12-23", "12-10"), self.row.replace("A,B", "B,A"),
                     self.row.replace("17,", "27,"), self.row.replace("100", "104"),
                     self.row + self.row, self.row.replace("00:00:00+", "00:01:00+")):
            self.assertIsNone(self.next_day(rows))
            self.assertEqual(self.alerts()[0]["result"], "待核")
        self.assertIn("正式", self.next_day(self.row))

    def test_total_and_home_spread(self):
        self.leg.update(pick_code="RFSF_HOME")
        self.anchor.update(market="DXF", pick_code="DXF_UNDER", line=218.5)
        self.state["strict"] = dict(signature="PARLAY", legs=[self.leg, self.anchor])
        self.run_review(True)
        self.next_day(self.row + self.second)
        self.assertEqual([l["result"] for l in self.alerts()[0]["legs"]], ["黑", "红"])
        self.assertEqual(self.alerts()[0]["result"], "黑")

    def test_sfc_and_non_nba(self):
        self.state["strict"] = dict(signature="SFC:301:客胜26++主胜1-5", legs=[])
        self.run_review(True)
        self.assertIn("红", self.next_day(self.row))
        self.state["matches"]["a"]["league"] = "NBL"
        self.state["scan_time_cst"] = "2026-12-22 19:10:00 CST"
        self.run_review(True)
        self.next_day(self.row)
        self.assertEqual(self.alerts()[1]["result"], "待核")

    def test_official_non_nba_needs_exact_freeze(self):
        self.state["matches"]["a"].update(league="EuroLeague", official_id="501", away_abbr=None, home_abbr=None)
        self.state["strict"] = dict(signature="SINGLE", legs=[self.leg])
        self.run_review(True)
        self.state["matches"] = {}
        self.state["scan_time_cst"] = "2026-12-23 14:30:00 CST"
        game = dict(id="501", code="301", tipoff_utc="2026-12-23T08:00:00+08:00", away_pts=85, home_pts=92)
        for change in (dict(id="502"), dict(code="302"), dict(tipoff_utc="2026-12-23T00:01:00Z")):
            self.assertIsNone(self.run_review(official=[game | change]))
        self.assertIn("85-92 黑", self.run_review(official=[game]))
        leg = self.alerts()[0]["legs"][0]
        self.assertEqual((leg["final_source"], leg["final_event_id"]), ("official", "501"))

    def test_conflicting_official_blocks_nba_fallback(self):
        self.state["matches"]["a"]["official_id"] = "501"
        self.state["strict"] = dict(signature="SINGLE", legs=[self.leg])
        self.run_review(True)
        game = dict(id="501", code="301", tipoff_utc="2026-12-23T00:00:00Z", away_pts=98, home_pts=109)
        for records in ([game, game | dict(home_pts=108)], [game | dict(id="other")],
                        [game | dict(code="303")], [game | dict(tipoff_utc="")], [game | dict(away_pts=0)],
                        [game | dict(away_pts=109)], [game | dict(home_pts=True)]):
            self.assertIsNone(self.next_day(self.row, records))
            self.assertEqual(self.alerts()[0]["result"], "待核")
        self.assertIn("98-109 黑", self.next_day(self.row, [game, game]))

    def test_b_pair_mixed_sources(self):
        self.state["matches"]["a"]["official_id"] = "501"
        self.state["matches"]["b"].update(league="NBL", official_id="502")
        self.run_review(True)
        game = dict(id="502", code="302", tipoff_utc="2026-12-23T01:30:00Z", away_pts=85, home_pts=92)
        self.assertIn("B首选", self.next_day(self.row, [game]))
        pair = self.alerts()[1]
        self.assertEqual(pair["result"], "红")
        self.assertEqual([leg["final_source"] for leg in pair["legs"]], ["nba_master", "official"])


if __name__ == "__main__":
    unittest.main()
