"""配对提醒、空盘、复盘和邮件展示的离线回归。"""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from jclq_model.cloud_monitor import _build_email_html, diff_monitor_states
from jclq_model.review_alerts import record_and_review


def slate(second="302", rush=False):
    first = dict(code="301", matchup="A@B", market="RFSF", pick_code="RFSF_HOME", pick_label="B-2.5",
                 key="301:RFSF_HOME", line=-2.5, sp=1.70, single_allowed=False)
    opponent = "C@D" if second == "302" else "E@F"
    anchor = dict(code=second, matchup=opponent, market="SF", pick_code="SF_HOME", sp=1.25)
    pair = dict(leg1_code="301", leg1_matchup="A@B", leg1_pick_code="RFSF_HOME", leg1_label="B-2.5 @1.70",
                leg2_code=second, leg2_matchup=opponent, leg2_pick_code="SF_HOME", leg2_label="主胜 @1.25",
                combined_odds=2.125)
    if rush:
        pair.update(leg2_pick_code="RFSF_AWAY", leg2_market="RFSF", leg2_line=-3.5,
                    leg2_sp=1.73, leg2_label="客+3.5 @1.73", leg2_shortfall_pts=0.7)
    watch = dict(ready_single_legs=[first], safe_ml_anchors=[anchor],
                 plan_b_anchor_pairs=[] if rush else [pair], rush_pair_suggestions=[pair] if rush else [])
    matches = {code: dict(mk=code, code=code, matchup=name, league="NBA", away_abbr=name[0],
                          home_abbr=name[-1], tipoff_utc="2026-12-26T01:00:00Z")
               for code, name in (("301", "A@B"), ("302", "C@D"), ("303", "E@F"))}
    return dict(scan_time_cst="2026-12-25 15:10:00 CST", matches=matches, n_on_sale=len(matches),
                strict={"signature": "PASS", "summary": "空仓"}, must_bet={"signature": "PASS"},
                buy_watchlist=watch)


def diff(prev, curr):
    return diff_monitor_states(prev, curr, buy_only=True)


class PairAlerts(unittest.TestCase):
    def test_changed_partner_without_new_ready_leg(self):
        prev, curr = slate(), slate("303")
        self.assertTrue(diff(None, prev)[0])
        changes, tag = diff(prev, curr)
        self.assertEqual(tag, "配对更新")
        self.assertIn("302", str(changes))
        self.assertIn("303", str(changes))
        # SMTP 失败时上层传回旧快照，应得到同一提醒。
        self.assertEqual(diff(prev, curr), (changes, tag))
        self.assertEqual(diff(curr, slate("303")), ([], ""))
        newer = slate("303")
        newer["buy_watchlist"]["plan_b_anchor_pairs"][0].update(leg2_label="主胜 @1.26")
        self.assertEqual(diff(curr, newer), ([], ""))

    def test_priority_and_removal(self):
        prev = slate()
        curr = slate()
        curr["buy_watchlist"]["rush_pair_suggestions"] = slate("303", True)["buy_watchlist"]["rush_pair_suggestions"]
        self.assertEqual(diff(prev, curr), ([], ""))
        curr["buy_watchlist"]["plan_b_anchor_pairs"] = []
        changes, tag = diff(prev, curr)
        self.assertIn("撤单", tag)
        self.assertIn("第二腿尚未达标", str(changes))
        self.assertTrue(diff(curr, slate("302", True))[0])
        bare = slate()
        bare["buy_watchlist"]["plan_b_anchor_pairs"] = []
        self.assertIn("撤单", diff(prev, bare)[1])
        self.assertEqual(diff(bare, copy.deepcopy(bare)), ([], ""))
        self.assertTrue(diff(bare, prev)[0])

    def test_empty_merges_with_digest_and_does_not_repeat(self):
        prev, empty = slate(), slate()
        empty.update(matches={}, buy_watchlist={}, n_on_sale=0, scan_time_cst="2026-12-25 21:10:00 CST")
        changes, tag = diff(prev, empty)
        self.assertIn("撤单终审", tag)
        self.assertEqual(len(changes), 2)
        self.assertEqual(diff(empty, copy.deepcopy(empty)), ([], ""))
        empty["scan_time_cst"] = "2026-12-26 11:00:00 CST"
        self.assertEqual(diff(prev, empty), ([], ""))
        prev["strict"]["signature"] = "SINGLE"
        empty["scan_time_cst"] = "2026-12-25 17:00:00 CST"
        self.assertIn("撤单", diff(prev, empty)[1])

    def test_rush_snapshot_separate_from_official_or_b(self):
        s = slate(rush=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, master = root / "alert_results.json", root / "nba.csv"
            record_and_review(s, False, root, master)
            self.assertFalse(path.exists())
            record_and_review(s, True, root, master)
            master.write_text("event_id,away_team,home_team,tipoff_utc,away_pts,home_pts\n"
                              "10,A,B,2026-12-26T01:00:00Z,95,98\n"
                              "11,C,D,2026-12-26T01:00:00Z,94,98\n", encoding="utf-8")
            s["scan_time_cst"] = "2026-12-26 12:00:00 CST"
            record_and_review(s, False, root, master)
            record_and_review(s, True, root, master)
            rows = json.loads(path.read_text(encoding="utf-8"))["alerts"]
            self.assertEqual([t["result"] for t in rows], ["红", "黑"])
            self.assertEqual(rows[1]["kind"], "抢盘参考（第二腿未达标）")
            self.assertEqual(rows[1]["legs"][1]["line"], -3.5)

    def test_source_warnings_in_both_mail_formats(self):
        state = slate()
        state.update(matches={}, buy_watchlist={}, coverage={"official": 0},
                     source_health={"injury_unknown": 2, "conflicts": 1})
        state["strict"].update(signature="PARLAY", mode="PARLAY", tier="C", stake_units=0.25,
                               effective_odds=2.9, ev=-0.05, legs=[], punch_guide="", clv_redline="")
        subject, plain, rendered = _build_email_html(state, ["检查"], "通知")
        self.assertIn("资料待核", subject)
        for body in (plain, rendered):
            self.assertIn("官方未核实，暂停单关", body)
            self.assertIn("伤停资料未核全", body)
            self.assertIn("-5.00%", body)
            self.assertNotIn("严格正 EV", body)


if __name__ == "__main__":
    unittest.main()
