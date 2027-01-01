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

    def test_dxf_buy_point_trigger_dedupe_switch_and_drop(self):
        base = slate()
        base["buy_watchlist"] = {"ready_single_legs": [], "plan_b_anchor_pairs": [], "rush_pair_suggestions": []}
        self.assertEqual(diff(None, copy.deepcopy(base)), ([], ""))

        curr = copy.deepcopy(base)
        curr["dxf_reference"] = {
            "has_pick": True,
            "channel": "B预案(错价主腿×独赢稳胆)",
            "signature": "301:DXF 小209.5 @1.74|302:SF(独赢不让分) 主胜 @1.02",
            "title": "301 A@B DXF 小209.5 @1.74 × 302 C@D SF 主胜 @1.02",
            "odds": 1.7748,
            "prob": 0.4842,
            "tier": "C",
            "stake_units": 0.25,
            "punch_guide": "`301` 小分 1.74 ＋ `302` 主胜 1.02",
            "has_dxf": True,
        }
        changes, tag = diff(base, curr)
        self.assertEqual(tag, "🎯大小分买点触发")
        self.assertIn("小209.5", str(changes))

        # 同盘口仅水位微调 0.02 不重复刷屏
        jitter = copy.deepcopy(curr)
        jitter["dxf_reference"].update(
            signature="301:DXF 小209.5 @1.72|302:SF(独赢不让分) 主胜 @1.02",
            odds=1.7544,
        )
        self.assertEqual(diff(curr, jitter), ([], ""))

        # 盘口调线触发大小分买点切换
        switched = copy.deepcopy(jitter)
        switched["dxf_reference"].update(
            signature="301:DXF 小208.5 @1.74|302:SF(独赢不让分) 主胜 @1.02",
            title="301 A@B DXF 小208.5 @1.74 × 302 C@D SF 主胜 @1.02",
        )
        sw_changes, sw_tag = diff(jitter, switched)
        self.assertEqual(sw_tag, "🎯大小分买点触发")
        self.assertIn("大小分买点切换", str(sw_changes))

        # 邮件标题与正文包含大小分买点及按键提示
        subject, plain, rendered = _build_email_html({**switched, "matches": {}}, sw_changes, sw_tag)
        self.assertIn("大小分买点", subject)
        for body in (plain, rendered):
            self.assertIn("小208.5", body)
            self.assertIn("小分 1.74", body)

        # 大小分买点失效触发提醒
        dropped = copy.deepcopy(switched)
        dropped["dxf_reference"] = {"has_pick": False, "signature": "PASS", "has_dxf": False}
        dr_changes, dr_tag = diff(switched, dropped)
        self.assertEqual(dr_tag, "⚠️大小分买点失效")
        self.assertIn("不再达标", str(dr_changes))
        self.assertEqual(diff(dropped, copy.deepcopy(dropped)), ([], ""))

    def test_dxf_ignores_unqualified_rush_pairs_and_d_tier_parlays(self):
        base = slate()
        base["buy_watchlist"] = {"ready_single_legs": [], "plan_b_anchor_pairs": [], "rush_pair_suggestions": []}
        rush_dxf = copy.deepcopy(base)
        rush_dxf["dxf_reference"] = {
            "has_pick": True,
            "channel": "先手抢盘配对(第2腿差1.8分)",
            "signature": "303:DXF 小220.5 @1.70|305:RFSF 雄鹿+11.5 @1.70",
            "title": "303 快船@猛龙 DXF 小220.5 @1.70 × 305 76人@雄鹿 RFSF 雄鹿+11.5 @1.70",
            "odds": 2.89,
            "prob": 0.0,
            "tier": "C",
            "stake_units": 0.25,
            "has_dxf": True,
        }
        self.assertEqual(diff(base, rush_dxf), ([], ""))

        d_tier_dxf = copy.deepcopy(base)
        d_tier_dxf["dxf_reference"] = {
            "has_pick": True,
            "channel": "A正式主推票",
            "signature": "302:RFSF_HOME:14.5:1.70|303:DXF_UNDER:220.5:1.74",
            "title": "302 奇才+14.5 × 303 小220.5",
            "odds": 2.958,
            "prob": 0.3132,
            "tier": "D",
            "stake_units": 0.10,
            "has_dxf": True,
        }
        self.assertEqual(diff(base, d_tier_dxf), ([], ""))


if __name__ == "__main__":
    unittest.main()
