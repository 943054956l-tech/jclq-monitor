"""V3.1 核心业务规则单元测试：>=1.70x 硬约束 + 正EV空仓PASS + 双高FTr护盾 + V2.1红队否决。"""

from __future__ import annotations

import unittest

from jclq_model.ticket_optimizer import (
    MatchMarketContext,
    build_disjoint_parlay_portfolio,
    optimize_tickets_over_min_odds,
    summarize_dxf_buy_pick,
)


def run_tests() -> None:
    # 场景 1: 平盘高水诱盘拦截（0 线差下竞彩开 大1.62/小1.78）
    trap_game = MatchMarketContext(
        code="测试301",
        league="NBA",
        away_team="灰熊",
        home_team="开拓者",
        tip_cst="12-16 11:00",
        cutoff_cst="12-15 21:36",
        sf_away_sp=1.55,
        sf_home_sp=1.88,
        spread_home=4.5,
        rfsf_away_sp=1.70,
        rfsf_home_sp=1.70,
        total_line=224.5,
        dxf_over_sp=1.62,
        dxf_under_sp=1.78,  # 平盘高水诱盘！
        ext_source="DraftKings",
        ext_fair_total=224.3,
        ext_total_move=0.0,
        mu_margin_blind=-5.5,
        mu_margin_cal=-4.8,
        mu_total_blind=221.0,
        mu_total_cal=223.8,
        h_l5_opp_ppg=112.0,
        a_l5_opp_ppg=113.0,
        h_season_opp_ppg=114.0,
        a_season_opp_ppg=114.0,
        h_ftr_pct=24.0,
        a_ftr_pct=24.5,
        lg_team_ppg=114.0,
        data_verified=True,
    )

    # 场景 2: 买小分触发多重红队禁区（1.5 分极浅盘 + 漏勺防线 + 逆势接飞刀 + 双高FTr）
    veto_under_game = MatchMarketContext(
        code="测试302",
        league="NBA",
        away_team="奇才",
        home_team="老鹰",
        tip_cst="12-16 08:30",
        cutoff_cst="12-15 21:36",
        sf_away_sp=1.95,
        sf_home_sp=1.50,
        spread_home=-1.5,
        rfsf_away_sp=1.70,
        rfsf_home_sp=1.70,
        total_line=234.5,
        dxf_over_sp=1.70,
        dxf_under_sp=1.70,
        ext_source="DraftKings",
        ext_fair_total=232.0,
        ext_total_move=+1.5,
        mu_margin_blind=2.5,
        mu_margin_cal=2.0,
        mu_total_blind=231.0,
        mu_total_cal=231.8,
        h_l5_opp_ppg=123.5,
        a_l5_opp_ppg=122.0,
        h_season_opp_ppg=120.0,
        a_season_opp_ppg=121.0,
        h_ftr_pct=28.5,
        a_ftr_pct=29.0,
        lg_team_ppg=114.0,
        data_verified=True,
    )

    # 场景 2B: V3.1 严格空仓 PASS 测试（仅有 1.0 分薄盘 + 双高FTr买小被拦 => 必须输出 PASS_NO_BET 空仓！）
    thin_ftr_game = MatchMarketContext(
        code="测试302B",
        league="NBA",
        away_team="马刺",
        home_team="骑士",
        tip_cst="12-16 09:00",
        cutoff_cst="12-15 21:36",
        sf_away_sp=1.48,
        sf_home_sp=1.99,
        spread_home=4.5,  # 中浅盘 <= 5.5
        rfsf_away_sp=1.70,
        rfsf_home_sp=1.70,
        total_line=226.5,
        dxf_over_sp=1.70,
        dxf_under_sp=1.70,
        ext_source="DraftKings",
        ext_fair_spread_home=4.9,
        ext_spread_move=0.0,
        ext_fair_total=225.5,  # 仅 1.0 分薄滞后 (< 2.5 且 < 3.0 双高FTr护城河)
        ext_total_move=-2.0,
        mu_margin_blind=-6.0,
        mu_margin_cal=-5.0,
        mu_total_blind=223.4,
        mu_total_cal=225.0,
        h_l5_opp_ppg=120.2,
        a_l5_opp_ppg=104.4,
        h_ftr_pct=27.2,  # 双高 FTr >= 27%!
        a_ftr_pct=29.4,
        lg_team_ppg=113.8,
        data_verified=True,
    )
    res_pass = optimize_tickets_over_min_odds([trap_game, thin_ftr_game], min_odds=1.70)
    assert res_pass["verdict"] == "PASS_NO_BET", f"薄盘日未触发空仓PASS: {res_pass['verdict']}"
    assert res_pass["primary_recommendation"] is None, "空仓日不得强推主单！"
    ftr_veto = [lg for lg in res_pass["vetoed_legs"] if lg.code == "测试302B" and lg.pick_code == "DXF_UNDER"]
    assert len(ftr_veto) == 1 and "双高罚球率买小禁区" in " ".join(ftr_veto[0].veto_reasons), "双高FTr买小护盾未触发！"

    # 场景 3 & 4: 两场强达标 NBA 场次（303 让分滞后 3.5 分 + 小分滞后 5.5 分；304 大分滞后 5.0 分）
    good_game_1 = MatchMarketContext(
        code="测试303",
        league="NBA",
        away_team="马刺",
        home_team="骑士",
        tip_cst="12-16 08:30",
        cutoff_cst="12-15 21:36",
        sf_away_sp=1.38,
        sf_home_sp=2.25,
        spread_home=6.5,
        rfsf_away_sp=1.70,
        rfsf_home_sp=1.70,
        total_line=228.5,
        dxf_over_sp=1.70,
        dxf_under_sp=1.70,
        sfc_sp_map={
            "客胜1-5": 4.2, "客胜6-10": 4.0, "客胜11-15": 5.5, "客胜16-20": 9.0, "客胜21-25": 15.0, "客胜26+": 18.0,
            "主胜1-5": 5.8, "主胜6-10": 7.5, "主胜11-15": 13.0, "主胜16-20": 24.0, "主胜21-25": 35.0, "主胜26+": 45.0,
        },
        ext_source="DraftKings",
        ext_fair_spread_home=10.0,  # 让分滞后 +3.5 分（客队马刺-6.5强共振！）
        ext_spread_move=+1.5,
        ext_fair_total=223.0,  # 总分滞后 +5.5 分
        ext_total_move=-2.0,
        ext_home_win_prob=0.22,
        mu_margin_blind=-10.5,
        mu_margin_cal=-10.1,
        sigma_margin=13.0,
        mu_total_blind=222.0,
        mu_total_cal=223.0,
        sigma_total=17.8,
        h_l5_opp_ppg=109.0,
        a_l5_opp_ppg=110.5,
        h_season_opp_ppg=110.0,
        a_season_opp_ppg=111.0,
        h_ftr_pct=24.0,
        a_ftr_pct=25.0,
        lg_team_ppg=114.0,
        data_verified=True,
    )

    good_game_2 = MatchMarketContext(
        code="测试304",
        league="NBA",
        away_team="凯尔特人",
        home_team="活塞",
        tip_cst="12-16 09:00",
        cutoff_cst="12-15 21:36",
        sf_away_sp=1.42,
        sf_home_sp=2.12,
        spread_home=5.5,
        rfsf_away_sp=1.70,
        rfsf_home_sp=1.70,
        total_line=214.5,
        dxf_over_sp=1.74,  # 5.0 分真错价高水红利！
        dxf_under_sp=1.66,
        ext_source="DraftKings",
        ext_fair_spread_home=5.5,
        ext_spread_move=0.0,
        ext_fair_total=219.5,
        ext_total_move=+2.0,
        ext_home_win_prob=0.31,
        mu_margin_blind=-6.0,
        mu_margin_cal=-5.7,
        sigma_margin=13.2,
        mu_total_blind=221.0,
        mu_total_cal=220.0,
        sigma_total=18.0,
        h_l5_opp_ppg=112.0,
        a_l5_opp_ppg=108.5,
        h_season_opp_ppg=112.5,
        a_season_opp_ppg=109.5,
        h_ftr_pct=25.0,
        a_ftr_pct=25.0,
        lg_team_ppg=114.0,
        data_verified=True,
    )

    # 测试单达标日：仅有 1 场达标 + 1 场垃圾盘 => 必须交付单关 (SINGLE >= 1.70x)，绝不硬凑二串一！
    res_single = optimize_tickets_over_min_odds([trap_game, good_game_1], min_odds=1.70)
    assert res_single["verdict"] == "BET_QUALIFIED"
    assert res_single["primary_recommendation"].mode == "SINGLE"
    assert res_single["primary_recommendation"].effective_odds >= 1.70
    assert len(res_single["best_parlays"]) == 0, "仅有1场达标时严禁强凑二串一！"

    # 测试双达标日：2 场均独立达标 => 允许双达标 A 级二串一 (>= 1.70x)
    res_dual = optimize_tickets_over_min_odds([trap_game, veto_under_game, good_game_1, good_game_2], min_odds=1.70)
    assert res_dual["verdict"] == "BET_QUALIFIED"
    prim = res_dual["primary_recommendation"]
    assert prim is not None and prim.tier == "A" and prim.effective_odds >= 1.70

    # 所有输出票 100% 满足 >= 1.70x 且不含红队否决腿
    for t in res_dual["best_parlays"] + res_dual["best_singles"] + res_dual["best_sfc_dutching"] + [prim]:
        assert t.effective_odds >= 1.70 - 1e-9
        for lg in t.legs:
            assert not lg.is_vetoed

    print(
        f"V3.1 TICKET OPTIMIZER & PASS/FTr/RED-TEAM TESTS: ALL PASS! "
        f"(ThinDay=PASS_NO_BET | 1-Match=SINGLE@{res_single['primary_recommendation'].effective_odds:.2f}x | "
        f"2-Match={prim.mode}@{prim.effective_odds:.2f}x Tier={prim.tier} EV={prim.ev*100:+.2f}%)"
    )


class TicketOptimizerTests(unittest.TestCase):
    def test_v31_suite(self):
        run_tests()

    def test_retail_contra_value_beats_non_b2b_ultra_tanking_team(self):
        # 复刻 2026-12-29 21:10 场景：
        # 1) 独行侠+2.5 @1.75 (初盘+1.5被散户买热火顶至+2.5@1.75，美盘6庄稳守+1.50，L8 7-1/+12.12，盲测+7.75) -> 不应被误杀为诱盘
        # 2) 国王+9.5 @1.70 (4-26=13.3%非B2B极度摆烂4连败，线差仅+0.76分) -> 应被红牌1B直接否决
        # 3) 雷霆胜 @1.02 (零B2B硬基本面独赢稳胆搭子)
        dal = MatchMarketContext(
            code="周二309",
            league="NBA",
            away_team="热火",
            home_team="独行侠",
            tip_cst="12-30 09:00",
            cutoff_cst="12-29 21:36",
            sf_away_sp=1.52,
            sf_home_sp=1.92,
            spread_home=2.5,
            open_jclq_spread=1.5,
            rfsf_away_sp=1.65,
            rfsf_home_sp=1.75,
            ext_source="MultiBook(6家共识)",
            ext_open_spread_home=1.54,
            ext_fair_spread_home=1.50,
            ext_spread_move=-0.04,
            ext_home_win_prob=0.481,
            ext_n_books=6,
            ext_book_std=0.20,
            ext_num_bets=1767,
            sp_home_ticket_pct=37.0,
            sp_home_money_pct=41.0,
            mu_margin_blind=7.75,
            mu_margin_cal=-0.90,
            sigma_margin=13.4,
            away_season_win_rate=0.625,
            home_season_win_rate=19 / 30.0,
            away_recent_win_rate=0.50,
            home_recent_win_rate=7 / 8.0,
            away_recent_net=-7.25,
            home_recent_net=12.12,
            away_recent_streak=-3,
            home_recent_streak=4,
            sl_net_diff_l8=18.8,
            form_trend_diff=9.5,
            three_pt_bubble_diff=-0.8,
            single_allowed_markets=set(),
            data_verified=True,
        )
        sac = MatchMarketContext(
            code="周二312",
            league="NBA",
            away_team="76人",
            home_team="国王",
            tip_cst="12-30 11:00",
            cutoff_cst="12-29 21:36",
            sf_away_sp=1.12,
            sf_home_sp=3.50,
            spread_home=9.5,
            rfsf_away_sp=1.70,
            rfsf_home_sp=1.70,
            ext_source="MultiBook(5家共识)",
            ext_open_spread_home=8.30,
            ext_fair_spread_home=8.74,
            ext_spread_move=0.44,
            ext_home_win_prob=0.241,
            ext_n_books=5,
            ext_book_std=0.20,
            mu_margin_blind=-5.05,
            mu_margin_cal=-8.50,
            sigma_margin=13.8,
            away_season_win_rate=21 / 32.0,
            home_season_win_rate=4 / 30.0,
            away_recent_win_rate=3 / 8.0,
            home_recent_win_rate=2 / 8.0,
            away_recent_net=-9.75,
            home_recent_net=-8.12,
            away_recent_streak=2,
            home_recent_streak=-4,
            single_allowed_markets=set(),
            data_verified=True,
        )
        okc = MatchMarketContext(
            code="周二311",
            league="NBA",
            away_team="雄鹿",
            home_team="雷霆",
            tip_cst="12-30 09:00",
            cutoff_cst="12-29 21:36",
            sf_away_sp=5.05,
            sf_home_sp=1.02,
            spread_home=-12.5,
            rfsf_away_sp=1.70,
            rfsf_home_sp=1.70,
            ext_source="MultiBook(5家共识)",
            ext_fair_spread_home=-12.42,
            ext_home_win_prob=0.852,
            ext_n_books=5,
            ext_book_std=0.24,
            mu_margin_blind=15.23,
            mu_margin_cal=12.6,
            sigma_margin=13.5,
            away_season_win_rate=5 / 33.0,
            home_season_win_rate=18 / 32.0,
            away_recent_win_rate=0.0,
            home_recent_win_rate=6 / 8.0,
            away_recent_net=-15.5,
            home_recent_net=4.88,
            away_recent_streak=-10,
            home_recent_streak=3,
            single_allowed_markets=set(),
            data_verified=True,
        )

        mb_res = optimize_tickets_over_min_odds([dal, sac, okc], min_odds=1.70, must_bet=True, exclude_dxf=True)
        prim = mb_res["primary_recommendation"]
        self.assertIsNotNone(prim)
        leg_codes = {g.code: g.pick_code for g in prim.legs}
        self.assertEqual(leg_codes, {"周二309": "RFSF_HOME", "周二311": "SF_HOME"})

        pf = build_disjoint_parlay_portfolio([dal, sac, okc], min_odds=1.70, max_tickets=2, exclude_dxf=True)
        self.assertTrue(pf)
        pf_codes = {g["code"]: g["pick_code"] for g in pf[0]["legs"]}
        self.assertEqual(pf_codes, {"周二309": "RFSF_HOME", "周二311": "SF_HOME"})
        for tk in pf:
            for g in tk["legs"]:
                self.assertNotEqual((g["code"], g["pick_code"]), ("周二312", "RFSF_HOME"))

    def test_non_nba_anchor_requires_dual_source_and_60pct_win_rate(self):
        # 复刻 2026-12-29 周二303 德篮甲 耶拿@维尔茨堡 (@1.025 主场 83-85 爆冷输球)：
        # 1) 近10场 4-6 (40%) 虽有短促 2连胜，严禁进入独赢稳胆池；
        # 2) 单源 'dxvs' 或 '500' 掉线未交叉核通时，即便表面胜率 70% 也严禁进入独赢稳胆池；
        # 3) 仅当 '500+dxvs' 双源核通且近10场胜率下界 >= 60% 才准入！
        bbl_lead = MatchMarketContext(
            code="周二301",
            league="BBL",
            away_team="客甲",
            home_team="主甲",
            tip_cst="12-30 01:30",
            cutoff_cst="12-29 21:36",
            spread_home=-5.5,
            rfsf_away_sp=1.70,
            rfsf_home_sp=1.70,
            ext_source="500 + 大象比分",
            ext_fair_spread_home=-9.0,
            ext_spread_move=-1.2,
            ext_n_books=10,
            ext_book_std=0.25,
            mu_margin_blind=9.5,
            mu_margin_cal=8.8,
            sigma_margin=11.5,
            home_l10_win_rate=0.70,
            away_l10_win_rate=0.30,
            home_recent_streak=3,
            away_recent_streak=-3,
            non_nba_form_source="500+dxvs",
            single_allowed_markets=set(),
            data_verified=True,
        )
        wuerzburg_40pct = MatchMarketContext(
            code="周二303",
            league="BBL",
            away_team="耶拿",
            home_team="维尔茨堡",
            tip_cst="12-30 03:00",
            cutoff_cst="12-29 21:36",
            sf_away_sp=4.90,
            sf_home_sp=1.025,
            spread_home=-10.5,
            rfsf_away_sp=1.75,
            rfsf_home_sp=1.65,
            ext_source="500 + 大象比分",
            ext_fair_spread_home=-10.5,
            ext_home_win_prob=0.83,
            ext_n_books=10,
            ext_book_std=0.18,
            mu_margin_blind=10.9,
            mu_margin_cal=10.6,
            sigma_margin=11.5,
            home_l10_win_rate=0.40,
            home_wr_min=0.40,
            away_l10_win_rate=0.20,
            away_wr_max=0.20,
            home_recent_streak=2,
            home_streak_min=2,
            away_recent_streak=1,
            non_nba_form_source="500+dxvs",
            single_allowed_markets=set(),
            data_verified=True,
        )
        single_src_only = MatchMarketContext(
            code="周二302",
            league="EuroLeague",
            away_team="客乙",
            home_team="主乙",
            tip_cst="12-30 02:00",
            cutoff_cst="12-29 21:36",
            sf_away_sp=3.80,
            sf_home_sp=1.12,
            spread_home=-7.5,
            rfsf_away_sp=1.70,
            rfsf_home_sp=1.70,
            ext_source="大象比分",
            ext_fair_spread_home=-7.6,
            ext_home_win_prob=0.78,
            ext_n_books=10,
            ext_book_std=0.20,
            mu_margin_blind=8.0,
            mu_margin_cal=7.7,
            sigma_margin=11.5,
            home_l10_win_rate=0.70,
            home_wr_min=0.70,
            away_l10_win_rate=0.30,
            away_wr_max=0.30,
            home_recent_streak=4,
            home_streak_min=4,
            away_recent_streak=-3,
            non_nba_form_source="dxvs",
            single_allowed_markets=set(),
            data_verified=True,
        )
        res_blocked = optimize_tickets_over_min_odds(
            [bbl_lead, wuerzburg_40pct, single_src_only], min_odds=1.70, exclude_dxf=True
        )
        anc_codes_blocked = [a["code"] for a in res_blocked["buy_watchlist"]["safe_ml_anchors"]]
        self.assertNotIn("周二303", anc_codes_blocked)
        self.assertNotIn("周二302", anc_codes_blocked)

        # 一旦双源核通 ('500+dxvs') 且胜率 >= 60%，立刻正常准入稳胆池
        dual_verified = single_src_only
        dual_verified.non_nba_form_source = "500+dxvs"
        res_ok = optimize_tickets_over_min_odds(
            [bbl_lead, wuerzburg_40pct, dual_verified], min_odds=1.70, exclude_dxf=True
        )
        anc_codes_ok = [a["code"] for a in res_ok["buy_watchlist"]["safe_ml_anchors"]]
        self.assertIn("周二302", anc_codes_ok)
        self.assertNotIn("周二303", anc_codes_ok)

    def test_default_min_odds_150_allows_slashed_qualified_leg_with_top_ml_anchor(self) -> None:
        """默认最低赔率放宽至 1.50x 后：已过砍水防线的 1.60 强错价主腿（如掘金+1.5 @1.60）可直接配 1.02~1.05 顶级铁胆（1.63x~1.68x），无需硬拉未达标第二腿。"""
        den_min = MatchMarketContext(
            code="周四308",
            league="NBA",
            away_team="掘金",
            home_team="森林狼",
            tip_cst="01-01 09:00",
            cutoff_cst="12-31 21:36",
            sf_away_sp=1.70,
            sf_home_sp=1.70,
            spread_home=-1.5,
            rfsf_away_sp=1.60,
            rfsf_home_sp=1.81,
            ext_source="US_6Books",
            ext_fair_spread_home=2.07,
            ext_home_win_prob=0.46,
            ext_n_books=6,
            ext_book_std=0.24,
            mu_margin_blind=1.13,
            mu_margin_cal=-1.92,
            sigma_margin=13.5,
            away_season_win_rate=0.581,
            home_season_win_rate=0.647,
            away_recent_win_rate=0.625,
            home_recent_win_rate=0.375,
            away_recent_net=9.12,
            home_recent_net=-1.00,
            single_allowed_markets=set(),
            data_verified=True,
        )
        lal_nop = MatchMarketContext(
            code="周四311",
            league="NBA",
            away_team="湖人",
            home_team="鹈鹕",
            tip_cst="01-01 09:00",
            cutoff_cst="12-31 21:36",
            sf_away_sp=1.02,
            sf_home_sp=5.05,
            spread_home=11.5,
            rfsf_away_sp=1.60,
            rfsf_home_sp=1.81,
            ext_source="US_6Books",
            ext_fair_spread_home=12.19,
            ext_home_win_prob=0.14,
            ext_n_books=6,
            ext_book_std=0.20,
            mu_margin_blind=-9.95,
            mu_margin_cal=-12.0,
            sigma_margin=13.5,
            away_season_win_rate=0.758,
            home_season_win_rate=0.229,
            away_recent_win_rate=0.750,
            home_recent_win_rate=0.000,
            away_recent_streak=2,
            home_recent_streak=-9,
            home_b2b=True,
            b2b_tag="主B2B",
            single_allowed_markets=set(),
            data_verified=True,
        )
        res = optimize_tickets_over_min_odds([den_min, lal_nop], must_bet=True, exclude_dxf=True)
        self.assertAlmostEqual(res["min_odds"], 1.50)
        pb = res["buy_watchlist"]["plan_b_anchor_pairs"]
        self.assertEqual(len(pb), 1)
        self.assertEqual(pb[0]["leg1_code"], "周四308")
        self.assertEqual(pb[0]["leg2_code"], "周四311")
        self.assertAlmostEqual(pb[0]["combined_odds"], 1.632, places=3)
        prim = res["primary_recommendation"]
        self.assertIsNotNone(prim)
        self.assertGreaterEqual(prim.effective_odds, 1.50)
        self.assertAlmostEqual(prim.effective_odds, 1.632, places=3)

    def test_v53_dxf_precision_gates_and_anchor_priority(self) -> None:
        """V5.3 大小分六重加固：拦早盘3庄薄线/逆势回弹/高分大让分GTD漏勺，豁免6庄暴跌被散户顶高L5背离，且优先配独赢稳胆而非D级双硬腿。"""
        # 1) 13:20 尼克斯@太阳 3庄早盘薄线 + 大1.62极低水防线 -> 必须否决
        ny_phx_thin = MatchMarketContext(
            code="周四312",
            league="NBA",
            away_team="尼克斯",
            home_team="太阳",
            tip_cst="01-01 10:00",
            cutoff_cst="12-31 21:36",
            hours_to_tip=18.0,
            spread_home=1.5,
            rfsf_away_sp=1.70,
            rfsf_home_sp=1.70,
            total_line=215.5,
            dxf_over_sp=1.62,
            dxf_under_sp=1.78,
            ext_source="MultiBook(3家共识)",
            ext_tot_source="US",
            ext_n_tot_books=3,
            ext_tot_book_std=0.10,
            ext_fair_spread_home=2.4,
            ext_fair_total=212.5,
            ext_total_move=-0.25,
            mu_margin_blind=-2.0,
            mu_margin_cal=-2.3,
            mu_total_blind=214.1,
            mu_total_cal=213.0,
            lg_team_ppg=113.0,
            single_allowed_markets=set(),
            data_verified=True,
        )
        # 2) 76人@太阳 6庄但美盘总分正向反方向回升 (+0.74) -> 逆势走盘否决买小
        phi_phx_contra = MatchMarketContext(
            code="周三318",
            league="NBA",
            away_team="76人",
            home_team="太阳",
            tip_cst="12-31 10:00",
            cutoff_cst="12-30 22:00",
            hours_to_tip=4.0,
            spread_home=-1.5,
            rfsf_away_sp=1.70,
            rfsf_home_sp=1.70,
            total_line=223.5,
            dxf_over_sp=1.70,
            dxf_under_sp=1.70,
            ext_source="MultiBook(6家共识)",
            ext_tot_source="US",
            ext_n_tot_books=6,
            ext_tot_book_std=0.31,
            ext_fair_spread_home=-1.8,
            ext_fair_total=219.0,
            ext_total_move=+0.74,  # 美盘正在涨盘看大！
            mu_margin_blind=2.0,
            mu_margin_cal=1.8,
            mu_total_blind=218.3,
            mu_total_cal=218.9,
            lg_team_ppg=113.0,
            single_allowed_markets=set(),
            data_verified=True,
        )
        # 3) 快船@骑士 232.5高总分 + -11.5深让 + 近5失119.2防线松动 + 加兰GTD上行敞口 -> 否决买小
        lac_cle_blowout = MatchMarketContext(
            code="周四305",
            league="NBA",
            away_team="快船",
            home_team="骑士",
            tip_cst="01-01 08:00",
            cutoff_cst="12-31 21:36",
            hours_to_tip=4.0,
            spread_home=-11.5,
            rfsf_away_sp=1.70,
            rfsf_home_sp=1.70,
            total_line=232.5,
            dxf_over_sp=1.70,
            dxf_under_sp=1.70,
            ext_source="MultiBook(6家共识)",
            ext_tot_source="US",
            ext_n_tot_books=6,
            ext_tot_book_std=0.15,
            ext_fair_spread_home=-11.5,
            ext_fair_total=229.1,
            ext_total_move=-2.0,
            mu_margin_blind=11.0,
            mu_margin_cal=11.4,
            mu_total_blind=227.8,
            mu_total_cal=228.9,
            a_l5_opp_ppg=119.2,
            h_l5_opp_ppg=113.0,
            away_gtd_total_upside_pts=1.5,
            lg_team_ppg=113.0,
            single_allowed_markets=set(),
            data_verified=True,
        )
        # 4) 马刺@黄蜂 小211.5：国内散户追大顶至211.5(大1.66)且双L5中位>211.5，但美盘6庄暴跌-3.58分至206.64 -> 豁免并达标！
        sa_cha_true_crash = MatchMarketContext(
            code="周四304",
            league="NBA",
            away_team="马刺",
            home_team="黄蜂",
            tip_cst="01-01 07:00",
            cutoff_cst="12-31 21:36",
            hours_to_tip=4.0,
            spread_home=8.5,
            rfsf_away_sp=1.70,
            rfsf_home_sp=1.70,
            total_line=211.5,
            open_jclq_total=208.5,
            dxf_over_sp=1.66,
            dxf_under_sp=1.74,
            ext_source="MultiBook(6家共识)",
            ext_tot_source="US",
            ext_n_tot_books=6,
            ext_tot_book_std=0.37,
            ext_fair_spread_home=9.0,
            ext_fair_total=206.64,
            ext_total_move=-3.58,
            mu_margin_blind=-7.0,
            mu_margin_cal=-8.8,
            mu_total_blind=209.72,
            mu_total_cal=207.2,
            a_l5_opp_ppg=96.8,
            h_l5_opp_ppg=103.8,
            a_l5_total_med=221.0,
            h_l5_total_med=218.0,
            lg_team_ppg=113.0,
            single_allowed_markets=set(),
            data_verified=True,
        )
        # 5) 同盘有一条达标让分腿（奇才+14.5 @1.70）+ 一条 -11.3 深让超强独赢稳胆（76人 @1.03，带1.4分新秀GTD不应误剔）
        was_rfsf = MatchMarketContext(
            code="周五302",
            league="NBA",
            away_team="马刺",
            home_team="奇才",
            tip_cst="01-02 08:00",
            cutoff_cst="01-01 21:36",
            hours_to_tip=4.0,
            spread_home=14.5,
            rfsf_away_sp=1.70,
            rfsf_home_sp=1.70,
            ext_source="MultiBook(5家共识)",
            ext_n_books=5,
            ext_book_std=0.20,
            ext_fair_spread_home=12.3,
            ext_spread_move=-0.2,
            mu_margin_blind=-11.5,
            mu_margin_cal=-12.2,
            away_season_win_rate=0.78,
            home_season_win_rate=0.36,
            away_recent_win_rate=0.75,
            home_recent_win_rate=0.375,
            single_allowed_markets=set(),
            data_verified=True,
        )
        phi_mega_anc = MatchMarketContext(
            code="周五305",
            league="NBA",
            away_team="76人",
            home_team="雄鹿",
            tip_cst="01-02 09:00",
            cutoff_cst="01-01 21:36",
            hours_to_tip=4.0,
            sf_away_sp=1.03,
            sf_home_sp=4.85,
            spread_home=11.5,
            rfsf_away_sp=1.70,
            rfsf_home_sp=1.70,
            ext_source="MultiBook(6家共识)",
            ext_n_books=6,
            ext_book_std=0.22,
            ext_fair_spread_home=11.3,
            ext_home_win_prob=0.15,
            mu_margin_blind=-9.1,
            mu_margin_cal=-11.0,
            away_gtd_exposure_pts=1.4,  # 角色新秀 GTD < 2.0，深让 >=9.5 超强稳胆不误杀
            away_season_win_rate=0.64,
            home_season_win_rate=0.15,
            away_recent_streak=-1,
            home_recent_streak=-12,
            home_b2b=True,
            b2b_tag="主B2B",
            single_allowed_markets=set(),
            data_verified=True,
        )

        res = optimize_tickets_over_min_odds(
            [ny_phx_thin, phi_phx_contra, lac_cle_blowout, sa_cha_true_crash, was_rfsf, phi_mega_anc],
            exclude_dxf=False,
        )
        q_keys = {(g.code, g.pick_code) for g in res["qualified_legs"]}
        self.assertNotIn(("周四312", "DXF_UNDER"), q_keys)
        self.assertNotIn(("周三318", "DXF_UNDER"), q_keys)
        self.assertNotIn(("周四305", "DXF_UNDER"), q_keys)
        self.assertIn(("周四304", "DXF_UNDER"), q_keys)

        dxf_pick = summarize_dxf_buy_pick(res)
        self.assertTrue(dxf_pick["has_pick"])
        self.assertTrue(dxf_pick["has_dxf"])
        # 必须优先配 76人 @1.03 独赢稳胆 B预案（高胜率 ~50%），绝不硬拉 奇才+14.5 凑 2.96x D级低胜率双硬腿！
        self.assertIn("B预案", dxf_pick["channel"])
        self.assertIn("周四304", dxf_pick["title"])
        self.assertIn("周五305", dxf_pick["title"])
        self.assertGreater(dxf_pick["prob"], 0.45)

    def test_pending_schedule_b2b_and_euro_watchlist_label(self) -> None:
        """早/午盘前序比赛仍在进行中未入完赛库时，pending_schedule 必须准确识别背靠背且不污染原状态；小联赛观察池须标欧亚盘。"""
        import pandas as pd
        from jclq_model.features import _TeamState, build_single_live_feature_row

        st_utah = _TeamState()
        st_utah.recent_dates.append(pd.Timestamp("2026-12-30T02:00:00Z"))
        st_utah.last_arena = "UTAH"
        st_okc = _TeamState()
        st_okc.recent_dates.append(pd.Timestamp("2027-01-01T01:00:00Z"))
        st_okc.last_arena = "OKC"
        states = {"UTAH": st_utah, "OKC": st_okc}
        lg_state = {"season": 2027, "n": 200.0, "ortg_sum": 22800.0, "pace_sum": 19800.0, "ppg_sum": 22600.0, "tp_sum": 72.0}

        # 未传进行中赛程时，误判爵士休 3 天非 B2B
        f_no = build_single_live_feature_row(
            home_team="OKC", away_team="UTAH", tipoff_utc=pd.Timestamp("2027-01-03T01:00:00Z"),
            season_end_year=2027, states=states, lg_state=lg_state,
        )
        self.assertEqual(float(f_no["away_b2b"].iloc[0]), 0.0)

        # 传入正在进行中的 BOS@UTAH (2027-01-02T02:30:00Z) 后，准确识别客B2B且不污染原 states
        pending = [
            {
                "event_id": "401910240",
                "tipoff_utc": pd.Timestamp("2027-01-02T02:30:00Z"),
                "home_team": "UTAH",
                "away_team": "BOS",
                "neutral_site": False,
            }
        ]
        f_yes = build_single_live_feature_row(
            home_team="OKC", away_team="UTAH", tipoff_utc=pd.Timestamp("2027-01-03T01:00:00Z"),
            season_end_year=2027, states=states, lg_state=lg_state, pending_schedule=pending,
        )
        self.assertEqual(float(f_yes["away_b2b"].iloc[0]), 1.0)
        self.assertEqual(len(states["UTAH"].recent_dates), 1)  # 零状态污染

        bbl_ctx = MatchMarketContext(
            code="周六306",
            league="BBL",
            away_team="费希塔",
            home_team="路德维希",
            tip_cst="01-03 03:00",
            cutoff_cst="01-02 22:36",
            hours_to_tip=11.0,
            spread_home=-4.5,
            rfsf_away_sp=1.70,
            rfsf_home_sp=1.70,
            ext_source="EuroAsia(9家)",
            ext_sp_source="EA",
            ext_n_books=9,
            ext_fair_spread_home=-6.8,
            ext_spread_move=-3.0,
            mu_margin_blind=5.0,
            mu_margin_cal=6.1,
            single_allowed_markets=set(),
            data_verified=True,
        )
        res_bbl = optimize_tickets_over_min_odds([bbl_ctx], nba_only=False)
        sw = res_bbl["buy_watchlist"]["sniper_watchlist"]
        self.assertEqual(len(sw), 1)
        self.assertIn("欧亚盘", sw[0]["curr_vs_ext"])
        self.assertNotIn("美盘", sw[0]["curr_vs_ext"])

    def test_nba_spread_single_book_shadow_line_vetoed(self) -> None:
        """V5.3.2 NBA 让分仅 1~2 家早盘影子初线(如 Cons:-11.5)时严禁触发一缺一/抢盘报警，须 >=3 家主流美庄开盘才解锁。"""
        okc_1book = MatchMarketContext(
            code="周六318",
            league="NBA",
            away_team="爵士",
            home_team="雷霆",
            tip_cst="01-03 09:00",
            cutoff_cst="01-02 22:36",
            hours_to_tip=20.0,
            spread_home=-9.5,
            rfsf_away_sp=1.70,
            rfsf_home_sp=1.70,
            ext_source="MultiBook(1家共识)",
            ext_sp_source="US",
            ext_n_books=1,
            ext_fair_spread_home=-11.5,
            ext_spread_move=0.0,
            mu_margin_blind=15.4,
            mu_margin_cal=12.3,
            away_b2b=True,
            b2b_tag="客B2B",
            single_allowed_markets=set(),
            data_verified=True,
        )
        res_thin = optimize_tickets_over_min_odds([okc_1book], exclude_dxf=True)
        self.assertEqual(len(res_thin["qualified_legs"]), 0)
        self.assertEqual(len(res_thin["buy_watchlist"]["ready_single_legs"]), 0)
        self.assertEqual(len(res_thin["buy_watchlist"]["rush_pair_suggestions"]), 0)
        sw = res_thin["buy_watchlist"]["sniper_watchlist"]
        self.assertEqual(len(sw), 1)
        self.assertIn("影子初线", sw[0]["catalyst_note"])

        # 一旦 >=3 家主流美庄开盘确认 -11.5，立即正常解锁达标！
        okc_4book = MatchMarketContext(**{**okc_1book.__dict__, "ext_source": "MultiBook(4家共识)", "ext_n_books": 4})
        res_ok = optimize_tickets_over_min_odds([okc_4book], exclude_dxf=True)
        self.assertEqual(len(res_ok["qualified_legs"]), 1)
        self.assertEqual(res_ok["qualified_legs"][0].code, "周六318")


if __name__ == "__main__":
    unittest.main()
