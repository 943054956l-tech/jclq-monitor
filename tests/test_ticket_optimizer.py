"""V3.1 核心业务规则单元测试：>=1.70x 硬约束 + 正EV空仓PASS + 双高FTr护盾 + V2.1红队否决。"""

from __future__ import annotations

from jclq_model.ticket_optimizer import MatchMarketContext, optimize_tickets_over_min_odds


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


if __name__ == "__main__":
    run_tests()
