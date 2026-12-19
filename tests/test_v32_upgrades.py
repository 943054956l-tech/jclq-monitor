"""V3.2 升级模块专项单元测试：
1. 球员伤停：老伤去重(0扣分) vs 新增OUT扣分 vs GTD隔夜盲窗波动率放大与高危拦截；
2. 竞彩真实单关白名单校验：未开单关(仅SFC)时严禁输出无法打票的 RFSF/DXF 单关；双达标时正常组 2串1；
3. 停售前临盘加速逆向飞刀拦截（late_spread_steam）；
4. NBA>=4 场时小联赛物理隔离（nba_only=True）。
"""

from __future__ import annotations

from jclq_model.cloud_monitor import _build_email_html, compute_minutes_to_today_cutoff, diff_monitor_states
from jclq_model.live_predict import _load_configs, fetch_500_jclq_live
from jclq_model.player_injury import (
    PlayerRollingProfile,
    audit_team_injuries,
    resolve_effective_injury_status,
)
from jclq_model.ticket_optimizer import (
    MatchMarketContext,
    format_ticket_punch_guide,
    optimize_tickets_over_min_odds,
)


def run_v32_tests() -> None:
    # 1. 球员伤停：老伤 vs 新伤 vs GTD 盲窗
    profs = {
        "old star": PlayerRollingProfile(
            athlete_id="1", name="Old Star", team="ORL", pos="F",
            games_played=5, team_games_total=25, mpg_season=34.0, ppg_season=25.0, apg_season=5.0,
            l8_games_played=0, l8_mpg=0.0, consecutive_missed=15, ast_share_l8=0.0,
            fresh_absence_margin_loss=3.8, fresh_absence_total_delta=-1.5,
        ),
        "fresh starter": PlayerRollingProfile(
            athlete_id="2", name="Fresh Starter", team="ORL", pos="G",
            games_played=24, team_games_total=25, mpg_season=33.0, ppg_season=21.0, apg_season=7.0,
            l8_games_played=8, l8_mpg=33.5, consecutive_missed=0, ast_share_l8=0.45,
            fresh_absence_margin_loss=3.2, fresh_absence_total_delta=-1.2,
        ),
        "gtd star": PlayerRollingProfile(
            athlete_id="3", name="GTD Star", team="ORL", pos="C",
            games_played=25, team_games_total=25, mpg_season=35.0, ppg_season=24.0, apg_season=4.0,
            l8_games_played=8, l8_mpg=35.0, consecutive_missed=0, ast_share_l8=0.15,
            fresh_absence_margin_loss=3.6, fresh_absence_total_delta=-0.8,
        ),
    }

    # Case A: 只有老伤 Out => 0 扣分！
    aud_old = audit_team_injuries("ORL", profs, [{"name": "Old Star", "status": "Out", "type_abbr": "O"}])
    assert aud_old.delta_team_margin_pts == 0.0, f"老伤不应重复扣分: {aud_old}"
    assert len(aud_old.old_injuries_priced_in) == 1

    # Case B: 新增核心主控 Out => 必须负向扣分且触发 creator_wipeout！
    aud_fresh = audit_team_injuries("ORL", profs, [{"name": "Fresh Starter", "status": "Out", "type_abbr": "O"}])
    assert aud_fresh.delta_team_margin_pts < -2.0, f"新增主力缺阵未扣分: {aud_fresh}"
    assert aud_fresh.creator_wipeout is True, "主控缺阵>=40%助攻份额未触发 creator_wipeout"

    # Case C: 全勤核心挂 Questionable => 触发 GTD 盲窗方差与风险敞口
    aud_gtd = audit_team_injuries("ORL", profs, [{"name": "GTD Star", "status": "Questionable", "type_abbr": "Q"}])
    assert aud_gtd.gtd_sigma_add_pts > 1.0 and aud_gtd.gtd_exposure_pts >= 3.5

    # 2. 竞彩真实单关白名单硬校验（模拟工作日 RFSF 未开单关，仅 SFC 开单关）
    g1 = MatchMarketContext(
        code="周三315", league="NBA", away_team="热火", home_team="灰熊",
        tip_cst="12-17 09:00", cutoff_cst="12-16 21:36",
        spread_home=3.5, rfsf_away_sp=1.65, rfsf_home_sp=1.75,
        ext_source="MultiBook(5家共识)", ext_fair_spread_home=1.0, ext_spread_move=-1.0,
        ext_n_books=5, ext_book_std=0.20,
        mu_margin_blind=1.2, mu_margin_cal=-0.8, sigma_margin=13.5,
        single_allowed_markets={"SFC"},  # 真实工作日：RFSF 不可买单关！
        data_verified=True,
    )
    res_no_dg = optimize_tickets_over_min_odds([g1], min_odds=1.70)
    assert res_no_dg["verdict"] == "PASS_NO_BET", "未开单关且仅1场达标时不得输出无法打票的 RFSF 单关！"
    assert len(res_no_dg["blocked_single_legs"]) == 1
    assert "未对该场 RFSF 玩法开放单关" in res_no_dg["pass_reason"]

    # 加入第 2 场独立达标腿 + 1 场非 NBA 伪高边际腿，测试双达标 2串1 与 nba_only 物理隔离
    g2 = MatchMarketContext(
        code="周三310", league="NBA", away_team="骑士", home_team="魔术",
        tip_cst="12-17 08:00", cutoff_cst="12-16 21:36",
        spread_home=-2.5, rfsf_away_sp=1.70, rfsf_home_sp=1.70,
        ext_source="MultiBook(5家共识)", ext_fair_spread_home=-5.8, ext_spread_move=-1.5,
        ext_n_books=5, ext_book_std=0.15,
        mu_margin_blind=5.5, mu_margin_cal=5.8, sigma_margin=13.5,
        single_allowed_markets={"SFC"},
        data_verified=True,
    )
    non_nba = MatchMarketContext(
        code="周三302", league="EuroLeague", away_team="客队", home_team="主队",
        tip_cst="12-17 03:00", cutoff_cst="12-16 21:36",
        spread_home=-3.5, rfsf_away_sp=1.75, rfsf_home_sp=1.75,
        ext_source="Bet365", ext_fair_spread_home=-8.0, ext_spread_move=-2.0,
        mu_margin_blind=8.0, mu_margin_cal=8.0, sigma_margin=11.5,
        single_allowed_markets={"SFC"},
        data_verified=True,
    )
    res_parlay = optimize_tickets_over_min_odds([g1, g2, non_nba], min_odds=1.70, nba_only=True)
    assert res_parlay["verdict"] == "BET_QUALIFIED"
    prim = res_parlay["primary_recommendation"]
    assert prim is not None and prim.mode == "PARLAY_2X1"
    assert prim.effective_odds >= 1.70
    assert all(lg.league == "NBA" for lg in prim.legs), "nba_only=True 未能物理隔离小联赛！"

    # 3. 测试隔夜 GTD 盲窗高危拦截 & 临盘逆向急动飞刀拦截
    g_gtd_risk = MatchMarketContext(
        code="周三399", league="NBA", away_team="A队", home_team="B队",
        tip_cst="12-17 08:30", cutoff_cst="12-16 21:36",
        spread_home=-2.5, rfsf_away_sp=1.70, rfsf_home_sp=1.75,
        ext_source="MultiBook", ext_fair_spread_home=-4.6, ext_spread_move=-0.6,
        mu_margin_blind=4.2, mu_margin_cal=4.5, sigma_margin=14.2,
        home_gtd_exposure_pts=3.8,  # 主队超巨挂 GTD（敞口 3.8 分），线差仅 2.1 分 (<3.0) => 必须拦截！
        data_verified=True,
    )
    res_gtd = optimize_tickets_over_min_odds([g_gtd_risk], min_odds=1.70)
    assert res_gtd["verdict"] == "PASS_NO_BET"
    assert any("隔夜GTD盲窗高危禁区" in " ".join(v.veto_reasons) for v in res_gtd["vetoed_legs"])

    g_late_knife = MatchMarketContext(
        code="周三398", league="NBA", away_team="C队", home_team="D队",
        tip_cst="12-17 08:30", cutoff_cst="12-16 21:36",
        spread_home=-2.5, rfsf_away_sp=1.70, rfsf_home_sp=1.75,
        ext_source="MultiBook", ext_fair_spread_home=-4.8, ext_spread_move=+0.2,
        late_spread_steam=+1.5,  # 主队视角从 -6.3 急退至 -4.8（逆向退盘 +1.5 分）=> 接飞刀拦截！
        mu_margin_blind=4.5, mu_margin_cal=4.6, sigma_margin=13.5,
        data_verified=True,
    )
    res_knife = optimize_tickets_over_min_odds([g_late_knife], min_odds=1.70)
    assert res_knife["verdict"] == "PASS_NO_BET"
    assert any("临盘逆向飞刀" in " ".join(v.veto_reasons) for v in res_knife["vetoed_legs"])

    # 4. V3.3 MustBet 应急出单 + 对手 GTD 看涨期权 + 打票机防呆核对条（精确复现 2026-12-16 21:24 实票 297.50 元！）
    g307_thin = MatchMarketContext(
        code="周三307", league="NBA", away_team="奇才", home_team="凯尔特人",
        tip_cst="12-17 08:00", cutoff_cst="12-16 21:36",
        spread_home=-13.5, rfsf_away_sp=1.70, rfsf_home_sp=1.70,
        ext_source="MultiBook(4家共识)", ext_fair_spread_home=-11.83, ext_spread_move=0.0,
        ext_n_books=4, ext_book_std=0.20,
        mu_margin_blind=13.0, mu_margin_cal=12.0, sigma_margin=13.8,
        home_gtd_exposure_pts=3.1,  # 对手绿军怀特+普里查德挂 GTD！
        away_gtd_exposure_pts=0.2,
        single_allowed_markets={"SFC"},
        data_verified=True,
    )
    g315_thin = MatchMarketContext(
        code="周三315", league="NBA", away_team="热火", home_team="灰熊",
        tip_cst="12-17 09:00", cutoff_cst="12-16 21:36",
        spread_home=3.5, rfsf_away_sp=1.65, rfsf_home_sp=1.75,
        ext_source="MultiBook(4家共识)", ext_fair_spread_home=1.8, ext_spread_move=-0.2,
        ext_n_books=4, ext_book_std=0.25,
        mu_margin_blind=1.3, mu_margin_cal=-1.6, sigma_margin=13.6,
        single_allowed_markets={"SFC"},
        data_verified=True,
    )
    res_strict_thin = optimize_tickets_over_min_odds([g307_thin, g315_thin], min_odds=1.70, must_bet=False)
    assert res_strict_thin["verdict"] == "PASS_NO_BET"

    res_mb = optimize_tickets_over_min_odds([g307_thin, g315_thin], min_odds=1.70, must_bet=True)
    assert res_mb["verdict"] == "MUST_BET_SAFE_PICK"
    mb_tkt = res_mb["primary_recommendation"]
    assert mb_tkt is not None and mb_tkt.tier == "C" and mb_tkt.stake_units == 0.25
    assert abs(mb_tkt.effective_odds - 2.975) < 1e-4
    guide = format_ticket_punch_guide(mb_tkt)
    assert "左键 · 让分主负 1.70" in guide and "右键 · 让分主胜 1.75" in guide and "297.50 元" in guide
    assert any("对手核心挂GTD隔夜免费看涨期权" in w for w in mb_tkt.warnings)

    # 5. 云端盯盘异动差分器单元测试（无变化 0 误报，调盘/伤停变化精准告警）
    base_state = {
        "scan_time_cst": "2026-12-17 18:00:00 CST",
        "n_on_sale": 1,
        "strict": {"signature": "PASS", "mode": "PASS", "effective_odds": 0.0, "summary": "空仓", "punch_guide": "", "clv_redline": "", "legs": []},
        "must_bet": {"signature": "PARLAY", "mode": "PARLAY_2X1", "effective_odds": 2.98, "summary": "备选", "punch_guide": guide, "clv_redline": "", "legs": []},
        "matches": {
            "20261217-301": {
                "mk": "20261217-301", "code": "周四301", "league": "NBA", "matchup": "A@B", "cutoff_cst": "21:36",
                "jclq_spread": -4.5, "rfsf_away_sp": 1.70, "rfsf_home_sp": 1.70,
                "jclq_total": 225.5, "dxf_over_sp": 1.70, "dxf_under_sp": 1.70,
                "ext_fair_spread": -4.8, "ext_fair_total": 225.0, "ext_n_books": 5,
                "blind_margin": 5.0, "blind_total": 224.0, "best_unslashed_rfsf_edge": 0.3,
                "injury_summary": "无核心新伤",
            }
        },
    }
    import copy
    same_state = copy.deepcopy(base_state)
    ch0, _ = diff_monitor_states(base_state, same_state)
    assert ch0 == [], f"无变化时不应触发邮件: {ch0}"

    moved_state = copy.deepcopy(base_state)
    moved_state["matches"]["20261217-301"]["ext_fair_spread"] = -6.8
    moved_state["matches"]["20261217-301"]["best_unslashed_rfsf_edge"] = 2.3
    moved_state["matches"]["20261217-301"]["injury_summary"] = "客Δ-2.8(Star Out)"
    ch1, tag1 = diff_monitor_states(base_state, moved_state)
    assert len(ch1) == 3, f"应精准捕获美盘异动+新错价+伤停变更 3 项: {ch1}"
    subj, txt_b, html_b = _build_email_html(moved_state, ch1, tag1)
    assert "297.50 元" in html_b and "竞彩篮球盯盘" in subj

    # 6. V3.4 专项测试：ESPN shortComment 正文伤情覆盖 + 球星战力倒序防截断 + 逐人异动 + 体彩砍水抢盘警报 + 周末动态停售 + 500热备源
    b1, l1 = resolve_effective_injury_status("Out", "O", "Kuzma (groin) is listed as probable for Friday's game.")
    assert b1 == "PROBABLE_RETURN" and l1 == "Probable", f"应识别正文 Probable 覆盖滞后 Out: {b1}/{l1}"
    b2, l2 = resolve_effective_injury_status("Out", "O", "Murray-Boyles (shin) is questionable for Friday's game.")
    assert b2 == "GTD" and l2 == "Questionable"
    b3, _ = resolve_effective_injury_status("Questionable", "Q", "Was questionable earlier, has been ruled out for Friday's game.")
    assert b3 == "HARD_OUT"

    # 模拟勇士 3 人 GTD（库里排在第 3 位输入），验证排序后库里排第 1 且全量进入 core_status_map
    gs_profs = {
        "role a": PlayerRollingProfile("10", "Role A", "GS", "F", 20, 26, 25.0, 7.0, 5.0, 6, 25.0, 0, 0.15, 0.0, 0.0),
        "role b": PlayerRollingProfile("11", "Role B", "GS", "G", 20, 26, 22.0, 9.0, 2.0, 6, 20.0, 0, 0.08, 0.3, -0.2),
        "stephen curry": PlayerRollingProfile("3975", "Stephen Curry", "GS", "G", 14, 26, 27.6, 29.4, 3.8, 4, 15.1, 1, 0.10, 2.55, -0.7),
    }
    gs_aud = audit_team_injuries(
        "GS",
        gs_profs,
        [
            {"name": "Role A", "status": "Day-To-Day", "type_abbr": "DD", "short_comment": "is questionable"},
            {"name": "Role B", "status": "Day-To-Day", "type_abbr": "DD", "short_comment": "is questionable"},
            {"name": "Stephen Curry", "status": "Day-To-Day", "type_abbr": "DD", "short_comment": "Curry is questionable for Friday's game."},
        ],
    )
    assert gs_aud.gtd_core_players[0].startswith("Stephen Curry"), f"巨星库里必须排第一不被截断: {gs_aud.gtd_core_players}"
    assert "Stephen Curry" in gs_aud.format_side_summary("客", max_items=2)
    assert len(gs_aud.core_status_map) == 3

    # 测试体彩砍水即将缩盘抢盘警报 (1.81 -> 1.70, 盘口 -7.5 未动, 外围 -4.6) + 球星逐人伤停升级 + 周末 22:36 停售动态识别
    rush_prev = copy.deepcopy(base_state)
    rush_prev["scan_time_cst"] = "2026-12-19 21:15:00 CST"  # 周六 21:15，距周末 22:36 停售还有 81 分钟（不应提前发周末终审！）
    rush_prev["matches"]["20261217-301"].update({
        "cutoff_cst": "12-19 22:36",
        "jclq_spread": -7.5, "rfsf_away_sp": 1.81, "rfsf_home_sp": 1.60,
        "ext_fair_spread": -4.6, "best_unslashed_rfsf_edge": 2.9,
        "core_injuries": {"客:Stephen Curry": "GTD(若休-2.6分)", "客:Role A": "GTD(若休-0.0分)"},
    })
    rush_curr = copy.deepcopy(rush_prev)
    rush_curr["scan_time_cst"] = "2026-12-19 21:18:00 CST"
    rush_curr["matches"]["20261217-301"]["rfsf_away_sp"] = 1.70  # 体彩先砍水不调盘！
    rush_curr["matches"]["20261217-301"]["core_injuries"]["客:Stephen Curry"] = "PROBABLE"
    ch_rush, tag_rush = diff_monitor_states(rush_prev, rush_curr)
    assert tag_rush == "🔥体彩砍水抢盘警报", f"应触发砍水抢盘警报且周六21:18不误发终审: {tag_rush} / {ch_rush}"
    assert any("体彩砍水即将缩盘" in c for c in ch_rush)
    assert any("Stephen Curry" in c and "PROBABLE" in c for c in ch_rush)

    # 周六 22:15（距 22:36 停售剩 21 分钟）=> 必须精准触发周末黄金窗口终审！
    sat_golden = copy.deepcopy(rush_curr)
    sat_golden["scan_time_cst"] = "2026-12-19 22:15:00 CST"
    ch_sat, tag_sat = diff_monitor_states(rush_curr, sat_golden)
    assert tag_sat == "停售前终审定稿" and any("21 分钟" in c for c in ch_sat), f"周末动态黄金终审异常: {tag_sat} / {ch_sat}"

    # 跨日新盘上架（matches mk 完全不重叠）=> 绝不误报“撤单预警”，应报“新盘上架初扫”
    prev_with_bet = copy.deepcopy(base_state)
    prev_with_bet["strict"]["signature"] = "PARLAY_2X1:OLD"
    next_day_state = copy.deepcopy(base_state)
    next_day_state["matches"] = {"20261218-309": copy.deepcopy(base_state["matches"]["20261217-301"])}
    ch_newday, tag_newday = diff_monitor_states(prev_with_bet, next_day_state)
    assert tag_newday == "新盘上架初扫" and not any("撤单" in c for c in ch_newday)

    # 500.com 备用源离线 HTML 解析单测
    sample_500_html = """
    <table>
      <tr class="bet-tb-tr" data-id="101" data-isend="0" data-matchnum="周五309" data-processdate="2026-12-18"
          data-simpleleague="美职篮" data-awaysxname="勇士" data-homesxname="猛龙"
          data-rangfen="-1.5" data-yszf="223.5" data-buyendtime="2026-12-18 22:00:00"
          data-subactive="dxfdg:0,rfsfdg:1,sfcdg:1,sfdg:0">
        <td class="td-endtime"><span>12-19 08:00</span></td>
        <td>
          <p class="betbtn" data-type="sf" data-value="2" data-sp="1.75"></p>
          <p class="betbtn" data-type="sf" data-value="1" data-sp="1.65"></p>
          <p class="betbtn" data-type="rfsf" data-value="2" data-sp="1.70"></p>
          <p class="betbtn" data-type="rfsf" data-value="1" data-sp="1.70"></p>
          <p class="betbtn" data-type="dxf" data-value="1" data-sp="1.66"></p>
          <p class="betbtn" data-type="dxf" data-value="2" data-sp="1.74"></p>
        </td>
      </tr>
      <tr class="bet-more-wrap hide"><td>
        <p class="sbetbtn" data-type="sfc" data-value="11" data-sp="4.45"></p>
        <p class="sbetbtn" data-type="sfc" data-value="01" data-sp="5.20"></p>
      </td></tr>
    </table>
    """
    _, aliases_cfg = _load_configs()
    r500 = fetch_500_jclq_live(aliases_cfg, html_text=sample_500_html)
    assert len(r500) == 1 and r500[0]["mk"] == "20261218-309" and r500[0]["away_abbr"] == "GS" and r500[0]["home_abbr"] == "TOR"
    assert r500[0]["spread_home"] == -1.5 and r500[0]["total_line"] == 223.5 and "RFSF" in r500[0]["single_allowed_markets"]
    assert r500[0]["sfc_sp_map"]["客胜1-5"] == 4.45 and r500[0]["cutoff_cst"].endswith("21:36")

    # 7. V3.5 专项测试：盘口异动微观原因自动归因（散户买歪封闭彩池 vs 背靠背延迟开盘落位 vs B2B美盘变盘）
    cause_prev = copy.deepcopy(base_state)
    cause_prev["scan_time_cst"] = "2026-12-19 14:00:00 CST"
    cause_prev["matches"]["20261217-301"].update({
        "code": "周六311", "matchup": "湖人@掘金", "cutoff_cst": "12-19 22:36",
        "b2b_tag": "客B2B", "open_jclq_spread": -1.5, "jclq_spread": -1.5,
        "rfsf_away_sp": 1.75, "rfsf_home_sp": 1.65,
        "ext_fair_spread": None, "ext_fair_total": None,
        "core_injuries": {"客:Luka Doncic": "GTD(若休-4.2分)"},
    })
    # Case 7A: 背靠背场次下午美盘首次挂牌开出掘金 -5.5（比竞彩 -1.5 深 4.0 分）
    cause_open = copy.deepcopy(cause_prev)
    cause_open["scan_time_cst"] = "2026-12-19 15:20:00 CST"
    cause_open["matches"]["20261217-301"]["ext_fair_spread"] = -5.5
    cause_open["matches"]["20261217-301"]["ext_fair_total"] = 229.5
    ch_op, _ = diff_monitor_states(cause_prev, cause_open)
    assert any("美盘正式开盘落位" in c and "原因剖析" in c and "4.0 分显著裂口" in c for c in ch_op), f"美盘首开归因异常: {ch_op}"

    # Case 7B: 美盘稳定不动 (-1.0)，国内散户买歪竞彩从 -1.5 翻为 +2.5（复刻周五309勇士@猛龙！）
    pub_prev = copy.deepcopy(cause_open)
    pub_prev["matches"]["20261217-301"].update({"jclq_spread": -1.5, "ext_fair_spread": -1.0})
    pub_curr = copy.deepcopy(pub_prev)
    pub_curr["scan_time_cst"] = "2026-12-19 19:20:00 CST"
    pub_curr["matches"]["20261217-301"]["jclq_spread"] = 2.5
    ch_pub, _ = diff_monitor_states(pub_prev, pub_curr)
    assert any("国内散户人气买歪封闭彩池" in c for c in ch_pub), f"散户买歪盘口归因异常: {ch_pub}"
    _, _, html_v35 = _build_email_html(pub_curr, ch_pub, "盘口与伤停异动")
    assert "盘口走势与原因剖析" in html_v35

    print("V3.5 ALL UPGRADE & CLOUD MONITOR UNIT TESTS (CAUSE_ATTRIBUTION + SHORT_COMMENT + 500_FAILOVER + RUSH_ALERT): PASS!")


if __name__ == "__main__":
    run_v32_tests()
