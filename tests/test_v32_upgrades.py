"""V3.2 升级模块专项单元测试：
1. 球员伤停：老伤去重(0扣分) vs 新增OUT扣分 vs GTD隔夜盲窗波动率放大与高危拦截；
2. 竞彩真实单关白名单校验：未开单关(仅SFC)时严禁输出无法打票的 RFSF/DXF 单关；双达标时正常组 2串1；
3. 停售前临盘加速逆向飞刀拦截（late_spread_steam）；
4. NBA>=4 场时小联赛物理隔离（nba_only=True）。
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from jclq_model.cloud_monitor import _build_email_html, compute_minutes_to_today_cutoff, diff_monitor_states
from jclq_model.live_predict import _load_configs, fetch_500_jclq_live
from jclq_model.market_monitor import (
    enrich_context_with_euro_asia,
    parse_500_ouzhi_html,
    parse_500_rangfen_or_zongfen_html,
    parse_500_shuju_fundamentals_html,
)
from jclq_model.player_injury import (
    PlayerRollingProfile,
    audit_team_injuries,
    resolve_effective_injury_status,
)
from jclq_model.ticket_optimizer import (
    MatchMarketContext,
    build_buy_trigger_watchlist,
    build_disjoint_parlay_portfolio,
    format_ticket_punch_guide,
    optimize_tickets_over_min_odds,
    summarize_top_unique_pick,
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
    assert set(r500[0]["single_allowed_markets"]) == {"RFSF", "SFC"}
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

    # 8. V3.6 专项测试：买点狙击沙盘 + 多庄强共识彩池失衡通道 + 小联赛100%静音 + 0错价调水降噪 + 屏蔽深度负EV应急框
    # 8A. 买点狙击沙盘（1条达标『一缺一』铁腿 + 1条差 0.4 分临门一脚种子 + 1条美盘待开伏击种子）
    g_ready = MatchMarketContext(
        code="周日301", league="NBA", away_team="灰熊", home_team="快船",
        tip_cst="12-21 08:00", cutoff_cst="12-20 22:36",
        spread_home=-2.5, rfsf_away_sp=1.70, rfsf_home_sp=1.70,
        ext_source="MultiBook(6家共识)", ext_fair_spread_home=-5.2, ext_spread_move=-0.8,
        ext_n_books=6, ext_book_std=0.20,
        mu_margin_blind=5.0, mu_margin_cal=5.2, sigma_margin=13.5,
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    g_near = MatchMarketContext(
        code="周日302", league="NBA", away_team="太阳", home_team="湖人",
        tip_cst="12-21 09:00", cutoff_cst="12-20 22:36",
        spread_home=-4.5, rfsf_away_sp=1.72, rfsf_home_sp=1.70,
        ext_source="MultiBook(6家共识)", ext_fair_spread_home=-6.1, ext_spread_move=-0.4,
        ext_n_books=6, ext_book_std=0.25,
        mu_margin_blind=5.8, mu_margin_cal=6.0, sigma_margin=13.5,
        single_allowed_markets={"SFC"}, b2b_tag="客B2B", data_verified=True,
    )
    g_wait = MatchMarketContext(
        code="周日303", league="NBA", away_team="掘金", home_team="开拓者",
        tip_cst="12-21 10:00", cutoff_cst="12-20 22:36",
        spread_home=2.5, rfsf_away_sp=1.70, rfsf_home_sp=1.70,
        ext_source="", ext_fair_spread_home=None, ext_n_books=0,
        mu_margin_blind=-0.8, mu_margin_cal=-0.8, sigma_margin=14.0,
        single_allowed_markets={"SFC"}, b2b_tag="主B2B", data_verified=True,
    )
    res_v36_wl = optimize_tickets_over_min_odds([g_ready, g_near, g_wait], min_odds=1.70, nba_only=True)
    assert res_v36_wl["version"] == "4.0"
    assert res_v36_wl["verdict"] == "PASS_NO_BET"
    wl = res_v36_wl["buy_watchlist"]
    assert len(wl["ready_single_legs"]) == 1 and wl["ready_single_legs"][0]["code"] == "周日301"
    sniper_map = {s["code"]: s for s in wl["sniper_watchlist"]}
    assert "周日302" in sniper_map and sniper_map["周日302"]["status"] == "SNIPER_NEAR"
    assert abs(sniper_map["周日302"]["shortfall_pts"] - 0.4) < 1e-6
    assert "-6.5" in sniper_map["周日302"]["trigger_us"] and "湖人-6.5" in sniper_map["周日302"]["trigger_us"]
    assert "-3.5" in sniper_map["周日302"]["trigger_jclq"] and "湖人-3.5" in sniper_map["周日302"]["trigger_jclq"]
    assert "客B2B" in sniper_map["周日302"]["catalyst_note"]
    assert "周日303" in sniper_map and sniper_map["周日303"]["status"] == "WAIT_US_OPEN"

    # 8B. 多庄强共识彩池失衡通道：6家美盘强一致(std=0.20) + 错价>=3.0分 + 盲测仅微偏(-1.0分) => 允许准入！
    g_pool_ok = MatchMarketContext(
        code="周日304", league="NBA", away_team="热火", home_team="魔术",
        tip_cst="12-21 08:30", cutoff_cst="12-20 22:36",
        spread_home=-1.5, rfsf_away_sp=1.70, rfsf_home_sp=1.70,
        ext_source="MultiBook(6家共识)", ext_fair_spread_home=-4.8, ext_spread_move=-0.3,
        ext_n_books=6, ext_book_std=0.20,
        mu_margin_blind=0.5, mu_margin_cal=4.2, sigma_margin=13.5,  # blind_edge_home = 0.5 + (-1.5) = -1.0 >= -1.5!
        single_allowed_markets={"RFSF"}, data_verified=True,
    )
    res_pool_ok = optimize_tickets_over_min_odds([g_pool_ok], min_odds=1.70)
    assert res_pool_ok["verdict"] == "BET_QUALIFIED", f"6庄强共识彩池失衡(3.3分,盲测仅-1.0)应放行: {res_pool_ok['pass_reason']}"
    assert any("多庄强共识" in w for w in res_pool_ok["primary_recommendation"].warnings)

    # 反例：若只有 2 家庄家或盲测反向 >= 2.0 分，则必须继续拦截！
    g_pool_bad_books = MatchMarketContext(
        code="周日305", league="NBA", away_team="热火", home_team="魔术",
        tip_cst="12-21 08:30", cutoff_cst="12-20 22:36",
        spread_home=-1.5, rfsf_away_sp=1.70, rfsf_home_sp=1.70,
        ext_source="MultiBook(2家)", ext_fair_spread_home=-4.8, ext_spread_move=-0.3,
        ext_n_books=2, ext_book_std=0.20,
        mu_margin_blind=0.5, mu_margin_cal=4.2, sigma_margin=13.5,
        single_allowed_markets={"RFSF"}, data_verified=True,
    )
    assert optimize_tickets_over_min_odds([g_pool_bad_books], min_odds=1.70)["verdict"] == "PASS_NO_BET"

    g_pool_bad_blind = MatchMarketContext(
        code="周日306", league="NBA", away_team="热火", home_team="魔术",
        tip_cst="12-21 08:30", cutoff_cst="12-20 22:36",
        spread_home=-1.5, rfsf_away_sp=1.70, rfsf_home_sp=1.70,
        ext_source="MultiBook(6家)", ext_fair_spread_home=-4.8, ext_spread_move=-0.3,
        ext_n_books=6, ext_book_std=0.20,
        mu_margin_blind=-0.8, mu_margin_cal=3.8, sigma_margin=13.5,  # blind_edge_home = -2.3 < -1.5!
        single_allowed_markets={"RFSF"}, data_verified=True,
    )
    assert optimize_tickets_over_min_odds([g_pool_bad_blind], min_odds=1.70)["verdict"] == "PASS_NO_BET"

    # 8C. 云盯盘降噪测试：NBA>=4场时，德篮/西篮小联赛调盘调水 0 邮件 + 0错价NBA常规 0.05 水位抖动 0 邮件 + 新『一缺一』精准提醒
    def _mk_nba(mk: str, code: str) -> dict:
        return {
            "mk": mk, "code": code, "league": "NBA", "matchup": "A@B", "cutoff_cst": "12-20 22:36",
            "jclq_spread": -4.5, "rfsf_away_sp": 1.70, "rfsf_home_sp": 1.70,
            "jclq_total": 225.5, "dxf_over_sp": 1.70, "dxf_under_sp": 1.70,
            "ext_fair_spread": -4.5, "ext_fair_total": 225.5, "ext_n_books": 6,
            "blind_margin": 4.5, "blind_total": 225.0,
            "best_unslashed_rfsf_edge": 0.0, "best_unslashed_dxf_edge": 0.0,
            "injury_summary": "无核心新伤", "core_injuries": {},
        }

    noisy_prev = {
        "scan_time_cst": "2026-12-20 18:00:00 CST",
        "n_on_sale": 5,
        "nba_only": True,
        "buy_watchlist": {"ready_single_legs": [], "sniper_watchlist": []},
        "strict": {"signature": "PASS", "mode": "PASS", "effective_odds": 0.0, "ev": 0.0, "summary": "空仓", "punch_guide": "", "clv_redline": "", "legs": []},
        "must_bet": {"signature": "PARLAY", "mode": "PARLAY_2X1", "effective_odds": 3.04, "ev": -0.157, "summary": "负EV凑单", "punch_guide": "BAD_PUNCH", "clv_redline": "", "legs": []},
        "matches": {
            "20261220-301": _mk_nba("20261220-301", "周日301"),
            "20261220-302": _mk_nba("20261220-302", "周日302"),
            "20261220-303": _mk_nba("20261220-303", "周日303"),
            "20261220-304": _mk_nba("20261220-304", "周日304"),
            "20261220-201": {
                "mk": "20261220-201", "code": "周日201", "league": "BBL", "matchup": "德甲客@德甲主", "cutoff_cst": "12-20 22:36",
                "jclq_spread": -3.5, "rfsf_away_sp": 1.70, "rfsf_home_sp": 1.70,
                "jclq_total": 165.5, "dxf_over_sp": 1.70, "dxf_under_sp": 1.70,
                "ext_fair_spread": None, "ext_fair_total": None, "ext_n_books": 0,
                "blind_margin": None, "blind_total": None,
                "best_unslashed_rfsf_edge": 0.0, "best_unslashed_dxf_edge": 0.0,
                "injury_summary": "-", "core_injuries": {},
            },
        },
    }
    noisy_curr = copy.deepcopy(noisy_prev)
    noisy_curr["scan_time_cst"] = "2026-12-20 18:03:00 CST"
    # 小联赛暴动 + 0错价NBA常规 0.05 调水 + 平盘总分 1.0 分微抖 => 必须 0 邮件静音！
    noisy_curr["matches"]["20261220-201"]["jclq_total"] = 169.5
    noisy_curr["matches"]["20261220-201"]["rfsf_away_sp"] = 1.60
    noisy_curr["matches"]["20261220-301"]["rfsf_away_sp"] = 1.65
    noisy_curr["matches"]["20261220-301"]["rfsf_home_sp"] = 1.75
    noisy_curr["matches"]["20261220-302"]["jclq_total"] = 226.5
    ch_quiet, tag_quiet = diff_monitor_states(noisy_prev, noisy_curr)
    assert ch_quiet == [] and tag_quiet == "", f"小联赛波动与0错价调水不应触发垃圾邮件: {tag_quiet} / {ch_quiet}"

    # 8D. 新『一缺一』就位 + 邮件渲染：屏蔽 -15.7% 负 EV MustBet 框并显示 🎯 今日明确可能买点狙击沙盘
    radar_curr = copy.deepcopy(noisy_prev)
    radar_curr["scan_time_cst"] = "2026-12-20 18:10:00 CST"
    radar_curr["buy_watchlist"] = wl
    ch_radar, tag_radar = diff_monitor_states(noisy_prev, radar_curr)
    assert tag_radar == "🎯准买点狙击预警", f"应触发准买点狙击预警: {tag_radar} / {ch_radar}"
    assert any("一缺一铁腿就位" in c for c in ch_radar) and any("临门一脚准买点预警" in c for c in ch_radar)
    subj_r, txt_r, html_r = _build_email_html(radar_curr, ch_radar, tag_radar)
    assert "已就位1腿(一缺一)" in subj_r and "应急备选" not in subj_r
    assert "今日明确可能买点狙击沙盘" in html_r and "BAD_PUNCH" not in html_r and "已自动屏蔽负 EV 应急买单框" in html_r
    assert "已100%达标就位单腿" in txt_r and "湖人-6.5" in txt_r

    # 8E. 纯买点静默模式 (buy_only=True)：无买点(含伤停/调盘/跨日首扫/临门一脚/停售前PASS) 100% 静默，有买点/切换/撤单立刻发信！
    # (1) 跨日首扫无买点 => 静默
    ch_bo_new, tag_bo_new = diff_monitor_states(prev_with_bet, next_day_state, buy_only=True)
    assert ch_bo_new == [] and tag_bo_new == "", f"buy_only 跨日无买点应静默: {tag_bo_new} / {ch_bo_new}"
    # (2) 跨日首扫直接带买点 => 立即发信
    next_day_bet = copy.deepcopy(next_day_state)
    next_day_bet["strict"]["signature"] = "PARLAY_2X1:BUY"
    next_day_bet["strict"]["summary"] = "新盘即达标2串1"
    ch_bo_new_bet, tag_bo_new_bet = diff_monitor_states(prev_with_bet, next_day_bet, buy_only=True)
    assert tag_bo_new_bet == "🎯正式买点触发" and len(ch_bo_new_bet) == 1
    # (3) 美盘异动+伤停+仅准买点(无一缺一、无正式买点) => 100% 静默；而一旦出现新『一缺一』100%达标铁腿 => 立即发信抢盘预警！
    only_near_curr = copy.deepcopy(noisy_prev)
    only_near_curr["buy_watchlist"] = {"ready_single_legs": [], "sniper_watchlist": wl["sniper_watchlist"], "rush_pair_suggestions": []}
    ch_bo_near, tag_bo_near = diff_monitor_states(noisy_prev, only_near_curr, buy_only=True)
    assert ch_bo_near == [] and tag_bo_near == "", f"buy_only 仅准买点无一缺一时应静默: {tag_bo_near} / {ch_bo_near}"

    ch_bo_radar, tag_bo_radar = diff_monitor_states(noisy_prev, radar_curr, buy_only=True)
    assert tag_bo_radar == "🟢一缺一抢盘预警" and any("一缺一铁腿就位" in c for c in ch_bo_radar), f"buy_only 新出现一缺一达标铁腿必须发信: {tag_bo_radar} / {ch_bo_radar}"
    _, txt_rush, html_rush = _build_email_html(radar_curr, ch_bo_radar, tag_bo_radar)
    assert "防体彩补洞" in html_rush and "50元(25倍)" in html_rush and "防补洞先手抢盘最优配对" in txt_rush

    ch_bo_inj, tag_bo_inj = diff_monitor_states(base_state, moved_state, buy_only=True)
    assert ch_bo_inj == [] and tag_bo_inj == "", f"buy_only 仅盘口/伤停变动无买点时应静默: {tag_bo_inj} / {ch_bo_inj}"
    # (4) V4.0 停售前黄金窗口若仍 PASS => 默认发送每日仅 1 封『停售前定心丸终审』汇报，且同日第 2 次扫描不再重发！
    sat_pass = copy.deepcopy(sat_golden)
    sat_pass["strict"]["signature"] = "PASS"
    ch_bo_cut_pass, tag_bo_cut_pass = diff_monitor_states(rush_curr, sat_pass, buy_only=True)
    assert tag_bo_cut_pass == "停售前定心丸终审" and len(ch_bo_cut_pass) == 1, f"应发1封停售前定心丸终审: {tag_bo_cut_pass} / {ch_bo_cut_pass}"
    sat_pass_again = copy.deepcopy(sat_pass)
    sat_pass_again["scan_time_cst"] = "2026-12-19 22:18:00 CST"
    ch_bo_cut_again, _ = diff_monitor_states(sat_pass, sat_pass_again, buy_only=True)
    assert ch_bo_cut_again == [], "定心丸终审同日只准发1封，不得重复刷屏！"
    # 若显式关闭定心丸开关则保持静默
    sat_pass_off = copy.deepcopy(sat_golden)
    sat_pass_off["strict"]["signature"] = "PASS"
    assert diff_monitor_states(rush_curr, sat_pass_off, buy_only=True, final_heartbeat_on_pass=False)[0] == []
    # (5) 正式买点成型 => 立即发信！
    bet_on = copy.deepcopy(noisy_prev)
    bet_on["strict"]["signature"] = "PARLAY_2X1:323+315"
    bet_on["strict"]["mode"] = "PARLAY_2X1"
    bet_on["strict"]["effective_odds"] = 2.89
    bet_on["strict"]["summary"] = "步行者-2.5 x 猛龙+8.5"
    ch_bo_buy, tag_bo_buy = diff_monitor_states(noisy_prev, bet_on, buy_only=True)
    assert tag_bo_buy == "🎯正式买点触发" and any("重磅买点成型" in c for c in ch_bo_buy)
    # (6) 停售前黄金窗口买点仍有效 => 补发 1 封买点终审确认
    bet_on_cut = copy.deepcopy(bet_on)
    bet_on_cut["scan_time_cst"] = "2026-12-20 22:15:00 CST"
    ch_bo_cut_bet, tag_bo_cut_bet = diff_monitor_states(bet_on, bet_on_cut, buy_only=True)
    assert tag_bo_cut_bet == "停售前买点终审" and len(ch_bo_cut_bet) == 1
    # (7) 已发出买点后盘口恶化退回 PASS => 紧急撤单预警必须发信！
    bet_off = copy.deepcopy(bet_on)
    bet_off["strict"]["signature"] = "PASS"
    ch_bo_wd, tag_bo_wd = diff_monitor_states(bet_on, bet_off, buy_only=True)
    assert tag_bo_wd == "🚨紧急撤单预警" and any("紧急撤单" in c for c in ch_bo_wd)

    # 9. V4.0 全维升级专项测试：欧亚8庄解析 + 跨赛背靠背暗雷剔除 + B预案(一缺一×低赔独赢稳胆) + 当晚主档停售锚定 + 过度防御校准
    # 9A. 当晚 21:36 停售锚定不被次日 11:05 跨夜场覆盖
    cst_tz = timezone(timedelta(hours=8))
    ref_2110 = datetime(2026, 12, 22, 21, 10, tzinfo=cst_tz)
    m_cut_test = {
        "301": {"league": "NBL", "cutoff_cst": "12-22 14:05"},
        "307": {"league": "NBA", "cutoff_cst": "12-22 21:36"},
        "308": {"league": "NBA", "cutoff_cst": "12-23 11:05"},
    }
    mins_2110 = compute_minutes_to_today_cutoff(m_cut_test, ref_2110)
    assert mins_2110 == 26.0, f"21:10 距当晚 21:36 停售应精确为 26.0 分钟，实际={mins_2110}"

    # 9B. 500.com 欧亚亚盘/总分/欧指/战绩跨赛背靠背离线解析
    sample_rf_html = """
    <table>
      <tr><td>B*****</td><td>0.83</td><td>5.50</td><td>0.91</td><td>2026-12-21 23:09:02</td><td>0.87</td><td>4.00</td><td>0.87</td><td>2026-12-21 17:00:58</td></tr>
      <tr><td>伟*</td><td>0.80</td><td>5.50</td><td>0.90</td><td>2026-12-22 07:01:38</td><td>0.85</td><td>2.50</td><td>0.77</td><td>2026-12-21 11:19:56</td></tr>
    </table>
    """
    rf_parsed = parse_500_rangfen_or_zongfen_html(sample_rf_html, is_total=False)
    assert rf_parsed["n_books"] == 2 and rf_parsed["fair_now"] > 5.5 and rf_parsed["move"] > 1.5

    sample_oz_html = """
    <table>
      <tr><td>1</td><td>官*</td><td>1.26</td><td>2.60</td><td>67.36%</td><td>32.64%</td></tr>
      <tr><td>2</td><td>易**</td><td>1.37</td><td>2.90</td><td>67.92%</td><td>32.08%</td></tr>
      <tr><td>3</td><td>B*****</td><td>1.36</td><td>3.00</td><td>68.80%</td><td>31.20%</td></tr>
    </table>
    """
    wp_h = parse_500_ouzhi_html(sample_oz_html)
    assert wp_h is not None and 0.28 <= wp_h <= 0.33  # 主队受让弱旅胜率约 31%，客队约 69%

    sample_shuju_b2b = """
    <table><tr><th>赛事</th><th>时间</th><th>客队</th><th>比分</th><th>主队</th><th>胜负</th></tr>
      <tr><td>西篮甲</td><td>2026-12-21</td><td>巴塞罗那</td><td>91-92</td><td>毕尔巴鄂</td><td>负</td></tr>
      <tr><td>欧篮联</td><td>2026-12-19</td><td>维图斯</td><td>106-97</td><td>巴塞罗那</td><td>负</td></tr>
      <tr><td>欧篮联</td><td>2026-12-17</td><td>巴塞罗那</td><td>72-78</td><td>巴斯克尼亚</td><td>负</td></tr>
      <tr><td>西篮甲</td><td>2026-12-14</td><td>巴塞罗那</td><td>112-82</td><td>布尔戈斯</td><td>胜</td></tr>
    </table>
    <table><tr><th>赛事</th><th>时间</th><th>客队</th><th>比分</th><th>主队</th><th>胜负</th></tr>
      <tr><td>法篮甲</td><td>2026-12-20</td><td>南泰尔</td><td>74-80</td><td>阿斯维尔</td><td>胜</td></tr>
      <tr><td>欧篮联</td><td>2026-12-18</td><td>迪拜</td><td>101-85</td><td>阿斯维尔</td><td>负</td></tr>
      <tr><td>欧篮联</td><td>2026-12-16</td><td>阿斯维尔</td><td>83-96</td><td>维图斯</td><td>负</td></tr>
      <tr><td>法篮甲</td><td>2026-12-14</td><td>巴黎</td><td>108-89</td><td>阿斯维尔</td><td>负</td></tr>
    </table>
    """
    fnd_b2b = parse_500_shuju_fundamentals_html(sample_shuju_b2b, tip_cst_str="12-23 03:00", league="EuroLeague", league_cn="欧篮联")
    assert fnd_b2b is not None and fnd_b2b["away"]["is_b2b"] is True and fnd_b2b["away"]["is_cross_b2b"] is True
    assert fnd_b2b["away"]["streak"] == -3 and "客跨赛B2B" in fnd_b2b["b2b_tag"]

    # 9C. B预案（一缺一×硬基本面独赢稳胆）：自动拒绝跨赛B2B连败巴萨，精准选中休4天5连胜打6连败的费内巴切客胜 1.26！
    nba_one_leg = MatchMarketContext(
        code="周二307", league="NBA", away_team="活塞", home_team="雷霆",
        tip_cst="12-23 09:00", cutoff_cst="12-22 21:36",
        spread_home=-3.5, rfsf_away_sp=1.70, rfsf_home_sp=1.70,
        ext_source="MultiBook(6家共识)", ext_fair_spread_home=-1.2, ext_spread_move=+0.5,
        ext_n_books=6, ext_book_std=0.20,
        mu_margin_blind=1.8, mu_margin_cal=1.3, sigma_margin=13.5,
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    euro_trap_barca = MatchMarketContext(
        code="周二304", league="EuroLeague", away_team="巴萨", home_team="阿斯维尔",
        tip_cst="12-23 03:00", cutoff_cst="12-22 21:36",
        sf_away_sp=1.40, sf_home_sp=2.15, spread_home=3.5, rfsf_away_sp=1.65, rfsf_home_sp=1.75,
        ext_source="EuroAsia(8庄共识)", ext_fair_spread_home=4.2, ext_spread_move=+1.0, ext_home_win_prob=0.41,
        mu_margin_blind=2.5, mu_margin_cal=-3.5, sigma_margin=11.8,
        b2b_tag="客跨赛B2B", away_b2b=True, away_recent_streak=-3, away_l10_win_rate=0.20, home_recent_streak=1,
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    euro_safe_fener = MatchMarketContext(
        code="周二302", league="EuroLeague", away_team="费内巴切", home_team="贝西克塔斯",
        tip_cst="12-23 01:00", cutoff_cst="12-22 21:36",
        sf_away_sp=1.26, sf_home_sp=2.60, spread_home=5.5, rfsf_away_sp=1.65, rfsf_home_sp=1.75,
        ext_source="EuroAsia(8庄共识)", ext_fair_spread_home=5.7, ext_spread_move=+2.0, ext_home_win_prob=0.31,
        mu_margin_blind=-8.2, mu_margin_cal=-6.1, sigma_margin=11.5,
        away_b2b=False, away_recent_streak=5, away_l10_win_rate=0.70, home_recent_streak=-6, home_l10_win_rate=0.30,
        fund_summary="近10场7-3(5连胜,休4天) @ 近10场3-7(6连败)",
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    res_b_plan = optimize_tickets_over_min_odds([nba_one_leg, euro_trap_barca, euro_safe_fener], min_odds=1.70)
    assert res_b_plan["verdict"] == "PASS_NO_BET"  # 严格 A 预案保持纪律不强凑
    wl_b = res_b_plan["buy_watchlist"]
    assert all(a["code"] != "周二304" for a in wl_b["safe_ml_anchors"]), "跨赛B2B连败豪门巴萨必须被剔除出稳胆池！"
    assert len(wl_b["plan_b_anchor_pairs"]) == 1
    pb0 = wl_b["plan_b_anchor_pairs"][0]
    assert pb0["leg1_code"] == "周二307" and pb0["leg2_code"] == "周二302"
    assert abs(pb0["combined_odds"] - 2.142) < 1e-4 and pb0["payout_100"] == 214.20

    # 9D. 过度防御清理验证：盲测微偏 -0.2 分不再一刀切误杀 +2.2 分 6 庄真错价
    g_neutral_blind = MatchMarketContext(
        code="周二391", league="NBA", away_team="活塞", home_team="雷霆",
        tip_cst="12-23 09:00", cutoff_cst="12-22 21:36",
        spread_home=-3.5, rfsf_away_sp=1.70, rfsf_home_sp=1.70,
        ext_source="MultiBook(6家共识)", ext_fair_spread_home=-1.2, ext_spread_move=+0.4,
        ext_n_books=6, ext_book_std=0.20,
        mu_margin_blind=3.7, mu_margin_cal=1.5, sigma_margin=13.5,  # 客+3.5 盲测微偏 -0.2 分 (>=-0.45)
        single_allowed_markets={"RFSF"}, data_verified=True,
    )
    assert optimize_tickets_over_min_odds([g_neutral_blind], min_odds=1.70)["verdict"] == "BET_QUALIFIED"

    # 9E. V4.2 双补丁验证：① 背靠背核心残阵(新伤>=1.8分)买小分一票否决；② 纯净小分达标单硬性封顶 C级(0.25U / 50元)
    tor_mem_b2b_depleted = MatchMarketContext(
        code="周三313", league="NBA", away_team="猛龙", home_team="灰熊",
        tip_cst="12-24 09:00", cutoff_cst="12-23 21:36",
        spread_home=-6.5, rfsf_away_sp=1.75, rfsf_home_sp=1.65,
        total_line=220.5, dxf_over_sp=1.66, dxf_under_sp=1.74,
        ext_source="MultiBook(6家共识)", ext_fair_spread_home=-6.9, ext_fair_total=216.6, ext_total_move=-0.8,
        mu_margin_blind=3.6, mu_margin_cal=6.5, mu_total_blind=218.2, mu_total_cal=217.0,
        away_b2b=True, b2b_tag="客B2B", away_fresh_injury_loss_pts=2.2,
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    sa_bkn_clean_under = MatchMarketContext(
        code="周三312", league="NBA", away_team="马刺", home_team="篮网",
        tip_cst="12-24 08:30", cutoff_cst="12-23 21:36",
        sf_away_sp=1.05, sf_home_sp=4.40, spread_home=10.5, rfsf_away_sp=1.65, rfsf_home_sp=1.75,
        total_line=219.5, dxf_over_sp=1.70, dxf_under_sp=1.70,
        ext_source="MultiBook(6家共识)", ext_fair_spread_home=11.3, ext_fair_total=215.8, ext_total_move=-2.8,
        mu_margin_blind=-10.7, mu_margin_cal=-11.2, mu_total_blind=215.0, mu_total_cal=215.7,
        away_b2b=False, home_b2b=False,
        single_allowed_markets={"DXF", "SFC"}, data_verified=True,
    )
    bos_clean_anchor = MatchMarketContext(
        code="周三308", league="NBA", away_team="开拓者", home_team="凯尔特人",
        tip_cst="12-24 08:30", cutoff_cst="12-23 21:36",
        sf_away_sp=3.95, sf_home_sp=1.08, spread_home=-9.5, rfsf_away_sp=1.75, rfsf_home_sp=1.65,
        ext_source="MultiBook(6家共识)", ext_fair_spread_home=-9.9, ext_home_win_prob=0.80,
        mu_margin_blind=10.0, mu_margin_cal=9.9,
        away_b2b=False, home_b2b=False, single_allowed_markets={"SFC"}, data_verified=True,
    )
    res_v42 = optimize_tickets_over_min_odds([tor_mem_b2b_depleted, sa_bkn_clean_under, bos_clean_anchor], min_odds=1.70)
    vetoed_313 = [lg for lg in res_v42["vetoed_legs"] if lg.code == "周三313" and lg.pick_code == "DXF_UNDER"]
    assert len(vetoed_313) == 1 and "背靠背核心残阵买小禁区" in " ".join(vetoed_313[0].veto_reasons)
    assert res_v42["verdict"] == "BET_QUALIFIED"
    prim_v42 = res_v42["primary_recommendation"]
    assert prim_v42 is not None and prim_v42.tier == "C" and prim_v42.stake_units == 0.25, f"小分单必须封顶C级0.25U: {prim_v42}"

    # 验证小分一缺一 B 预案同样硬性封顶 C 级 0.25U
    sa_bkn_no_single = copy.deepcopy(sa_bkn_clean_under)
    sa_bkn_no_single.single_allowed_markets = {"SFC"}
    res_v42_b = optimize_tickets_over_min_odds([tor_mem_b2b_depleted, sa_bkn_no_single, bos_clean_anchor], min_odds=1.70)
    pb_v42 = res_v42_b["buy_watchlist"]["plan_b_anchor_pairs"][0]
    assert pb_v42["leg1_code"] == "周三312" and pb_v42["recommended_tier"] == "C" and pb_v42["recommended_stake_units"] == 0.25
    assert "50元" in pb_v42["stake_cap_note"]

    # 9F. V4.3 四大漏洞修复验证：
    # ① 强队(让分方)B2B轮休2.0分得分手不误杀真小分；受让弱队B2B挂下午GTD(3.2分*0.6=1.92>=1.8)照样拦截！
    fav_b2b_scorer_rest = MatchMarketContext(
        code="测试431", league="NBA", away_team="马刺", home_team="篮网",
        tip_cst="12-25 08:30", cutoff_cst="12-24 21:36",
        spread_home=5.5, rfsf_away_sp=1.70, rfsf_home_sp=1.70,  # 客队马刺是让分强队(-5.5)
        total_line=218.5, dxf_over_sp=1.70, dxf_under_sp=1.70,
        ext_source="MultiBook(6家共识)", ext_fair_spread_home=5.5, ext_fair_total=214.8, ext_total_move=-2.5,
        mu_margin_blind=-6.0, mu_margin_cal=-5.6, mu_total_blind=214.5, mu_total_cal=215.0,
        away_b2b=True, b2b_tag="客B2B", away_fresh_injury_loss_pts=2.0,  # 强队轮休2.0分得分手(<3.2)不应误杀！
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    dog_b2b_gtd_blind = copy.deepcopy(tor_mem_b2b_depleted)
    dog_b2b_gtd_blind.code = "测试432"
    dog_b2b_gtd_blind.away_fresh_injury_loss_pts = 0.5
    dog_b2b_gtd_blind.away_gtd_exposure_pts = 2.5  # 0.5 + 0.6*2.5 = 2.0 >= 1.8，下午GTD盲窗同样拦截！
    res_fav_vs_dog = optimize_tickets_over_min_odds([fav_b2b_scorer_rest, dog_b2b_gtd_blind, bos_clean_anchor], min_odds=1.70)
    assert any(lg.code == "测试431" and lg.pick_code == "DXF_UNDER" for lg in res_fav_vs_dog["qualified_legs"]), "强队B2B轮休真小分不应被误杀！"
    assert any(lg.code == "测试432" and lg.pick_code == "DXF_UNDER" for lg in res_fav_vs_dog["vetoed_legs"]), "受让弱队下午GTD盲窗买小必须被拦截！"

    # ② 236.5+ 超高跑轰刷分盘买小分门槛+1.0分（公牛@热火 239.5 仅优2.6分 < 3.5分被拒） & 严禁组“小分×小分”双小分串关！
    high_pace_chi_mia = MatchMarketContext(
        code="周三310", league="NBA", away_team="公牛", home_team="热火",
        tip_cst="12-24 08:30", cutoff_cst="12-23 21:36",
        spread_home=-9.5, rfsf_away_sp=1.75, rfsf_home_sp=1.65,
        total_line=239.5, dxf_over_sp=1.70, dxf_under_sp=1.70,
        ext_source="MultiBook(6家共识)", ext_fair_spread_home=-8.8, ext_fair_total=236.9, ext_total_move=-1.0,
        mu_margin_blind=9.8, mu_margin_cal=9.0, mu_total_blind=237.1, mu_total_cal=236.9,
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    res_no_high_pace = optimize_tickets_over_min_odds([high_pace_chi_mia], min_odds=1.70)
    assert not any(lg.code == "周三310" and lg.pick_code == "DXF_UNDER" for lg in res_no_high_pace["qualified_legs"]), "239.5跑轰盘仅+2.6分差不得准入！"

    second_clean_under = copy.deepcopy(sa_bkn_no_single)
    second_clean_under.code = "测试433"
    second_clean_under.dxf_under_sp = 1.78
    sa_bkn_high_sp = copy.deepcopy(sa_bkn_no_single)
    sa_bkn_high_sp.dxf_under_sp = 1.78
    res_no_dual_under = optimize_tickets_over_min_odds([sa_bkn_high_sp, second_clean_under, bos_clean_anchor], min_odds=1.70)
    assert len(res_no_dual_under["best_parlays"]) == 0, "严禁组小分×小分双小分二串一！"
    assert len(res_no_dual_under["buy_watchlist"]["plan_b_anchor_pairs"]) >= 1, "双小分不互串但应自动走B预案配绿军独赢稳胆！"

    # ③ 圣诞真单关(single_allowed=True)被砍水至 1.65 (<1.70) 但手握 +2.7 分大优势 => 自动转入 B预案配湖人独赢稳胆！
    xmas_gsw_slashed_single = MatchMarketContext(
        code="周五305", league="NBA", away_team="掘金", home_team="勇士",
        tip_cst="12-26 11:30", cutoff_cst="12-26 11:05",
        sf_away_sp=1.81, sf_home_sp=1.60, spread_home=1.5, rfsf_away_sp=1.75, rfsf_home_sp=1.65,
        ext_source="MultiBook(6家共识)", ext_fair_spread_home=-1.2, ext_spread_move=-2.5,
        mu_margin_blind=1.8, mu_margin_cal=1.3,
        single_allowed_markets={"SF", "RFSF", "DXF", "SFC"}, data_verified=True,
    )
    xmas_lal_anchor = MatchMarketContext(
        code="周五303", league="NBA", away_team="76人", home_team="湖人",
        tip_cst="12-26 06:00", cutoff_cst="12-25 21:36",
        sf_away_sp=3.15, sf_home_sp=1.16, spread_home=-7.5, rfsf_away_sp=1.70, rfsf_home_sp=1.70,
        ext_source="MultiBook(6家共识)", ext_fair_spread_home=-7.4, ext_spread_move=-5.0, ext_home_win_prob=0.73,
        mu_margin_blind=11.9, mu_margin_cal=7.6,
        away_b2b=False, home_b2b=False, single_allowed_markets={"SFC"}, data_verified=True,
    )
    res_xmas = optimize_tickets_over_min_odds([xmas_gsw_slashed_single, xmas_lal_anchor], min_odds=1.70)
    assert res_xmas["verdict"] == "PASS_NO_BET"  # 1.65 单买不到 1.70x
    pb_xmas = res_xmas["buy_watchlist"]["plan_b_anchor_pairs"]
    assert len(pb_xmas) >= 1 and pb_xmas[0]["leg1_code"] == "周五305" and pb_xmas[0]["leg2_code"] == "周五303"
    assert pb_xmas[0]["combined_odds"] >= 1.90 and pb_xmas[0]["recommended_tier"] == "B"

    # 9G. V4.4 三大核心补强验证（超巨体系坍塌+同位连伤+复出限时令 / 聪明钱背离防诱盘 / 国内孤立推盘防虚小）：
    # ① 持球大核(东契奇级)缺阵放大 + 同位后卫连伤真空惩罚 + 带伤复出限时令扣分
    v44_profs = {
        "luka engine": PlayerRollingProfile(
            "77", "Luka Engine", "LAL", "PG", 24, 28, 35.0, 30.5, 8.8, 4, 21.0, 0, 0.36, 4.4, -2.1
        ),
        "guard b": PlayerRollingProfile(
            "78", "Guard B", "LAL", "SG", 25, 28, 22.0, 11.0, 2.5, 7, 21.0, 0, 0.08, 1.0, -0.4
        ),
        "star limited": PlayerRollingProfile(
            "23", "Star Limited", "LAL", "SF", 22, 28, 33.0, 24.0, 6.5, 6, 32.0, 0, 0.25, 3.2, -1.2
        ),
    }
    aud_v44 = audit_team_injuries(
        "LAL",
        v44_profs,
        [
            {"name": "Luka Engine", "status": "Out", "type_abbr": "O", "short_comment": "ruled out for Christmas Day"},
            {"name": "Guard B", "status": "Out", "type_abbr": "O", "short_comment": "ruled out"},
            {
                "name": "Star Limited",
                "status": "Probable",
                "type_abbr": "P",
                "short_comment": "probable to play on a strict 22 minutes restriction",
            },
        ],
    )
    # 东契奇大核放大(4.4*1.25*0.88=4.84 > 旧版4.5上限) + 后卫2人连伤真空惩罚 + 限时令扣分 => 总净损突破 -5.2 分！
    assert aud_v44.delta_team_margin_pts <= -5.2, f"超巨缺阵+同位连伤+限时令折损不足: {aud_v44}"
    assert any("同位后卫连伤真空" in s for s in aud_v44.fresh_outs), f"未触发同位后卫连伤真空: {aud_v44.fresh_outs}"
    assert any("限时令" in s for s in aud_v44.fresh_outs), f"未触发常规主力限时出战扣分: {aud_v44.fresh_outs}"

    # ② 散户扎堆(75%注单)但大户真金白银逆流(仅45%资金，差-30% <= -15%) => 让分门槛自动从 2.0 抬升至 2.5 拦截诱盘！
    public_trap_sp = MatchMarketContext(
        code="测试441", league="NBA", away_team="客队", home_team="热门主队",
        tip_cst="12-26 08:00", cutoff_cst="12-25 21:36",
        spread_home=-3.5, rfsf_away_sp=1.70, rfsf_home_sp=1.70,
        ext_source="MultiBook(6家共识)", ext_fair_spread_home=-5.7, ext_spread_move=-0.8,  # 2.2分差(>2.0但<2.5)
        mu_margin_blind=5.8, mu_margin_cal=5.7,
        ext_num_bets=12000, sp_home_ticket_pct=75.0, sp_home_money_pct=45.0,  # 散户75%但资金仅45%(-30%)！
        single_allowed_markets={"RFSF", "SFC"}, data_verified=True,
    )
    res_trap = optimize_tickets_over_min_odds([public_trap_sp], min_odds=1.70)
    assert res_trap["verdict"] == "PASS_NO_BET", "散户扎堆+聪明钱强烈逆流时 2.2 分擦边让分必须抬高门槛防诱盘！"

    # 反之若聪明钱强烈顺向超配(注单38%/资金66%，+28%) + 美盘先行变盘真滞后 => 2.2 分差稳稳准入直出真单关！
    sharp_backed_sp = copy.deepcopy(public_trap_sp)
    sharp_backed_sp.code = "测试442"
    sharp_backed_sp.sp_home_ticket_pct = 38.0
    sharp_backed_sp.sp_home_money_pct = 66.0
    sharp_backed_sp.late_spread_steam = -1.2
    sharp_backed_sp.late_jclq_spread_move = 0.0
    res_sharp_ok = optimize_tickets_over_min_odds([sharp_backed_sp], min_odds=1.70)
    assert res_sharp_ok["verdict"] == "BET_QUALIFIED" and res_sharp_ok["primary_recommendation"].mode == "SINGLE"

    # ③ 国内散户孤立买歪总分(美盘0移动，体彩自己涨+1.5分，仅+2.6分擦边且无聪明钱背书) => 门槛抬至 3.0 分自动过滤中午那种擦边虚小！
    passive_drift_under = MatchMarketContext(
        code="测试443", league="NBA", away_team="热火", home_team="凯尔特人",
        tip_cst="12-26 03:30", cutoff_cst="12-25 21:36",
        spread_home=-6.5, rfsf_away_sp=1.70, rfsf_home_sp=1.70,
        total_line=229.5, dxf_over_sp=1.66, dxf_under_sp=1.74,
        ext_source="MultiBook(6家共识)", ext_fair_spread_home=-6.5,
        ext_fair_total=226.92, ext_total_move=-0.1, late_total_steam=0.0, late_jclq_total_move=1.5,  # 美盘未动，体彩孤立升盘
        mu_margin_blind=6.5, mu_margin_cal=6.5, mu_total_blind=226.4, mu_total_cal=226.8,
        ext_num_bets=14000, tot_over_ticket_pct=60.0, tot_over_money_pct=58.0,  # 小分无聪明钱超配(仅+2%)
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    res_drift = optimize_tickets_over_min_odds([passive_drift_under], min_odds=1.70)
    assert len(res_drift["qualified_legs"]) == 0, "美盘未动、体彩孤立微涨2.58分且无聪明钱背书的擦边虚小应被+0.5分垫过滤！"

    # ④ V4.4.1 反误判回归测试：
    # (a) 头号超巨控卫(如SGA级 35mpg/32ppg)健康在场时，两名替补后卫缺阵绝不误叠加“同位连伤真空”惩罚！
    okc_profs = {
        "sga alpha": PlayerRollingProfile(
            "2", "SGA Alpha", "OKC", "PG", 26, 28, 35.2, 31.8, 6.4, 8, 35.5, 0, 0.28, 4.8, -1.8
        ),
        "bench g1": PlayerRollingProfile(
            "21", "Bench G1", "OKC", "G", 25, 28, 22.0, 9.5, 2.4, 7, 23.0, 0, 0.08, 1.4, -0.3
        ),
        "bench g2": PlayerRollingProfile(
            "9", "Bench G2", "OKC", "SG", 22, 28, 19.5, 6.8, 2.1, 6, 18.0, 0, 0.07, 1.0, -0.2
        ),
    }
    aud_okc = audit_team_injuries(
        "OKC",
        okc_profs,
        [
            {"name": "Bench G1", "status": "Out", "type_abbr": "O", "short_comment": "out"},
            {"name": "Bench G2", "status": "Out", "type_abbr": "O", "short_comment": "out"},
        ],
    )
    assert not any("同位后卫连伤真空" in s for s in aud_okc.fresh_outs), f"头号核心SGA健康在场时不应误判后卫真空: {aud_okc.fresh_outs}"

    # (b) B预案独赢稳胆严禁选入赛季胜率<42%的摆烂弱队（如 8-20 鹈鹕 vs 3-22 国王菜鸡互啄 1.14 伪稳胆）
    tanking_pelicans = MatchMarketContext(
        code="测试444", league="NBA", away_team="国王", home_team="鹈鹕",
        tip_cst="12-19 09:00", cutoff_cst="12-18 21:36",
        sf_away_sp=3.32, sf_home_sp=1.14, spread_home=-8.5, rfsf_away_sp=1.75, rfsf_home_sp=1.65,
        ext_source="MultiBook(6家共识)", ext_fair_spread_home=-8.1, ext_home_win_prob=0.72,
        mu_margin_blind=7.9, mu_margin_cal=8.0,
        fund_summary="3-22(Net-12.4,L8:1-7/-11.0) @ 8-20(Net-5.7,L8:2-6/+0.1)",
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    res_no_tank_anc = optimize_tickets_over_min_odds([sa_bkn_no_single, tanking_pelicans], min_odds=1.70)
    assert all(a["code"] != "测试444" for a in res_no_tank_anc["buy_watchlist"]["safe_ml_anchors"]), "8胜20负摆烂弱队不得入选独赢稳胆！"

    # 9H. V4.5 双轨制验证：实战主推版(exclude_dxf=True 纯胜负+让分) vs 含大小分全玩法参考版(exclude_dxf=False)
    rfsf_leg_a = MatchMarketContext(
        code="周日321", league="NBA", away_team="活塞", home_team="凯尔特人",
        tip_cst="12-21 09:00", cutoff_cst="12-20 22:36",
        spread_home=-9.5, rfsf_away_sp=1.81, rfsf_home_sp=1.60,
        ext_source="MultiBook(6家共识)", ext_fair_spread_home=-7.3, ext_spread_move=0.2,
        mu_margin_blind=5.8, mu_margin_cal=7.2,
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    rfsf_leg_b = MatchMarketContext(
        code="周日315", league="NBA", away_team="火箭", home_team="猛龙",
        tip_cst="12-21 07:00", cutoff_cst="12-20 22:36",
        spread_home=9.5, rfsf_away_sp=1.70, rfsf_home_sp=1.70,
        ext_source="MultiBook(6家共识)", ext_fair_spread_home=7.4, ext_spread_move=-0.1,
        mu_margin_blind=-7.1, mu_margin_cal=-7.3,
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    dxf_tempt_leg = MatchMarketContext(
        code="周日319", league="NBA", away_team="雷霆", home_team="老鹰",
        tip_cst="12-21 08:30", cutoff_cst="12-20 22:36",
        spread_home=-1.5, rfsf_away_sp=1.65, rfsf_home_sp=1.75,
        total_line=229.5, dxf_over_sp=1.62, dxf_under_sp=1.78,
        ext_source="MultiBook(6家共识)", ext_fair_spread_home=-1.5, ext_fair_total=224.5, ext_total_move=-0.5,
        mu_margin_blind=1.5, mu_margin_cal=1.5, mu_total_blind=225.0, mu_total_cal=224.6,
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    opt_main_v45 = optimize_tickets_over_min_odds([rfsf_leg_a, rfsf_leg_b, dxf_tempt_leg], min_odds=1.70, exclude_dxf=True)
    opt_ref_v45 = optimize_tickets_over_min_odds([rfsf_leg_a, rfsf_leg_b, dxf_tempt_leg], min_odds=1.70, exclude_dxf=False)
    sum_main = summarize_top_unique_pick(opt_main_v45)
    sum_ref = summarize_top_unique_pick(opt_ref_v45)
    assert sum_main["has_pick"] and not sum_main["has_dxf"], f"实战主推版必须100%不含大小分: {sum_main}"
    assert "周日321" in sum_main["title"] and "周日315" in sum_main["title"]
    assert sum_ref["has_pick"] and sum_ref["has_dxf"] and "周日319" in sum_ref["title"], f"含大小分参考版应保留大小分对照: {sum_ref}"

    dual_email_state = copy.deepcopy(pub_curr)
    dual_email_state["main_unique_pick"] = sum_main
    dual_email_state["dxf_reference"] = sum_ref
    _, txt_v45, html_v45 = _build_email_html(dual_email_state, ["🎯 买点触发"], "🎯正式买点触发")
    assert "大小分买点方案" in html_v45 and "含大小分参考版" in html_v45
    assert "大小分买点方案" in txt_v45 and "含大小分参考版" in txt_v45

    # 9I. V4.5.1 圣诞大战防卡盘回归测试：MustBet 取消胜负单腿 EV>=-4% 与单腿最低赔率限制，只要二串一>=1.70x 优先配独赢稳胆防卡盘！
    xmas_spurs_ny = MatchMarketContext(
        code="周五301", league="NBA", away_team="马刺", home_team="尼克斯",
        tip_cst="12-26 01:00", cutoff_cst="12-25 21:36",
        sf_away_sp=1.25, sf_home_sp=2.64, spread_home=5.5, rfsf_away_sp=1.70, rfsf_home_sp=1.70,
        ext_source="MultiBook(5家共识)", ext_fair_spread_home=4.93, ext_spread_move=3.8, ext_home_win_prob=0.33,
        mu_margin_blind=-6.0, mu_margin_cal=-5.1,
        fund_summary="26-7(Net+8.6,L8:6-2/+4.6) @ 15-15(Net+1.8,L8:3-5/-1.6)",
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    xmas_mia_bos = MatchMarketContext(
        code="周五302", league="NBA", away_team="热火", home_team="凯尔特人",
        tip_cst="12-26 03:30", cutoff_cst="12-25 21:36",
        sf_away_sp=2.64, sf_home_sp=1.25, spread_home=-5.5, rfsf_away_sp=1.65, rfsf_home_sp=1.75,
        ext_source="MultiBook(5家共识)", ext_fair_spread_home=-6.34, ext_spread_move=-0.7, ext_home_win_prob=0.69,
        mu_margin_blind=6.5, mu_margin_cal=6.3,
        fund_summary="20-10(Net+1.8,L8:6-2/+7.0) @ 23-8(Net+8.3,L8:8-0/+12.5)",
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    res_xmas_mb = optimize_tickets_over_min_odds([xmas_spurs_ny, xmas_mia_bos], min_odds=1.70, must_bet=True, exclude_dxf=True)
    pr_xmas = res_xmas_mb["primary_recommendation"]
    assert pr_xmas is not None and pr_xmas.effective_odds >= 1.70
    codes_picks = {(g.code, g.pick_code) for g in pr_xmas.legs}
    assert codes_picks == {("周五302", "RFSF_HOME"), ("周五301", "SF_AWAY")}, f"圣诞MustBet必须自动选出凯尔特人-5.5×马刺客胜防卡盘: {codes_picks}"

    # 9J. V4.5.2 B预案优先锁定保护：当当日已就位 B预案(满格错价主腿×独赢稳胆，如 12-22 奇才+1.5 × 费内巴切客胜)时，
    # 即使开启 must_bet=True 也必须硬性保留 B预案，严禁被 0 达标腿的高赔率凑单(如 拜仁+7.5×勇士胜 3.60x)覆盖！
    wsh_ready = MatchMarketContext(
        code="周二306", league="NBA", away_team="猛龙", home_team="奇才",
        tip_cst="12-23 08:00", cutoff_cst="12-22 21:36",
        sf_away_sp=1.55, sf_home_sp=1.87, spread_home=1.5, rfsf_away_sp=1.81, rfsf_home_sp=1.60,
        ext_source="MultiBook(6家共识)", ext_fair_spread_home=-1.6, ext_spread_move=-2.1,
        mu_margin_blind=1.8, mu_margin_cal=1.6,
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    fener_anchor = MatchMarketContext(
        code="周二302", league="EuroLeague", away_team="费内巴切", home_team="贝西克塔",
        tip_cst="12-23 01:00", cutoff_cst="12-22 21:36",
        sf_away_sp=1.16, sf_home_sp=3.15, spread_home=6.5, rfsf_away_sp=1.70, rfsf_home_sp=1.70,
        ext_source="500EuroAsia10Books", ext_fair_spread_home=5.8, ext_spread_move=3.5, ext_n_books=10,
        mu_margin_blind=-8.6, mu_margin_cal=-6.5, sigma_margin=11.5,
        away_l10_win_rate=0.70, home_l10_win_rate=0.30, away_recent_streak=5, home_recent_streak=-6,
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    bayern_distract = MatchMarketContext(
        code="周二303", league="EuroLeague", away_team="奥林匹亚", home_team="拜仁",
        tip_cst="12-23 03:30", cutoff_cst="12-22 21:36",
        sf_away_sp=1.13, sf_home_sp=3.40, spread_home=7.5, rfsf_away_sp=1.60, rfsf_home_sp=1.81,
        ext_source="500EuroAsia10Books", ext_fair_spread_home=6.5, ext_spread_move=0.1, ext_n_books=10,
        mu_margin_blind=-1.6, mu_margin_cal=-5.3, sigma_margin=11.5,
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    gsw_distract = MatchMarketContext(
        code="周二308", league="NBA", away_team="独行侠", home_team="勇士",
        tip_cst="12-23 11:00", cutoff_cst="12-22 21:36",
        sf_away_sp=1.48, sf_home_sp=1.99, spread_home=-2.5, rfsf_away_sp=1.75, rfsf_home_sp=1.65,
        ext_source="MultiBook(6家共识)", ext_fair_spread_home=-3.5, ext_spread_move=0.1,
        mu_margin_blind=0.2, mu_margin_cal=3.2,
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    res_1222_mb = optimize_tickets_over_min_odds(
        [wsh_ready, fener_anchor, bayern_distract, gsw_distract], min_odds=1.70, must_bet=True, exclude_dxf=True
    )
    assert res_1222_mb["verdict"] == "PLAN_B_ANCHOR_PICK", f"已有B预案时MustBet必须锁定PLAN_B_ANCHOR_PICK: {res_1222_mb['verdict']}"
    pr_1222 = res_1222_mb["primary_recommendation"]
    assert pr_1222 is not None
    cp_1222 = {(g.code, g.pick_code) for g in pr_1222.legs}
    assert cp_1222 == {("周二306", "RFSF_HOME"), ("周二302", "SF_AWAY")}, f"12-22 MustBet不得覆盖奇才+1.5×费内巴切客胜: {cp_1222}"
    sum_1222 = summarize_top_unique_pick(res_1222_mb)
    assert sum_1222["channel"] == "B预案(错价主腿×独赢稳胆)"

    # 9K. V4.6 大盘日多单互不重叠 2串1 出票矩阵 + 欧亚小联赛不物理隔离 + 周末 21:20 黄金出票点邮件推送验证
    g_nyk = MatchMarketContext(
        code="周日319", league="NBA", away_team="篮网", home_team="尼克斯",
        tip_cst="12-28 07:00", cutoff_cst="12-27 22:36",
        sf_away_sp=5.10, sf_home_sp=1.06, spread_home=-9.5, rfsf_away_sp=1.75, rfsf_home_sp=1.65,
        ext_source="MultiBook(6家共识)", ext_fair_spread_home=-11.27, ext_spread_move=-0.8, ext_home_win_prob=0.83,
        ext_n_books=6, ext_book_std=0.25,
        mu_margin_blind=11.0, mu_margin_cal=11.2, b2b_tag="客B2B", away_b2b=True,
        fund_summary="11-20(Net-4.2,L8:2-6/-5.8) @ 21-10(Net+6.5,L8:6-2/+7.1)",
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    g_den = MatchMarketContext(
        code="周日323", league="NBA", away_team="步行者", home_team="掘金",
        tip_cst="12-28 09:00", cutoff_cst="12-27 22:36",
        sf_away_sp=3.75, sf_home_sp=1.12, spread_home=-8.5, rfsf_away_sp=1.70, rfsf_home_sp=1.70,
        ext_source="MultiBook(6家共识)", ext_fair_spread_home=-9.91, ext_spread_move=-0.6, ext_home_win_prob=0.79,
        ext_n_books=6, ext_book_std=0.30,
        mu_margin_blind=9.8, mu_margin_cal=9.9, b2b_tag="客B2B", away_b2b=True,
        fund_summary="14-18(Net-1.8,L8:3-5/-2.4) @ 19-11(Net+4.8,L8:6-2/+6.2)",
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    g_min = MatchMarketContext(
        code="周日324", league="NBA", away_team="森林狼", home_team="勇士",
        tip_cst="12-28 09:30", cutoff_cst="12-27 22:36",
        sf_away_sp=1.55, sf_home_sp=1.87, spread_home=1.5, rfsf_away_sp=1.70, rfsf_home_sp=1.70,
        ext_source="MultiBook(6家共识)", ext_fair_spread_home=2.35, ext_spread_move=0.4, ext_home_win_prob=0.44,
        ext_n_books=6, ext_book_std=0.25,
        mu_margin_blind=-2.6, mu_margin_cal=-2.4,
        fund_summary="18-13(Net+3.4,L8:5-3/+4.0) @ 15-15(Net+0.5,L8:3-5/-3.1)",
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    g_cle = MatchMarketContext(
        code="周日317", league="NBA", away_team="奇才", home_team="骑士",
        tip_cst="12-28 07:00", cutoff_cst="12-27 22:36",
        sf_away_sp=5.55, sf_home_sp=1.05, spread_home=-10.5, rfsf_away_sp=1.70, rfsf_home_sp=1.70,
        ext_source="MultiBook(6家共识)", ext_fair_spread_home=-11.34, ext_spread_move=-0.5, ext_home_win_prob=0.83,
        ext_n_books=6, ext_book_std=0.25,
        mu_margin_blind=12.5, mu_margin_cal=11.6, b2b_tag="客B2B", away_b2b=True,
        fund_summary="5-24(Net-11.2,L8:1-7/-12.5) @ 26-5(Net+10.4,L8:7-1/+11.2)",
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    g_rma = MatchMarketContext(
        code="周日314", league="ACB", away_team="皇马", home_team="巴萨",
        tip_cst="12-28 01:30", cutoff_cst="12-27 22:36",
        sf_away_sp=1.50, sf_home_sp=1.96, spread_home=2.5, rfsf_away_sp=1.70, rfsf_home_sp=1.70,
        ext_source="EuroAsia(7庄共识)", ext_fair_spread_home=4.22, ext_spread_move=0.51, ext_home_win_prob=0.3425,
        ext_n_books=7, ext_book_std=0.20,
        mu_margin_blind=-8.6, mu_margin_cal=-4.9, sigma_margin=11.5,
        away_l10_win_rate=0.70, home_l10_win_rate=0.30, away_recent_streak=2, home_recent_streak=-2,
        fund_summary="近10场7-3(2连胜,休4天) @ 近10场3-7(2连败,休4天)",
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    g_mur = MatchMarketContext(
        code="周日312", league="ACB", away_team="穆尔天主", home_team="奥布拉多",
        tip_cst="12-28 00:00", cutoff_cst="12-27 22:36",
        sf_away_sp=1.33, sf_home_sp=2.39, spread_home=4.5, rfsf_away_sp=1.70, rfsf_home_sp=1.70,
        ext_source="EuroAsia(8庄共识)", ext_fair_spread_home=5.42, ext_spread_move=0.40, ext_home_win_prob=0.3121,
        ext_n_books=8, ext_book_std=0.20,
        mu_margin_blind=-9.5, mu_margin_cal=-6.1, sigma_margin=11.5,
        away_l10_win_rate=0.60, home_l10_win_rate=0.40, away_recent_streak=3, home_recent_streak=-2,
        fund_summary="近10场6-4(3连胜,休7天) @ 近10场4-6(2连败,休7天)",
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    pf_v46 = build_disjoint_parlay_portfolio(
        [g_nyk, g_den, g_min, g_cle, g_rma, g_mur], min_odds=1.70, max_tickets=3, exclude_dxf=True
    )
    assert len(pf_v46) == 3, f"6场优质大盘(4NBA+2ACB)应生成3张互不重叠2串1: {pf_v46}"

    # 验证 6-24 摆烂鱼腩背靠背(即使 streak=-1 未达2连败) 与 顶着对手L8 7-1火热强让深盘且盲测严重背离(热火-8.5) 均被定单前自动双审拦截！
    g_lac_trap = MatchMarketContext(
        code="周日325", league="NBA", away_team="76人", home_team="快船",
        tip_cst="12-28 11:00", cutoff_cst="12-27 22:36",
        sf_away_sp=1.09, sf_home_sp=3.82, spread_home=9.5, rfsf_away_sp=1.65, rfsf_home_sp=1.75,
        ext_source="MultiBook(5家共识)", ext_fair_spread_home=8.5, ext_spread_move=-1.0, ext_home_win_prob=0.227,
        ext_n_books=5, ext_book_std=0.25,
        mu_margin_blind=-4.08, mu_margin_cal=-8.1, b2b_tag="主B2B", home_b2b=True, home_recent_streak=-1,
        fund_summary="20-11(Net-1.0,L8:2-6/-9.6) @ 6-24(Net-7.1,L8:1-7/-13.3)",
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    g_mia_trap = MatchMarketContext(
        code="周日320", league="NBA", away_team="黄蜂", home_team="热火",
        tip_cst="12-28 07:00", cutoff_cst="12-27 22:36",
        sf_away_sp=3.95, sf_home_sp=1.08, spread_home=-8.5, rfsf_away_sp=1.70, rfsf_home_sp=1.70,
        ext_source="MultiBook(5家共识)", ext_fair_spread_home=-9.78, ext_spread_move=0.17, ext_home_win_prob=0.785,
        ext_n_books=5, ext_book_std=0.30,
        mu_margin_blind=4.72, mu_margin_cal=8.9, b2b_tag="客B2B", away_b2b=True, away_recent_streak=3, home_recent_streak=-2,
        fund_summary="12-18(Net-4.8,L8:7-1/+8.6) @ 20-11(Net+0.4,L8:5-3/-4.5)",
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    pf_no_lac = build_disjoint_parlay_portfolio(
        [g_lac_trap, g_mia_trap, g_nyk, g_den, g_min, g_cle, g_rma, g_mur], min_odds=1.70, max_tickets=3, exclude_dxf=True
    )
    assert all(lg["code"] != "周日325" for tk in pf_no_lac for lg in tk["legs"]), f"6胜24负背靠背快船必须被硬性剔除: {pf_no_lac}"
    assert all(not (lg["code"] == "周日320" and lg["market"] == "RFSF") for tk in pf_no_lac for lg in tk["legs"]), (
        f"对手L8 7-1且盲测背离-3.78分的热火-8.5深让盘必须被双审拦截: {pf_no_lac}"
    )
    assert all("利好：" in lg.get("audit_line", "") and "实情风险核查：" in lg.get("audit_line", "") for tk in pf_no_lac for lg in tk["legs"])
    # 验证伤停摘要明确区分『季均X.X分』(得分)与『L8均XX分钟』(出场时间)，杜绝人工复核把分钟当得分胡说！
    assert any("季均21.0分/L8均34分钟" in s for s in aud_fresh.fresh_outs), f"伤停文本必须区分得分与分钟: {aud_fresh.fresh_outs}"
    seen_pf_codes = [lg["code"] for tk in pf_v46 for lg in tk["legs"]]
    assert len(seen_pf_codes) == 6 and len(set(seen_pf_codes)) == 6, f"跨单场次必须100%零重叠: {seen_pf_codes}"
    assert all(tk["effective_odds"] >= 1.70 and all(lg["market"] != "DXF" for lg in tk["legs"]) for tk in pf_v46)
    assert any("第 2 张实票 · 欧亚小联赛单" in tk["slot_title"] and {lg["code"] for lg in tk["legs"]} == {"周日314", "周日312"} for tk in pf_v46)

    sun_2120_prev = copy.deepcopy(noisy_prev)
    sun_2120_prev["scan_time_cst"] = "2026-12-27 21:10:00 CST"
    sun_2120_prev["nba_only"] = False
    sun_2120_curr = copy.deepcopy(sun_2120_prev)
    sun_2120_curr["scan_time_cst"] = "2026-12-27 21:20:00 CST"
    sun_2120_curr["ticket_portfolio"] = pf_v46
    ch_2120, tag_2120 = diff_monitor_states(sun_2120_prev, sun_2120_curr, buy_only=True)
    assert tag_2120 == "停售前定心丸终审" and len(ch_2120) == 1 and "3张 2串1 实票打票单" in ch_2120[0]
    subj_2120, txt_2120, html_2120 = _build_email_html(sun_2120_curr, ch_2120, tag_2120)
    assert "直接照单打票！今晚共定死3张2串1实票" in subj_2120
    assert "不用选！直接照单打完下面这 3 张 2串1 实票" in html_2120
    assert "暂未成单，空仓等待下方买点触发" not in html_2120
    assert "欧亚小联赛单" in html_2120 and "周日314" in html_2120 and "皇马" in html_2120
    assert "欧亚小联赛单" in txt_2120 and "奖金防呆核对" in html_2120

    # V4.6.4 新增回归：非 NBA 双源（500.com vs 大象比分）战绩交叉取严防漏场 & 伪连胜低赔稳胆拦截 & 午盘(>3h)禁发非严格打票条
    from jclq_model.market_monitor import enrich_context_with_euro_asia, merge_non_nba_fundamentals_conservative

    fnd_500_mur = {
        "away": {
            "n_games": 10, "wins": 6, "win_rate": 0.60, "streak": 3, "days_rest": 7,
            "is_b2b": False, "is_cross_b2b": False, "last_comp": "西篮甲", "last_date": "2026-12-20",
            "l5_ppg": 88.0, "l5_opp_ppg": 81.0, "l10_opp_ppg": 82.0, "l5_total_med": 170.0,
            "net_l10": 5.4, "net_l5": 7.0, "summary": "近10场6-4(3连胜,Net+5.4,休7天)",
        },
        "home": {
            "n_games": 10, "wins": 4, "win_rate": 0.40, "streak": 1, "days_rest": 8,
            "is_b2b": False, "is_cross_b2b": False, "last_comp": "西篮甲", "last_date": "2026-12-19",
            "l5_ppg": 80.0, "l5_opp_ppg": 84.0, "l10_opp_ppg": 85.0, "l5_total_med": 164.0,
            "net_l10": -3.2, "net_l5": -2.0, "summary": "近10场4-6(上场胜,Net-3.2,休8天)",
        },
        "b2b_tag": "",
        "fund_summary": "近10场6-4(3连胜) @ 近10场4-6(上场胜)",
        "mu_margin_blind": -3.4,
        "mu_total_blind": 166.5,
    }
    fnd_dx_mur = {
        "away": {
            "n_games": 10, "wins": 5, "win_rate": 0.50, "streak": -1, "days_rest": 4,
            "is_b2b": False, "is_cross_b2b": False, "last_comp": "篮冠联", "last_date": "2026-12-23",
            "l5_ppg": 83.0, "l5_opp_ppg": 84.0, "l10_opp_ppg": 83.5, "l5_total_med": 168.0,
            "net_l10": 1.2, "net_l5": -1.0, "summary": "近10场5-5(上场负,Net+1.2,休4天)",
        },
        "home": {
            "n_games": 10, "wins": 5, "win_rate": 0.50, "streak": 2, "days_rest": 8,
            "is_b2b": False, "is_cross_b2b": False, "last_comp": "西篮甲", "last_date": "2026-12-19",
            "l5_ppg": 82.0, "l5_opp_ppg": 80.0, "l10_opp_ppg": 83.0, "l5_total_med": 163.0,
            "net_l10": -0.5, "net_l5": 2.0, "summary": "近10场5-5(2连胜,Net-0.5,休8天)",
        },
        "b2b_tag": "",
        "fund_summary": "近10场5-5(上场负) @ 近10场5-5(2连胜)",
        "mu_margin_blind": 2.75,
        "mu_total_blind": 164.5,
    }
    merged_mur = merge_non_nba_fundamentals_conservative(fnd_500_mur, fnd_dx_mur)
    assert merged_mur is not None and merged_mur["dual_source_verified"] is True
    assert merged_mur["away"]["streak_min"] == -1 and merged_mur["away"]["streak_max"] == 3
    assert merged_mur["away"]["win_rate_min"] == 0.50 and merged_mur["home"]["streak_max"] == 2
    assert len(merged_mur["form_conflicts"]) == 2 and "双源差异" in merged_mur["fund_summary"]

    g_mur_dual = MatchMarketContext(
        code="周日312", league="ACB", away_team="穆尔天主", home_team="奥布拉多",
        tip_cst="12-28 02:00", cutoff_cst="12-27 22:36",
        sf_away_sp=1.33, sf_home_sp=2.34, spread_home=4.5, rfsf_away_sp=1.70, rfsf_home_sp=1.70,
        single_allowed_markets={"SFC"},
    )
    enrich_context_with_euro_asia(
        g_mur_dual,
        "20261227-312",
        {
            "provider": "500 + 大象比分",
            "fair_sp_now": 5.42,
            "open_sp": 5.00,
            "sp_move": 0.42,
            "n_sp_books": 8,
            "sp_book_std": 0.25,
            "ext_h_wp": 0.32,
            "n_wp_books": 8,
            "fundamentals": merged_mur,
        },
        {"team_ppg_baseline": 83.0, "margin_std_prior": 11.5, "total_std_prior": 15.0},
    )
    g_malaga_true = MatchMarketContext(
        code="周日307", league="ACB", away_team="马拉加", home_team="拉科",
        tip_cst="12-28 00:00", cutoff_cst="12-27 22:36",
        sf_away_sp=1.17, sf_home_sp=3.45, spread_home=6.5, rfsf_away_sp=1.75, rfsf_home_sp=1.65,
        ext_source="500 + 大象比分", ext_fair_spread_home=7.10, ext_spread_move=0.50, ext_home_win_prob=0.22,
        ext_n_books=8, ext_book_std=0.20,
        mu_margin_blind=-9.8, mu_margin_cal=-7.5, sigma_margin=11.5,
        away_l10_win_rate=0.70, home_l10_win_rate=0.20, away_recent_streak=3, home_recent_streak=-4,
        away_streak_min=3, away_streak_max=3, home_streak_min=-4, home_streak_max=-4,
        away_wr_min=0.60, away_wr_max=0.70, home_wr_min=0.20, home_wr_max=0.20,
        fund_summary="近10场7-3(3连胜,休4天) @ 近10场2-8(4连败,休5天)（500+大象双源一致）",
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    wl_dual = build_buy_trigger_watchlist([g_rma, g_mur_dual, g_malaga_true], min_odds=1.70, exclude_dxf=True)
    anc_codes = [a["code"] for a in wl_dual["safe_ml_anchors"]]
    assert "周日312" not in anc_codes and "周日307" in anc_codes, (
        f"双源取严后伪3连胜穆尔西亚(实为上场负 vs 主队2连胜)必须被剔除出稳胆池，真3连胜马拉加保留: {anc_codes}"
    )
    pf_dual = build_disjoint_parlay_portfolio([g_rma, g_mur_dual, g_malaga_true], min_odds=1.70, max_tickets=2, exclude_dxf=True)
    assert all(not (lg["code"] == "周日312" and lg["market"] == "SF") for tk in pf_dual for lg in tk["legs"]), (
        f"双源取严后穆尔西亚1.33低赔伪稳胆严禁混入出票矩阵: {pf_dual}"
    )

    # 验证早盘(>180分钟)非终审通知不展示应急 MustBet 打票口令框
    noon_state = copy.deepcopy(sun_2120_prev)
    noon_state["scan_time_cst"] = "2026-12-27 12:45:00 CST"
    noon_state["minutes_to_today_cutoff"] = 591.0
    noon_state["strict"] = {"signature": "PASS", "summary": "早盘空仓观察"}
    noon_state["must_bet"] = {
        "signature": "PARLAY:312|314", "mode": "PARLAY_2X1", "tier": "C", "stake_units": 0.25,
        "effective_odds": 2.26, "ev": -0.02, "summary": "早盘观察", "punch_guide": "🧾 早盘不应出现的打票条",
        "clv_redline": "", "legs": [],
    }
    _, noon_txt, _ = _build_email_html(noon_state, ["早盘扫描"], "准买点升温")
    assert "🧾 早盘不应出现的打票条" not in noon_txt

    # V5.0 新增回归：1. 移出伤病榜核心满血复出双重安全锁(防API断线与DNP伪复出)；2. 外盘冲高回落反扑禁区 vs 全庄同步突破；3. 仓位与安全垫硬绑定
    import numpy as np
    from jclq_model.models import MarketAnchoredCalibrator
    from jclq_model.ticket_optimizer import _compute_ext_spread_dynamics, evaluate_match_legs

    star_ret = PlayerRollingProfile(
        athlete_id="10", name="Joel Star", team="PHI", pos="C", games_played=20, team_games_total=28,
        mpg_season=33.5, ppg_season=27.2, apg_season=4.5,
        l8_games_played=2, l8_mpg=8.5, consecutive_missed=5, fresh_absence_margin_loss=3.8,
        fresh_absence_total_delta=-1.2, ast_share_l8=0.18,
    )
    bench_dnp = PlayerRollingProfile(
        athlete_id="11", name="Bench Warmer", team="PHI", pos="G", games_played=12, team_games_total=28,
        mpg_season=14.0, ppg_season=4.8, apg_season=1.1,
        l8_games_played=0, l8_mpg=0.0, consecutive_missed=6, fresh_absence_margin_loss=0.3,
        fresh_absence_total_delta=0.0, ast_share_l8=0.03,
    )
    active_p1 = PlayerRollingProfile(
        athlete_id="12", name="Active Starter", team="PHI", pos="G", games_played=28, team_games_total=28,
        mpg_season=34.0, ppg_season=22.0, apg_season=6.0,
        l8_games_played=8, l8_mpg=34.0, consecutive_missed=0, fresh_absence_margin_loss=2.5,
        fresh_absence_total_delta=-0.5, ast_share_l8=0.25,
    )
    profs_phi = {"joel star": star_ret, "bench warmer": bench_dnp, "active starter": active_p1}
    for k_i in range(6):
        profs_phi[f"rot_{k_i}"] = PlayerRollingProfile(
            athlete_id=f"2{k_i}", name=f"Rot {k_i}", team="PHI", pos="F", games_played=28, team_games_total=28,
            mpg_season=24.0, ppg_season=11.0, apg_season=2.0, l8_games_played=8, l8_mpg=24.0,
            consecutive_missed=0, fresh_absence_margin_loss=0.9, fresh_absence_total_delta=-0.2, ast_share_l8=0.07,
        )
    # 锁1：当 ESPN 伤病接口未覆盖该队 (espn_team_covered=False) 时，严禁把空名单误判成核心痊愈复出！
    aud_no_cov = audit_team_injuries("PHI", profs_phi, [], espn_team_covered=False)
    assert aud_no_cov.delta_team_margin_pts == 0.0 and not aud_no_cov.returning_cores
    # 锁2：当 ESPN 明确覆盖该队且当家核心移出伤病榜时，正向回补核心战力，同时边缘 DNP 替补 0 误报！
    aud_cov = audit_team_injuries("PHI", profs_phi, [], espn_team_covered=True)
    assert aud_cov.delta_team_margin_pts > 1.2 and len(aud_cov.returning_cores) == 1
    assert "Joel Star" in aud_cov.returning_cores[0] and "Bench Warmer" not in str(aud_cov.returning_cores)

    # 外盘冲高回落反扑检测：初盘主让-4.5 -> 盘中冲至-7.6 -> 临盘被聪明钱买回至-5.9（回吐1.70分），竞彩-4.5仅剩1.4分薄垫 -> 硬拦截！
    g_pullback = MatchMarketContext(
        code="周一301", league="NBA", away_team="魔术", home_team="猛龙",
        tip_cst="12-29 08:30", cutoff_cst="12-28 21:36",
        sf_away_sp=2.15, sf_home_sp=1.45, spread_home=-4.5, rfsf_away_sp=1.75, rfsf_home_sp=1.75,
        ext_source="MultiBook(5家共识)", ext_open_spread_home=-4.5, ext_fair_spread_home=-5.9, ext_spread_move=-1.4,
        intraday_min_ext_sp=-7.6, intraday_max_ext_sp=-4.5,
        ext_n_books=5, ext_book_std=0.30,
        mu_margin_blind=5.2, mu_margin_cal=5.8, sigma_margin=13.5,
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    _, rev_pts, rev_reg = _compute_ext_spread_dynamics(g_pullback, "home")
    assert rev_pts == 1.70 and rev_reg == "PEAK_REVERSAL_BUYBACK"
    legs_pb = [g for g in evaluate_match_legs(g_pullback) if g.pick_code == "RFSF_HOME"]
    assert len(legs_pb) == 1 and legs_pb[0].is_vetoed and "冲高回落" in str(legs_pb[0].veto_reasons)

    # Layer 3 鲁棒创新门控验证：当盲测与市场出现 10 分极端阵容剧变背离时，拉扯幅度显著小于线性硬拉
    cal_v5 = MarketAnchoredCalibrator(w_model_margin=0.12, innovation_tau_margin=5.0)
    out_mild = cal_v5.predict(np.array([5.0, 12.0]), np.array([13.5, 13.5]), np.array([-3.0, -2.0]),
                              np.array([220.0, 220.0]), np.array([18.0, 18.0]), np.array([220.0, 220.0]))
    assert abs(out_mild["mu_margin_c"][1] - 2.0) < 0.30  # 10分极端背离被门控衰减至 <0.30 分，不逆顶巨星轮休盘

    # V5.0.1 回归：单票 MustBet 必须锁死前 3 铁胆并优先最高胜率第 1 铁胆(马刺1.05)，严禁贪高赔率选第 4 稳胆(湖人1.44)！
    c_lac_1223 = MatchMarketContext(
        code="周三319", league="NBA", away_team="勇士", home_team="快船",
        tip_cst="12-24 11:30", cutoff_cst="12-23 21:36",
        sf_away_sp=1.33, sf_home_sp=2.34, spread_home=6.5, rfsf_away_sp=1.65, rfsf_home_sp=1.75,
        ext_source="MultiBook(5家共识)", ext_fair_spread_home=5.07, ext_spread_move=0.57,
        ext_n_books=5, ext_book_std=0.25, mu_margin_blind=2.41, mu_margin_cal=-4.96,
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    c_sas_1223 = MatchMarketContext(
        code="周三312", league="NBA", away_team="马刺", home_team="篮网",
        tip_cst="12-24 08:30", cutoff_cst="12-23 21:36",
        sf_away_sp=1.05, sf_home_sp=4.40, spread_home=10.5, rfsf_away_sp=1.70, rfsf_home_sp=1.70,
        ext_source="MultiBook(5家共识)", ext_fair_spread_home=11.34, ext_spread_move=-0.08,
        ext_n_books=5, ext_book_std=0.20, mu_margin_blind=-10.31, mu_margin_cal=-11.33,
        fund_summary="24-7(Net+8.1,L8:6-2/+5.5) @ 9-21(Net-6.4,L8:2-6/-7.2)",
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    c_bos_1223 = MatchMarketContext(
        code="周三308", league="NBA", away_team="开拓者", home_team="凯尔特人",
        tip_cst="12-24 08:30", cutoff_cst="12-23 21:36",
        sf_away_sp=3.95, sf_home_sp=1.08, spread_home=-9.5, rfsf_away_sp=1.70, rfsf_home_sp=1.70,
        ext_source="MultiBook(5家共识)", ext_fair_spread_home=-9.91, ext_spread_move=0.10,
        ext_n_books=5, ext_book_std=0.20, mu_margin_blind=9.1, mu_margin_cal=9.8,
        fund_summary="11-19(Net-4.2,L8:3-5/-3.0) @ 23-8(Net+8.5,L8:7-1/+10.2)",
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    c_mia_1223 = MatchMarketContext(
        code="周三310", league="NBA", away_team="猛龙", home_team="热火",
        tip_cst="12-24 08:30", cutoff_cst="12-23 21:36",
        sf_away_sp=3.35, sf_home_sp=1.12, spread_home=-8.5, rfsf_away_sp=1.70, rfsf_home_sp=1.70,
        ext_source="MultiBook(5家共识)", ext_fair_spread_home=-8.80, ext_spread_move=0.05,
        ext_n_books=5, ext_book_std=0.20, mu_margin_blind=7.8, mu_margin_cal=8.7,
        fund_summary="10-21(Net-5.1,L8:2-6/-5.8) @ 19-11(Net+3.2,L8:5-3/+4.1)",
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    c_lal_1223 = MatchMarketContext(
        code="周三318", league="NBA", away_team="掘金", home_team="湖人",
        tip_cst="12-24 11:00", cutoff_cst="12-23 21:36",
        sf_away_sp=2.06, sf_home_sp=1.44, spread_home=-4.5, rfsf_away_sp=1.70, rfsf_home_sp=1.70,
        ext_source="MultiBook(5家共识)", ext_fair_spread_home=-4.91, ext_spread_move=-0.86,
        ext_n_books=5, ext_book_std=0.25, mu_margin_blind=5.76, mu_margin_cal=4.91,
        fund_summary="17-13(Net+1.5,L8:4-4/+1.0) @ 18-12(Net+2.1,L8:5-3/+2.8)",
        single_allowed_markets={"SFC"}, data_verified=True,
    )
    res_1223 = optimize_tickets_over_min_odds(
        [c_lac_1223, c_sas_1223, c_bos_1223, c_mia_1223, c_lal_1223], min_odds=1.70, must_bet=True, exclude_dxf=True
    )
    pr_1223 = res_1223["primary_recommendation"]
    assert pr_1223 is not None
    picked_1223 = {g.code for g in pr_1223.legs}
    assert "周三318" not in picked_1223 and "周三312" in picked_1223, f"单票MustBet严禁跳过马刺1.05选第4名湖人1.44: {picked_1223}"

    # V5.0.2 回归：加时赛 (53/58分钟) 百回合去三分运气效率 sl_ortg 分子分母必须保持同口径(总分/总回合)，同时 L5 场均得分按 48 分钟规整
    from jclq_model.features import _TeamState, _compute_shot_luck_window
    st_ot = _TeamState(adj_ortg_l=115.0, adj_drtg_l=115.0, tp_base_ewm=0.360)
    for _ in range(8):
        st_ot.recent_box.append({
            "my_pts": 130.0, "opp_pts": 128.0,
            "reg_my_pts": 130.0 * (48.0 / 53.0), "reg_opp_pts": 128.0 * (48.0 / 53.0),
            "my_poss": 112.0, "opp_poss": 112.0,
            "my_tpm": 14.0, "my_tpa": 39.0, "opp_tpm": 14.0, "opp_tpa": 39.0,
        })
    sl_ot = _compute_shot_luck_window(st_ot, lg_ortg=115.0, lg_3p=0.360, window=8)
    assert sl_ot["sl_ortg"] > 114.5, f"加时赛 sl_ortg 严禁被 48/53 错缩分子导致暴跌: {sl_ot}"
    assert abs(sl_ot["l5_pts"] - 130.0 * (48.0 / 53.0)) < 0.05, f"L5 场均得分应按 48 分钟规整: {sl_ot}"

    assert all("recommended_stake_rmb" in tk and "stake_rule_note" in tk for tk in pf_v46)
    print("V5.0.2 ALL UPGRADE (DATA AUDIT + OT FIX + CLEARED RETURN + EXT LINE DYNAMICS + ROBUST LAYER3): PASS!")


if __name__ == "__main__":
    run_v32_tests()
