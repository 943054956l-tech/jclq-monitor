"""竞彩篮球 >=1.70 倍硬约束全玩法推荐优化器与 V2.1 前置红队否决闸门。

核心职责：
1. 硬不变量：所有输出推荐票据（单关 / 二串一 / 胜分差双档覆盖）必须满足
   `effective_odds >= min_odds`（默认 1.70 倍），由断言与逻辑双重锁死；
2. 完整落地 V2.1 前置红队一票否决（定单前硬拦截，绝不带病放行）：
   - 平盘高水诱盘陷阱（0 线差下 1.74/1.78 vs 1.66/1.62 严禁贪高水）；
   - 逆势接飞刀（外围同源盘口向反向移动 >= 1.0 分）；
   - 买小分四大禁区（防线雪崩漏勺、1-3 分极浅盘、13+ 分大深盘、双 L5 中位偏高 + 庄低水防大）；
   - 买大分禁区（双 L5 中位偏低 + 庄低水防小、逆势砸盘）；
   - 非 NBA 信息分层门槛（非 NBA 无 >= 2.0 分双源实盘错价禁入 A/B 主力仓）。
3. 打破“单腿 1.70+ 容易掉入高水陷阱”的结构难题：
   - 允许在二串一中将低水强优势腿（如 SF 1.35-1.55 或 RFSF/DXF 1.65）跨场组合出 >=1.70x 的高质量组合；
   - 支持单关高价值腿（SP >= 1.70 且无诱盘）与胜分差单关双档荷兰式覆盖（O_eff >= 1.70）。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, List, Optional, Set, Tuple

from jclq_model.odds_math import (
    SFC_BUCKETS,
    DutchingEval,
    analyze_cross_market_sf_rfsf,
    analyze_jclq_spread_intrinsic_odds,
    analyze_sfc_implied_cover,
    devig_two_way,
    evaluate_dutching_combo,
    evaluate_spread_bet,
    evaluate_total_bet,
    margin_to_moneyline_probs,
    margin_to_sfc_probs,
    solve_market_implied_sigma,
)


@dataclass
class MatchMarketContext:
    """单场竞彩篮球的完整盘口、外围基准、模型预测与红队诊断上下文。"""

    code: str  # 如 周二306
    league: str  # NBA / EuroLeague / NBL / ACB / BBL / CBA / WNBA / FIBA
    away_team: str
    home_team: str
    tip_cst: str
    cutoff_cst: str
    hours_to_tip: float = 6.0

    # 竞彩四大玩法盘口与 SP（主队视角 spread_home）
    sf_away_sp: Optional[float] = None
    sf_home_sp: Optional[float] = None
    spread_home: Optional[float] = None
    rfsf_away_sp: Optional[float] = None
    rfsf_home_sp: Optional[float] = None
    total_line: Optional[float] = None
    dxf_over_sp: Optional[float] = None
    dxf_under_sp: Optional[float] = None
    sfc_sp_map: Dict[str, float] = field(default_factory=dict)

    # 外围主流博彩同源主盘与走势（严禁预测站参考盘）
    ext_source: str = ""
    ext_open_spread_home: Optional[float] = None
    ext_fair_spread_home: Optional[float] = None
    ext_spread_move: Optional[float] = None  # fair - open（主队视角：更负=主队受捧）
    ext_open_total: Optional[float] = None
    ext_fair_total: Optional[float] = None
    ext_total_move: Optional[float] = None  # fair - open（正=升盘看大，负=降盘看小）
    ext_home_win_prob: Optional[float] = None

    # 第一步：盲测独立定价（Model B 纯基本面）
    mu_margin_blind: Optional[float] = None
    mu_total_blind: Optional[float] = None

    # 第三步：校准后概率分布（Model C 市场锚定 或 非NBA独立合成）
    mu_margin_cal: Optional[float] = None
    sigma_margin: float = 13.8
    df_margin: float = 16.0
    mu_total_cal: Optional[float] = None
    sigma_total: float = 18.8
    df_total: float = 18.0

    # V2.1 红队诊断指标
    h_l5_opp_ppg: Optional[float] = None
    a_l5_opp_ppg: Optional[float] = None
    h_season_opp_ppg: Optional[float] = None
    a_season_opp_ppg: Optional[float] = None
    h_l5_total_med: Optional[float] = None
    a_l5_total_med: Optional[float] = None
    h_ftr_pct: Optional[float] = None
    a_ftr_pct: Optional[float] = None
    lg_team_ppg: float = 114.0
    creator_wipeout_flag: bool = False  # 核心组织者全灭标记（可由 player_injury 自动检测）
    data_verified: bool = True  # 非 NBA 未查清权威攻防数据时标 False

    # V3.2 新增：竞彩官方真实单关白名单、多源庄家共识离散度、临盘斜率与 GTD 隔夜盲窗敞口
    single_allowed_markets: Set[str] = field(default_factory=lambda: {"SF", "RFSF", "DXF", "SFC"})
    ext_n_books: int = 1
    ext_book_std: float = 0.0
    ext_books_detail: str = ""
    late_spread_steam: Optional[float] = None  # 停售前 15-240 分钟内让分加速变盘（主队视角）
    late_total_steam: Optional[float] = None   # 停售前 15-240 分钟内总分加速变盘
    home_gtd_exposure_pts: float = 0.0
    away_gtd_exposure_pts: float = 0.0
    injury_summary: str = ""
    b2b_tag: str = ""
    # V4.0 新增：全联赛近期连胜/连败、近10场胜率、跨赛背靠背排雷与赛前实时伤病快讯
    away_recent_streak: int = 0
    home_recent_streak: int = 0
    away_l10_win_rate: Optional[float] = None
    home_l10_win_rate: Optional[float] = None
    away_b2b: bool = False
    home_b2b: bool = False
    away_fresh_injury_loss_pts: float = 0.0
    home_fresh_injury_loss_pts: float = 0.0
    fund_summary: str = ""
    flash_news_notes: List[str] = field(default_factory=list)
    # V4.4 新增：外盘散户注单人数占比 vs 真金白银资金占比（聪明钱背离）与体彩自身分时调盘幅度（区分美盘先行真滞后 vs 国内散户买歪）
    ext_num_bets: int = 0
    sp_home_ticket_pct: Optional[float] = None
    sp_home_money_pct: Optional[float] = None
    tot_over_ticket_pct: Optional[float] = None
    tot_over_money_pct: Optional[float] = None
    late_jclq_spread_move: Optional[float] = None
    late_jclq_total_move: Optional[float] = None
    open_jclq_spread: Optional[float] = None
    open_jclq_total: Optional[float] = None
    away_season_win_rate: Optional[float] = None
    home_season_win_rate: Optional[float] = None
    # V4.6.3 强类型原始战绩字段直传（杜绝把结构化数字拼成摘要字符串后再用正则二次反拆造成单位/符号错乱）
    away_recent_win_rate: Optional[float] = None
    home_recent_win_rate: Optional[float] = None
    away_recent_net: Optional[float] = None
    home_recent_net: Optional[float] = None
    away_last_game_margin: Optional[int] = None
    home_last_game_margin: Optional[int] = None
    # V4.6.4 非 NBA 双源（500.com + 大象比分）战绩防漏场取严上下界（我方取 min，对手取 max）
    away_streak_min: Optional[int] = None
    away_streak_max: Optional[int] = None
    home_streak_min: Optional[int] = None
    home_streak_max: Optional[int] = None
    away_wr_min: Optional[float] = None
    away_wr_max: Optional[float] = None
    home_wr_min: Optional[float] = None
    home_wr_max: Optional[float] = None
    non_nba_form_conflicts: List[str] = field(default_factory=list)
    non_nba_form_source: str = ""
    # V5.0 外盘多时段变盘动力学（短周期加速斜率 + 日内极值回吐幅度，精准识别冲高回落假滞后 vs 全庄同步突破）
    short_spread_vel: Optional[float] = None
    intraday_min_ext_sp: Optional[float] = None
    intraday_max_ext_sp: Optional[float] = None
    # V5.2 同量纲基本面状态动力学双核（近8场去运气效率相对自身长期效率的升降势头差 + 近8场三分运气虚火泡沫差，主减客，单位均为百回合净分）
    sl_net_diff_l8: Optional[float] = None
    tactical_clash_diff: Optional[float] = None
    form_trend_diff: Optional[float] = None
    three_pt_bubble_diff: Optional[float] = None
    # V5.3 大小分专属多庄流动性、总分日内极值/短线斜率与高分 GTD 复出上行暴雷敞口
    ext_sp_source: Optional[str] = None
    ext_tot_source: Optional[str] = None
    ext_wp_source: Optional[str] = None
    ext_n_tot_books: int = 0
    ext_tot_book_std: float = 0.0
    short_total_vel: Optional[float] = None
    intraday_min_ext_tot: Optional[float] = None
    intraday_max_ext_tot: Optional[float] = None
    home_gtd_total_upside_pts: float = 0.0
    away_gtd_total_upside_pts: float = 0.0


@dataclass
class CandidateLeg:
    code: str
    league: str
    matchup: str
    market: str  # SF / RFSF / DXF
    pick_code: str  # SF_HOME / SF_AWAY / RFSF_HOME / RFSF_AWAY / DXF_OVER / DXF_UNDER
    pick_label: str  # 可读中文：主胜 / 客胜 / 主-4.5 / 客+4.5 / 大226.5 / 小226.5
    line: Optional[float]
    sp: float
    opp_sp: Optional[float]
    model_prob: float
    fair_odds: float
    ev: float
    kelly_full: float
    blind_edge_pts: Optional[float]
    ext_edge_pts: Optional[float]
    edge_tag: str  # LAGGING_EDGE / STABLE_EDGE / FALLING_KNIFE / FLAT_SP_TRAP / MODEL_ONLY / UNVERIFIED / DIVERGE
    veto_reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    cutoff_cst: str = ""
    ext_ref_line: Optional[float] = None
    single_allowed: bool = True
    ext_n_books: int = 1
    ext_book_std: float = 0.0
    opp_gtd_option_pts: float = 0.0
    # V4.4 新增：我方所选方向的聪明钱资金超配差(money% - ticket%)、美盘先行真滞后标记与国内彩池孤立买歪标记
    ticket_pct: Optional[float] = None
    money_pct: Optional[float] = None
    sharp_money_diff_pct: Optional[float] = None
    is_true_us_steam_lag: bool = False
    is_domestic_pool_drift: bool = False
    # V5.0 外盘变动动力学标签与日内极值回吐分差
    peak_reversal_pts: float = 0.0
    ext_move_regime: str = "STEADY_CONSENSUS"
    # V5.1 赔率本身四维定价指标（竞彩返还率、净水等效安全垫、薄垫高水诱盘标记、同场跨玩法印证分、外盘关键数字真实EV、隐含融合波动率）
    jclq_return_rate: float = 0.85
    juice_equiv_pts: float = 0.0
    is_thin_high_water_bait: bool = False
    cross_mkt_confirm_pts: float = 0.0
    mkt_key_ev: Optional[float] = None
    eff_sigma: Optional[float] = None
    # V5.2 同量纲近期状态升降势头、三分虚火泡沫、12档胜分差未调盘真滞后印证与黄金状态标记
    sl_form_edge_pts: Optional[float] = None
    tactical_edge_pts: Optional[float] = None
    sfc_stale_lag_flag: bool = False
    is_tactical_form_collapse: bool = False
    my_form_trend_pts: Optional[float] = None
    my_3p_bubble_pts: Optional[float] = None
    is_prime_form_no_bubble: bool = False
    # V5.3 大小分专属高分 GTD 复出上行暴雷敞口与对侧极限低水防线标记
    gtd_total_upside_pts: float = 0.0
    is_extreme_opp_water_guard: bool = False

    @property
    def is_vetoed(self) -> bool:
        return len(self.veto_reasons) > 0


@dataclass
class RecommendedTicket:
    mode: str  # SINGLE / PARLAY_2X1 / SFC_DUTCHING
    effective_odds: float
    joint_prob: float
    ev: float
    kelly_quarter: float
    tier: str  # A / B / C / D
    stake_units: float
    legs: List[CandidateLeg] = field(default_factory=list)
    sfc_dutch: Optional[DutchingEval] = None
    sfc_match_code: str = ""
    sfc_matchup: str = ""
    clv_redline: str = ""
    rationale: str = ""
    warnings: List[str] = field(default_factory=list)


def _compute_sharp_and_lag_profile(
    ctx: MatchMarketContext,
    market: str,
    side: str,
) -> Tuple[Optional[float], Optional[float], Optional[float], bool, bool]:
    """V4.4 提取我方方向的 (散户注单%, 大户资金%, 聪明钱超配差%, 是否美盘先行真滞后, 是否国内彩池孤立推盘)。"""
    t_pct: Optional[float] = None
    m_pct: Optional[float] = None
    sharp_diff: Optional[float] = None

    if ctx.ext_num_bets >= 500:
        if market in ("RFSF", "SF") and ctx.sp_home_ticket_pct is not None and ctx.sp_home_money_pct is not None:
            t_pct = float(ctx.sp_home_ticket_pct) if side == "home" else round(100.0 - float(ctx.sp_home_ticket_pct), 1)
            m_pct = float(ctx.sp_home_money_pct) if side == "home" else round(100.0 - float(ctx.sp_home_money_pct), 1)
            sharp_diff = round(m_pct - t_pct, 1)
        elif market == "DXF" and ctx.tot_over_ticket_pct is not None and ctx.tot_over_money_pct is not None:
            t_pct = float(ctx.tot_over_ticket_pct) if side == "over" else round(100.0 - float(ctx.tot_over_ticket_pct), 1)
            m_pct = float(ctx.tot_over_money_pct) if side == "over" else round(100.0 - float(ctx.tot_over_money_pct), 1)
            sharp_diff = round(m_pct - t_pct, 1)

    is_true_us_lag = False
    is_dom_drift = False
    if market == "RFSF" and ctx.ext_fair_spread_home is not None and math.isfinite(ctx.ext_fair_spread_home):
        move = ctx.ext_spread_move if (ctx.ext_spread_move is not None and math.isfinite(ctx.ext_spread_move)) else 0.0
        late_s = ctx.late_spread_steam if (ctx.late_spread_steam is not None and math.isfinite(ctx.late_spread_steam)) else 0.0
        jc_late = ctx.late_jclq_spread_move if (ctx.late_jclq_spread_move is not None and math.isfinite(ctx.late_jclq_spread_move)) else 0.0
        fav_move = (-move) if side == "home" else move
        fav_late = (-late_s) if side == "home" else late_s
        # 对买主胜有利的体彩单边异动是 jclq_spread 变大（主队少让分/多受让）；对买客胜有利是 jclq_spread 变小（主队多让分）
        full_jc_move = (
            float(ctx.spread_home) - float(ctx.open_jclq_spread)
            if (
                ctx.spread_home is not None
                and math.isfinite(ctx.spread_home)
                and ctx.open_jclq_spread is not None
                and math.isfinite(ctx.open_jclq_spread)
            )
            else 0.0
        )
        fav_jc_drift = max(
            jc_late if side == "home" else (-jc_late),
            full_jc_move if side == "home" else (-full_jc_move),
        )
        is_true_us_lag = (fav_late >= 0.6 and fav_jc_drift > -0.4) or (fav_move >= 1.2 and abs(jc_late) < 0.5)
        is_dom_drift = (abs(move) < 0.55 and abs(late_s) < 0.35 and fav_jc_drift >= 0.95)
    elif market == "DXF" and ctx.ext_fair_total is not None and math.isfinite(ctx.ext_fair_total):
        move = ctx.ext_total_move if (ctx.ext_total_move is not None and math.isfinite(ctx.ext_total_move)) else 0.0
        late_t = ctx.late_total_steam if (ctx.late_total_steam is not None and math.isfinite(ctx.late_total_steam)) else 0.0
        jc_late = ctx.late_jclq_total_move if (ctx.late_jclq_total_move is not None and math.isfinite(ctx.late_jclq_total_move)) else 0.0
        fav_move = move if side == "over" else (-move)
        fav_late = late_t if side == "over" else (-late_t)
        # 对买小分有利的体彩单边异动是 jclq_total 被国内散户追大顶高（jc_late > 0）；对买大分有利是 jc_late < 0
        full_jc_t_move = (
            float(ctx.total_line) - float(ctx.open_jclq_total)
            if (
                ctx.total_line is not None
                and math.isfinite(ctx.total_line)
                and ctx.open_jclq_total is not None
                and math.isfinite(ctx.open_jclq_total)
            )
            else 0.0
        )
        fav_jc_drift = max(
            (-jc_late) if side == "over" else jc_late,
            (-full_jc_t_move) if side == "over" else full_jc_t_move,
        )
        is_true_us_lag = (fav_late >= 0.6 and fav_jc_drift > -0.4) or (fav_move >= 1.5 and abs(jc_late) < 0.5)
        is_dom_drift = (abs(move) < 0.55 and abs(late_t) < 0.35 and fav_jc_drift >= 0.95)

    return t_pct, m_pct, sharp_diff, is_true_us_lag, is_dom_drift


def _is_valid_sp(sp: Optional[float]) -> bool:
    return sp is not None and math.isfinite(sp) and sp > 1.01


def _effective_tot_books_and_std(ctx: MatchMarketContext) -> Tuple[int, float, bool]:
    """提取大小分真实持牌开盘庄家数、总分跨庄离散度与是否处于多庄实盘监控模式。"""
    is_live_mb = (ctx.ext_n_tot_books > 0) or (ctx.ext_tot_source == "US")
    n_b = int(ctx.ext_n_tot_books) if ctx.ext_n_tot_books > 0 else int(ctx.ext_n_books or 1)
    b_std = float(ctx.ext_tot_book_std) if ctx.ext_n_tot_books > 0 else float(ctx.ext_book_std or 0.0)
    return n_b, b_std, is_live_mb


def _effective_sp_books_and_mode(ctx: MatchMarketContext) -> Tuple[int, bool]:
    """提取让分真实持牌开盘庄家数与是否处于多庄实盘监控模式（兼容历史单测 MultiBook(N家共识) 简写）。"""
    src_s = str(ctx.ext_source or "")
    m_mb = re.search(r"MultiBook\((\d+)家", src_s)
    if ctx.ext_sp_source == "US":
        return int(ctx.ext_n_books or 0), True
    if m_mb:
        parsed_n = int(m_mb.group(1))
        eff_n = int(ctx.ext_n_books) if int(ctx.ext_n_books or 0) > 1 else parsed_n
        return eff_n, True
    return int(ctx.ext_n_books or 1), False


def _compute_ext_total_dynamics(ctx: MatchMarketContext, side: str) -> Tuple[float, float, str]:
    """V5.3 计算大小分方向的外盘总分多时段变动动力学：(顺势总移盘 fav_move, 较日内极值反向回弹 peak_reversal_pts, 格局 regime)。"""
    if ctx.ext_fair_total is None or not math.isfinite(ctx.ext_fair_total):
        return 0.0, 0.0, "NO_EXT_LINE"
    cur_tot = float(ctx.ext_fair_total)
    move = float(ctx.ext_total_move) if (ctx.ext_total_move is not None and math.isfinite(ctx.ext_total_move)) else 0.0
    fav_move = move if side == "over" else (-move)
    late_t = float(ctx.late_total_steam) if (ctx.late_total_steam is not None and math.isfinite(ctx.late_total_steam)) else 0.0
    fav_late = late_t if side == "over" else (-late_t)
    short_tv = float(ctx.short_total_vel) if (ctx.short_total_vel is not None and math.isfinite(ctx.short_total_vel)) else 0.0
    fav_short = short_tv if side == "over" else (-short_tv)

    n_b, b_std, _ = _effective_tot_books_and_std(ctx)
    open_ref = float(ctx.ext_open_total) if (ctx.ext_open_total is not None and math.isfinite(ctx.ext_open_total)) else (cur_tot - move)
    peak_rev = 0.0
    if side == "under" and ctx.intraday_min_ext_tot is not None and math.isfinite(ctx.intraday_min_ext_tot):
        min_tot = float(ctx.intraday_min_ext_tot)
        if min_tot <= open_ref - 0.60 or (cur_tot - min_tot) >= 1.00:
            peak_rev = max(0.0, round(cur_tot - min_tot, 2))
    elif side == "over" and ctx.intraday_max_ext_tot is not None and math.isfinite(ctx.intraday_max_ext_tot):
        max_tot = float(ctx.intraday_max_ext_tot)
        if max_tot >= open_ref + 0.60 or (max_tot - cur_tot) >= 1.00:
            peak_rev = max(0.0, round(max_tot - cur_tot, 2))

    # 总分方差高于让分(sigma_T=18.8 vs 13.8)：凡美盘总分向反方向回升/下砸 >=0.50 分或临盘急退 >=0.65 分，一律定性为逆势飞刀！
    if fav_move <= -0.50 or fav_late <= -0.65 or fav_short <= -0.65:
        regime = "CONTRA_STEAM_KNIFE"
    elif peak_rev >= 0.90:
        regime = "PEAK_REVERSAL_BUYBACK"
    elif n_b >= 3 and b_std >= 0.95:
        regime = "SPLIT_BOOK_DIVERGENCE"
    elif (fav_move >= 0.85 or fav_late >= 0.55 or fav_short >= 0.45) and n_b >= 4 and b_std <= 0.60 and peak_rev <= 0.35:
        regime = "SYNC_STEAM_BREAKOUT"
    else:
        regime = "STEADY_CONSENSUS"
    return round(fav_move, 2), peak_rev, regime


def _classify_edge_and_vetoes_total(
    ctx: MatchMarketContext,
    side: str,  # over / under
    sp: float,
    opp_sp: Optional[float],
    blind_edge: Optional[float],
    ext_edge: Optional[float],
) -> Tuple[str, List[str], List[str]]:
    vetoes: List[str] = []
    warns: List[str] = []

    if not ctx.data_verified:
        vetoes.append("未核实权威基本面与盘口数据（严禁盲推）")
        return "UNVERIFIED", vetoes, warns

    # 1. 外围走势、多庄流动性与线差定性（顺势滞后 / 稳健错价 / 逆势接飞刀 / 平盘）
    has_ext = ctx.ext_fair_total is not None and math.isfinite(ctx.ext_fair_total)
    move = ctx.ext_total_move if (ctx.ext_total_move is not None and math.isfinite(ctx.ext_total_move)) else 0.0
    fav_ext = (ext_edge if side == "over" else -ext_edge) if ext_edge is not None else 0.0
    fav_move = move if side == "over" else -move
    late_t = ctx.late_total_steam if (ctx.late_total_steam is not None and math.isfinite(ctx.late_total_steam)) else 0.0
    fav_late = late_t if side == "over" else -late_t
    fav_blind = (blind_edge if side == "over" else -blind_edge) if blind_edge is not None else 0.0
    has_blind = blind_edge is not None and math.isfinite(blind_edge)
    n_tot_books, tot_std, is_live_mb_tot = _effective_tot_books_and_std(ctx)
    _, tot_peak_rev, tot_regime = _compute_ext_total_dynamics(ctx, side)

    # V5.3 早盘/午盘大小分多庄流动性硬门禁（防 13:20 尼克斯@太阳仅 3 家早盘庄开虚线提前锁单）
    if ctx.league == "NBA" and has_ext and is_live_mb_tot:
        if n_tot_books < 4 and ctx.hours_to_tip > 2.5:
            vetoes.append(f"外盘总分流动性不足禁区（当前仅{n_tot_books}家美盘开出总分<4家，早盘薄线极易随伤病出炉巨震）")
        elif n_tot_books < 5 and ctx.hours_to_tip > 6.5 and fav_ext < 3.6:
            vetoes.append(f"早午盘总分未开齐禁区（距开球{ctx.hours_to_tip:.1f}h仅{n_tot_books}家开盘<5家且线差<{3.6:.1f}分，须等主流庄开齐）")

    is_us_crash_vs_retail = (
        ctx.league == "NBA"
        and n_tot_books >= 5
        and tot_std <= 0.60
        and fav_ext >= 3.6
        and fav_move >= 1.2
    )

    edge_tag = "MODEL_ONLY"
    if has_ext:
        if tot_regime == "CONTRA_STEAM_KNIFE":
            edge_tag = "FALLING_KNIFE"
            if fav_late <= -0.65:
                vetoes.append(f"总分临盘逆向飞刀（停售前美盘总分逆向移动 {late_t:+.2f} 分，严禁逆势接盘）")
            elif ctx.short_total_vel is not None and ((ctx.short_total_vel if side == "over" else -ctx.short_total_vel) <= -0.65):
                vetoes.append(f"总分短线30分钟突发反抽飞刀（美盘近30m急动 {ctx.short_total_vel:+.2f} 分）")
            else:
                vetoes.append(f"外盘总分逆势走盘禁区（美盘总分较初盘反向移动 {move:+.2f} 分，严禁买进反走盘）")
        elif tot_peak_rev >= 1.00 and fav_ext < 3.8:
            edge_tag = "FALLING_KNIFE"
            vetoes.append(f"外盘总分探底回抽禁区（美盘总分较日内极值已反向回弹 {tot_peak_rev:.2f} 分，早盘垫子正被抹平）")
        elif fav_ext >= 1.5 and ((not has_blind) or fav_blind >= -0.45):
            # V5.3 全季 374 场样本外实证：无美盘顺向变盘背书的静态总分差(fav_move<0.5)命中率仅 40.7% (ROI -29.9%)，
            # 唯美盘真金白银顺向砸盘/拉盘(fav_move>=0.50 或 fav_late>=0.50)且体彩滞后时命中率跃升至 58.8%~60.0% (+1.8%~+3.0% 单腿正ROI)！
            edge_tag = "LAGGING_EDGE" if (fav_move >= 0.50 or fav_late >= 0.50) else "STABLE_EDGE"
        elif (
            ctx.league == "NBA"
            and n_tot_books >= 4
            and tot_std <= 0.60
            and fav_ext >= 3.2
            and (fav_move >= 0.50 or fav_late >= 0.50)
            and fav_blind >= -1.80
        ):
            edge_tag = "LAGGING_EDGE"
            warns.append(
                f"多庄总分顺势突破通道({n_tot_books}庄std={tot_std:.2f}/美盘顺向{fav_move:+.1f}分，启用+0.5分高安全垫)"
            )
        elif abs(fav_ext) <= 0.5:
            edge_tag = "FLAT_LINE"
        elif fav_ext <= -1.0:
            edge_tag = "DIVERGE"
            warns.append(f"外围主盘反向偏离 ({fav_ext:+.1f} 分)")
        elif has_blind and fav_blind < -0.45:
            edge_tag = "DIVERGE"
            warns.append(f"盲测总分反向背离 ({fav_blind:+.2f} 分)")
    else:
        warns.append("缺权威外围主盘对标（仅限独立定价参考）")

    # 2. V2.1 + V5.3 铁律：0 线差平盘高水诱盘 & 对侧 1.62 极限低水严防硬拦截
    if (not has_ext or abs(fav_ext) <= 0.5) and sp >= 1.74 and opp_sp is not None and opp_sp <= 1.66:
        edge_tag = "FLAT_SP_TRAP"
        vetoes.append(f"平盘高水诱盘禁区（0线差下竞彩低水{opp_sp:.2f}严防对侧，严禁贪高水{sp:.2f}）")
    elif opp_sp is not None and opp_sp <= 1.63 and sp >= 1.76 and not is_us_crash_vs_retail and fav_ext < 3.4:
        edge_tag = "FLAT_SP_TRAP"
        vetoes.append(f"体彩对侧极限低水严防禁区（对侧已压至{opp_sp:.2f}极低水防变盘且无5庄深砸背书，严禁贪{sp:.2f}高水）")

    # 3. V2.1 + V5.3 买【小分】前置红队一票否决禁区
    if side == "under":
        base = ctx.lg_team_ppg
        if (ctx.h_l5_opp_ppg is not None and ctx.h_l5_opp_ppg >= base + 7.5) or (
            ctx.h_season_opp_ppg is not None and ctx.h_season_opp_ppg >= base + 8.5
        ):
            vetoes.append(f"主队防线雪崩漏勺禁区（近5失{ctx.h_l5_opp_ppg}/全季失{ctx.h_season_opp_ppg} vs 基准{base:.1f}）")
        if (ctx.a_l5_opp_ppg is not None and ctx.a_l5_opp_ppg >= base + 7.5) or (
            ctx.a_season_opp_ppg is not None and ctx.a_season_opp_ppg >= base + 8.5
        ):
            vetoes.append(f"客队防线雪崩漏勺禁区（近5失{ctx.a_l5_opp_ppg}/全季失{ctx.a_season_opp_ppg} vs 基准{base:.1f}）")

        jc_sp_abs = abs(float(ctx.spread_home)) if (ctx.spread_home is not None and math.isfinite(ctx.spread_home)) else 0.0
        ex_sp_abs = (
            abs(float(ctx.ext_fair_spread_home))
            if (ctx.ext_fair_spread_home is not None and math.isfinite(ctx.ext_fair_spread_home))
            else 0.0
        )
        max_abs_sp = max(jc_sp_abs, ex_sp_abs)
        if max_abs_sp > 0:
            if jc_sp_abs > 0 and jc_sp_abs <= 3.0:
                warns.append(f"1-3分浅盘提示（让分{ctx.spread_home:+.1f}，留意末节战术犯规节奏）")
            if max_abs_sp >= 13.0:
                vetoes.append(f"13+分大深盘禁区（竞彩/美盘深让{max_abs_sp:.1f}分，垃圾时间撤防失控高危）")
            elif (
                max_abs_sp >= 11.0
                and ctx.total_line is not None
                and float(ctx.total_line) >= 228.0
                and (
                    (ctx.h_l5_opp_ppg is not None and ctx.h_l5_opp_ppg >= base + 5.8)
                    or (ctx.a_l5_opp_ppg is not None and ctx.a_l5_opp_ppg >= base + 5.8)
                )
                and fav_ext < 4.5
            ):
                vetoes.append(
                    f"高总分大让分+防线松动买小禁区（总分{ctx.total_line:.1f}>=228且深让{max_abs_sp:.1f}分叠加近5场失分偏高，垃圾时间互刷极易爆大）"
                )

        if (
            ctx.total_line is not None
            and ctx.h_l5_total_med is not None
            and ctx.a_l5_total_med is not None
            and ctx.h_l5_total_med > ctx.total_line
            and ctx.a_l5_total_med > ctx.total_line
            and opp_sp is not None
            and opp_sp <= 1.66
            and not is_us_crash_vs_retail
        ):
            vetoes.append(
                f"趋势与庄防双重背离（双L5中位{ctx.a_l5_total_med:.1f}/{ctx.h_l5_total_med:.1f}>{ctx.total_line}且庄低水{opp_sp:.2f}防大）"
            )
        elif (
            is_us_crash_vs_retail
            and ctx.total_line is not None
            and ctx.h_l5_total_med is not None
            and ctx.a_l5_total_med is not None
            and ctx.h_l5_total_med > ctx.total_line
            and ctx.a_l5_total_med > ctx.total_line
        ):
            warns.append(
                f"⚡散户买大顶高盘口而美盘{n_tot_books}庄同步暴跌{move:+.1f}分(真滞后+{fav_ext:.1f}分豁免L5中位背离)"
            )

        tot_gtd_up = float(ctx.home_gtd_total_upside_pts) + float(ctx.away_gtd_total_upside_pts)
        if tot_gtd_up >= 1.8 and fav_ext < 3.8:
            vetoes.append(
                f"高分攻击手GTD复出买小禁区（待定得分手潜在火线出战总分上行敞口+{tot_gtd_up:.1f}分，线差<{3.8:.1f}分严禁盲博小分）"
            )
        elif tot_gtd_up >= 1.0:
            warns.append(f"⚠️存在待定得分手GTD上行敞口(+{tot_gtd_up:.1f}分，买小门槛自动抬高)")

        # V4.3 精准校准：仅当【受让弱队(受让>=4.0分)或极端残阵(有效伤损>=3.2分)】打背靠背且(新伤净损 + 0.60*GTD敞口 >= 1.8分)时否决小分，
        # 既防住下午GTD未转Out的盲窗与35分惨案替补互刷，又绝不误杀强队轮休得分手的焦灼真小分！
        is_a_b2b = bool(ctx.away_b2b or "客" in ctx.b2b_tag or "双B2B" in ctx.b2b_tag)
        is_h_b2b = bool(ctx.home_b2b or "主" in ctx.b2b_tag or "双B2B" in ctx.b2b_tag)
        jc_sp_h = float(ctx.spread_home) if (ctx.spread_home is not None and math.isfinite(ctx.spread_home)) else 0.0
        ex_sp_h = (
            float(ctx.ext_fair_spread_home)
            if (ctx.ext_fair_spread_home is not None and math.isfinite(ctx.ext_fair_spread_home))
            else jc_sp_h
        )
        away_dog_pts = max(-jc_sp_h, -ex_sp_h)
        home_dog_pts = max(jc_sp_h, ex_sp_h)
        a_eff_loss = ctx.away_fresh_injury_loss_pts + 0.60 * ctx.away_gtd_exposure_pts
        h_eff_loss = ctx.home_fresh_injury_loss_pts + 0.60 * ctx.home_gtd_exposure_pts
        if is_a_b2b and a_eff_loss >= 1.8 and (away_dog_pts >= 4.0 or a_eff_loss >= 3.2):
            vetoes.append(
                f"背靠背核心残阵买小禁区（客队受让+{away_dog_pts:.1f}分B2B且有效伤损-{a_eff_loss:.1f}分>=1.8分，防线易崩盘致惨案替补互刷）"
            )
        if is_h_b2b and h_eff_loss >= 1.8 and (home_dog_pts >= 4.0 or h_eff_loss >= 3.2):
            vetoes.append(
                f"背靠背核心残阵买小禁区（主队受让+{home_dog_pts:.1f}分B2B且有效伤损-{h_eff_loss:.1f}分>=1.8分，防线易崩盘致惨案替补互刷）"
            )

        # V3.1 新增：双高罚球率（双方 FTr >= 27.0%）+ 中浅盘（|让分| <= 5.5）买小护盾
        if (
            ctx.h_ftr_pct is not None
            and ctx.a_ftr_pct is not None
            and ctx.h_ftr_pct >= 27.0
            and ctx.a_ftr_pct >= 27.0
            and ctx.spread_home is not None
            and abs(ctx.spread_home) <= 5.5
        ):
            if fav_ext < 3.0:
                vetoes.append(
                    f"双高罚球率买小禁区（主FTr={ctx.h_ftr_pct:.1f}%/客FTr={ctx.a_ftr_pct:.1f}%>=27%且中浅盘{ctx.spread_home:+.1f}，买小须>=3.0分滞后护城河）"
                )
            else:
                warns.append(f"双高罚球率+中浅盘（已达{fav_ext:+.1f}分滞后护城河，仍须警惕末节点球）")

    # 4. V2.1 买【大分】前置红队一票否决禁区
    if side == "over":
        if ctx.creator_wipeout_flag:
            vetoes.append("创造者全灭便秘禁区（核心持球组织大面积缺阵）")
        if (
            ctx.total_line is not None
            and ctx.h_l5_total_med is not None
            and ctx.a_l5_total_med is not None
            and ctx.h_l5_total_med < ctx.total_line
            and ctx.a_l5_total_med < ctx.total_line
            and opp_sp is not None
            and opp_sp <= 1.66
        ):
            vetoes.append(
                f"趋势与庄防双重背离（双L5中位{ctx.a_l5_total_med:.1f}/{ctx.h_l5_total_med:.1f}<{ctx.total_line}且庄低水{opp_sp:.2f}防小）"
            )

    if ctx.hours_to_tip > 12.0:
        warns.append(f"距开赛 {ctx.hours_to_tip:.1f}h（>12h 薄流动性早盘，停售前须双向CLV核盘）")

    return edge_tag, vetoes, warns


def _compute_ext_spread_dynamics(ctx: MatchMarketContext, side: str) -> Tuple[float, float, str]:
    """V5.0 计算我方让分/独赢方向的外盘多时段变动动力学：(顺势总移盘 fav_move, 较日内极值回吐幅度 peak_reversal_pts, 变盘格局标签 regime)。

    - `side == 'home'` 时：外盘主让越负对我方越有利，日内最有利极值为 `min(open_sp, intraday_min_ext_sp, fair_sp_now)`，
      若当前 `fair_sp_now` 较日内最深极值往回退（变大），`peak_reversal_pts = fair_sp_now - best_home_sp > 0`；
    - `side == 'away'` 时：外盘主让越正对我方越有利，日内最有利极值为 `max(open_sp, intraday_max_ext_sp, fair_sp_now)`，
      若当前 `fair_sp_now` 较日内最浅极值往回退（变小），`peak_reversal_pts = best_away_sp - fair_sp_now > 0`。
    """
    if ctx.ext_fair_spread_home is None or not math.isfinite(ctx.ext_fair_spread_home):
        return 0.0, 0.0, "NO_EXT_LINE"
    cur_sp = float(ctx.ext_fair_spread_home)
    move = float(ctx.ext_spread_move) if (ctx.ext_spread_move is not None and math.isfinite(ctx.ext_spread_move)) else 0.0
    fav_move = (-move) if side == "home" else move
    late_s = float(ctx.late_spread_steam) if (ctx.late_spread_steam is not None and math.isfinite(ctx.late_spread_steam)) else 0.0
    fav_late = (-late_s) if side == "home" else late_s
    short_v = float(ctx.short_spread_vel) if (ctx.short_spread_vel is not None and math.isfinite(ctx.short_spread_vel)) else 0.0
    fav_short = (-short_v) if side == "home" else short_v

    cands = [cur_sp]
    open_ref = float(ctx.ext_open_spread_home) if (ctx.ext_open_spread_home is not None and math.isfinite(ctx.ext_open_spread_home)) else cur_sp
    peak_rev = 0.0
    if side == "home" and ctx.intraday_min_ext_sp is not None and math.isfinite(ctx.intraday_min_ext_sp):
        min_sp = float(ctx.intraday_min_ext_sp)
        # 仅当日内真实打出过超出初盘 >=0.8 分的深盘极值后又反向买回回吐，才判定为『冲高回落反扑』
        if min_sp <= open_ref - 0.80:
            peak_rev = max(0.0, round(cur_sp - min_sp, 2))
    elif side == "away" and ctx.intraday_max_ext_sp is not None and math.isfinite(ctx.intraday_max_ext_sp):
        max_sp = float(ctx.intraday_max_ext_sp)
        if max_sp >= open_ref + 0.80:
            peak_rev = max(0.0, round(max_sp - cur_sp, 2))

    if fav_move <= -1.0 or fav_late <= -1.0 or fav_short <= -0.85:
        regime = "CONTRA_STEAM_KNIFE"
    elif peak_rev >= 0.75:
        regime = "PEAK_REVERSAL_BUYBACK"
    elif ctx.ext_n_books >= 3 and ctx.ext_book_std >= 0.90:
        regime = "SPLIT_BOOK_DIVERGENCE"
    elif (fav_move >= 0.75 or fav_late >= 0.55 or fav_short >= 0.45) and ctx.ext_n_books >= 3 and ctx.ext_book_std <= 0.40 and peak_rev <= 0.35:
        regime = "SYNC_STEAM_BREAKOUT"
    else:
        regime = "STEADY_CONSENSUS"
    return round(fav_move, 2), peak_rev, regime


def _classify_edge_and_vetoes_spread(
    ctx: MatchMarketContext,
    side: str,  # home / away
    sp: float,
    opp_sp: Optional[float],
    blind_edge: Optional[float],
    ext_edge: Optional[float],
) -> Tuple[str, List[str], List[str]]:
    """让分盘口的顺势错价/逆势飞刀/平盘诱盘检查。

    注：spread_home 为主队视角（越负表示主队越强）。
    对我方有利线差：
    - 买让分主胜：希望竞彩给主队的让分比外围更浅（即 jclq_sp > ext_fair_sp，例如竞彩 -3.5 vs 外围 -5.5 => 赚 +2.0 分）
    - 买让分客胜：希望竞彩给主队的让分比外围更深（即 jclq_sp < ext_fair_sp，例如竞彩 -6.5 vs 外围 -4.5 => 客队多拿 +2.0 分）
    """
    vetoes: List[str] = []
    warns: List[str] = []

    if not ctx.data_verified:
        vetoes.append("未核实权威基本面与盘口数据（严禁盲推）")
        return "UNVERIFIED", vetoes, warns

    has_ext = ctx.ext_fair_spread_home is not None and math.isfinite(ctx.ext_fair_spread_home)
    move = ctx.ext_spread_move if (ctx.ext_spread_move is not None and math.isfinite(ctx.ext_spread_move)) else 0.0
    # move < 0 代表主队越来越受捧；买主胜时顺势为 -move > 0，买客胜时顺势为 +move > 0
    fav_ext = ext_edge if ext_edge is not None else 0.0
    fav_move = (-move) if side == "home" else move
    late_s = ctx.late_spread_steam if (ctx.late_spread_steam is not None and math.isfinite(ctx.late_spread_steam)) else 0.0
    fav_late = (-late_s) if side == "home" else late_s
    fav_blind = blind_edge if blind_edge is not None else 0.0
    n_sp_books, is_live_mb_sp = _effective_sp_books_and_mode(ctx)
    _, peak_rev, move_regime = _compute_ext_spread_dynamics(ctx, side)

    # V5.3.2 NBA 让分多庄流动性硬门禁：严禁前序比赛未完时仅 1~2 家影子初线(如 Cons 单庄)提前触发“一缺一/B预案”报警
    if ctx.league == "NBA" and has_ext and is_live_mb_sp and n_sp_books < 3 and ctx.hours_to_tip > 1.5:
        vetoes.append(
            f"外盘让分流动性不足禁区（当前仅{n_sp_books}家美庄开出让分<3家，主流大庄DK/FD未齐前严禁单庄影子初线触发买点）"
        )

    edge_tag = "MODEL_ONLY"
    if has_ext:
        if move_regime == "CONTRA_STEAM_KNIFE":
            edge_tag = "FALLING_KNIFE"
            if fav_late <= -1.0:
                vetoes.append(f"让分临盘逆向飞刀（停售前外围让分逆向急动 {late_s:+.1f} 分）")
            elif (ctx.short_spread_vel is not None) and (((-ctx.short_spread_vel) if side == "home" else ctx.short_spread_vel) <= -0.85):
                vetoes.append(f"让分短线30分钟突发跳水飞刀（外围近30m急退 {ctx.short_spread_vel:+.2f} 分）")
            else:
                vetoes.append(f"让分逆势接飞刀（外围让分向反方向移动 {move:+.1f} 分）")
        elif peak_rev >= 1.35 and fav_ext < 2.0:
            edge_tag = "FALLING_KNIFE"
            vetoes.append(f"外盘冲高回落买盘反扑禁区（外盘较日内极值已向反方向回吐 {peak_rev:.2f} 分，薄垫 <2.0 分极易隔夜抹平）")
        elif fav_ext >= 1.0 and fav_blind >= -0.45:
            edge_tag = "LAGGING_EDGE" if (fav_move >= 0.5 or fav_late >= 0.6) else "STABLE_EDGE"
        elif fav_ext >= 1.5 and fav_blind >= -0.75:
            edge_tag = "LAGGING_EDGE" if (fav_move >= 0.5 or fav_late >= 0.6) else "STABLE_EDGE"
        elif (
            ctx.league == "NBA"
            and ctx.ext_n_books >= 4
            and ctx.ext_book_std <= 0.35
            and fav_ext >= 2.8
            and fav_blind >= -1.5
        ):
            edge_tag = "LAGGING_EDGE" if (fav_move >= 0.5 or fav_late >= 0.6) else "STABLE_EDGE"
            warns.append(
                f"多庄强共识({ctx.ext_n_books}庄std={ctx.ext_book_std:.2f})彩池失衡通道(盲测微偏{fav_blind:+.1f}分，启用+1.0分高安全垫)"
            )
        elif abs(fav_ext) <= 0.5:
            edge_tag = "FLAT_LINE"
        elif fav_ext <= -1.0:
            edge_tag = "DIVERGE"
            warns.append(f"外围让分反向偏离 ({fav_ext:+.1f} 分)")
    else:
        warns.append("缺权威外围主盘对标")

    if (not has_ext or abs(fav_ext) <= 0.5) and sp >= 1.74 and opp_sp is not None and opp_sp <= 1.66:
        edge_tag = "FLAT_SP_TRAP"
        vetoes.append(f"让分平盘高水诱盘禁区（0线差下竞彩低水{opp_sp:.2f}严防对侧，严禁贪高水{sp:.2f}）")
    elif fav_ext < 2.0 and sp >= 1.78 and opp_sp is not None and opp_sp <= 1.62:
        # V5.1 对称赔率铁律：体彩将对侧砍至 <=1.62 极限低水（如 1.60 vs 1.81）代表风控台正极限严防对侧即将调盘，未满2.0分真错价严禁接高水飞刀
        edge_tag = "FLAT_SP_TRAP"
        vetoes.append(f"体彩对侧极限砍水严防禁区（对侧已压至{opp_sp:.2f}极限低水防调盘，线差<{2.0:.1f}分严禁贪{sp:.2f}高水诱盘）")

    # V3.2 新增：21:36 停售至次日开球的隔夜盲窗 GTD 核心缺阵风险硬拦截 + V3.3 对手 GTD 看涨期权识别
    my_gtd_exp = ctx.home_gtd_exposure_pts if side == "home" else ctx.away_gtd_exposure_pts
    opp_gtd_exp = ctx.away_gtd_exposure_pts if side == "home" else ctx.home_gtd_exposure_pts
    net_opp_opt = max(0.0, opp_gtd_exp - my_gtd_exp)
    if my_gtd_exp >= 3.2 and fav_ext < 3.0:
        vetoes.append(f"隔夜GTD盲窗高危禁区（我方核心挂GTD潜在战力敞口-{my_gtd_exp:.1f}分，线差<{3.0:.1f}分不足以对冲隔夜休战风险）")
    elif my_gtd_exp >= 1.5:
        warns.append(f"我方主力挂GTD隔夜盲窗敞口-{my_gtd_exp:.1f}分（已调高预测标准差）")
    elif net_opp_opt >= 1.5:
        warns.append(f"🎁 对手核心挂GTD隔夜免费看涨期权(若休战预计利好我方+{net_opp_opt:.1f}分)")

    if ctx.ext_n_books >= 2 and ctx.ext_book_std >= 1.0:
        warns.append(f"外围庄家间存在分歧(std={ctx.ext_book_std:.2f}分)")
    if peak_rev >= 0.75:
        warns.append(f"⚠️外盘冲高回落预警(较日内极值已反向回吐{peak_rev:.2f}分，门槛+0.5分)")
    elif move_regime == "SYNC_STEAM_BREAKOUT":
        warns.append(f"🚀外盘{ctx.ext_n_books}庄同步单边突破(顺势{fav_move:+.2f}分/零回吐)")

    # V4.0 新增：非 NBA 跨联赛背靠背 + 连败豪门暗雷提示（如欧篮联 24h 跨国 B2B 且近期状态低迷的热门让分方）
    my_is_b2b = (
        (ctx.home_b2b or "主" in ctx.b2b_tag or "双B2B" in ctx.b2b_tag)
        if side == "home"
        else (ctx.away_b2b or "客" in ctx.b2b_tag or "双B2B" in ctx.b2b_tag)
    )
    my_streak = (
        (ctx.home_streak_min if ctx.home_streak_min is not None else ctx.home_recent_streak)
        if side == "home"
        else (ctx.away_streak_min if ctx.away_streak_min is not None else ctx.away_recent_streak)
    )
    my_giving_pts = (ctx.spread_home is not None) and ((ctx.spread_home < -1.0 and side == "home") or (ctx.spread_home > 1.0 and side == "away"))
    if ctx.league != "NBA" and my_is_b2b and my_giving_pts and my_streak <= -2 and fav_ext < 3.5:
        vetoes.append(f"非NBA跨赛背靠背连败让分暗雷（我方B2B且近期{abs(my_streak)}连败仍让分，爆冷高危）")

    if ctx.hours_to_tip > 12.0:
        warns.append(f"距开赛 {ctx.hours_to_tip:.1f}h（>12h 早盘，停售前须复核）")

    return edge_tag, vetoes, warns


def evaluate_match_legs(ctx: MatchMarketContext) -> List[CandidateLeg]:
    """对单场比赛枚举所有有效玩法（SF / RFSF / DXF）并计算校准概率、EV 与前置红队否决。"""
    legs: List[CandidateLeg] = []
    matchup = f"{ctx.away_team}@{ctx.home_team}"

    # V5.1 外盘『独赢 + 让分』联立反解单场期权隐含波动率 sigma_mkt（35% 市场隐含波动率 + 65% 模型异方差波动率）
    imp_sig = solve_market_implied_sigma(
        ctx.ext_fair_spread_home,
        ctx.ext_home_win_prob,
        df_margin=ctx.df_margin,
        min_sigma=(8.5 if ctx.league != "NBA" else 10.5),
        max_sigma=(14.8 if ctx.league != "NBA" else 16.8),
    )
    sigma_m_eff = round(0.65 * float(ctx.sigma_margin) + 0.35 * float(imp_sig), 3) if imp_sig is not None else float(ctx.sigma_margin)

    # 1. 胜负（SF）
    if ctx.mu_margin_cal is not None and math.isfinite(ctx.mu_margin_cal):
        p_home, p_away = margin_to_moneyline_probs(ctx.mu_margin_cal, sigma_m_eff, ctx.df_margin)
        blind_m = ctx.mu_margin_blind

        for side, sp, opp_sp, p_win, pick_code, label in [
            ("home", ctx.sf_home_sp, ctx.sf_away_sp, p_home, "SF_HOME", f"{ctx.home_team}胜(主)"),
            ("away", ctx.sf_away_sp, ctx.sf_home_sp, p_away, "SF_AWAY", f"{ctx.away_team}胜(客)"),
        ]:
            if not _is_valid_sp(sp):
                continue
            ev = p_win * sp - 1.0
            kelly = max(0.0, ev / (sp - 1.0)) if sp > 1.0 else 0.0
            vetoes: List[str] = []
            warns: List[str] = []
            if not ctx.data_verified:
                vetoes.append("未核实权威基本面与盘口数据（严禁盲推）")
                tag = "UNVERIFIED"
            else:
                move = ctx.ext_spread_move or 0.0
                fav_move = (-move) if side == "home" else move
                if ctx.ext_home_win_prob is not None and math.isfinite(ctx.ext_home_win_prob):
                    ext_p = ctx.ext_home_win_prob if side == "home" else (1.0 - ctx.ext_home_win_prob)
                    prob_edge = ext_p - (1.0 / sp)
                    if _is_valid_sp(opp_sp):
                        try:
                            jclq_imp_p = devig_two_way(float(sp), float(opp_sp), method="proportional").prob_a
                        except ValueError:
                            jclq_imp_p = min(0.98, (1.0 / float(sp)) / 1.135)
                    else:
                        jclq_imp_p = min(0.98, (1.0 / float(sp)) / 1.135)
                    devig_diff = ext_p - jclq_imp_p
                    if fav_move <= -1.5:
                        tag = "FALLING_KNIFE"
                        vetoes.append(f"胜负逆势接飞刀（外围让分反向移动 {move:+.1f} 分）")
                    elif prob_edge >= 0.015:
                        tag = "LAGGING_EDGE" if fav_move >= 0.5 else "STABLE_EDGE"
                    elif devig_diff <= -0.06:
                        tag = "DIVERGE"
                        warns.append(f"外围去水胜率显著低于竞彩隐含胜率（差 {devig_diff*100:+.1f}%）")
                    else:
                        tag = "FLAT_LINE"
                else:
                    tag = "MODEL_ONLY"
                    warns.append("缺外围 Moneyline 对标")
                if ctx.hours_to_tip > 12.0:
                    warns.append(f"距开赛 {ctx.hours_to_tip:.1f}h 早盘")

            _, sf_peak_rev, sf_regime = _compute_ext_spread_dynamics(ctx, side)
            legs.append(
                CandidateLeg(
                    code=ctx.code,
                    league=ctx.league,
                    matchup=matchup,
                    market="SF",
                    pick_code=pick_code,
                    pick_label=label,
                    line=0.0,
                    sp=float(sp),
                    opp_sp=float(opp_sp) if _is_valid_sp(opp_sp) else None,
                    model_prob=float(p_win),
                    fair_odds=1.0 / max(p_win, 1e-6),
                    ev=float(ev),
                    kelly_full=float(kelly),
                    blind_edge_pts=(blind_m if side == "home" else -blind_m) if blind_m is not None else None,
                    ext_edge_pts=(
                        (ctx.ext_home_win_prob - 1.0 / sp) * 100.0
                        if (side == "home" and ctx.ext_home_win_prob is not None)
                        else ((1.0 - ctx.ext_home_win_prob - 1.0 / sp) * 100.0 if ctx.ext_home_win_prob is not None else None)
                    ),
                    edge_tag=tag,
                    veto_reasons=vetoes,
                    warnings=warns,
                    cutoff_cst=ctx.cutoff_cst,
                    ext_ref_line=ctx.ext_fair_spread_home,
                    single_allowed=("SF" in ctx.single_allowed_markets),
                    ext_n_books=ctx.ext_n_books,
                    ext_book_std=ctx.ext_book_std,
                    opp_gtd_option_pts=max(
                        0.0,
                        (ctx.away_gtd_exposure_pts - ctx.home_gtd_exposure_pts)
                        if side == "home"
                        else (ctx.home_gtd_exposure_pts - ctx.away_gtd_exposure_pts),
                    ),
                    peak_reversal_pts=sf_peak_rev,
                    ext_move_regime=sf_regime,
                )
            )

    # 2. 让分胜负（RFSF）
    if ctx.mu_margin_cal is not None and ctx.spread_home is not None and math.isfinite(ctx.spread_home):
        sp_h = float(ctx.spread_home)
        for side, sp, opp_sp, pick_code, label in [
            ("home", ctx.rfsf_home_sp, ctx.rfsf_away_sp, "RFSF_HOME", f"{ctx.home_team}{sp_h:+.1f}(主)"),
            ("away", ctx.rfsf_away_sp, ctx.rfsf_home_sp, "RFSF_AWAY", f"{ctx.away_team}{-sp_h:+.1f}(客)"),
        ]:
            if not _is_valid_sp(sp):
                continue
            ev_res = evaluate_spread_bet(
                ctx.mu_margin_cal,
                sigma_m_eff,
                sp_h,
                side,
                float(sp),
                ctx.df_margin,
                key_number_calibration=(ctx.league == "NBA"),
            )
            # 对我方有利的盲测分差优势：主队需 margin + sp_h > 0；客队需 -(margin + sp_h) > 0
            blind_edge = None
            if ctx.mu_margin_blind is not None and math.isfinite(ctx.mu_margin_blind):
                blind_edge = (ctx.mu_margin_blind + sp_h) if side == "home" else -(ctx.mu_margin_blind + sp_h)
            ext_edge = None
            mkt_key_ev: Optional[float] = None
            if ctx.ext_fair_spread_home is not None and math.isfinite(ctx.ext_fair_spread_home):
                ext_edge = (sp_h - ctx.ext_fair_spread_home) if side == "home" else (ctx.ext_fair_spread_home - sp_h)
                mkt_eval = evaluate_spread_bet(
                    -float(ctx.ext_fair_spread_home),
                    sigma_m_eff,
                    sp_h,
                    side,
                    float(sp),
                    ctx.df_margin,
                    key_number_calibration=(ctx.league == "NBA"),
                )
                mkt_key_ev = round(float(mkt_eval.ev), 5)

            intr_eval = analyze_jclq_spread_intrinsic_odds(
                sp_h, ctx.rfsf_home_sp, ctx.rfsf_away_sp, side, sigma_eff=sigma_m_eff, df_margin=ctx.df_margin
            )
            cm_confirm = analyze_cross_market_sf_rfsf(
                sp_h, ctx.rfsf_home_sp, ctx.rfsf_away_sp, ctx.sf_home_sp, ctx.sf_away_sp,
                side, sigma_eff=sigma_m_eff, df_margin=ctx.df_margin,
            )

            tag, vetoes, warns = _classify_edge_and_vetoes_spread(ctx, side, float(sp), opp_sp, blind_edge, ext_edge)
            t_pct, m_pct, sh_diff, us_lag, dom_drift = _compute_sharp_and_lag_profile(ctx, "RFSF", side)
            _, rf_peak_rev, rf_regime = _compute_ext_spread_dynamics(ctx, side)
            _, sfc_cov_p = analyze_sfc_implied_cover(ctx.sfc_sp_map, sp_h, side)
            sfc_stale_lag = bool((ext_edge or 0.0) >= 1.5 and sfc_cov_p is not None and sfc_cov_p < 0.50)
            inj_adj_h = float(ctx.away_fresh_injury_loss_pts or 0.0) - float(ctx.home_fresh_injury_loss_pts or 0.0)
            my_sl_net: Optional[float] = None
            if ctx.sl_net_diff_l8 is not None and math.isfinite(ctx.sl_net_diff_l8):
                sl_h_adj = float(ctx.sl_net_diff_l8) + inj_adj_h
                my_sl_net = round(sl_h_adj if side == "home" else -sl_h_adj, 2)
            my_trend: Optional[float] = None
            if ctx.form_trend_diff is not None and math.isfinite(ctx.form_trend_diff):
                tr_h = float(ctx.form_trend_diff) + inj_adj_h
                my_trend = round(tr_h if side == "home" else -tr_h, 2)
            my_bub: Optional[float] = None
            if ctx.three_pt_bubble_diff is not None and math.isfinite(ctx.three_pt_bubble_diff):
                my_bub = round(float(ctx.three_pt_bubble_diff) if side == "home" else -float(ctx.three_pt_bubble_diff), 2)
            my_rec_wr = ctx.home_recent_win_rate if side == "home" else ctx.away_recent_win_rate
            prime_form = bool(
                my_trend is not None and my_bub is not None
                and my_trend >= -1.8
                and my_bub <= 2.5
                and (my_rec_wr is None or my_rec_wr >= 0.45)
            )
            # 真崩盘必须同时满足『较自身长期断崖下滑』且『当前近8场绝对战力已无优势(my_sl_net < 2.0)』，杜绝误杀骑士/凯尔特人等长期+11分回落至+8分的顶级豪门！
            form_slump_or_bubble = bool(
                (my_trend is not None and my_trend < -2.4 and (my_sl_net is None or my_sl_net < 2.0))
                or (my_bub is not None and my_bub > 2.8 and (my_sl_net is None or my_sl_net < 3.5))
            )

            # V5.2.1 区分『庄家偏水真诱盘』与『国内散户扎堆追热门买歪封闭彩池送出的温和升水红利（如 1.75 vs 1.65）』：
            # 若仅属温和偏水(对侧 >=1.64、我方 <=1.76，非 1.60 vs 1.81 极限砍水)，且美盘稳守 >=+0.95 分正向垫子零回撤、
            # 纯盲测强撑 >=+3.0 分、我方近期真状态碾压(近8胜率>=62.5%且净效优>=+5.0、零状态崩盘)，同时并非散户扎堆我方(我方注单<=45%或已识别国内孤立推盘)，
            # 则属于散户追热门被动抬高我方赔率的正向溢价，绝非诱盘！
            is_retail_contra_value = bool(
                opp_sp is not None
                and float(opp_sp) >= 1.64
                and float(sp) <= 1.76
                and ext_edge is not None
                and ext_edge >= 0.95
                and rf_regime != "PEAK_REVERSAL_BUYBACK"
                and rf_peak_rev < 0.35
                and blind_edge is not None
                and blind_edge >= 3.0
                and not form_slump_or_bubble
                and (
                    (my_sl_net is not None and my_sl_net >= 5.0)
                    or (
                        ctx.home_recent_net is not None
                        and ctx.away_recent_net is not None
                        and ((ctx.home_recent_net - ctx.away_recent_net) if side == "home" else (ctx.away_recent_net - ctx.home_recent_net)) >= 8.0
                    )
                )
                and my_rec_wr is not None
                and my_rec_wr >= 0.625
                and (dom_drift or t_pct is None or (t_pct <= 45.0 and (sh_diff is None or sh_diff >= -2.0)))
            )
            thin_bait = bool(
                intr_eval is not None
                and intr_eval.is_asymmetric_high_water_bait
                and (ext_edge is None or ext_edge < 1.35)
                and not us_lag
                and not dom_drift
                and not is_retail_contra_value
                and cm_confirm < 0.80
            )
            if thin_bait:
                warns.append(f"⚠️薄垫偏高水警示(竞彩{float(sp):.2f}vs对侧{float(opp_sp or 0):.2f}低水设防，线差<{1.35:.2f}分)")
            elif is_retail_contra_value or (dom_drift and intr_eval is not None and intr_eval.is_asymmetric_high_water_bait):
                warns.append(f"💎散户追对侧买歪封闭彩池升水红利(竞彩{float(sp):.2f}高赔+美盘稳守+{ext_edge or 0.0:.2f}分垫)")
            elif intr_eval is not None and intr_eval.is_symmetric_low_vig:
                warns.append(f"💎竞彩对称高返还率红利({intr_eval.return_rate*100:.1f}%, 等效+{intr_eval.juice_equiv_pts:.2f}分)")
            if cm_confirm >= 1.20:
                warns.append(f"🔗同场竞彩SF独赢已先行认同(+{cm_confirm:.1f}分内部交叉印证)")
            if sh_diff is not None and sh_diff >= 12.0:
                warns.append(f"💰外盘聪明钱加持(注单{t_pct:.0f}%/资金{m_pct:.0f}%, 资金超配+{sh_diff:.0f}%)")
            elif t_pct is not None and sh_diff is not None and t_pct >= 68.0 and sh_diff <= -15.0:
                warns.append(f"⚠️散户热捧而大户资金逆流(注单{t_pct:.0f}%/资金{m_pct:.0f}%, 门槛+0.5分防诱盘)")
            if us_lag:
                warns.append("⚡美盘先行变盘真滞后(体彩尚未跟进)")
            if prime_form and (ext_edge or 0.0) >= 1.5:
                warns.append(f"✅真状态在线零三分泡沫(势头{my_trend:+.1f}/运气泡沫{my_bub:+.1f})")
            elif form_slump_or_bubble:
                warns.append(f"⚠️状态掉队或三分虚火预警(势头{my_trend or 0.0:+.1f}/三分泡沫{my_bub or 0.0:+.1f})")
            if sfc_stale_lag:
                warns.append(f"🎯体彩12档胜分差仍滞留早盘({sfc_cov_p*100:.1f}%)印证美盘真突破")
            legs.append(
                CandidateLeg(
                    code=ctx.code,
                    league=ctx.league,
                    matchup=matchup,
                    market="RFSF",
                    pick_code=pick_code,
                    pick_label=label,
                    line=sp_h,
                    sp=float(sp),
                    opp_sp=float(opp_sp) if _is_valid_sp(opp_sp) else None,
                    model_prob=ev_res.eff_win_prob,
                    fair_odds=ev_res.fair_odds,
                    ev=ev_res.ev,
                    kelly_full=ev_res.kelly_full,
                    blind_edge_pts=blind_edge,
                    ext_edge_pts=ext_edge,
                    edge_tag=tag,
                    veto_reasons=vetoes,
                    warnings=warns,
                    cutoff_cst=ctx.cutoff_cst,
                    ext_ref_line=ctx.ext_fair_spread_home,
                    single_allowed=("RFSF" in ctx.single_allowed_markets),
                    ext_n_books=ctx.ext_n_books,
                    ext_book_std=ctx.ext_book_std,
                    opp_gtd_option_pts=max(
                        0.0,
                        (ctx.away_gtd_exposure_pts - ctx.home_gtd_exposure_pts)
                        if side == "home"
                        else (ctx.home_gtd_exposure_pts - ctx.away_gtd_exposure_pts),
                    ),
                    ticket_pct=t_pct,
                    money_pct=m_pct,
                    sharp_money_diff_pct=sh_diff,
                    is_true_us_steam_lag=us_lag,
                    is_domestic_pool_drift=dom_drift,
                    peak_reversal_pts=rf_peak_rev,
                    ext_move_regime=rf_regime,
                    jclq_return_rate=intr_eval.return_rate if intr_eval else 0.85,
                    juice_equiv_pts=intr_eval.juice_equiv_pts if intr_eval else 0.0,
                    is_thin_high_water_bait=thin_bait,
                    cross_mkt_confirm_pts=cm_confirm,
                    mkt_key_ev=mkt_key_ev,
                    eff_sigma=sigma_m_eff,
                    sfc_stale_lag_flag=sfc_stale_lag,
                    is_tactical_form_collapse=form_slump_or_bubble,
                    my_form_trend_pts=my_trend,
                    my_3p_bubble_pts=my_bub,
                    is_prime_form_no_bubble=prime_form,
                )
            )

    # 3. 大小分（DXF）
    if ctx.mu_total_cal is not None and ctx.total_line is not None and math.isfinite(ctx.total_line):
        t_line = float(ctx.total_line)
        for side, sp, opp_sp, pick_code, label in [
            ("over", ctx.dxf_over_sp, ctx.dxf_under_sp, "DXF_OVER", f"大{t_line:.1f}"),
            ("under", ctx.dxf_under_sp, ctx.dxf_over_sp, "DXF_UNDER", f"小{t_line:.1f}"),
        ]:
            if not _is_valid_sp(sp):
                continue
            ev_res = evaluate_total_bet(ctx.mu_total_cal, ctx.sigma_total, t_line, side, float(sp), ctx.df_total)
            blind_edge = (ctx.mu_total_blind - t_line) if (ctx.mu_total_blind is not None and math.isfinite(ctx.mu_total_blind)) else None
            ext_edge = (ctx.ext_fair_total - t_line) if (ctx.ext_fair_total is not None and math.isfinite(ctx.ext_fair_total)) else None
            tag, vetoes, warns = _classify_edge_and_vetoes_total(ctx, side, float(sp), opp_sp, blind_edge, ext_edge)
            t_pct, m_pct, sh_diff, us_lag, dom_drift = _compute_sharp_and_lag_profile(ctx, "DXF", side)
            if sh_diff is not None and sh_diff >= 12.0:
                warns.append(f"💰外盘聪明钱加持(注单{t_pct:.0f}%/资金{m_pct:.0f}%, 资金超配+{sh_diff:.0f}%)")
            elif t_pct is not None and sh_diff is not None and t_pct >= 68.0 and sh_diff <= -15.0:
                warns.append(f"⚠️散户热捧而大户资金逆流(注单{t_pct:.0f}%/资金{m_pct:.0f}%, 门槛+0.5分防诱盘)")
            if dom_drift and side == "under" and (sh_diff is None or sh_diff < 8.0):
                warns.append("国内彩池孤立推高总分(美盘未动且无聪明钱背书，门槛+0.5分防虚盘)")
            elif us_lag:
                warns.append("⚡美盘先行砸盘真滞后(体彩尚未跟进)")

            fav_blind = (blind_edge if side == "over" else -blind_edge) if blind_edge is not None else None
            fav_ext = (ext_edge if side == "over" else -ext_edge) if ext_edge is not None else None
            n_tot_b, tot_b_std, _ = _effective_tot_books_and_std(ctx)
            _, dxf_peak_rev, dxf_regime = _compute_ext_total_dynamics(ctx, side)
            tot_gtd_up_leg = round(float(ctx.home_gtd_total_upside_pts) + float(ctx.away_gtd_total_upside_pts), 2)
            ext_opp_guard = bool(_is_valid_sp(opp_sp) and float(opp_sp) <= 1.64 and float(sp) >= 1.76 and not us_lag)
            legs.append(
                CandidateLeg(
                    code=ctx.code,
                    league=ctx.league,
                    matchup=matchup,
                    market="DXF",
                    pick_code=pick_code,
                    pick_label=label,
                    line=t_line,
                    sp=float(sp),
                    opp_sp=float(opp_sp) if _is_valid_sp(opp_sp) else None,
                    model_prob=ev_res.eff_win_prob,
                    fair_odds=ev_res.fair_odds,
                    ev=ev_res.ev,
                    kelly_full=ev_res.kelly_full,
                    blind_edge_pts=fav_blind,
                    ext_edge_pts=fav_ext,
                    edge_tag=tag,
                    veto_reasons=vetoes,
                    warnings=warns,
                    cutoff_cst=ctx.cutoff_cst,
                    ext_ref_line=ctx.ext_fair_total,
                    single_allowed=("DXF" in ctx.single_allowed_markets),
                    ext_n_books=n_tot_b,
                    ext_book_std=tot_b_std,
                    ticket_pct=t_pct,
                    money_pct=m_pct,
                    sharp_money_diff_pct=sh_diff,
                    is_true_us_steam_lag=us_lag,
                    is_domestic_pool_drift=dom_drift,
                    peak_reversal_pts=dxf_peak_rev,
                    ext_move_regime=dxf_regime,
                    gtd_total_upside_pts=tot_gtd_up_leg,
                    is_extreme_opp_water_guard=ext_opp_guard,
                )
            )

    return legs


def _resonance_bonus(leg: CandidateLeg) -> float:
    """共振质量加权（V3.1：让分胜负低方差优先 + 顺势滞后 > 稳健错价 > 非NBA严控）。"""
    if leg.edge_tag == "LAGGING_EDGE":
        base = 0.035
    elif leg.edge_tag == "STABLE_EDGE":
        base = 0.025
    elif leg.edge_tag == "FLAT_LINE":
        base = 0.0
    elif leg.edge_tag == "MODEL_ONLY":
        base = -0.020
    else:
        base = -0.045
    # V3.1/V4.2 物理方差红利与小分高脆弱度惩罚：让分(13.8)抗垃圾时间互刷显著优于小分(18.8)
    if leg.market == "RFSF":
        base += 0.035
    elif leg.pick_code == "DXF_UNDER":
        base -= 0.015
    # V3.2 多源持牌庄家高度一致共振加分（>=3家主流盘且离散度<=0.35分）
    if leg.ext_n_books >= 3 and leg.ext_book_std <= 0.35:
        base += 0.006
    # V3.3 对手核心 GTD 隔夜免费看涨期权正向加权（260场历史隔夜巨震顺风侧赢盘率 63.8%）
    if leg.opp_gtd_option_pts >= 1.2 and leg.market in ("RFSF", "SF"):
        base += min(0.016, 0.005 * leg.opp_gtd_option_pts)
    # V4.4 聪明钱资金超配与美盘先行真滞后优先加权（淘汰被动虚盘，优先锁定机构大资金真突破）
    if leg.sharp_money_diff_pct is not None:
        if leg.sharp_money_diff_pct >= 12.0:
            base += min(0.016, 0.008 + 0.0004 * leg.sharp_money_diff_pct)
        elif (leg.ticket_pct or 0.0) >= 68.0 and leg.sharp_money_diff_pct <= -15.0:
            base -= 0.018
    if leg.is_true_us_steam_lag:
        base += 0.010
    elif leg.is_domestic_pool_drift and leg.pick_code == "DXF_UNDER":
        base -= 0.008
    # V5.0 外盘多时段变盘动力学加减分（全庄同步单边突破正向奖励 vs 冲高回落/庄家劈叉惩罚）
    if leg.ext_move_regime == "SYNC_STEAM_BREAKOUT":
        base += 0.014
    elif leg.ext_move_regime == "PEAK_REVERSAL_BUYBACK":
        base -= 0.022
    elif leg.ext_move_regime == "SPLIT_BOOK_DIVERGENCE":
        base -= 0.012
    # V5.1 赔率本身四维定价质量加减权
    if leg.market == "RFSF":
        if leg.is_thin_high_water_bait:
            base -= 0.045
        elif leg.jclq_return_rate >= 0.862:
            base += 0.010
        if leg.cross_mkt_confirm_pts >= 1.20:
            base += 0.012
        if leg.mkt_key_ev is not None:
            base += max(-0.020, min(0.022, 0.22 * (leg.mkt_key_ev + 0.055)))
        if leg.is_prime_form_no_bubble:
            base += 0.018
        elif leg.is_tactical_form_collapse:
            base -= 0.022
        if leg.sfc_stale_lag_flag:
            base += 0.008
    # NBA 主战场信息透明度优先于非 NBA
    if leg.league != "NBA":
        base -= 0.035
    return base


def _ceil_half_pt(val: float) -> float:
    """向上取最近的竞彩标准半点盘口（x.5）。"""
    return math.ceil(val - 0.5 - 1e-9) + 0.5


def _floor_half_pt(val: float) -> float:
    """向下取最近的竞彩标准半点盘口（x.5）。"""
    return math.floor(val - 0.5 + 1e-9) + 0.5


def compute_nba_leg_required_edge(leg: CandidateLeg) -> Optional[float]:
    """计算 NBA 让分/大小分单腿准入所需的精确外围正向滞后分差门槛（V4.0 校准版单一真值源）。

    - 标准通道（盲测同向或仅微幅中性偏差 `blind_edge_pts >= -0.45`，消除占比9.4%盲测模型 -0.1 分误杀真错价）：
      RFSF >= 2.0 分（分歧大 >= 2.5），DXF >= 2.5 分（分歧大 >= 3.0）；若体彩砍水 `SP < 1.69` 额外 +1.0 分。
    - 极端多庄强共识彩池失衡通道（`ext_n_books >= 4` 且 `ext_book_std <= 0.35`）：
      当盲测中度保守（RFSF `-1.5 <= blind_edge_pts < -0.45` / DXF `-2.0 <= blind_edge_pts < -0.45`）时，
      额外抬高 +1.0 分安全垫（未砍水 RFSF >= 3.0 分 / DXF >= 3.5 分）准予放行。
    """
    water_slash_add = 0.5 if leg.sp < 1.69 else 0.0
    # V4.4 散户扎堆而大户聪明钱强烈逆流时，额外抬高 +0.5 分防诱盘护城河
    sharp_contra_add = (
        0.5
        if (
            leg.ticket_pct is not None
            and leg.sharp_money_diff_pct is not None
            and leg.ticket_pct >= 68.0
            and leg.sharp_money_diff_pct <= -15.0
        )
        else 0.0
    )
    if leg.market == "RFSF":
        if not _is_valid_sp(leg.sp):
            return None
        reversal_add = 0.5 if leg.peak_reversal_pts >= 0.75 else 0.0
        # V5.1 连续净水等效与关键卡盘数字准入修正（对称1.75高返还+黄金卡盘6/7/8分可减免至1.75分；偏水诱盘或1.60深砍水自动抬高门槛）
        # V5.1 连续净水等效与关键卡盘数字准入修正：
        # 1) 体彩顺向砍水(1.60/1.65)封顶 +0.50 分(对齐实盘已验证门槛)；2) 仅在线差<1.6分的薄盘区对偏水诱盘加罚，不误杀>=2.0分真主客倒挂！
        if leg.is_thin_high_water_bait:
            juice_adj = 0.50
        elif leg.juice_equiv_pts < 0:
            juice_adj = min(0.50, -leg.juice_equiv_pts) if leg.sp < 1.69 else 0.0
        else:
            juice_adj = max(-0.25, -leg.juice_equiv_pts)
        key_adj = 0.0
        if leg.mkt_key_ev is not None:
            # 按标准 1.70 赔率基准剥离水位项（水位已由 juice_adj 单独精确计权，杜绝在 1.60 低水盘上重复双重加罚）
            p_mkt_key = (1.0 + float(leg.mkt_key_ev)) / max(float(leg.sp), 1.01)
            key_ev_std170 = p_mkt_key * 1.70 - 1.0
            if key_ev_std170 >= -0.025 and not leg.is_thin_high_water_bait:
                key_adj = -0.15
            elif key_ev_std170 <= -0.080:
                key_adj = 0.20
        cm_adj = -0.10 if (leg.cross_mkt_confirm_pts >= 1.40 and not leg.is_thin_high_water_bait) else 0.0
        # 稳健版 V5.2 纪律：状态掉队/三分虚火仅做严格排雷抬高门槛(+0.35分)，绝不因对手摆烂而向下放水降低准入门槛！
        tact_adj = 0.35 if leg.is_tactical_form_collapse else 0.0
        base_req = max(
            1.75,
            (2.5 if (leg.ext_n_books >= 2 and leg.ext_book_std >= 1.1) else 2.0)
            + juice_adj
            + key_adj
            + cm_adj
            + tact_adj
            + sharp_contra_add
            + reversal_add,
        )
        if leg.blind_edge_pts is None or leg.blind_edge_pts >= -0.45:
            return round(base_req, 3)
        if leg.ext_n_books >= 4 and leg.ext_book_std <= 0.35 and leg.blind_edge_pts >= -1.5:
            return round(base_req + 1.0, 3)
        return None
    if leg.market == "DXF":
        # V5.3 铁律：NBA 大小分必须具备美盘真金白银顺向变盘背书(edge_tag == 'LAGGING_EDGE', fav_move/fav_late >= +0.50)，
        # 彻底剔除静态早盘虚线(374场样本外无美盘顺向变盘的静态差 11/27=40.7%, ROI -29.85%)！
        if leg.edge_tag != "LAGGING_EDGE":
            return None
        dxf_slash_add = 1.0 if leg.sp < 1.69 else 0.0
        high_pace_add = 1.0 if (leg.pick_code == "DXF_UNDER" and leg.line is not None and float(leg.line) >= 236.5) else 0.0
        drift_under_add = (
            0.5
            if (
                leg.pick_code == "DXF_UNDER"
                and leg.is_domestic_pool_drift
                and (leg.sharp_money_diff_pct is None or leg.sharp_money_diff_pct < 8.0)
            )
            else 0.0
        )
        opp_guard_add = 0.5 if leg.is_extreme_opp_water_guard else 0.0
        gtd_under_add = 0.65 if (leg.pick_code == "DXF_UNDER" and leg.gtd_total_upside_pts >= 1.0) else 0.0
        rev_tot_add = 0.60 if leg.peak_reversal_pts >= 0.65 else 0.0
        core_base = 3.2 if (leg.ext_n_books >= 2 and leg.ext_book_std >= 0.90) else 2.8
        if (
            core_base <= 2.8
            and leg.blind_edge_pts is not None
            and leg.blind_edge_pts >= 2.8
            and not leg.is_extreme_opp_water_guard
            and leg.gtd_total_upside_pts < 0.8
            and leg.peak_reversal_pts < 0.35
        ):
            core_base = 2.5
        base_req = (
            core_base
            + dxf_slash_add
            + high_pace_add
            + sharp_contra_add
            + drift_under_add
            + opp_guard_add
            + gtd_under_add
            + rev_tot_add
        )
        if leg.blind_edge_pts is None or leg.blind_edge_pts >= -0.45:
            return round(base_req, 3)
        if (
            leg.ext_n_books >= 4
            and leg.ext_book_std <= 0.60
            and leg.blind_edge_pts >= -1.80
        ):
            return round(max(3.3, base_req + 0.5), 3)
        return None
    return None


def is_v31_qualified_leg(leg: CandidateLeg) -> bool:
    """V3.1/V3.6 硬准入门禁：严卡滞后分差门槛，宁可空仓绝不放行薄盘凑数腿。

    - NBA 让分胜负 (RFSF)：外围顺势/稳健滞后 >= 2.0 分（砍水+1.0；盲测微偏<=1.5分且4+庄强共识须+1.0即>=3.0分）+ 零红队禁区；
    - NBA 大小分 (DXF)：外围顺势/稳健滞后 >= 2.5 分（砍水+1.0；盲测微偏<=2.0分且4+庄强共识须+1.0即>=3.5分）+ 零红队禁区；
    - NBA 胜负 (SF)：正 EV >= 1.5% + 外围同向；
    - 非 NBA 联赛：须双源实盘滞后 >= 3.0 分（或 SF EV >= 3.0%）+ 盲测同向 >= 0.5 分。
    """
    if leg.is_vetoed:
        return False
    if leg.edge_tag not in ("LAGGING_EDGE", "STABLE_EDGE"):
        return False

    if leg.league == "NBA":
        if leg.market in ("RFSF", "DXF"):
            req_edge = compute_nba_leg_required_edge(leg)
            return (
                req_edge is not None
                and leg.ext_edge_pts is not None
                and leg.ext_edge_pts >= req_edge - 1e-9
            )
        if leg.market == "SF":
            return leg.ev >= 0.015 and leg.model_prob >= 0.45
        return False
    else:
        # 非 NBA 严苛准入（彻底杜绝 40% 胜率小联赛拖垮 NBA 主战场）
        if leg.market in ("RFSF", "DXF"):
            return (
                leg.ext_edge_pts is not None
                and leg.ext_edge_pts >= 3.0
                and (leg.blind_edge_pts is None or leg.blind_edge_pts >= 0.5)
                and leg.ev >= 0.0
            )
        if leg.market == "SF":
            return leg.ev >= 0.03 and leg.model_prob >= 0.50
        return False


def _is_strong_resonant_leg(leg: CandidateLeg) -> bool:
    return is_v31_qualified_leg(leg)


def _assign_tier_and_stake(
    n_on_sale: int,
    n_nba_verified: int,
    legs: List[CandidateLeg],
    joint_ev: float,
) -> Tuple[str, float]:
    """V3.1/V4.2 仓位梯度（A:1.00U / B:0.50U / C:0.25U / D:0.10U；含小分腿硬性封顶 C级 0.25U / 50元轻仓）。"""
    has_under = any(lg.pick_code == "DXF_UNDER" for lg in legs)
    strong_n = sum(1 for lg in legs if _is_strong_resonant_leg(lg))
    if len(legs) == 1:
        lg = legs[0]
        if strong_n == 1 and ((lg.ext_edge_pts or 0.0) >= 3.0 or joint_ev >= 0.02):
            tier, stake = "A", 1.00
        elif strong_n == 1 and joint_ev >= -0.01:
            tier, stake = "B", 0.50
        elif strong_n == 1:
            tier, stake = "C", 0.25
        else:
            tier, stake = "D", 0.10
    elif strong_n == 2 and joint_ev >= 0.02:
        tier, stake = "A", 1.00
    elif strong_n == 2 and joint_ev >= -0.02:
        tier, stake = "B", 0.50
    elif strong_n >= 1 and joint_ev >= -0.03:
        tier, stake = "C", 0.25
    else:
        tier, stake = "D", 0.10

    if has_under and stake > 0.25:
        return "C", 0.25
    return tier, stake


def format_leg_button_instruction(lg: CandidateLeg) -> str:
    """生成竞彩打票机/好运计算器精确左右按键防呆指引（竞彩界面永远客左主右）。"""
    if lg.pick_code == "RFSF_AWAY":
        return f"`{lg.code}` {lg.matchup} → 点**【左键 · 让分主负 {lg.sp:.2f}】**（即客队{lg.pick_label}）"
    if lg.pick_code == "RFSF_HOME":
        return f"`{lg.code}` {lg.matchup} → 点**【右键 · 让分主胜 {lg.sp:.2f}】**（即主队{lg.pick_label}）"
    if lg.pick_code == "SF_AWAY":
        return f"`{lg.code}` {lg.matchup} → 点**【左键 · 主负(客胜) {lg.sp:.2f}】**"
    if lg.pick_code == "SF_HOME":
        return f"`{lg.code}` {lg.matchup} → 点**【右键 · 主胜 {lg.sp:.2f}】**"
    if lg.pick_code == "DXF_OVER":
        return f"`{lg.code}` {lg.matchup} → 点**【大分 {lg.sp:.2f}】**（总分>{lg.line:.1f}）"
    if lg.pick_code == "DXF_UNDER":
        return f"`{lg.code}` {lg.matchup} → 点**【小分 {lg.sp:.2f}】**（总分<{lg.line:.1f}）"
    return f"`{lg.code}` {lg.matchup} → {lg.pick_label} @{lg.sp:.2f}"


def format_ticket_punch_guide(tkt: RecommendedTicket) -> str:
    """输出完整打票机按钮位置指引 + 100元（50倍）标准投注精确理论奖金防呆校验码。"""
    payout_100 = 100.0 * tkt.effective_odds
    if tkt.mode == "SFC_DUTCHING" and tkt.sfc_dutch is not None:
        d = tkt.sfc_dutch
        parts = [f"胜分差【{s}@{o:.2f}】投{w*100:.0f}元" for s, o, w in zip(d.selections, d.odds_list, d.stake_weights)]
        return f"🧾 **打票核对条**：{tkt.sfc_match_code} {tkt.sfc_matchup}（单关拆单：{' + '.join(parts)}） | **100元标准理论奖金校验码：`{payout_100:.2f} 元`**"
    pass_label = "单关(1场1关)" if len(tkt.legs) == 1 else f"{len(tkt.legs)}场{len(tkt.legs)}关({len(tkt.legs)}串1)"
    btns = " ＋ ".join(format_leg_button_instruction(lg) for lg in tkt.legs)
    return (
        f"🧾 **打票防呆核对条（{pass_label}）**：{btns} ｜ "
        f"**按 100元(50倍) 核对右上角最高理论奖金必须 = `{payout_100:.2f} 元`（回报 `{tkt.effective_odds:.2f}` 倍，差1分钱即点反！）**"
    )


def _build_clv_redline(legs: List[CandidateLeg]) -> str:
    parts = []
    for lg in legs:
        if lg.market == "DXF" and lg.line is not None:
            if lg.pick_code == "DXF_OVER":
                parts.append(f"{lg.code}大{lg.line:.1f}：停售前若外围跌破{lg.line - 0.5:.1f}或竞彩涨超{lg.line + 1.5:.1f}撤单")
            else:
                parts.append(f"{lg.code}小{lg.line:.1f}：停售前若外围升破{lg.line + 0.5:.1f}或竞彩跌破{lg.line - 1.5:.1f}撤单")
        elif lg.market == "RFSF" and lg.line is not None:
            parts.append(f"{lg.code}{lg.pick_label}：停售前若外围向反向移动>=1.5分撤单")
        else:
            parts.append(f"{lg.code}{lg.pick_label}：核查临场核心伤停与主胜水位异动")
    return "；".join(parts)


DEFAULT_MIN_ODDS: float = 1.50


def build_buy_trigger_watchlist(
    contexts: List[MatchMarketContext],
    min_odds: float = DEFAULT_MIN_ODDS,
    nba_only: bool = False,
    max_watch_items: int = 5,
    precomputed_legs: Optional[List[CandidateLeg]] = None,
    exclude_dxf: bool = False,
) -> Dict[str, List[dict]]:
    """V3.6 明确可能买点狙击沙盘生成器。

    输出两部分结构化实战情报：
    1. `ready_single_legs`：已100%通过全部硬门槛的单腿（若未开单关则标为【一缺一】就位铁腿，任何一条准买点冲线即可组 2串1）；
    2. `sniper_watchlist`：按『距买点还差几分 (`shortfall_pts`)』升序排列的 Top N 重点盯防准买点种子，
       白纸黑字给出精确触发价格公式（Trigger A 美盘到多少分 / Trigger B 竞彩调到多少分 / Trigger C 背靠背或球星 GTD 催化）。
    """
    active_contexts = [c for c in contexts if (not nba_only or c.league == "NBA")]
    ctx_by_code: Dict[str, MatchMarketContext] = {c.code: c for c in active_contexts}
    legs_pool = (
        [lg for lg in precomputed_legs if lg.code in ctx_by_code]
        if precomputed_legs is not None
        else [lg for c in active_contexts for lg in evaluate_match_legs(c)]
    )
    if exclude_dxf:
        legs_pool = [lg for lg in legs_pool if lg.market != "DXF"]

    ready_legs_objs = [
        lg
        for lg in legs_pool
        if is_v31_qualified_leg(lg) and lg.model_prob >= 0.35 and lg.sp <= 3.20
    ]
    ready_legs_objs.sort(
        key=lambda g: (1 if g.market == "RFSF" else 0, g.ev + _resonance_bonus(g)),
        reverse=True,
    )

    ready_single_legs: List[dict] = []
    ready_code_markets: Set[Tuple[str, str]] = set()
    for lg in ready_legs_objs:
        ready_code_markets.add((lg.code, lg.market))
        c_obj = ctx_by_code.get(lg.code)
        req_e = compute_nba_leg_required_edge(lg) if lg.league == "NBA" else 3.0
        ready_single_legs.append(
            {
                "key": f"{lg.code}:{lg.pick_code}",
                "code": lg.code,
                "league": lg.league,
                "matchup": lg.matchup,
                "b2b_tag": c_obj.b2b_tag if c_obj else "",
                "market": lg.market,
                "pick_code": lg.pick_code,
                "pick_label": lg.pick_label,
                "line": lg.line,
                "sp": lg.sp,
                "single_allowed": lg.single_allowed,
                "ext_edge_pts": round(lg.ext_edge_pts, 2) if lg.ext_edge_pts is not None else None,
                "req_edge_pts": round(req_e, 2) if req_e is not None else 2.0,
                "blind_edge_pts": round(lg.blind_edge_pts, 2) if lg.blind_edge_pts is not None else None,
                "model_prob": round(lg.model_prob, 4),
                "ev": round(lg.ev, 4),
                "button_guide": format_leg_button_instruction(lg),
                "status_note": (
                    "✅ 官方已开单关，可直出单关！"
                    if (lg.single_allowed and lg.sp >= min_odds - 1e-9)
                    else "🟢 单腿已100%达标就位（体彩未开该玩法单关，呈【一缺一】待配对状态，下方任一准买点冲线即可组2串1！）"
                ),
            }
        )

    hard_veto_keywords = (
        "未核实权威基本面",
        "逆势接飞刀",
        "临盘逆向飞刀",
        "临盘加速逆向砸盘飞刀",
        "外盘总分逆势走盘禁区",
        "外盘总分探底回抽禁区",
        "外盘总分流动性不足禁区",
        "防线雪崩漏勺禁区",
        "13+分大深盘禁区",
        "高总分大让分+防线松动买小禁区",
        "高分攻击手GTD复出买小禁区",
        "趋势与庄防双重背离",
        "创造者全灭便秘禁区",
        "非NBA跨赛背靠背连败让分暗雷",
        "背靠背核心残阵买小禁区",
    )

    best_seed_per_market: Dict[Tuple[str, str], Tuple[Tuple[int, float, int, float], dict]] = {}
    for lg in legs_pool:
        if lg.market not in ("RFSF", "DXF") or lg.line is None:
            continue
        if (lg.code, lg.market) in ready_code_markets:
            continue
        c_obj = ctx_by_code.get(lg.code)
        if c_obj is None or not c_obj.data_verified:
            continue
        if any(any(hk in vr for hk in hard_veto_keywords) for vr in lg.veto_reasons):
            continue

        min_req_override = 0.0
        for vr in lg.veto_reasons:
            if "双高罚球率买小禁区" in vr or "隔夜GTD盲窗高危禁区" in vr:
                min_req_override = max(min_req_override, 3.0)

        has_ext = (
            (c_obj.ext_fair_spread_home is not None and math.isfinite(c_obj.ext_fair_spread_home))
            if lg.market == "RFSF"
            else (c_obj.ext_fair_total is not None and math.isfinite(c_obj.ext_fair_total))
        )

        if lg.league == "NBA":
            water_slash_add = (0.5 if lg.market == "RFSF" else 1.0) if lg.sp < 1.69 else 0.0
            std_add = (
                0.5
                if (
                    (lg.market == "RFSF" and c_obj.ext_n_books >= 2 and c_obj.ext_book_std >= 1.1)
                    or (lg.market == "DXF" and c_obj.ext_n_books >= 2 and c_obj.ext_book_std >= 1.2)
                )
                else 0.0
            )
            high_pace_add = 1.0 if (lg.pick_code == "DXF_UNDER" and lg.line is not None and float(lg.line) >= 236.5) else 0.0
            sharp_contra_add = (
                0.5
                if (
                    lg.ticket_pct is not None
                    and lg.sharp_money_diff_pct is not None
                    and lg.ticket_pct >= 68.0
                    and lg.sharp_money_diff_pct <= -15.0
                )
                else 0.0
            )
            drift_under_add = (
                0.5
                if (
                    lg.pick_code == "DXF_UNDER"
                    and lg.is_domestic_pool_drift
                    and (lg.sharp_money_diff_pct is None or lg.sharp_money_diff_pct < 8.0)
                )
                else 0.0
            )
            base_unslashed = (
                (2.0 if lg.market == "RFSF" else (2.5 + high_pace_add + drift_under_add))
                + std_add
                + sharp_contra_add
            )
            if lg.blind_edge_pts is None or lg.blind_edge_pts >= -0.45:
                blind_mode = "盲测同向"
                req_edge = max(base_unslashed + water_slash_add, min_req_override)
            elif (
                (lg.market == "RFSF" and lg.blind_edge_pts >= -1.5)
                or (lg.market == "DXF" and lg.blind_edge_pts >= -2.0)
            ):
                if has_ext and not (c_obj.ext_n_books >= 4 and c_obj.ext_book_std <= 0.35):
                    continue
                blind_mode = "多庄强共识通道"
                req_edge = max(base_unslashed + 1.0 + water_slash_add, min_req_override)
            else:
                continue
        else:
            if lg.blind_edge_pts is not None and lg.blind_edge_pts < 0.0:
                continue
            blind_mode = "盲测同向"
            base_unslashed = 3.0
            req_edge = max(3.0, min_req_override)

        catalysts: List[str] = []
        if lg.market == "RFSF" and lg.league == "NBA":
            n_sp_w, is_mb_w = _effective_sp_books_and_mode(c_obj)
            if has_ext and is_mb_w and n_sp_w < 3:
                catalysts.append(f"⏳当前仅{n_sp_w}家影子初线(待≥3家主流美庄开齐解锁)")
        if lg.pick_code == "RFSF_HOME" and "客B2B" in c_obj.b2b_tag:
            catalysts.append("对手客场背靠背(客B2B)")
        elif lg.pick_code == "RFSF_AWAY" and "主B2B" in c_obj.b2b_tag:
            catalysts.append("对手主场背靠背(主B2B)")
        elif c_obj.b2b_tag:
            catalysts.append(f"赛程[{c_obj.b2b_tag}]")

        if lg.market == "RFSF" and lg.opp_gtd_option_pts >= 1.2:
            catalysts.append(f"对手核心挂GTD期权(+{lg.opp_gtd_option_pts:.1f}分，若官宣休战易直接冲线)")
        if lg.sharp_money_diff_pct is not None and lg.sharp_money_diff_pct >= 12.0:
            catalysts.append(f"💰聪明钱超配+{lg.sharp_money_diff_pct:.0f}%(票{lg.ticket_pct:.0f}%/钱{lg.money_pct:.0f}%)")
        if lg.is_true_us_steam_lag:
            catalysts.append("⚡美盘先行真滞后")
        if lg.sp < 1.69:
            catalysts.append(f"体彩现压低水{lg.sp:.2f}(门槛+1分)；若升回1.70门槛立减1.0分")
        if blind_mode == "多庄强共识通道" and lg.blind_edge_pts is not None:
            catalysts.append(f"多庄强共识监控(盲测微偏{lg.blind_edge_pts:+.1f}分，已加+1分安全垫)")
        elif lg.blind_edge_pts is not None and lg.blind_edge_pts >= 1.5:
            catalysts.append(f"盲测基本面强支撑({lg.blind_edge_pts:+.1f}分)")

        line_f = float(lg.line)
        if has_ext and lg.ext_edge_pts is not None:
            curr_edge = float(lg.ext_edge_pts)
            shortfall = round(max(0.0, req_edge - curr_edge), 2)
            # 过滤完全反向或差距过大的无效死盘（非NBA仅保留距3.0分门槛<=1.2分的大错价种子，避免平盘刷屏）
            max_sf_allowed = 2.8 if lg.league == "NBA" else 1.2
            if curr_edge < -0.6 or shortfall > max_sf_allowed:
                continue
            progress_pct = int(round(min(99.0, max(0.0, (curr_edge / max(req_edge, 0.1)) * 100.0))))
            ext_mkt_lbl = (
                "美盘"
                if (c_obj.league == "NBA" or c_obj.ext_sp_source == "US" or c_obj.ext_tot_source == "US")
                else "欧亚盘"
            )

            if lg.pick_code == "RFSF_HOME":
                ext_now = float(c_obj.ext_fair_spread_home)
                us_target = round(line_f - req_edge, 1)
                cand_jc = _ceil_half_pt(ext_now + max(base_unslashed, min_req_override))
                if c_obj.mu_margin_blind is not None and (c_obj.mu_margin_blind + cand_jc) < 0.0:
                    cand_jc = _ceil_half_pt(ext_now + max(base_unslashed + 1.0, min_req_override))
                curr_vs_ext = f"竞彩 {c_obj.home_team}{line_f:+.1f}@{lg.sp:.2f} vs {ext_mkt_lbl} {c_obj.home_team}{ext_now:+.1f}"
                if us_target < 0:
                    trigger_us = f"{ext_mkt_lbl}看好主队走强至 {c_obj.home_team}{us_target:+.1f} 及更深(主≤{us_target:+.1f})"
                else:
                    trigger_us = f"{ext_mkt_lbl}看好主队走强至 {c_obj.home_team}{us_target:+.1f} 及更少受让(主≤{us_target:+.1f})"
                if cand_jc < 0:
                    trigger_jclq = f"竞彩主队让更少至 {c_obj.home_team}{cand_jc:+.1f} 及更浅(主≥{cand_jc:+.1f}, SP≥1.70)"
                else:
                    trigger_jclq = f"竞彩主队多受让至 {c_obj.home_team}{cand_jc:+.1f} 及更多(主≥{cand_jc:+.1f}, SP≥1.70)"
            elif lg.pick_code == "RFSF_AWAY":
                ext_now = float(c_obj.ext_fair_spread_home)
                us_target = round(line_f + req_edge, 1)
                cand_jc = _floor_half_pt(ext_now - max(base_unslashed, min_req_override))
                if c_obj.mu_margin_blind is not None and -(c_obj.mu_margin_blind + cand_jc) < 0.0:
                    cand_jc = _floor_half_pt(ext_now - max(base_unslashed + 1.0, min_req_override))
                curr_vs_ext = f"竞彩 {c_obj.away_team}{-line_f:+.1f}(主{line_f:+.1f})@{lg.sp:.2f} vs {ext_mkt_lbl} {c_obj.away_team}{-ext_now:+.1f}(主{ext_now:+.1f})"
                if -us_target < 0:
                    trigger_us = f"{ext_mkt_lbl}看好客队走强至 {c_obj.away_team}{-us_target:+.1f}(主{us_target:+.1f}) 及更深"
                else:
                    trigger_us = f"{ext_mkt_lbl}看好客队走强至 {c_obj.away_team}{-us_target:+.1f}(主{us_target:+.1f}) 及更少受让"
                if -cand_jc < 0:
                    trigger_jclq = f"竞彩客队让更少至 {c_obj.away_team}{-cand_jc:+.1f}(主{cand_jc:+.1f}) 及更浅(SP≥1.70)"
                else:
                    trigger_jclq = f"竞彩客队多受让至 {c_obj.away_team}{-cand_jc:+.1f}(主{cand_jc:+.1f}) 及更多(SP≥1.70)"
            elif lg.pick_code == "DXF_OVER":
                ext_now = float(c_obj.ext_fair_total)
                us_target = round(line_f + req_edge, 1)
                cand_jc = _floor_half_pt(ext_now - max(base_unslashed, min_req_override))
                if c_obj.mu_total_blind is not None and (c_obj.mu_total_blind - cand_jc) < 0.0:
                    cand_jc = _floor_half_pt(ext_now - max(base_unslashed + 1.0, min_req_override))
                curr_vs_ext = f"竞彩大{line_f:.1f}@{lg.sp:.2f} vs {ext_mkt_lbl}{ext_now:.1f}"
                trigger_us = f"{ext_mkt_lbl}总分升至 ≥ {us_target:.1f}"
                trigger_jclq = f"竞彩总分降至 ≤ {cand_jc:.1f}(SP≥1.70)"
            else:  # DXF_UNDER
                ext_now = float(c_obj.ext_fair_total)
                us_target = round(line_f - req_edge, 1)
                cand_jc = _ceil_half_pt(ext_now + max(base_unslashed, min_req_override))
                if c_obj.mu_total_blind is not None and (cand_jc - c_obj.mu_total_blind) < 0.0:
                    cand_jc = _ceil_half_pt(ext_now + max(base_unslashed + 1.0, min_req_override))
                curr_vs_ext = f"竞彩小{line_f:.1f}@{lg.sp:.2f} vs {ext_mkt_lbl}{ext_now:.1f}"
                trigger_us = f"{ext_mkt_lbl}总分降至 ≤ {us_target:.1f}"
                trigger_jclq = f"竞彩总分升至 ≥ {cand_jc:.1f}(SP≥1.70)"

            item = {
                "key": f"{lg.code}:{lg.pick_code}",
                "status": "SNIPER_NEAR" if shortfall <= 0.5 else "WATCHING",
                "code": lg.code,
                "league": lg.league,
                "matchup": lg.matchup,
                "b2b_tag": c_obj.b2b_tag,
                "market": lg.market,
                "pick_code": lg.pick_code,
                "pick_label": lg.pick_label,
                "line": line_f,
                "sp": lg.sp,
                "curr_vs_ext": curr_vs_ext,
                "current_edge_pts": round(curr_edge, 2),
                "req_edge_pts": round(req_edge, 2),
                "shortfall_pts": shortfall,
                "progress_pct": progress_pct,
                "us_target_line": us_target,
                "jclq_target_line": cand_jc,
                "trigger_us": trigger_us,
                "trigger_jclq": trigger_jclq,
                "trigger_formula": f"① {trigger_us}；或 ② {trigger_jclq}",
                "catalyst_note": " ｜ ".join(catalysts) if catalysts else "紧盯晚间美盘主力资金流向与首发名单",
                "button_guide": format_leg_button_instruction(lg),
            }
            sort_key = (0, shortfall, 0 if lg.market == "RFSF" else 1, -(lg.blind_edge_pts or 0.0))
        else:
            # 美盘尚未挂牌（典型如背靠背球队等待下午伤病报告）：若盲测模型已发现 >= 0.8 分先发优势，提前预埋开盘伏击线！
            if lg.league != "NBA" or lg.blind_edge_pts is None or lg.blind_edge_pts < 0.8:
                continue
            if lg.pick_code == "RFSF_HOME":
                us_target = round(line_f - req_edge, 1)
                trigger_us = f"下午美盘首开 {c_obj.home_team}{us_target:+.1f} 及更优(主≤{us_target:+.1f})"
                curr_vs_ext = f"竞彩早盘 {c_obj.home_team}{line_f:+.1f}@{lg.sp:.2f} vs 美盘待开"
            elif lg.pick_code == "RFSF_AWAY":
                us_target = round(line_f + req_edge, 1)
                trigger_us = f"下午美盘首开 {c_obj.away_team}{-us_target:+.1f}(主{us_target:+.1f}) 及更优"
                curr_vs_ext = f"竞彩早盘 {c_obj.away_team}{-line_f:+.1f}@{lg.sp:.2f} vs 美盘待开"
            elif lg.pick_code == "DXF_OVER":
                us_target = round(line_f + req_edge, 1)
                trigger_us = f"下午美盘总分首开 ≥ {us_target:.1f}"
                curr_vs_ext = f"竞彩早盘大{line_f:.1f}@{lg.sp:.2f} vs 美盘待开"
            else:
                us_target = round(line_f - req_edge, 1)
                trigger_us = f"下午美盘总分首开 ≤ {us_target:.1f}"
                curr_vs_ext = f"竞彩早盘小{line_f:.1f}@{lg.sp:.2f} vs 美盘待开"

            item = {
                "key": f"{lg.code}:{lg.pick_code}",
                "status": "WAIT_US_OPEN",
                "code": lg.code,
                "league": lg.league,
                "matchup": lg.matchup,
                "b2b_tag": c_obj.b2b_tag,
                "market": lg.market,
                "pick_code": lg.pick_code,
                "pick_label": lg.pick_label,
                "line": line_f,
                "sp": lg.sp,
                "curr_vs_ext": curr_vs_ext,
                "current_edge_pts": None,
                "req_edge_pts": round(req_edge, 2),
                "shortfall_pts": round(req_edge, 2),
                "progress_pct": 0,
                "us_target_line": us_target,
                "jclq_target_line": None,
                "trigger_us": trigger_us,
                "trigger_jclq": "待美盘首开定锚",
                "trigger_formula": f"⏳ 【待美盘首开伏击】盲测领先 {lg.blind_edge_pts:+.1f} 分，{trigger_us} 即刻触发买点！",
                "catalyst_note": " ｜ ".join(catalysts) if catalysts else "背靠背球队待交伤病名单，紧盯下午美盘首开裂口",
                "button_guide": format_leg_button_instruction(lg),
            }
            sort_key = (1, round(req_edge - min(lg.blind_edge_pts, req_edge), 2), 0 if lg.market == "RFSF" else 1, -lg.blind_edge_pts)

        mk_pair = (lg.code, lg.market)
        prev_best = best_seed_per_market.get(mk_pair)
        if prev_best is None or sort_key < prev_best[0]:
            best_seed_per_market[mk_pair] = (sort_key, item)

    ranked_seeds = sorted(best_seed_per_market.values(), key=lambda x: x[0])
    sniper_watchlist = [it for _, it in ranked_seeds[:max_watch_items]]

    # V3.7/V4.3 新增：当处于【一缺一】（已有达标铁腿，但未开单关或单关砍水<1.70无法直出）时，自动筛选最稳第二腿（严禁双小分互串）
    has_direct_single = any(r["single_allowed"] and float(r["sp"]) >= min_odds - 1e-9 for r in ready_single_legs)
    needs_partner_legs = [
        r for r in ready_single_legs if (not r["single_allowed"] or float(r["sp"]) < min_odds - 1e-9)
    ]
    rush_pair_suggestions: List[dict] = []
    if not has_direct_single and len(needs_partner_legs) == 1:
        r0 = needs_partner_legs[0]
        leg_by_cp = {(g.code, g.pick_code): g for g in legs_pool}
        partner_pool: List[Tuple[Tuple[int, float, int, float], dict]] = []
        for _, cand in ranked_seeds:
            if cand["code"] == r0["code"] or cand.get("status") == "WAIT_US_OPEN":
                continue
            if r0.get("pick_code") == "DXF_UNDER" and cand.get("pick_code") == "DXF_UNDER":
                continue  # V4.3 严禁双小分互串
            comb_odds = round(float(r0["sp"]) * float(cand["sp"]), 4)
            if comb_odds < min_odds - 1e-9 or comb_odds > 4.50:
                continue
            c_part = ctx_by_code.get(cand["code"])
            lg_part = leg_by_cp.get((str(cand["code"]), str(cand["pick_code"])))
            if c_part is not None and lg_part is not None and lg_part.market in ("RFSF", "SF"):
                fund_chk = audit_leg_fundamentals_fact_checked(c_part, lg_part, is_anchor=False)
                if not fund_chk.get("passed", True):
                    continue
            my_gtd = 0.0
            if c_part is not None and cand["market"] == "RFSF":
                my_gtd = c_part.home_gtd_exposure_pts if cand["pick_code"] == "RFSF_HOME" else c_part.away_gtd_exposure_pts
            has_gtd_risk = 1 if my_gtd >= 0.8 else 0
            p_key = (
                has_gtd_risk,
                float(cand["shortfall_pts"]),
                0 if cand["market"] == "RFSF" else 1,
                round(my_gtd, 2),
            )
            partner_pool.append(
                (
                    p_key,
                    {
                        "leg1_code": r0["code"],
                        "leg1_pick_code": r0["pick_code"],
                        "leg1_matchup": r0["matchup"],
                        "leg1_label": f"{r0['market']} {r0['pick_label']} @{r0['sp']:.2f}",
                        "leg1_edge_pts": r0["ext_edge_pts"],
                        "leg1_button": r0["button_guide"],
                        "leg2_code": cand["code"],
                        "leg2_market": cand["market"],
                        "leg2_pick_code": cand["pick_code"],
                        "leg2_line": cand["line"],
                        "leg2_sp": cand["sp"],
                        "leg2_matchup": cand["matchup"],
                        "leg2_label": f"{cand['market']} {cand['pick_label']} @{cand['sp']:.2f}",
                        "leg2_edge_pts": cand["current_edge_pts"],
                        "leg2_shortfall_pts": cand["shortfall_pts"],
                        "leg2_my_gtd_pts": round(my_gtd, 2),
                        "leg2_button": cand["button_guide"],
                        "combined_odds": comb_odds,
                        "payout_50": round(50.0 * comb_odds, 2),
                        "payout_100": round(100.0 * comb_odds, 2),
                    },
                )
            )
        partner_pool.sort(key=lambda x: x[0])
        if partner_pool:
            rush_pair_suggestions.append(partner_pool[0][1])

    # V4.0 新增：筛选全盘『零背靠背 + 零核心GTD隐患 + 连胜硬基本面 + 外围真实胜率>=65%』的低赔不让分独赢稳胆（B预案搭子池）
    safe_ml_anchors: List[dict] = []
    anchor_ranked: List[Tuple[float, dict]] = []
    for c_anc in contexts:
        if not c_anc.data_verified or c_anc.mu_margin_cal is None or not math.isfinite(c_anc.mu_margin_cal):
            continue
        p_h_cal, p_a_cal = margin_to_moneyline_probs(c_anc.mu_margin_cal, c_anc.sigma_margin, c_anc.df_margin)
        mv = c_anc.ext_spread_move if (c_anc.ext_spread_move is not None and math.isfinite(c_anc.ext_spread_move)) else 0.0
        for side, sf_sp, opp_sf_sp, p_cal, p_code, p_lbl in [
            ("home", c_anc.sf_home_sp, c_anc.sf_away_sp, p_h_cal, "SF_HOME", f"{c_anc.home_team}胜(主)"),
            ("away", c_anc.sf_away_sp, c_anc.sf_home_sp, p_a_cal, "SF_AWAY", f"{c_anc.away_team}胜(客)"),
        ]:
            # 二串一联合赔率 >= 1.70x 即可，不对单腿最低赔率设限
            if not _is_valid_sp(sf_sp) or float(sf_sp) > 3.20:
                continue
            my_b2b = (
                (c_anc.home_b2b or "主" in c_anc.b2b_tag or "双B2B" in c_anc.b2b_tag)
                if side == "home"
                else (c_anc.away_b2b or "客" in c_anc.b2b_tag or "双B2B" in c_anc.b2b_tag)
            )
            if my_b2b:
                continue  # 硬性剔除一切背靠背/跨国背靠背豪门暗雷（如巴萨/皇马跨赛B2B）
            my_gtd = c_anc.home_gtd_exposure_pts if side == "home" else c_anc.away_gtd_exposure_pts
            is_mega_fav_nba = (
                c_anc.league == "NBA"
                and c_anc.ext_fair_spread_home is not None
                and math.isfinite(c_anc.ext_fair_spread_home)
                and (
                    (side == "home" and c_anc.ext_fair_spread_home <= -9.5)
                    or (side == "away" and c_anc.ext_fair_spread_home >= 9.5)
                )
            )
            if my_gtd >= (2.0 if is_mega_fav_nba else 1.0):
                continue
            fav_mv = (-mv) if side == "home" else mv
            if fav_mv <= -1.0:
                continue  # 剔除逆向退盘飞刀

            ext_wp = None
            if c_anc.ext_fair_spread_home is not None and math.isfinite(c_anc.ext_fair_spread_home):
                sp_h_wp, sp_a_wp = margin_to_moneyline_probs(-c_anc.ext_fair_spread_home, c_anc.sigma_margin, c_anc.df_margin)
                sp_side_wp = float(sp_h_wp if side == "home" else sp_a_wp)
                if c_anc.ext_home_win_prob is not None and math.isfinite(c_anc.ext_home_win_prob):
                    ml_side_wp = float(c_anc.ext_home_win_prob if side == "home" else (1.0 - c_anc.ext_home_win_prob))
                    # 亚盘主盘流动性远高于部分欧指初盘滞后行，当多庄亚盘>=4家时以亚盘隐含胜率为主锚(75%)
                    ext_wp = (0.75 * sp_side_wp + 0.25 * ml_side_wp) if c_anc.ext_n_books >= 4 else (0.5 * sp_side_wp + 0.5 * ml_side_wp)
                else:
                    ext_wp = sp_side_wp
            elif c_anc.ext_home_win_prob is not None and math.isfinite(c_anc.ext_home_win_prob):
                ext_wp = float(c_anc.ext_home_win_prob if side == "home" else (1.0 - c_anc.ext_home_win_prob))
            if ext_wp is not None and ext_wp < 0.61:
                continue
            true_wp = (0.65 * ext_wp + 0.35 * float(p_cal)) if ext_wp is not None else float(p_cal)
            if true_wp < 0.62:
                continue

            my_st = (
                (c_anc.home_streak_min if c_anc.home_streak_min is not None else c_anc.home_recent_streak)
                if side == "home"
                else (c_anc.away_streak_min if c_anc.away_streak_min is not None else c_anc.away_recent_streak)
            )
            opp_st = (
                (c_anc.away_streak_max if c_anc.away_streak_max is not None else c_anc.away_recent_streak)
                if side == "home"
                else (c_anc.home_streak_max if c_anc.home_streak_max is not None else c_anc.home_recent_streak)
            )
            my_wr = (
                (c_anc.home_wr_min if c_anc.home_wr_min is not None else c_anc.home_l10_win_rate)
                if side == "home"
                else (c_anc.away_wr_min if c_anc.away_wr_min is not None else c_anc.away_l10_win_rate)
            )
            opp_wr = (
                (c_anc.away_wr_max if c_anc.away_wr_max is not None else c_anc.away_l10_win_rate)
                if side == "home"
                else (c_anc.home_wr_max if c_anc.home_wr_max is not None else c_anc.home_l10_win_rate)
            )
            if my_st <= -2 or opp_st >= 3:
                continue  # 严禁选连败球队，且严禁顶着对手3+连胜硬上
            if c_anc.league != "NBA":
                # V5.2.2 防小联赛超低赔翻车硬锁（复盘 12-29 德篮甲维尔茨堡 @1.025 近10场4-6 主场83-85爆冷）：
                # 1) 真实抓取中若仅单源战绩响应（'500' 或 'dxvs'，未达 '500+dxvs' 双源核通），严禁入稳胆池；
                # 2) 近 10 场胜率下界 my_wr 必须 >= 60%（废除 `my_st >= 2 or my_wr >= 0.65` 让 4胜6负 鱼腩靠短促2连胜混入的漏洞）！
                if c_anc.non_nba_form_source in ("500", "dxvs"):
                    continue
                if my_wr is None or my_wr < 0.60:
                    continue
                if not (my_st >= 2 or (my_st >= 1 and my_wr >= 0.60) or my_wr >= 0.70):
                    continue
                if not (opp_st <= -2 or (opp_wr is not None and opp_wr <= 0.45) or true_wp >= 0.72):
                    continue
                if side == "away" and opp_st >= 2 and my_st < 3 and true_wp < 0.78:
                    continue  # 严禁客场低赔蚊子肉顶着主场2+连胜对手硬上（如穆尔西亚@奥布拉多）
            else:
                fav_blind_m = ((c_anc.mu_margin_blind or 0.0) if side == "home" else -(c_anc.mu_margin_blind or 0.0))
                req_fav_blind = (
                    2.5
                    if (
                        c_anc.ext_n_books >= 4
                        and c_anc.ext_fair_spread_home is not None
                        and abs(c_anc.ext_fair_spread_home) >= 8.0
                        and true_wp >= 0.75
                    )
                    else 3.5
                )
                if fav_blind_m < req_fav_blind:
                    continue
                # V4.4.1 硬基本面底线：严禁将赛季胜率<42%的摆烂弱队（如8胜20负菜鸡互啄场次）选作低赔独赢稳胆搭子！
                s_wr = c_anc.home_season_win_rate if side == "home" else c_anc.away_season_win_rate
                if s_wr is None and c_anc.fund_summary and "@" in c_anc.fund_summary:
                    seg_a, seg_h = c_anc.fund_summary.split("@", 1)
                    seg_t = seg_h.strip() if side == "home" else seg_a.strip()
                    m_rec = re.match(r"^(\d+)-(\d+)\b", seg_t)
                    if m_rec:
                        w_cnt, l_cnt = int(m_rec.group(1)), int(m_rec.group(2))
                        if w_cnt + l_cnt >= 10:
                            s_wr = w_cnt / float(w_cnt + l_cnt)
                if s_wr is not None and s_wr < 0.42:
                    continue

            # V5.0 保守置信下界胜率 (Lower-Confidence Bound Win Prob, p_LCB)：扣除跨庄分歧、双源近况差异、盘中回吐与异国客场不确定性折价
            _, anc_peak_rev, anc_regime = _compute_ext_spread_dynamics(c_anc, side)
            if anc_regime == "PEAK_REVERSAL_BUYBACK" and anc_peak_rev >= 1.0:
                continue  # 严禁选用外盘正在明显回吐的低赔独赢搭子
            unc_haircut = (
                0.018 * max(0.0, float(c_anc.ext_book_std) - 0.35)
                + (0.035 if c_anc.non_nba_form_conflicts else 0.0)
                + 0.025 * max(0.0, anc_peak_rev - 0.50)
                + (0.012 if (c_anc.league != "NBA" and side == "away") else 0.0)
            )
            p_lcb = true_wp - unc_haircut
            if p_lcb < 0.61:
                continue

            anc_ev = true_wp * float(sf_sp) - 1.0
            anc_eta = true_wp * float(sf_sp)
            # V5.1 独赢稳胆『隐形重税过滤器』：中等热门(真实胜率<75%)若被体彩极端压赔抽走>21.5%重税(返还效率<0.785，如68%胜率压至1.10)，直接剔除
            if true_wp < 0.75 and anc_eta < 0.785:
                continue
            opp_weak_bonus = 0.025 if opp_st <= -3 else (0.012 if opp_st <= -2 else 0.0)
            nba_pref = 0.015 if c_anc.league == "NBA" else 0.0
            anc_score = 0.56 * p_lcb + 0.44 * anc_ev + opp_weak_bonus + nba_pref
            btn_s = (
                f"`{c_anc.code}` {c_anc.away_team}@{c_anc.home_team} → 点**【右键 · 主胜 {float(sf_sp):.2f}】**"
                if side == "home"
                else f"`{c_anc.code}` {c_anc.away_team}@{c_anc.home_team} → 点**【左键 · 主负(客胜) {float(sf_sp):.2f}】**"
            )
            st_desc = []
            if my_st >= 2:
                st_desc.append(f"我方{my_st}连胜")
            if opp_st <= -2:
                st_desc.append(f"对手{abs(opp_st)}连败")
            if fav_mv >= 0.8:
                st_desc.append(f"外盘顺势深拉{fav_mv:+.1f}分")
            if c_anc.fund_summary:
                st_desc.append(c_anc.fund_summary)
            anchor_ranked.append(
                (
                    anc_score,
                    {
                        "code": c_anc.code,
                        "league": c_anc.league,
                        "matchup": f"{c_anc.away_team}@{c_anc.home_team}",
                        "market": "SF",
                        "pick_code": p_code,
                        "pick_label": p_lbl,
                        "sp": round(float(sf_sp), 2),
                        "true_win_prob": round(true_wp, 4),
                        "ev": round(anc_ev, 4),
                        "button_guide": btn_s,
                        "reason": " ｜ ".join(st_desc[:3]) if st_desc else "非B2B硬基本面高胜率独赢稳胆",
                    },
                )
            )

    anchor_ranked.sort(key=lambda x: x[0], reverse=True)
    safe_ml_anchors = [a for _, a in anchor_ranked[:6]]

    # 当存在满格达标主腿时，始终同步构建『B预案：头号错价主腿 × 硬基本面独赢稳胆 (>=1.70x)』，供与擦边双串做真实 EV & 命中率择优PK！
    plan_b_anchor_pairs: List[dict] = []
    if not has_direct_single and ready_single_legs and safe_ml_anchors:
        r0 = needs_partner_legs[0] if needs_partner_legs else ready_single_legs[0]
        for anc in safe_ml_anchors:
            if anc["code"] == r0["code"]:
                continue
            comb_b = round(float(r0["sp"]) * float(anc["sp"]), 4)
            if comb_b < min_odds - 1e-9 or comb_b > 4.50:
                continue
            jp_b = round(float(r0["model_prob"]) * float(anc["true_win_prob"]), 4)
            is_under_b = r0.get("pick_code") == "DXF_UNDER"
            plan_b_anchor_pairs.append(
                {
                    "leg1_code": r0["code"],
                    "leg1_matchup": r0["matchup"],
                    "leg1_market": r0["market"],
                    "leg1_pick_code": r0["pick_code"],
                    "leg1_label": f"{r0['market']} {r0['pick_label']} @{r0['sp']:.2f}",
                    "leg1_edge_pts": r0["ext_edge_pts"],
                    "leg1_button": r0["button_guide"],
                    "leg2_code": anc["code"],
                    "leg2_league": anc["league"],
                    "leg2_matchup": anc["matchup"],
                    "leg2_pick_code": anc["pick_code"],
                    "leg2_label": f"SF(独赢不让分) {anc['pick_label']} @{anc['sp']:.2f}",
                    "leg2_win_prob": anc["true_win_prob"],
                    "leg2_reason": anc["reason"],
                    "leg2_button": anc["button_guide"],
                    "combined_odds": comb_b,
                    "joint_prob": jp_b,
                    "recommended_tier": "C" if is_under_b else "B",
                    "recommended_stake_units": 0.25 if is_under_b else 0.50,
                    "stake_cap_note": (
                        "⚠️ 小分高波动玩法：硬性封顶 C级轻仓（0.25U / 上限 50元 套利，严禁下主力重仓！）"
                        if is_under_b
                        else "🟢 让分核心主腿：建议 B/A级主力仓位（0.50U~1.00U / 100~200元）"
                    ),
                    "payout_50": round(50.0 * comb_b, 2),
                    "payout_100": round(100.0 * comb_b, 2),
                }
            )
            if len(plan_b_anchor_pairs) >= 2:
                break

    # V5.3 新增：单独构建大小分达标主腿专属 B 预案（dxf_anchor_pairs），杜绝同盘存在让分腿时 DXF 被迫去串 2.95x 高波双硬腿而丢弃独赢稳胆搭子！
    dxf_anchor_pairs: List[dict] = []
    dxf_ready_legs = [r for r in ready_single_legs if r.get("market") == "DXF"]
    if dxf_ready_legs and safe_ml_anchors:
        d0 = dxf_ready_legs[0]
        if not (d0.get("single_allowed") and float(d0["sp"]) >= min_odds - 1e-9):
            for anc in safe_ml_anchors:
                if anc["code"] == d0["code"]:
                    continue
                comb_d = round(float(d0["sp"]) * float(anc["sp"]), 4)
                if comb_d < min_odds - 1e-9 or comb_d > 4.50:
                    continue
                jp_d = round(float(d0["model_prob"]) * float(anc["true_win_prob"]), 4)
                is_under_d = d0.get("pick_code") == "DXF_UNDER"
                dxf_anchor_pairs.append(
                    {
                        "leg1_code": d0["code"],
                        "leg1_matchup": d0["matchup"],
                        "leg1_market": d0["market"],
                        "leg1_pick_code": d0["pick_code"],
                        "leg1_label": f"{d0['market']} {d0['pick_label']} @{d0['sp']:.2f}",
                        "leg1_edge_pts": d0["ext_edge_pts"],
                        "leg1_button": d0["button_guide"],
                        "leg2_code": anc["code"],
                        "leg2_league": anc["league"],
                        "leg2_matchup": anc["matchup"],
                        "leg2_pick_code": anc["pick_code"],
                        "leg2_label": f"SF(独赢不让分) {anc['pick_label']} @{anc['sp']:.2f}",
                        "leg2_win_prob": anc["true_win_prob"],
                        "leg2_reason": anc["reason"],
                        "leg2_button": anc["button_guide"],
                        "combined_odds": comb_d,
                        "joint_prob": jp_d,
                        "recommended_tier": "C" if is_under_d else "B",
                        "recommended_stake_units": 0.25 if is_under_d else 0.50,
                        "stake_cap_note": (
                            "⚠️ 小分高波动玩法：硬性封顶 C级轻仓（0.25U / 上限 50~100元 套利，严禁下主力重仓！）"
                            if is_under_d
                            else "🟢 大分错价主腿：建议 B/C级克制仓位（0.25U~0.50U）"
                        ),
                        "payout_50": round(50.0 * comb_d, 2),
                        "payout_100": round(100.0 * comb_d, 2),
                    }
                )
                if len(dxf_anchor_pairs) >= 2:
                    break

    return {
        "ready_single_legs": ready_single_legs,
        "sniper_watchlist": sniper_watchlist,
        "rush_pair_suggestions": rush_pair_suggestions,
        "safe_ml_anchors": safe_ml_anchors,
        "plan_b_anchor_pairs": plan_b_anchor_pairs,
        "dxf_anchor_pairs": dxf_anchor_pairs,
    }


def optimize_tickets_over_min_odds(
    contexts: List[MatchMarketContext],
    min_odds: float = DEFAULT_MIN_ODDS,
    max_single_odds: float = 3.20,
    max_parlay_odds: float = 4.50,
    min_leg_prob: float = 0.35,
    top_k_each: int = 3,
    allow_d_tier_fallback: bool = False,
    single_first: bool = True,
    nba_only: bool = False,
    must_bet: bool = False,
    exclude_dxf: bool = False,
) -> Dict[str, object]:
    """全盘扫描并生成严格满足 `effective_odds >= min_odds`（默认 1.70 倍）的推荐票（V3.1 正 EV 准入版）。

    V3.1/V4.5 核心纪律：
    - `exclude_dxf=True`（V4.5 实战主力版）：100% 物理剔除大小分（DXF），仅在【胜负(SF) + 让分胜负(RFSF)】中选单；
    - `exclude_dxf=False`（含大小分全玩法参考版）：保留大小分供对照观察；
    - 默认 `allow_d_tier_fallback=False`：仅当存在通过硬滞后门槛且零红队禁区的达标腿时才出单。
    """
    if min_odds < 1.01:
        raise ValueError(f"min_odds 必须 > 1.01, 当前={min_odds}")

    all_legs: List[CandidateLeg] = []
    active_contexts = [c for c in contexts if (not nba_only or c.league == "NBA")]
    for ctx in active_contexts:
        all_legs.extend(evaluate_match_legs(ctx))
    if exclude_dxf:
        all_legs = [lg for lg in all_legs if lg.market != "DXF"]

    valid_legs = [lg for lg in all_legs if not lg.is_vetoed]
    qualified_legs = [lg for lg in valid_legs if is_v31_qualified_leg(lg)]
    vetoed_legs = [lg for lg in all_legs if lg.is_vetoed]

    n_on_sale = len(contexts)
    n_nba_verified = sum(1 for c in contexts if c.league == "NBA" and c.data_verified)

    # 决定候选池：严格正 EV 模式只用 qualified_legs；仅当显式开启 allow_d_tier_fallback 时才允许观察单回退
    single_source = valid_legs if allow_d_tier_fallback else qualified_legs
    parlay_source = valid_legs if allow_d_tier_fallback else qualified_legs

    # ---------- 1. 单关精选（Single, 必须通过竞彩官方单关白名单 single_allowed 且 SP >= min_odds）----------
    single_candidates: List[Tuple[float, RecommendedTicket]] = []
    blocked_by_no_single_rule: List[CandidateLeg] = []
    for lg in single_source:
        if lg.sp < min_odds - 1e-9 or lg.sp > max_single_odds or lg.model_prob < min_leg_prob:
            continue
        if not lg.single_allowed:
            blocked_by_no_single_rule.append(lg)
            continue
        tier, stake = _assign_tier_and_stake(n_on_sale, n_nba_verified, [lg], lg.ev)
        score = lg.ev + _resonance_bonus(lg) + 0.05 * (lg.model_prob - 0.55)
        w_single = list(lg.warnings)
        if lg.pick_code == "DXF_UNDER":
            w_single.append("⚠️ 小分高波动玩法：已硬性封顶 C级轻仓(0.25U / 上限50元，严禁下主力重仓)")
        tkt = RecommendedTicket(
            mode="SINGLE",
            effective_odds=round(lg.sp, 4),
            joint_prob=round(lg.model_prob, 5),
            ev=round(lg.ev, 5),
            kelly_quarter=round(min(1.0, 0.25 * lg.kelly_full), 4),
            tier=tier,
            stake_units=stake,
            legs=[lg],
            clv_redline=_build_clv_redline([lg]),
            rationale=f"单关精选({lg.market}) | {lg.edge_tag} | 胜率{lg.model_prob*100:.1f}% vs 保本{100.0/lg.sp:.1f}% | EV={lg.ev*100:+.2f}%",
            warnings=w_single,
        )
        assert tkt.effective_odds >= min_odds - 1e-9
        single_candidates.append((score, tkt))

    single_candidates.sort(key=lambda x: x[0], reverse=True)
    best_singles = [t for _, t in single_candidates[:top_k_each]]

    # ---------- 2. 双达标二串一（Parlay 2x1, 两腿均须独立达标，彻底杜绝凑数腿！）----------
    parlay_candidates: List[Tuple[float, RecommendedTicket]] = []
    parlay_pool = [lg for lg in parlay_source if lg.model_prob >= min_leg_prob and lg.sp <= max_single_odds]
    for l1, l2 in combinations(parlay_pool, 2):
        if l1.code == l2.code:
            continue  # 严禁同场串关
        if l1.pick_code == "DXF_UNDER" and l2.pick_code == "DXF_UNDER":
            continue  # V4.3 命中率优先铁律：严禁组“小分×小分”双高波动二串一
        comb_sp = l1.sp * l2.sp
        if comb_sp < min_odds - 1e-9 or comb_sp > max_parlay_odds:
            continue
        joint_p = l1.model_prob * l2.model_prob
        corr_pen = 0.015 if (l1.league == l2.league and l1.league != "NBA" and l1.pick_code == l2.pick_code) else 0.0
        joint_ev = joint_p * comb_sp - 1.0 - corr_pen
        # V4.4.1 修正：parlay_pool 内双腿均已通过 >=2.0~3.5分硬门槛与零红队核验；
        # 因体彩二串一复合抽水约24%~27%，两条56%~57%胜率的真达标让分腿联合EV约-4%~-7.5%（仍显著优于1.70×1.14的B预案），放宽至-8.5%避免双达标好票被误杀。
        if not allow_d_tier_fallback and joint_ev < -0.085:
            continue

        ordered = sorted([l1, l2], key=lambda g: (g.ev + _resonance_bonus(g)), reverse=True)
        tier, stake = _assign_tier_and_stake(n_on_sale, n_nba_verified, ordered, joint_ev)
        kelly_full = max(0.0, joint_ev / (comb_sp - 1.0)) if comb_sp > 1.0 else 0.0
        score = joint_ev + 0.65 * (_resonance_bonus(ordered[0]) + _resonance_bonus(ordered[1])) + 0.12 * min(joint_p, 0.55)
        warns = list(dict.fromkeys(ordered[0].warnings + ordered[1].warnings))
        if corr_pen > 0:
            warns.append("同非NBA联赛同向组合已施加相关性惩罚")
        if any(g.pick_code == "DXF_UNDER" for g in ordered):
            warns.append("⚠️ 含小分高波动腿：已硬性封顶 C级轻仓(0.25U / 上限50元，严禁下主力重仓)")

        tkt = RecommendedTicket(
            mode="PARLAY_2X1",
            effective_odds=round(comb_sp, 4),
            joint_prob=round(joint_p, 5),
            ev=round(joint_ev, 5),
            kelly_quarter=round(min(1.0, 0.25 * kelly_full), 4),
            tier=tier,
            stake_units=stake,
            legs=ordered,
            clv_redline=_build_clv_redline(ordered),
            rationale=(
                f"双达标二串一({ordered[0].market}+{ordered[1].market}) | "
                f"联合赔率{comb_sp:.2f}x | 联合胜率{joint_p*100:.1f}% vs 保本{100.0/comb_sp:.1f}% | EV={joint_ev*100:+.2f}%"
            ),
            warnings=warns,
        )
        assert tkt.effective_odds >= min_odds - 1e-9
        parlay_candidates.append((score, tkt))

    parlay_candidates.sort(key=lambda x: x[0], reverse=True)
    best_parlays: List[RecommendedTicket] = []
    seen_pairs = set()
    for _, tkt in parlay_candidates:
        pair_key = tuple(sorted([lg.code for lg in tkt.legs]))
        if pair_key in seen_pairs and len(best_parlays) >= 1:
            continue
        seen_pairs.add(pair_key)
        best_parlays.append(tkt)
        if len(best_parlays) >= top_k_each:
            break

    # ---------- 3. 胜分差单关 2-3 档荷兰式覆盖（严格模式仅在 EV > 0 时准入）----------
    sfc_candidates: List[Tuple[float, RecommendedTicket]] = []
    adj_combos = [
        ("客胜1-5", "客胜6-10"), ("客胜6-10", "客胜11-15"), ("客胜11-15", "客胜16-20"),
        ("主胜1-5", "主胜6-10"), ("主胜6-10", "主胜11-15"), ("主胜11-15", "主胜16-20"),
        ("客胜1-5", "主胜1-5"),
        ("客胜1-5", "客胜6-10", "客胜11-15"), ("客胜6-10", "客胜11-15", "客胜16-20"),
        ("主胜1-5", "主胜6-10", "主胜11-15"), ("主胜6-10", "主胜11-15", "主胜16-20"),
    ]
    for ctx in active_contexts:
        if "SFC" not in ctx.single_allowed_markets:
            continue
        if not ctx.data_verified or ctx.mu_margin_cal is None or not ctx.sfc_sp_map:
            continue
        if ctx.ext_fair_spread_home is None:
            continue
        sfc_probs = margin_to_sfc_probs(ctx.mu_margin_cal, ctx.sigma_margin, ctx.df_margin)
        for combo in adj_combos:
            odds_seq = [ctx.sfc_sp_map.get(b) for b in combo]
            if not all(_is_valid_sp(o) for o in odds_seq):
                continue
            dutch = evaluate_dutching_combo(combo, [float(o) for o in odds_seq], [sfc_probs[b] for b in combo])
            if dutch.effective_odds < min_odds - 1e-9 or dutch.joint_prob < 0.25:
                continue
            if not allow_d_tier_fallback and dutch.ev <= 0.0:
                continue
            tier = "B" if (dutch.ev >= 0.03 and ctx.league == "NBA") else ("C" if dutch.ev >= 0.0 else "D")
            stake = {"A": 1.0, "B": 0.5, "C": 0.25, "D": 0.10}[tier]
            w_str = "/".join(f"{w*100:.1f}%" for w in dutch.stake_weights)
            tkt = RecommendedTicket(
                mode="SFC_DUTCHING",
                effective_odds=round(dutch.effective_odds, 4),
                joint_prob=round(dutch.joint_prob, 5),
                ev=round(dutch.ev, 5),
                kelly_quarter=round(min(1.0, 0.25 * dutch.kelly_full), 4),
                tier=tier,
                stake_units=stake,
                sfc_dutch=dutch,
                sfc_match_code=ctx.code,
                sfc_matchup=f"{ctx.away_team}@{ctx.home_team}",
                clv_redline=f"{ctx.code}胜分差单关：核查临场核心伤停与让分盘口未发生>=2分剧烈偏移",
                rationale=(
                    f"胜分差单关覆盖({'+'.join(combo)}) | 等赔率荷兰式有效赔率{dutch.effective_odds:.2f}x | "
                    f"分配比例 {w_str} | 命中率{dutch.joint_prob*100:.1f}% | EV={dutch.ev*100:+.2f}%"
                ),
            )
            assert tkt.effective_odds >= min_odds - 1e-9
            sfc_candidates.append((dutch.ev + 0.08 * dutch.joint_prob, tkt))

    sfc_candidates.sort(key=lambda x: x[0], reverse=True)
    best_sfc_dutching = [t for _, t in sfc_candidates[:top_k_each]]

    # ---------- 4. 选定唯一主推票（V3.1：单关优先 / 双达标才串 / 无达标空仓 PASS）----------
    primary: Optional[RecommendedTicket] = None
    if single_first:
        if best_parlays and best_parlays[0].tier == "A" and (
            not best_singles or best_parlays[0].ev > best_singles[0].ev + 0.02
        ):
            primary = best_parlays[0]
        elif best_singles:
            primary = best_singles[0]
        elif best_parlays:
            primary = best_parlays[0]
        elif best_sfc_dutching:
            primary = best_sfc_dutching[0]
    else:
        if best_parlays:
            primary = best_parlays[0]
        elif best_singles:
            primary = best_singles[0]
        elif best_sfc_dutching:
            primary = best_sfc_dutching[0]

    if primary is not None:
        assert primary.effective_odds >= min_odds - 1e-9, f"严重违约: 主推赔率 {primary.effective_odds} < {min_odds}"

    buy_watchlist = build_buy_trigger_watchlist(
        contexts=contexts,
        min_odds=min_odds,
        nba_only=nba_only,
        max_watch_items=5,
        precomputed_legs=all_legs,
        exclude_dxf=exclude_dxf,
    )

    # V5.2 双强串 vs 一强一铁胆 质量择优仲裁：
    # 若 primary 为双串(PARLAY_2X1)，但第二腿仅为擦边薄盘导致联合EV偏弱(< -3.8%)且联合胜率偏低(< 36.5%)，
    # 而同盘存在『头号强腿 × 顶级独赢稳胆(B预案)』在联合EV与联合胜率(+12%以上)上双双更优，则拒绝让擦边第二腿拖死头号强腿！
    # 反之，若两腿均为高价值强信号(如联合EV >= -3.8% 或高赔真倒挂正EV)，则100%保留高赔双强二串一拿满高回报！
    if (
        primary is not None
        and primary.mode == "PARLAY_2X1"
        and primary.ev < -0.038
        and primary.joint_prob < 0.365
    ):
        pb_cand_list = buy_watchlist.get("plan_b_anchor_pairs") or []
        if pb_cand_list:
            pb_top = pb_cand_list[0]
            leg_lk = {(g.code, g.pick_code): g for g in all_legs if not g.is_vetoed}
            pl1 = leg_lk.get((str(pb_top["leg1_code"]), str(pb_top.get("leg1_pick_code", ""))))
            pl2 = leg_lk.get((str(pb_top["leg2_code"]), str(pb_top.get("leg2_pick_code", ""))))
            if pl1 is not None and pl2 is not None:
                c_pb = float(pl1.sp) * float(pl2.sp)
                jp_pb = float(pb_top.get("joint_prob") or (pl1.model_prob * pl2.model_prob))
                ev_pb = jp_pb * c_pb - 1.0
                if (
                    min_odds - 1e-9 <= c_pb <= max_parlay_odds
                    and ev_pb > primary.ev + 0.008
                    and jp_pb >= primary.joint_prob + 0.12
                ):
                    primary = RecommendedTicket(
                        mode="PARLAY_2X1",
                        effective_odds=round(c_pb, 4),
                        joint_prob=round(jp_pb, 5),
                        ev=round(ev_pb, 5),
                        kelly_quarter=round(min(0.50, max(0.0, 0.25 * ev_pb / max(c_pb - 1.0, 0.1))), 4),
                        tier=str(pb_top.get("recommended_tier", "B")),
                        stake_units=float(pb_top.get("recommended_stake_units", 0.50)),
                        legs=[pl1, pl2],
                        clv_redline=_build_clv_redline([pl1, pl2]),
                        rationale=(
                            f"V5.2择优锁定(头号强腿{pl1.market}+顶级稳胆{pl2.market}，淘汰擦边弱二腿) | "
                            f"联合赔率{c_pb:.2f}x | 联合胜率{jp_pb*100:.1f}% | EV={ev_pb*100:+.2f}%"
                        ),
                        warnings=list(dict.fromkeys(pl1.warnings + pl2.warnings)),
                    )

    # ---------- 5. V4.5.2 用户指令强制出单安全回退模式（must_bet=True：若当日已就位『B预案(满格错价主腿×独赢稳胆)』则硬性锁定保留B预案，绝不用0达标腿凑单覆盖！）----------
    used_must_bet_fallback = False
    used_plan_b_in_must_bet = False
    if primary is None and must_bet:
        pb_list = buy_watchlist.get("plan_b_anchor_pairs") or []
        if pb_list:
            pb0 = pb_list[0]
            leg_lookup = {(g.code, g.pick_code): g for g in all_legs if not g.is_vetoed}
            pb_l1 = leg_lookup.get((str(pb0["leg1_code"]), str(pb0.get("leg1_pick_code", ""))))
            pb_l2 = leg_lookup.get((str(pb0["leg2_code"]), str(pb0.get("leg2_pick_code", ""))))
            if pb_l1 is not None and pb_l2 is not None:
                comb_pb = float(pb_l1.sp) * float(pb_l2.sp)
                if min_odds - 1e-9 <= comb_pb <= max_parlay_odds:
                    jp_pb = float(pb0.get("joint_prob") or (pb_l1.model_prob * pb_l2.model_prob))
                    jev_pb = jp_pb * comb_pb - 1.0
                    pb_tier = str(pb0.get("recommended_tier", "B"))
                    pb_stake = float(pb0.get("recommended_stake_units", 0.50))
                    primary = RecommendedTicket(
                        mode="PARLAY_2X1",
                        effective_odds=round(comb_pb, 4),
                        joint_prob=round(jp_pb, 5),
                        ev=round(jev_pb, 5),
                        kelly_quarter=round(min(0.50, max(0.0, 0.25 * jev_pb / max(comb_pb - 1.0, 0.1))), 4),
                        tier=pb_tier,
                        stake_units=pb_stake,
                        legs=[pb_l1, pb_l2],
                        clv_redline=_build_clv_redline([pb_l1, pb_l2]),
                        rationale=(
                            f"B预案优先锁定({pb_l1.market}满格错价主腿+{pb_l2.market}硬基本面独赢稳胆) | "
                            f"联合赔率{comb_pb:.2f}x | 联合胜率{jp_pb*100:.1f}% | EV={jev_pb*100:+.2f}%"
                        ),
                        warnings=list(dict.fromkeys(pb_l1.warnings + pb_l2.warnings)),
                    )
                    used_plan_b_in_must_bet = True

    if primary is None and must_bet:
        # V5.0.1 单票主推硬铁律：单张唯一主推单仅准从稳胆安全性排名前 3 的真铁胆中选搭子（第 4-6 名仅留给大盘日多单副票），
        # 严禁为了贪 1.40+ 表面赔率跳过前 3 名高胜率真铁胆(如马刺1.05/绿军1.08)去选第 4-6 名低胜率伪稳胆(如湖人1.44)！
        top3_anchors = [
            a
            for a in (buy_watchlist.get("safe_ml_anchors") or [])[:3]
            if isinstance(a, dict) and "code" in a and "pick_code" in a
        ]
        safe_anchor_keys = {(str(a["code"]), str(a["pick_code"])) for a in top3_anchors}
        anc_rank_bonus = {
            (str(a["code"]), str(a["pick_code"])): 0.025 * (3 - idx)
            for idx, a in enumerate(top3_anchors)
        }
        ctx_map_mb: Dict[str, MatchMarketContext] = {c.code: c for c in active_contexts}
        safe_legs = [
            lg
            for lg in valid_legs
            if not lg.is_vetoed
            and lg.model_prob >= min_leg_prob
            and lg.sp <= max_single_odds
            and (
                lg.code not in ctx_map_mb
                or audit_leg_fundamentals_fact_checked(
                    ctx_map_mb[lg.code], lg, is_anchor=((lg.code, lg.pick_code) in safe_anchor_keys)
                )["passed"]
            )
            and (
                (lg.code, lg.pick_code) in safe_anchor_keys
                or (
                    lg.edge_tag not in ("DIVERGE", "UNVERIFIED", "FLAT_SP_TRAP", "FALLING_KNIFE")
                    and not lg.is_thin_high_water_bait
                    and not lg.is_tactical_form_collapse
                    and (
                        is_v31_qualified_leg(lg)
                        or (lg.market == "RFSF" and (lg.ext_edge_pts or 0.0) >= 0.6)
                        or (lg.market == "DXF" and (lg.ext_edge_pts or 0.0) >= 1.3)
                        or (
                            lg.market == "SF"
                            and lg.model_prob >= 0.45
                            and (lg.sp < 1.70 or lg.sl_form_edge_pts is None or lg.sl_form_edge_pts >= -0.50)
                        )
                    )
                )
            )
        ]
        # 若全盘极干，退回所有零红队禁区且非反向偏离的合规腿（无任何单腿最低赔率限制，仅在串关时校验联合赔率 >= min_odds）
        if len({lg.code for lg in safe_legs}) < 2 and not any(lg.single_allowed and lg.sp >= min_odds for lg in safe_legs):
            safe_legs = [
                lg
                for lg in valid_legs
                if not lg.is_vetoed
                and lg.model_prob >= min_leg_prob
                and lg.sp <= max_single_odds
                and lg.edge_tag not in ("DIVERGE", "UNVERIFIED")
            ]

        mb_candidates: List[Tuple[float, RecommendedTicket]] = []
        for lg in safe_legs:
            if lg.single_allowed and min_odds - 1e-9 <= lg.sp <= max_single_odds:
                sc = lg.ev + _resonance_bonus(lg) + 0.04
                mb_candidates.append(
                    (
                        sc,
                        RecommendedTicket(
                            mode="SINGLE",
                            effective_odds=round(lg.sp, 4),
                            joint_prob=round(lg.model_prob, 5),
                            ev=round(lg.ev, 5),
                            kelly_quarter=round(min(0.25, 0.25 * lg.kelly_full), 4),
                            tier="C",
                            stake_units=0.25,
                            legs=[lg],
                            clv_redline=_build_clv_redline([lg]),
                            rationale=f"MustBet应急精选单关({lg.market}) | 零红队禁区 | 胜率{lg.model_prob*100:.1f}% | EV={lg.ev*100:+.2f}%",
                            warnings=list(lg.warnings) + ["⚠️ 今日未达严格A/B满格门槛，按MustBet指令输出全盘最干净C级0.25U轻仓方案"],
                        ),
                    )
                )
        for l1, l2 in combinations(safe_legs, 2):
            if l1.code == l2.code:
                continue
            if l1.pick_code == "DXF_UNDER" and l2.pick_code == "DXF_UNDER":
                continue
            comb_sp = l1.sp * l2.sp
            if comb_sp < min_odds - 1e-9 or comb_sp > max_parlay_odds:
                continue
            jp = l1.model_prob * l2.model_prob
            jev = jp * comb_sp - 1.0
            l1_is_anc = (l1.code, l1.pick_code) in safe_anchor_keys
            l2_is_anc = (l2.code, l2.pick_code) in safe_anchor_keys
            # V4.5 防卡盘稳胆优先：当一腿为正向错价盘口腿(让分优先)、另一腿为零B2B硬基本面独赢稳胆(赢1分即中)时，优先配对避免双浅让分卡盘！
            anti_hook_bonus = 0.0
            if (l1_is_anc and l2.market in ("RFSF", "DXF") and (l2.ext_edge_pts or 0.0) >= 0.45) or (
                l2_is_anc and l1.market in ("RFSF", "DXF") and (l1.ext_edge_pts or 0.0) >= 0.45
            ):
                main_lg = l2 if l1_is_anc else l1
                anc_lg = l1 if l1_is_anc else l2
                if main_lg.blind_edge_pts is None or main_lg.blind_edge_pts >= -0.25:
                    rfsf_main_pref = 0.025 if main_lg.market == "RFSF" else 0.0
                    rk_b = anc_rank_bonus.get((anc_lg.code, anc_lg.pick_code), 0.0)
                    anti_hook_bonus = (
                        0.16
                        + 0.28 * jp
                        + 0.03 * min(3.0, float(main_lg.ext_edge_pts or 0.0))
                        + 0.16 * anc_lg.model_prob
                        + rk_b
                        + rfsf_main_pref
                    )

            ordered = sorted(
                [l1, l2],
                key=lambda g: (1 if g.market in ("RFSF", "DXF") else 0, g.ev + _resonance_bonus(g)),
                reverse=True,
            )
            sc = jev + 0.75 * (_resonance_bonus(ordered[0]) + _resonance_bonus(ordered[1])) + 0.12 * min(jp, 0.55) + anti_hook_bonus
            mb_candidates.append(
                (
                    sc,
                    RecommendedTicket(
                        mode="PARLAY_2X1",
                        effective_odds=round(comb_sp, 4),
                        joint_prob=round(jp, 5),
                        ev=round(jev, 5),
                        kelly_quarter=round(min(0.25, max(0.0, 0.25 * jev / max(comb_sp - 1.0, 0.1))), 4),
                        tier="C",
                        stake_units=0.25,
                        legs=ordered,
                        clv_redline=_build_clv_redline(ordered),
                        rationale=(
                            f"MustBet应急最优二串一({ordered[0].market}+{ordered[1].market}) | 零红队禁区+防卡盘优先 | "
                            f"联合赔率{comb_sp:.2f}x | 联合胜率{jp*100:.1f}% | EV={jev*100:+.2f}%"
                        ),
                        warnings=list(dict.fromkeys(ordered[0].warnings + ordered[1].warnings))
                        + ["⚠️ 今日未达严格A/B满格门槛，按MustBet指令输出全盘最干净防卡盘C级0.25U方案"],
                    ),
                )
            )
        if mb_candidates:
            mb_candidates.sort(key=lambda x: x[0], reverse=True)
            primary = mb_candidates[0][1]
            assert primary.effective_odds >= min_odds - 1e-9
            used_must_bet_fallback = True
        else:
            # V5.2 防断流兜底：若 safe_legs 中仅剩超低赔腿导致乘积均 < min_odds，自动在全盘零红队禁区合规腿中选最优达标票，确保有球绝不误空仓
            fallback_pool = [
                lg for lg in valid_legs
                if not lg.is_vetoed and lg.model_prob >= min_leg_prob and lg.sp <= max_single_odds
                and lg.edge_tag not in ("DIVERGE", "UNVERIFIED")
            ]
            fb_cands: List[Tuple[float, RecommendedTicket]] = []
            for l1, l2 in combinations(fallback_pool, 2):
                if l1.code == l2.code:
                    continue
                comb_sp = l1.sp * l2.sp
                if comb_sp < min_odds - 1e-9 or comb_sp > max_parlay_odds:
                    continue
                jp = l1.model_prob * l2.model_prob
                jev = jp * comb_sp - 1.0
                ordered = sorted([l1, l2], key=lambda g: g.ev + _resonance_bonus(g), reverse=True)
                sc = jev + 0.55 * (_resonance_bonus(ordered[0]) + _resonance_bonus(ordered[1])) + 0.18 * jp
                fb_cands.append((
                    sc,
                    RecommendedTicket(
                        mode="PARLAY_2X1",
                        effective_odds=round(comb_sp, 4),
                        joint_prob=round(jp, 5),
                        ev=round(jev, 5),
                        kelly_quarter=0.05,
                        tier="C",
                        stake_units=0.25,
                        legs=ordered,
                        clv_redline=_build_clv_redline(ordered),
                        rationale=f"MustBet全盘兜底二串一 | 联合赔率{comb_sp:.2f}x | 联合胜率{jp*100:.1f}%",
                        warnings=list(dict.fromkeys(ordered[0].warnings + ordered[1].warnings)),
                    ),
                ))
            if fb_cands:
                fb_cands.sort(key=lambda x: x[0], reverse=True)
                primary = fb_cands[0][1]
                used_must_bet_fallback = True

    if primary is not None and used_plan_b_in_must_bet:
        verdict = "PLAN_B_ANCHOR_PICK"
    elif primary is not None and used_must_bet_fallback:
        verdict = "MUST_BET_SAFE_PICK"
    else:
        verdict = "BET_QUALIFIED" if (primary is not None and not allow_d_tier_fallback) else (
            "WATCH_FALLBACK" if primary is not None else "PASS_NO_BET"
        )
    pass_reason = ""
    if primary is None:
        if blocked_by_no_single_rule and not allow_d_tier_fallback:
            b0 = blocked_by_no_single_rule[0]
            pass_reason = (
                f"今日虽有 1 条达标强腿（{b0.code} {b0.matchup} {b0.market} {b0.pick_label} @{b0.sp:.2f}），"
                f"但体彩官方未对该场 {b0.market} 玩法开放单关（仅支持串关），且全盘无第 2 条独立达标腿可配对二串一；"
                f"严格执行 V3.2 纪律空仓观望（0.00U），绝不硬凑负 EV 拖油瓶第二腿！"
            )
        else:
            mkt_desc = (
                f"（实战纯【胜负+让分】模式：NBA让分多源共识滞后>=2.0分 且零红队/GTD盲窗禁区、可出票赔率>={min_odds:.2f}x）"
                if exclude_dxf
                else f"（NBA让分多源共识滞后>=2.0分 / 大小分>=2.5分 且零红队/GTD盲窗禁区、可出票赔率>={min_odds:.2f}x）"
            )
            pass_reason = (
                f"今日全盘 {n_on_sale} 场（NBA已核 {n_nba_verified} 场）中，没有任何场次达到 V3.2 硬准入门槛"
                f"{mkt_desc}，严格执行空仓观望（0.00U），拒绝强行凑单送抽水！"
            )

    return {
        "version": "4.0",
        "exclude_dxf": exclude_dxf,
        "min_odds": min_odds,
        "verdict": verdict,
        "pass_reason": pass_reason,
        "blocked_single_legs": blocked_by_no_single_rule,
        "buy_watchlist": buy_watchlist,
        "all_legs": all_legs,
        "valid_legs": valid_legs,
        "qualified_legs": qualified_legs,
        "vetoed_legs": vetoed_legs,
        "best_parlays": best_parlays,
        "best_singles": best_singles,
        "best_sfc_dutching": best_sfc_dutching,
        "primary_recommendation": primary,
    }


def summarize_top_unique_pick(opt_res: Dict[str, object]) -> dict:
    """提取任意一轮优化器输出中的【唯一头号方案】（A正式票 -> B预案第1顺位 -> 先手抢盘第1顺位 -> PASS），用于双轨清晰对照。"""
    pr: Optional[RecommendedTicket] = opt_res.get("primary_recommendation")  # type: ignore[assignment]
    verdict = str(opt_res.get("verdict") or "PASS_NO_BET")
    if pr is not None:
        if pr.mode == "SFC_DUTCHING" and pr.sfc_dutch is not None:
            sig = f"SFC:{pr.sfc_match_code}:{'+'.join(pr.sfc_dutch.selections)}"
            title = f"{pr.sfc_match_code} {pr.sfc_matchup} 胜分差({'+'.join(pr.sfc_dutch.selections)})"
            has_dxf = False
        else:
            sig = "|".join(f"{g.code}:{g.pick_code}:{g.line}:{g.sp:.2f}" for g in sorted(pr.legs, key=lambda x: x.code))
            title = " × ".join(f"{g.code} {g.matchup} {g.market} {g.pick_label} @{g.sp:.2f}" for g in pr.legs)
            has_dxf = any(g.market == "DXF" for g in pr.legs)
        if verdict == "PLAN_B_ANCHOR_PICK":
            ch = "B预案(错价主腿×独赢稳胆)"
        elif verdict == "MUST_BET_SAFE_PICK":
            ch = "应急轻仓票"
        else:
            ch = "A正式主推票"
        return {
            "has_pick": True,
            "channel": ch,
            "signature": sig,
            "title": title,
            "odds": round(float(pr.effective_odds), 4),
            "prob": round(float(pr.joint_prob), 4),
            "tier": pr.tier,
            "stake_units": pr.stake_units,
            "punch_guide": format_ticket_punch_guide(pr),
            "has_dxf": has_dxf,
        }

    wl = opt_res.get("buy_watchlist") or {}
    if isinstance(wl, dict) and wl.get("plan_b_anchor_pairs"):
        pb = wl["plan_b_anchor_pairs"][0]
        sig = "|".join(sorted([f"{pb['leg1_code']}:{pb['leg1_label']}", f"{pb['leg2_code']}:{pb['leg2_label']}"]))
        title = f"{pb['leg1_code']} {pb['leg1_matchup']} {pb['leg1_label']} × {pb['leg2_code']} {pb['leg2_matchup']} {pb['leg2_label']}"
        return {
            "has_pick": True,
            "channel": "B预案(错价主腿×独赢稳胆)",
            "signature": sig,
            "title": title,
            "odds": round(float(pb["combined_odds"]), 4),
            "prob": round(float(pb["joint_prob"]), 4),
            "tier": str(pb.get("recommended_tier", "B")),
            "stake_units": float(pb.get("recommended_stake_units", 0.5)),
            "punch_guide": (
                f"{pb['leg1_button']} ＋ {pb['leg2_button']} ｜ "
                f"投50元={pb['payout_50']:.2f}元 / 投100元={pb['payout_100']:.2f}元"
            ),
            "has_dxf": (pb.get("leg1_market") == "DXF"),
        }

    if isinstance(wl, dict) and wl.get("rush_pair_suggestions"):
        rp = wl["rush_pair_suggestions"][0]
        sig = "|".join(sorted([f"{rp['leg1_code']}:{rp['leg1_label']}", f"{rp['leg2_code']}:{rp['leg2_label']}"]))
        title = f"{rp['leg1_code']} {rp['leg1_matchup']} {rp['leg1_label']} × {rp['leg2_code']} {rp['leg2_matchup']} {rp['leg2_label']}"
        return {
            "has_pick": True,
            "channel": f"先手抢盘配对(第2腿差{rp['leg2_shortfall_pts']:.1f}分)",
            "signature": sig,
            "title": title,
            "odds": round(float(rp["combined_odds"]), 4),
            "prob": 0.0,
            "tier": "C",
            "stake_units": 0.25,
            "punch_guide": (
                f"{rp['leg1_button']} ＋ {rp['leg2_button']} ｜ "
                f"投50元={rp['payout_50']:.2f}元 / 投100元={rp['payout_100']:.2f}元"
            ),
            "has_dxf": ("DXF" in str(rp.get("leg1_label")) or "DXF" in str(rp.get("leg2_label"))),
        }

    return {
        "has_pick": False,
        "channel": "PASS",
        "signature": "PASS",
        "title": "空仓观望（当前无达标买点）",
        "odds": 0.0,
        "prob": 0.0,
        "tier": "PASS",
        "stake_units": 0.0,
        "punch_guide": "",
        "has_dxf": False,
    }


def summarize_dxf_buy_pick(opt_res: Dict[str, object]) -> dict:
    """V5.3 大小分买点专用提取器：严守【真单关直出 -> 独赢稳胆B预案优先(保50%+高命中) -> 仅A/B级双达标兜底】，绝不把未达标抢盘配对或D级30%低胜率双硬腿当成大小分买点报警！"""
    best_singles: List[RecommendedTicket] = opt_res.get("best_singles") or []  # type: ignore[assignment]
    for sg in best_singles:
        if sg.legs and sg.legs[0].market == "DXF":
            g = sg.legs[0]
            return {
                "has_pick": True,
                "channel": "A正式单关票",
                "signature": f"{g.code}:{g.pick_code}:{g.line}:{g.sp:.2f}",
                "title": f"{g.code} {g.matchup} {g.market} {g.pick_label} @{g.sp:.2f}",
                "odds": round(float(sg.effective_odds), 4),
                "prob": round(float(sg.joint_prob), 4),
                "tier": sg.tier,
                "stake_units": sg.stake_units,
                "punch_guide": format_ticket_punch_guide(sg),
                "has_dxf": True,
            }

    wl = opt_res.get("buy_watchlist") or {}
    dxf_pb_list = (wl.get("dxf_anchor_pairs") or []) if isinstance(wl, dict) else []
    if not dxf_pb_list and isinstance(wl, dict):
        dxf_pb_list = [p for p in (wl.get("plan_b_anchor_pairs") or []) if p.get("leg1_market") == "DXF"]
    if dxf_pb_list:
        pb = dxf_pb_list[0]
        sig = "|".join(sorted([f"{pb['leg1_code']}:{pb['leg1_label']}", f"{pb['leg2_code']}:{pb['leg2_label']}"]))
        title = f"{pb['leg1_code']} {pb['leg1_matchup']} {pb['leg1_label']} × {pb['leg2_code']} {pb['leg2_matchup']} {pb['leg2_label']}"
        return {
            "has_pick": True,
            "channel": "B预案(大小分错价主腿×独赢稳胆)",
            "signature": sig,
            "title": title,
            "odds": round(float(pb["combined_odds"]), 4),
            "prob": round(float(pb["joint_prob"]), 4),
            "tier": str(pb.get("recommended_tier", "C")),
            "stake_units": float(pb.get("recommended_stake_units", 0.25)),
            "punch_guide": (
                f"{pb['leg1_button']} ＋ {pb['leg2_button']} ｜ "
                f"投50元={pb['payout_50']:.2f}元 / 投100元={pb['payout_100']:.2f}元"
            ),
            "has_dxf": True,
        }

    # 仅在全盘无合适独赢稳胆、且存在两条均100%达标、评级达 A/B 级(联合胜率>=35%，严禁 D 级凑数单)的二串一时才允许交付
    best_parlays: List[RecommendedTicket] = opt_res.get("best_parlays") or []  # type: ignore[assignment]
    for pl in best_parlays:
        if (
            any(g.market == "DXF" for g in pl.legs)
            and pl.tier in ("A", "B")
            and float(pl.joint_prob) >= 0.35
        ):
            sig = "|".join(f"{g.code}:{g.pick_code}:{g.line}:{g.sp:.2f}" for g in sorted(pl.legs, key=lambda x: x.code))
            title = " × ".join(f"{g.code} {g.matchup} {g.market} {g.pick_label} @{g.sp:.2f}" for g in pl.legs)
            return {
                "has_pick": True,
                "channel": "A正式双达标票",
                "signature": sig,
                "title": title,
                "odds": round(float(pl.effective_odds), 4),
                "prob": round(float(pl.joint_prob), 4),
                "tier": pl.tier,
                "stake_units": pl.stake_units,
                "punch_guide": format_ticket_punch_guide(pl),
                "has_dxf": True,
            }

    return {
        "has_pick": False,
        "channel": "PASS",
        "signature": "PASS",
        "title": "空仓观望（当前无达标大小分买点）",
        "odds": 0.0,
        "prob": 0.0,
        "tier": "PASS",
        "stake_units": 0.0,
        "punch_guide": "",
        "has_dxf": False,
    }


def _extract_team_window_stats(ctx: MatchMarketContext, is_home_side: bool, as_opponent: bool = False) -> dict:
    """优先直接读取强类型原始数值字段（双源不一致时：我方取 min 保守下界，对手取 max 保守上界）。"""
    swr = ctx.home_season_win_rate if is_home_side else ctx.away_season_win_rate
    if as_opponent:
        bound_wr = ctx.home_wr_max if is_home_side else ctx.away_wr_max
        bound_st = ctx.home_streak_max if is_home_side else ctx.away_streak_max
    else:
        bound_wr = ctx.home_wr_min if is_home_side else ctx.away_wr_min
        bound_st = ctx.home_streak_min if is_home_side else ctx.away_streak_min
    l_wr = (
        bound_wr
        if bound_wr is not None
        else (
            ctx.home_recent_win_rate
            if (is_home_side and ctx.home_recent_win_rate is not None)
            else (
                ctx.away_recent_win_rate
                if (not is_home_side and ctx.away_recent_win_rate is not None)
                else (ctx.home_l10_win_rate if is_home_side else ctx.away_l10_win_rate)
            )
        )
    )
    l_net: Optional[float] = ctx.home_recent_net if is_home_side else ctx.away_recent_net
    last_margin: Optional[int] = ctx.home_last_game_margin if is_home_side else ctx.away_last_game_margin
    streak = bound_st if bound_st is not None else (ctx.home_recent_streak if is_home_side else ctx.away_recent_streak)
    b2b = (
        (ctx.home_b2b or "主" in ctx.b2b_tag or "双B2B" in ctx.b2b_tag)
        if is_home_side
        else (ctx.away_b2b or "客" in ctx.b2b_tag or "双B2B" in ctx.b2b_tag)
    )
    rec_txt = ""
    if ctx.fund_summary and "@" in ctx.fund_summary:
        seg_a, seg_h = ctx.fund_summary.split("@", 1)
        seg = (seg_h if is_home_side else seg_a).strip()
        rec_txt = seg
        m_rec = re.match(r"^(\d+)-(\d+)\b", seg)
        if m_rec and swr is None:
            w_c, l_c = int(m_rec.group(1)), int(m_rec.group(2))
            if w_c + l_c >= 10:
                swr = w_c / float(w_c + l_c)
        if ctx.home_recent_win_rate is None and is_home_side or (ctx.away_recent_win_rate is None and not is_home_side):
            m_l8 = re.search(r"L8:(\d+)-(\d+)/([+-]?\d+(?:\.\d+)?)", seg)
            if m_l8:
                lw, ll = int(m_l8.group(1)), int(m_l8.group(2))
                if lw + ll > 0:
                    l_wr = lw / float(lw + ll)
                if l_net is None:
                    l_net = float(m_l8.group(3))
            elif l_net is None:
                m_l10 = re.search(r"近(\d+)场(\d+)-(\d+)\([^)]*Net([+-]?\d+(?:\.\d+)?)", seg)
                if m_l10:
                    lw, ll = int(m_l10.group(2)), int(m_l10.group(3))
                    if lw + ll > 0 and l_wr is None:
                        l_wr = lw / float(lw + ll)
                    l_net = float(m_l10.group(4))
    return {
        "season_wr": swr,
        "recent_wr": l_wr,
        "recent_net": l_net,
        "last_game_margin": last_margin,
        "streak": streak,
        "is_b2b": b2b,
        "raw_text": rec_txt,
    }


def audit_leg_fundamentals_fact_checked(
    ctx: MatchMarketContext,
    lg: CandidateLeg,
    is_anchor: bool = False,
) -> dict:
    """定单前强制自动基本面正反双审与反胡说核验器（100% 绑定原始库字段，正反双向实情直出）。

    返回 `{"passed": bool, "veto_reason": str, "pros": List[str], "risks": List[str], "audit_line": str}`。
    """
    is_home_side = lg.pick_code in ("RFSF_HOME", "SF_HOME")
    my = _extract_team_window_stats(ctx, is_home_side, as_opponent=False)
    opp = _extract_team_window_stats(ctx, not is_home_side, as_opponent=True)
    my_gtd = ctx.home_gtd_exposure_pts if is_home_side else ctx.away_gtd_exposure_pts
    opp_fresh_loss = ctx.away_fresh_injury_loss_pts if is_home_side else ctx.home_fresh_injury_loss_pts
    my_fresh_loss = ctx.home_fresh_injury_loss_pts if is_home_side else ctx.away_fresh_injury_loss_pts
    is_qual = is_v31_qualified_leg(lg)

    # ---------- 硬红牌自动否决（不待用户追问，定单前直接毙掉伪机会与确认偏误陷阱） ----------
    if not is_qual:
        # 红牌 1：赛季胜率 <30% 摆烂鱼腩背靠背（或近期胜率<=25%背靠背），如 6-24 主B2B 快船+9.5
        if my["is_b2b"] and (
            (my["season_wr"] is not None and my["season_wr"] < 0.30)
            or (my["recent_wr"] is not None and my["recent_wr"] <= 0.25 and my["streak"] <= -1)
        ):
            return {
                "passed": False,
                "veto_reason": f"背靠背摆烂鱼腩红牌：我方B2B且胜率偏低({my['raw_text']})，拒绝浅差诱盘",
                "pros": [],
                "risks": [],
                "audit_line": "",
            }
        # 红牌 1B（V5.2.1）：非背靠背但全季胜率 <22% 的极度摆烂鱼腩（如 4-26 国王 13.3%、6-25 快船 19.4%、5-28 雄鹿 15.2%），
        # 若近期仍在连败(streak <= -2)且近期胜率 <= 30%，在线差 < 1.50 分的薄垫区严禁顶上应急主腿！
        if (
            not is_anchor
            and my["season_wr"] is not None
            and my["season_wr"] < 0.22
            and my["streak"] <= -2
            and (my["recent_wr"] is None or my["recent_wr"] <= 0.30)
            and (lg.ext_edge_pts or 0.0) < 1.50
        ):
            return {
                "passed": False,
                "veto_reason": (
                    f"极低胜率摆烂鱼腩薄垫红牌：我方全季胜率仅{my['season_wr']*100:.1f}%且{abs(my['streak'])}连败({my['raw_text']})，"
                    f"线差{lg.ext_edge_pts or 0:.2f}分<1.50分严禁充当主力腿"
                ),
                "pros": [],
                "risks": [],
                "audit_line": "",
            }
        # 红牌 2：深让分主推（让 >=7.5 分，如热火-8.5）顶着近期极度火热的受让对手（近8/10场胜率>=75%，如黄蜂L8 7-1）且盲测基本面严重反向背离 <= -3.0 分
        my_line = (lg.line if is_home_side else -lg.line) if (lg.market == "RFSF" and lg.line is not None) else 0.0
        if (
            lg.market == "RFSF"
            and my_line <= -7.5
            and opp["recent_wr"] is not None
            and opp["recent_wr"] >= 0.75
            and lg.blind_edge_pts is not None
            and lg.blind_edge_pts <= -3.0
        ):
            return {
                "passed": False,
                "veto_reason": (
                    f"对手火热深让反向红牌：受让方近况火热({opp['raw_text']})且盲测反向背离 {lg.blind_edge_pts:+.1f} 分，拒绝强让深盘"
                ),
                "pros": [],
                "risks": [],
                "audit_line": "",
            }
        # 红牌 3：我方新增重伤净损 >= 3.5 分但盘口优势不足 1.5 分
        if my_fresh_loss >= 3.5 and (lg.ext_edge_pts or 0.0) < 1.5 and not is_anchor:
            return {
                "passed": False,
                "veto_reason": f"我方新增核心伤停重创(-{my_fresh_loss:.1f}分)且盘口补偿不足",
                "pros": [],
                "risks": [],
                "audit_line": "",
            }
        # 红牌 4（V4.6.4 / V5.2.2）：非 NBA 低赔独赢蚊子肉伪稳胆红牌（防止单源掉线漏记跨赛B2B、近10场胜率<60%伪连胜或客场冷态低赔去顶主场连胜队）
        if ctx.league != "NBA" and lg.market == "SF" and lg.sp < 1.55:
            my_wr_v = my["recent_wr"]
            if (
                ctx.non_nba_form_source in ("500", "dxvs")
                or my_wr_v is None
                or my_wr_v < 0.60
                or (my["streak"] <= 0 and my_wr_v < 0.65)
                or (not is_home_side and opp["streak"] >= 2 and my["streak"] < 3 and lg.model_prob < 0.78)
            ):
                return {
                    "passed": False,
                    "veto_reason": (
                        f"非NBA低赔伪稳胆红牌：战绩源={ctx.non_nba_form_source or '双源核定'} / "
                        f"我方双源取严连胜下界={my['streak']:+d}(胜率{((my_wr_v or 0.0)*100):.0f}%) "
                        f"vs 对手连胜上界={opp['streak']:+d}，严禁博<60%胜率或单源残缺低赔独赢防爆冷"
                    ),
                    "pros": [],
                    "risks": [],
                    "audit_line": "",
                }
        # 红牌 5（V5.1）：薄垫偏高水诱盘红牌（体彩压低对侧水位<=1.65严防对侧、用>=1.75高水诱买我方且线差<1.15分且无美盘突进）
        if lg.market == "RFSF" and lg.is_thin_high_water_bait and (lg.ext_edge_pts or 0.0) < 1.15:
            return {
                "passed": False,
                "veto_reason": f"薄垫偏高水诱盘红牌：竞彩高水{lg.sp:.2f}vs对侧低水{lg.opp_sp or 0:.2f}设防且线差仅{lg.ext_edge_pts or 0:.2f}分",
                "pros": [],
                "risks": [],
                "audit_line": "",
            }

    # ---------- 正反双向事实卡片（100% 原始库数值，绝不报喜不报忧） ----------
    pros: List[str] = []
    risks: List[str] = []

    if opp["is_b2b"] and not my["is_b2b"]:
        pros.append("体能占优(对手背靠背/我方休整)")
    elif my["is_b2b"] and not opp["is_b2b"]:
        risks.append("我方背靠背连续作战")

    if my["streak"] >= 2:
        pros.append(f"我方{my['streak']}连胜")
    elif my["streak"] <= -2:
        risks.append(f"我方近期{abs(my['streak'])}连败")

    if opp["streak"] <= -2:
        pros.append(f"对手{abs(opp['streak'])}连败")
    elif opp["streak"] >= 3:
        risks.append(f"对手近期{opp['streak']}连胜")

    if my["recent_net"] is not None and opp["recent_net"] is not None:
        if my["recent_net"] - opp["recent_net"] >= 4.0:
            pros.append(f"近期净胜分占优({my['recent_net']:+.1f} vs {opp['recent_net']:+.1f})")
        elif my["recent_net"] - opp["recent_net"] <= -4.0:
            risks.append(f"近期净胜分弱于对手({my['recent_net']:+.1f} vs {opp['recent_net']:+.1f})")

    if opp_fresh_loss >= 1.5:
        pros.append(f"对手新增主力缺阵净损-{opp_fresh_loss:.1f}分")
    if my_fresh_loss >= 1.2:
        risks.append(f"我方新增伤停净损-{my_fresh_loss:.1f}分")
    if my_gtd >= 1.2:
        risks.append(f"我方GTD待定敞口{my_gtd:.1f}分")

    if lg.market == "RFSF" and lg.blind_edge_pts is not None:
        if lg.blind_edge_pts >= 0.8:
            pros.append(f"盲测同向支持({lg.blind_edge_pts:+.1f}分)")
        elif lg.blind_edge_pts <= -0.8:
            risks.append(f"盲测偏保守({lg.blind_edge_pts:+.1f}分，主要靠外盘共识驱动)")
    if lg.ext_move_regime == "SYNC_STEAM_BREAKOUT":
        pros.append(f"外盘{ctx.ext_n_books}庄同步顺势突破(零回吐)")
    elif lg.ext_move_regime == "PEAK_REVERSAL_BUYBACK":
        risks.append(f"外盘较日内极值已回吐{lg.peak_reversal_pts:.2f}分(警惕临场回补)")
    elif lg.ext_move_regime == "SPLIT_BOOK_DIVERGENCE":
        risks.append(f"外盘各庄存在分歧(std={ctx.ext_book_std:.2f}分)")
    if ctx.non_nba_form_conflicts:
        risks.append("双源战绩漏场差异已按从严下界核定")

    pro_s = "、".join(pros[:3]) if pros else "外盘多庄公允共识同向支撑"
    risk_s = "、".join(risks[:2]) if risks else "无显著逆风红牌"
    audit_line = f"✅利好：{pro_s} ｜ ⚠️实情风险核查：{risk_s}"
    return {
        "passed": True,
        "veto_reason": "",
        "pros": pros,
        "risks": risks,
        "audit_line": audit_line,
    }


def build_disjoint_parlay_portfolio(
    contexts: List[MatchMarketContext],
    min_odds: float = DEFAULT_MIN_ODDS,
    max_parlay_odds: float = 4.50,
    max_tickets: int = 3,
    exclude_dxf: bool = True,
) -> List[dict]:
    """V4.6 大盘日多单互不重叠 2串1 出票矩阵生成器（NBA 主战场 + 欧亚小联赛全覆盖）。

    核心纪律：
    1. 实战默认 `exclude_dxf=True`（100% 纯胜负 SF + 让分胜负 RFSF，彻底剔除大小分高方差噪音）；
    2. 跨单 100% 场次物理隔离（`used_codes` 互不重叠）：任一冷门绝不连坐两张实票；
    3. 小联赛不物理隔离：当在售同时含已核验 NBA 与已核验非 NBA（西篮甲/德篮甲/欧篮联/澳篮联）场次时，
       自动分配『方案一 · NBA 主力首推』+『方案二 · 欧亚小联赛精选』+『方案三 · 大盘日独立分散第二单』；
    4. 防卡盘优先：优先锁定『双达标正式单』、『B预案（满格错价×零B2B独赢稳胆）』、『正向错价让分主腿×零B2B独赢稳胆』或『双零B2B硬基本面独赢稳胆』。
    """
    if max_tickets <= 0 or not contexts:
        return []

    verified_ctx = [c for c in contexts if c.data_verified]
    if len(verified_ctx) < 1:
        return []

    ctx_by_code: Dict[str, MatchMarketContext] = {c.code: c for c in verified_ctx}
    all_legs: List[CandidateLeg] = []
    for c in verified_ctx:
        all_legs.extend(evaluate_match_legs(c))
    if exclude_dxf:
        all_legs = [g for g in all_legs if g.market != "DXF"]

    wl_all = build_buy_trigger_watchlist(
        contexts=verified_ctx,
        min_odds=min_odds,
        nba_only=False,
        max_watch_items=8,
        precomputed_legs=all_legs,
        exclude_dxf=exclude_dxf,
    )
    anchor_map: Dict[Tuple[str, str], dict] = {
        (str(a["code"]), str(a["pick_code"])): a
        for a in (wl_all.get("safe_ml_anchors") or [])
        if isinstance(a, dict) and "code" in a and "pick_code" in a
    }

    clean_legs: List[CandidateLeg] = []
    for lg in all_legs:
        if lg.is_vetoed or lg.sp > 3.20 or lg.model_prob < 0.42:
            continue
        if lg.edge_tag in ("DIVERGE", "UNVERIFIED", "FLAT_SP_TRAP", "FALLING_KNIFE"):
            continue
        c_obj = ctx_by_code.get(lg.code)
        if c_obj is None:
            continue
        is_home_side = lg.pick_code in ("RFSF_HOME", "SF_HOME")
        my_gtd = c_obj.home_gtd_exposure_pts if is_home_side else c_obj.away_gtd_exposure_pts
        my_b2b = (
            (c_obj.home_b2b or "主" in c_obj.b2b_tag or "双B2B" in c_obj.b2b_tag)
            if is_home_side
            else (c_obj.away_b2b or "客" in c_obj.b2b_tag or "双B2B" in c_obj.b2b_tag)
        )
        my_st = c_obj.home_recent_streak if is_home_side else c_obj.away_recent_streak

        is_anc = (lg.code, lg.pick_code) in anchor_map
        is_qual = is_v31_qualified_leg(lg)
        aud_res = audit_leg_fundamentals_fact_checked(c_obj, lg, is_anchor=is_anc)
        if not aud_res["passed"]:
            continue
        if is_anc or is_qual:
            clean_legs.append(lg)
            continue

        if lg.market == "RFSF":
            if my_gtd >= 3.2 and (lg.ext_edge_pts or 0.0) < 2.5:
                continue
            blind_ok = (
                lg.blind_edge_pts is None
                or lg.blind_edge_pts >= -0.45
                or (
                    lg.ext_n_books >= 4
                    and lg.ext_book_std <= 0.45
                    and (lg.ext_edge_pts or 0.0) >= 1.2
                    and lg.blind_edge_pts >= -1.5
                )
            )
            if (lg.ext_edge_pts or 0.0) >= 0.45 and blind_ok and lg.model_prob >= 0.50:
                clean_legs.append(lg)
        elif lg.market == "SF":
            if my_gtd >= 1.5 or my_b2b or my_st <= -3:
                continue
            if lg.model_prob >= 0.58 and (lg.blind_edge_pts is None or lg.blind_edge_pts >= 2.0):
                clean_legs.append(lg)

    def _describe_leg(lg: CandidateLeg) -> dict:
        c_obj = ctx_by_code.get(lg.code)
        anc = anchor_map.get((lg.code, lg.pick_code))
        if lg.market == "RFSF" and c_obj is not None and c_obj.ext_fair_spread_home is not None:
            ext_vs = f"竞彩主让 {c_obj.spread_home:+.1f} vs 外盘{c_obj.ext_n_books}庄 {c_obj.ext_fair_spread_home:+.2f}（正向优 {lg.ext_edge_pts or 0.0:+.2f} 分）"
        elif c_obj is not None and c_obj.ext_home_win_prob is not None:
            side_wp = c_obj.ext_home_win_prob if lg.pick_code == "SF_HOME" else (1.0 - c_obj.ext_home_win_prob)
            sp_ref = f"，外盘让分 {c_obj.ext_fair_spread_home:+.2f}" if c_obj.ext_fair_spread_home is not None else ""
            ext_vs = f"外盘去水胜率 {side_wp*100:.1f}%{sp_ref}"
        elif c_obj is not None and c_obj.ext_fair_spread_home is not None:
            ext_vs = f"外盘{c_obj.ext_n_books}庄公允主让 {c_obj.ext_fair_spread_home:+.2f}"
        else:
            ext_vs = "已核验外盘共识"

        notes: List[str] = []
        if anc and anc.get("reason"):
            notes.append(str(anc["reason"]))
        elif c_obj is not None:
            if c_obj.b2b_tag:
                notes.append(f"赛程:{c_obj.b2b_tag}")
            if c_obj.fund_summary:
                notes.append(c_obj.fund_summary)
            if c_obj.injury_summary and c_obj.injury_summary not in ("-", "赛程正常"):
                notes.append(c_obj.injury_summary[:68])
        aud_info = audit_leg_fundamentals_fact_checked(c_obj, lg, is_anchor=(anc is not None)) if c_obj is not None else {"audit_line": ""}
        return {
            "code": lg.code,
            "league": lg.league,
            "matchup": lg.matchup,
            "market": lg.market,
            "pick_code": lg.pick_code,
            "pick_label": lg.pick_label,
            "line": lg.line,
            "sp": round(float(lg.sp), 2),
            "prob": round(float(anc["true_win_prob"]) if anc else float(lg.model_prob), 4),
            "ext_edge": round(float(lg.ext_edge_pts), 2) if lg.ext_edge_pts is not None else None,
            "is_qualified": is_v31_qualified_leg(lg),
            "is_anchor": anc is not None,
            "ext_vs_jclq": ext_vs,
            "fund_note": " ｜ ".join(notes[:2]) if notes else "基本面与外盘同向",
            "audit_line": aud_info.get("audit_line", ""),
            "button_guide": format_leg_button_instruction(lg),
        }

    # 构建所有合规二串一候选对并打分（保留联赛中立质量分用于小联赛专席，避免 -0.035 非NBA惩罚压制西篮/德篮强胆）
    pair_pool: List[dict] = []
    for l1, l2 in combinations(clean_legs, 2):
        if l1.code == l2.code:
            continue
        comb_sp = round(float(l1.sp) * float(l2.sp), 4)
        if comb_sp < min_odds - 1e-9 or comb_sp > max_parlay_odds:
            continue
        p1 = float(anchor_map[(l1.code, l1.pick_code)]["true_win_prob"]) if (l1.code, l1.pick_code) in anchor_map else float(l1.model_prob)
        p2 = float(anchor_map[(l2.code, l2.pick_code)]["true_win_prob"]) if (l2.code, l2.pick_code) in anchor_map else float(l2.model_prob)
        jp = p1 * p2
        if jp < 0.34:
            continue
        jev = jp * comb_sp - 1.0
        q1, q2 = is_v31_qualified_leg(l1), is_v31_qualified_leg(l2)
        a1, a2 = (l1.code, l1.pick_code) in anchor_map, (l2.code, l2.pick_code) in anchor_map

        if q1 and q2 and jev >= -0.085:
            channel = "A级·双达标正式单"
            tier = "A" if jev >= 0.01 else "B"
            stake = 1.00 if tier == "A" else 0.50
            struct_bonus = 0.36
        elif (q1 and a2) or (q2 and a1):
            channel = "B预案·满格错价×独赢稳胆"
            tier = "B"
            stake = 0.50
            struct_bonus = 0.28
        elif (a1 and l2.market == "RFSF" and (l2.ext_edge_pts or 0.0) >= 0.55) or (
            a2 and l1.market == "RFSF" and (l1.ext_edge_pts or 0.0) >= 0.55
        ):
            main_lg = l2 if a1 else l1
            channel = "出票点优选·让分错价×独赢稳胆"
            tier = "C"
            stake = 0.25
            struct_bonus = 0.17 + 0.03 * min(2.5, float(main_lg.ext_edge_pts or 0.0))
        elif a1 and a2:
            channel = "出票点优选·双硬基本面独赢稳胆"
            tier = "C"
            stake = 0.25
            struct_bonus = 0.16 + 0.18 * jp
        else:
            channel = "出票点备选·正向双让分组合"
            tier = "C"
            stake = 0.25
            struct_bonus = 0.04

        # 联赛中立净分（消除 _resonance_bonus 对非NBA的 -0.035 偏置，方便小联赛内部公平PK）
        rb1 = _resonance_bonus(l1) + (0.035 if l1.league != "NBA" else 0.0)
        rb2 = _resonance_bonus(l2) + (0.035 if l2.league != "NBA" else 0.0)
        neutral_score = jev + 0.70 * (rb1 + rb2) + 0.18 * min(jp, 0.60) + struct_bonus
        nba_count = int(l1.league == "NBA") + int(l2.league == "NBA")
        nba_first_score = neutral_score + 0.03 * nba_count

        ordered = sorted(
            [l1, l2],
            key=lambda g: (1 if is_v31_qualified_leg(g) else 0, 1 if g.market == "RFSF" else 0, g.ev),
            reverse=True,
        )
        tkt_obj = RecommendedTicket(
            mode="PARLAY_2X1",
            effective_odds=comb_sp,
            joint_prob=round(jp, 5),
            ev=round(jev, 5),
            kelly_quarter=round(min(0.50, max(0.0, 0.25 * jev / max(comb_sp - 1.0, 0.1))), 4),
            tier=tier,
            stake_units=stake,
            legs=ordered,
            clv_redline=_build_clv_redline(ordered),
            rationale=f"{channel} | 联合赔率{comb_sp:.2f}x | 联合胜率{jp*100:.1f}%",
        )
        has_pullback = any(g.ext_move_regime == "PEAK_REVERSAL_BUYBACK" for g in ordered)
        max_rfsf_edge = max((float(g.ext_edge_pts or 0.0) for g in ordered if g.market == "RFSF"), default=0.0)
        both_blind_ok = all((g.blind_edge_pts is None or g.blind_edge_pts >= -0.25) for g in ordered)
        if not has_pullback and ((q1 and q2 and jev >= 0.0) or ((q1 or q2) and max_rfsf_edge >= 2.2 and both_blind_ok)):
            rec_rmb = 200
            stake_rule_note = "🟢 厚安全垫共振单(线差>=2.0分+零回吐+盲测同向)：建议主力仓 200元 (1.00U)"
        elif not has_pullback and ((q1 or q2) or max_rfsf_edge >= 1.2):
            rec_rmb = 100
            stake_rule_note = "🔵 标准达标安全垫(线差1.2~2.0分+外盘稳态)：建议标准仓 100元 (0.50U)"
        else:
            rec_rmb = 50 if has_pullback else 100
            stake_rule_note = (
                "⚠️ 外盘存在盘中回吐：硬性控险轻仓封顶 50元 (严禁加码重仓！)"
                if has_pullback
                else "🟡 应急/薄垫优选单(线差<1.2分)：硬性封顶 100元 (严禁打200元以上重仓！)"
            )

        pair_pool.append(
            {
                "codes": {ordered[0].code, ordered[1].code},
                "nba_count": nba_count,
                "neutral_score": neutral_score,
                "nba_first_score": nba_first_score,
                "channel": channel,
                "tier": tier,
                "stake_units": stake,
                "recommended_stake_rmb": rec_rmb,
                "stake_rule_note": stake_rule_note,
                "effective_odds": comb_sp,
                "joint_prob": round(jp, 4),
                "ev": round(jev, 4),
                "payout_50": round(50.0 * comb_sp, 2),
                "payout_100": round(100.0 * comb_sp, 2),
                "payout_rec": round(float(rec_rmb) * comb_sp, 2),
                "punch_guide": format_ticket_punch_guide(tkt_obj),
                "clv_redline": tkt_obj.clv_redline,
                "legs": [_describe_leg(ordered[0]), _describe_leg(ordered[1])],
            }
        )

    if not pair_pool:
        return []

    n_nba_ctx = sum(1 for c in verified_ctx if c.league == "NBA")
    n_non_nba_ctx = sum(1 for c in verified_ctx if c.league != "NBA")
    has_nba = n_nba_ctx > 0
    has_non_nba = n_non_nba_ctx > 0
    used_codes: Set[str] = set()
    selected: List[dict] = []

    def _pick_best(predicate, score_key: str, slot_title: str) -> bool:
        cands = [p for p in pair_pool if not (p["codes"] & used_codes) and predicate(p)]
        if not cands:
            return False
        cands.sort(key=lambda x: x[score_key], reverse=True)
        chosen = dict(cands[0])
        chosen.pop("codes", None)
        chosen.pop("neutral_score", None)
        chosen.pop("nba_first_score", None)
        chosen["slot_index"] = len(selected) + 1
        chosen["slot_title"] = slot_title
        used_codes.update(cands[0]["codes"])
        selected.append(chosen)
        return True

    # 第 1 张实票：当 NBA 与小联赛各自均有 >=2 场时，优先选纯 NBA 组合（除非跨联赛出现了 A级双达标 / B预案满格票），为第 2 张实票保留完整欧亚小联赛专席！
    if n_nba_ctx >= 2 and n_non_nba_ctx >= 2:
        has_top_cross = any(
            p["nba_count"] == 1 and p["channel"].startswith(("A级", "B预案"))
            for p in pair_pool
        )
        picked_1 = False
        if not has_top_cross:
            picked_1 = _pick_best(lambda p: p["nba_count"] == 2, "nba_first_score", "第 1 张实票 · NBA主力单（直接打）")
        if not picked_1:
            picked_1 = _pick_best(lambda p: p["nba_count"] >= 1, "nba_first_score", "第 1 张实票 · NBA主力单（直接打）")
        if not picked_1:
            _pick_best(lambda _p: True, "neutral_score", "第 1 张实票 · 头号主力单（直接打）")
    elif has_nba:
        picked_1 = _pick_best(lambda p: p["nba_count"] >= 1, "nba_first_score", "第 1 张实票 · NBA主力单（直接打）")
        if not picked_1:
            _pick_best(lambda _p: True, "neutral_score", "第 1 张实票 · 头号主力单（直接打）")
    else:
        _pick_best(lambda _p: True, "neutral_score", "第 1 张实票 · 欧亚主力单（直接打）")

    def _is_high_conviction_extra(p: dict, min_jp: float) -> bool:
        if p["joint_prob"] < min_jp:
            return False
        if p["channel"] != "出票点备选·正向双让分组合":
            return True
        return all((lg.get("ext_edge") or 0.0) >= 1.2 for lg in p["legs"])

    # 第 2 张实票：若有已核验非 NBA 小联赛且达高把握门槛，直接定死一张『欧亚小联赛实票』（非备选，与第 1 张并列同打！）
    if len(selected) < max_tickets and has_non_nba:
        picked_non_nba = _pick_best(
            lambda p: p["nba_count"] == 0 and _is_high_conviction_extra(p, 0.37),
            "neutral_score",
            "第 2 张实票 · 欧亚小联赛单（直接打）",
        )
        if not picked_non_nba:
            _pick_best(
                lambda p: p["nba_count"] <= 1 and _is_high_conviction_extra(p, 0.38),
                "neutral_score",
                "第 2 张实票 · 跨联赛加买单（直接打）",
            )

    # 第 3 张实票（仅在大盘日剩余零重叠场次仍存在联合胜率 >= 40% 的高把握防卡盘组合时才加打，宁缺毋滥绝不硬凑！）
    while len(selected) < max_tickets:
        if len(verified_ctx) < 2 * (len(selected) + 1):
            break
        min_jp_floor = 0.40 if len(selected) >= 2 else 0.38
        ticket_no = len(selected) + 1
        ok = _pick_best(
            lambda p, fl=min_jp_floor: _is_high_conviction_extra(p, fl),
            "nba_first_score" if has_nba else "neutral_score",
            f"第 {ticket_no} 张实票 · 大盘分散加买单（直接打）",
        )
        if not ok:
            break

    return selected
