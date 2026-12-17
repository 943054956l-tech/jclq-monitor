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
from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, List, Optional, Set, Tuple

from jclq_model.odds_math import (
    SFC_BUCKETS,
    DutchingEval,
    evaluate_dutching_combo,
    evaluate_spread_bet,
    evaluate_total_bet,
    margin_to_moneyline_probs,
    margin_to_sfc_probs,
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


def _is_valid_sp(sp: Optional[float]) -> bool:
    return sp is not None and math.isfinite(sp) and sp > 1.01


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

    # 1. 外围走势与线差定性（顺势滞后 / 稳健错价 / 逆势接飞刀 / 平盘）
    has_ext = ctx.ext_fair_total is not None and math.isfinite(ctx.ext_fair_total)
    move = ctx.ext_total_move if (ctx.ext_total_move is not None and math.isfinite(ctx.ext_total_move)) else 0.0
    # 转为“对我方有利方向”的增量（买大：ext_fair > jclq 为正，move > 0 为顺势；买小相反）
    fav_ext = (ext_edge if side == "over" else -ext_edge) if ext_edge is not None else 0.0
    fav_move = move if side == "over" else -move
    late_t = ctx.late_total_steam if (ctx.late_total_steam is not None and math.isfinite(ctx.late_total_steam)) else 0.0
    fav_late = late_t if side == "over" else -late_t
    fav_blind = (blind_edge if side == "over" else -blind_edge) if blind_edge is not None else 0.0

    edge_tag = "MODEL_ONLY"
    if has_ext:
        if fav_move <= -1.0 or fav_late <= -1.0:
            edge_tag = "FALLING_KNIFE"
            if fav_late <= -1.0:
                vetoes.append(f"临盘加速逆向砸盘飞刀（停售前总分逆向急动 {late_t:+.1f} 分）")
            else:
                vetoes.append(f"逆势接飞刀（外围同源盘正反向移动 {move:+.1f} 分）")
        elif fav_ext >= 1.0 and fav_blind >= 0.5:
            edge_tag = "LAGGING_EDGE" if (fav_move >= 0.5 or fav_late >= 0.6) else "STABLE_EDGE"
        elif fav_ext >= 1.5 and fav_blind >= -0.5:
            edge_tag = "LAGGING_EDGE" if (fav_move >= 0.5 or fav_late >= 0.6) else "STABLE_EDGE"
        elif abs(fav_ext) <= 0.5:
            edge_tag = "FLAT_LINE"
        elif fav_ext <= -1.0:
            edge_tag = "DIVERGE"
            warns.append(f"外围主盘反向偏离 ({fav_ext:+.1f} 分)")
    else:
        warns.append("缺权威外围主盘对标（仅限独立定价参考）")

    # 2. V2.1 铁律：0 线差平盘高水诱盘硬拦截（1.74/1.78 vs 1.66/1.62）
    if (not has_ext or abs(fav_ext) <= 0.5) and sp >= 1.74 and opp_sp is not None and opp_sp <= 1.66:
        edge_tag = "FLAT_SP_TRAP"
        vetoes.append(f"平盘高水诱盘禁区（0线差下竞彩低水{opp_sp:.2f}严防对侧，严禁贪高水{sp:.2f}）")

    # 3. V2.1 买【小分】四大前置红队一票否决禁区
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

        if ctx.spread_home is not None and math.isfinite(ctx.spread_home):
            abs_sp = abs(ctx.spread_home)
            if abs_sp <= 3.0:
                vetoes.append(f"1-3分极浅盘禁区（让分{ctx.spread_home:+.1f}，末节战术犯规与加时破小高危）")
            elif abs_sp >= 13.0:
                vetoes.append(f"13+分大深盘禁区（让分{ctx.spread_home:+.1f}，垃圾时间撤防失控高危）")

        if (
            ctx.total_line is not None
            and ctx.h_l5_total_med is not None
            and ctx.a_l5_total_med is not None
            and ctx.h_l5_total_med > ctx.total_line
            and ctx.a_l5_total_med > ctx.total_line
            and opp_sp is not None
            and opp_sp <= 1.66
        ):
            vetoes.append(
                f"趋势与庄防双重背离（双L5中位{ctx.a_l5_total_med:.1f}/{ctx.h_l5_total_med:.1f}>{ctx.total_line}且庄低水{opp_sp:.2f}防大）"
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

    edge_tag = "MODEL_ONLY"
    if has_ext:
        if fav_move <= -1.0 or fav_late <= -1.0:
            edge_tag = "FALLING_KNIFE"
            if fav_late <= -1.0:
                vetoes.append(f"让分临盘逆向飞刀（停售前外围让分逆向急动 {late_s:+.1f} 分）")
            else:
                vetoes.append(f"让分逆势接飞刀（外围让分向反方向移动 {move:+.1f} 分）")
        elif fav_ext >= 1.0 and fav_blind >= 0.5:
            edge_tag = "LAGGING_EDGE" if (fav_move >= 0.5 or fav_late >= 0.6) else "STABLE_EDGE"
        elif fav_ext >= 1.5 and fav_blind >= -0.5:
            edge_tag = "LAGGING_EDGE" if (fav_move >= 0.5 or fav_late >= 0.6) else "STABLE_EDGE"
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

    if ctx.hours_to_tip > 12.0:
        warns.append(f"距开赛 {ctx.hours_to_tip:.1f}h（>12h 早盘，停售前须复核）")

    return edge_tag, vetoes, warns


def evaluate_match_legs(ctx: MatchMarketContext) -> List[CandidateLeg]:
    """对单场比赛枚举所有有效玩法（SF / RFSF / DXF）并计算校准概率、EV 与前置红队否决。"""
    legs: List[CandidateLeg] = []
    matchup = f"{ctx.away_team}@{ctx.home_team}"

    # 1. 胜负（SF）
    if ctx.mu_margin_cal is not None and math.isfinite(ctx.mu_margin_cal):
        p_home, p_away = margin_to_moneyline_probs(ctx.mu_margin_cal, ctx.sigma_margin, ctx.df_margin)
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
                    if fav_move <= -1.5:
                        tag = "FALLING_KNIFE"
                        vetoes.append(f"胜负逆势接飞刀（外围让分反向移动 {move:+.1f} 分）")
                    elif prob_edge >= 0.015:
                        tag = "LAGGING_EDGE" if fav_move >= 0.5 else "STABLE_EDGE"
                    elif prob_edge <= -0.06:
                        tag = "DIVERGE"
                        warns.append(f"外围隐含胜率低于竞彩保本率（差 {prob_edge*100:+.1f}%）")
                    else:
                        tag = "FLAT_LINE"
                else:
                    tag = "MODEL_ONLY"
                    warns.append("缺外围 Moneyline 对标")
                if ctx.hours_to_tip > 12.0:
                    warns.append(f"距开赛 {ctx.hours_to_tip:.1f}h 早盘")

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
            ev_res = evaluate_spread_bet(ctx.mu_margin_cal, ctx.sigma_margin, sp_h, side, float(sp), ctx.df_margin)
            # 对我方有利的盲测分差优势：主队需 margin + sp_h > 0；客队需 -(margin + sp_h) > 0
            blind_edge = None
            if ctx.mu_margin_blind is not None and math.isfinite(ctx.mu_margin_blind):
                blind_edge = (ctx.mu_margin_blind + sp_h) if side == "home" else -(ctx.mu_margin_blind + sp_h)
            ext_edge = None
            if ctx.ext_fair_spread_home is not None and math.isfinite(ctx.ext_fair_spread_home):
                ext_edge = (sp_h - ctx.ext_fair_spread_home) if side == "home" else (ctx.ext_fair_spread_home - sp_h)

            tag, vetoes, warns = _classify_edge_and_vetoes_spread(ctx, side, float(sp), opp_sp, blind_edge, ext_edge)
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

            fav_blind = (blind_edge if side == "over" else -blind_edge) if blind_edge is not None else None
            fav_ext = (ext_edge if side == "over" else -ext_edge) if ext_edge is not None else None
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
                    ext_n_books=ctx.ext_n_books,
                    ext_book_std=ctx.ext_book_std,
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
    # V3.1 物理方差红利：让分标准差(13.8)较大小分(18.8)窄 27%，同线差下确定性显著更高
    if leg.market == "RFSF":
        base += 0.015
    # V3.2 多源持牌庄家高度一致共振加分（>=3家主流盘且离散度<=0.35分）
    if leg.ext_n_books >= 3 and leg.ext_book_std <= 0.35:
        base += 0.006
    # V3.3 对手核心 GTD 隔夜免费看涨期权正向加权（260场历史隔夜巨震顺风侧赢盘率 63.8%）
    if leg.opp_gtd_option_pts >= 1.2 and leg.market in ("RFSF", "SF"):
        base += min(0.016, 0.005 * leg.opp_gtd_option_pts)
    # NBA 主战场信息透明度优先于非 NBA
    if leg.league != "NBA":
        base -= 0.035
    return base


def is_v31_qualified_leg(leg: CandidateLeg) -> bool:
    """V3.1 硬准入门禁：严卡滞后分差门槛，宁可空仓绝不放行薄盘凑数腿。

    - NBA 让分胜负 (RFSF)：外围顺势/稳健滞后 >= 2.0 分 + 盲测不反向 + 零红队禁区；
    - NBA 大小分 (DXF)：外围顺势/稳健滞后 >= 2.5 分 + 盲测不反向 + 零红队禁区；
    - NBA 胜负 (SF)：正 EV >= 1.5% + 外围同向；
    - 非 NBA 联赛：须双源实盘滞后 >= 3.0 分（或 SF EV >= 3.0%）+ 盲测同向 >= 0.5 分。
    """
    if leg.is_vetoed:
        return False
    if leg.edge_tag not in ("LAGGING_EDGE", "STABLE_EDGE"):
        return False

    if leg.league == "NBA":
        # V3.2 真实竞彩微观结构实证修正：若体彩已采取“砍水不调盘”（SP <= 1.68，如 1.60/1.65），
        # 水位本身已消化约 1.0-1.5 分线差，必须额外提高 +1.0 分滞后门槛才能覆盖 15% 抽水！
        water_slash_add = 1.0 if leg.sp < 1.69 else 0.0
        req_sp_edge = (2.5 if (leg.ext_n_books >= 2 and leg.ext_book_std >= 1.1) else 2.0) + water_slash_add
        req_tot_edge = (3.0 if (leg.ext_n_books >= 2 and leg.ext_book_std >= 1.2) else 2.5) + water_slash_add
        if leg.market == "RFSF":
            return (
                leg.ext_edge_pts is not None
                and leg.ext_edge_pts >= req_sp_edge
                and (leg.blind_edge_pts is None or leg.blind_edge_pts >= 0.0)
            )
        if leg.market == "DXF":
            return (
                leg.ext_edge_pts is not None
                and leg.ext_edge_pts >= req_tot_edge
                and (leg.blind_edge_pts is None or leg.blind_edge_pts >= 0.0)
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
    """V3.1 仓位梯度（A:1.00U / B:0.50U / C:0.25U / D:0.10U；严格正 EV 模式下不达标直接空仓）。"""
    strong_n = sum(1 for lg in legs if _is_strong_resonant_leg(lg))
    if len(legs) == 1:
        lg = legs[0]
        if strong_n == 1 and ((lg.ext_edge_pts or 0.0) >= 3.0 or joint_ev >= 0.02):
            return "A", 1.00
        if strong_n == 1 and joint_ev >= -0.01:
            return "B", 0.50
        if strong_n == 1:
            return "C", 0.25
        return "D", 0.10

    if strong_n == 2 and joint_ev >= 0.02:
        return "A", 1.00
    if strong_n == 2 and joint_ev >= -0.02:
        return "B", 0.50
    if strong_n >= 1 and joint_ev >= -0.03:
        return "C", 0.25
    return "D", 0.10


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


def optimize_tickets_over_min_odds(
    contexts: List[MatchMarketContext],
    min_odds: float = 1.70,
    max_single_odds: float = 3.20,
    max_parlay_odds: float = 4.50,
    min_leg_prob: float = 0.35,
    top_k_each: int = 3,
    allow_d_tier_fallback: bool = False,
    single_first: bool = True,
    nba_only: bool = False,
    must_bet: bool = False,
) -> Dict[str, object]:
    """全盘扫描并生成严格满足 `effective_odds >= min_odds`（默认 1.70 倍）的推荐票（V3.1 正 EV 准入版）。

    V3.1 核心纪律：
    - 默认 `allow_d_tier_fallback=False`：仅当存在通过硬滞后门槛（NBA 让分>=2.0 / 大小分>=2.5 / 非NBA>=3.0）
      且零红队禁区的达标腿时才出单；否则输出 `verdict="PASS_NO_BET"`（空仓观望，绝不硬凑负 EV 票）；
    - 默认 `single_first=True`：满足 `SP >= min_odds` 的单关优先（避免二串一 27.75% 复利抽水与硬凑第二腿），
      仅当存在 2 条独立达标腿时才组合二串一！
    """
    if min_odds < 1.01:
        raise ValueError(f"min_odds 必须 > 1.01, 当前={min_odds}")

    all_legs: List[CandidateLeg] = []
    active_contexts = [c for c in contexts if (not nba_only or c.league == "NBA")]
    for ctx in active_contexts:
        all_legs.extend(evaluate_match_legs(ctx))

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
            warnings=list(lg.warnings),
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
        comb_sp = l1.sp * l2.sp
        if comb_sp < min_odds - 1e-9 or comb_sp > max_parlay_odds:
            continue
        joint_p = l1.model_prob * l2.model_prob
        corr_pen = 0.015 if (l1.league == l2.league and l1.league != "NBA" and l1.pick_code == l2.pick_code) else 0.0
        joint_ev = joint_p * comb_sp - 1.0 - corr_pen
        if not allow_d_tier_fallback and joint_ev < -0.03:
            continue

        ordered = sorted([l1, l2], key=lambda g: (g.ev + _resonance_bonus(g)), reverse=True)
        tier, stake = _assign_tier_and_stake(n_on_sale, n_nba_verified, ordered, joint_ev)
        kelly_full = max(0.0, joint_ev / (comb_sp - 1.0)) if comb_sp > 1.0 else 0.0
        score = joint_ev + 0.65 * (_resonance_bonus(ordered[0]) + _resonance_bonus(ordered[1])) + 0.12 * min(joint_p, 0.55)
        warns = list(dict.fromkeys(ordered[0].warnings + ordered[1].warnings))
        if corr_pen > 0:
            warns.append("同非NBA联赛同向组合已施加相关性惩罚")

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

    # ---------- 5. V3.3 用户指令强制出单安全回退模式（must_bet=True：零红队禁区 + 未砍水优先 + C级0.25U锁仓）----------
    used_must_bet_fallback = False
    if primary is None and must_bet:
        safe_legs = [
            lg
            for lg in valid_legs
            if not lg.is_vetoed
            and lg.model_prob >= min_leg_prob
            and lg.sp <= max_single_odds
            and lg.edge_tag not in ("DIVERGE", "UNVERIFIED", "FLAT_SP_TRAP", "FALLING_KNIFE")
            and (
                (lg.market == "RFSF" and (lg.ext_edge_pts or 0.0) >= 0.8 and lg.sp >= 1.69)
                or (lg.market == "DXF" and (lg.ext_edge_pts or 0.0) >= 1.3 and lg.sp >= 1.69)
                or (lg.market == "SF" and lg.ev >= -0.04 and lg.model_prob >= 0.45)
            )
        ]
        # 若全盘极干连 >=0.8 分缓冲的未砍水腿都不足，则退回所有零红队禁区且非反向偏离的合规腿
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
                            rationale=f"MustBet应急精选单关({lg.market}) | 零红队禁区+未砍水缓冲 | 胜率{lg.model_prob*100:.1f}% | EV={lg.ev*100:+.2f}%",
                            warnings=list(lg.warnings) + ["⚠️ 今日未达严格A/B满格门槛，按MustBet指令输出全盘最干净C级0.25U轻仓方案"],
                        ),
                    )
                )
        for l1, l2 in combinations(safe_legs, 2):
            if l1.code == l2.code:
                continue
            comb_sp = l1.sp * l2.sp
            if comb_sp < min_odds - 1e-9 or comb_sp > max_parlay_odds:
                continue
            jp = l1.model_prob * l2.model_prob
            jev = jp * comb_sp - 1.0
            ordered = sorted([l1, l2], key=lambda g: (g.ev + _resonance_bonus(g)), reverse=True)
            sc = jev + 0.75 * (_resonance_bonus(ordered[0]) + _resonance_bonus(ordered[1])) + 0.12 * min(jp, 0.55)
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
                            f"MustBet应急最优二串一({ordered[0].market}+{ordered[1].market}) | 零红队禁区 | "
                            f"联合赔率{comb_sp:.2f}x | 联合胜率{jp*100:.1f}% | EV={jev*100:+.2f}%"
                        ),
                        warnings=list(dict.fromkeys(ordered[0].warnings + ordered[1].warnings))
                        + ["⚠️ 今日未达严格A/B满格门槛，按MustBet指令输出全盘最干净C级0.25U轻仓方案"],
                    ),
                )
            )
        if mb_candidates:
            mb_candidates.sort(key=lambda x: x[0], reverse=True)
            primary = mb_candidates[0][1]
            assert primary.effective_odds >= min_odds - 1e-9
            used_must_bet_fallback = True

    if primary is not None and used_must_bet_fallback:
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
            pass_reason = (
                f"今日全盘 {n_on_sale} 场（NBA已核 {n_nba_verified} 场）中，没有任何场次达到 V3.2 硬准入门槛"
                f"（NBA让分多源共识滞后>=2.0分 / 大小分>=2.5分 且零红队/GTD盲窗禁区、可出票赔率>={min_odds:.2f}x），"
                f"严格执行空仓观望（0.00U），拒绝强行凑单送抽水！"
            )

    return {
        "version": "3.3",
        "min_odds": min_odds,
        "verdict": verdict,
        "pass_reason": pass_reason,
        "blocked_single_legs": blocked_by_no_single_rule,
        "all_legs": all_legs,
        "valid_legs": valid_legs,
        "qualified_legs": qualified_legs,
        "vetoed_legs": vetoed_legs,
        "best_parlays": best_parlays,
        "best_singles": best_singles,
        "best_sfc_dutching": best_sfc_dutching,
        "primary_recommendation": primary,
    }
