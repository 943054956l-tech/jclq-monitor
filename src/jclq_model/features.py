"""严格点时（Point-in-Time）防时间泄露特征工程引擎。

核心铁律：
1. 按精确开球时间 `tipoff_utc` 分批处理：同一批（同一时刻开球）的所有比赛，
   只能读取 `tipoff_utc < current_tipoff_utc` 的已完赛历史状态，绝对禁止同批互看或偷看未来；
2. 严禁使用任何收盘赔率（`dk_close_*`）构造特征；开盘盘口特征严格隔离于 `MARKET_OPEN_FEATURES`；
3. 完整内化 V2.1 核心篮球物理学：
   - 动态赛季联盟均值锚定（零魔法常数）；
   - 剥离对手后的攻防效率与 48 分钟折算节奏（EWMA 短期 + 长期 + 全季贝叶斯收缩）；
   - 三分手感均值回归（Shot-Luck Regression：本队 40% + 对手 65%）；
   - 四要素（eFG% / TOV% / ORB% / FTr）+ 3PAr + 快攻/禁区风格；
   - 赛程疲劳（休整天数 / B2B / 3-in-4 / 4-in-6）+ 哈弗辛真实飞行里程 + 高原客场（DEN/UTAH）；
   - V2.1 前置红队诊断特征（近 5 场失分、全季失分、近 5 场总分中位数、近期波动率）。
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from jclq_model.odds_math import (
    devig_two_way,
    odds_to_fair_spread_home,
    odds_to_fair_total,
)

ROOT_DIR = Path(__file__).resolve().parents[2]
ALIASES_PATH = ROOT_DIR / "configs" / "team_aliases.json"

# 100% 纯基本面特征（盲测独立定价引擎专用，零市场盘口输入）
FUNDAMENTAL_MARGIN_FEATURES: List[str] = [
    "elo_diff",
    "phys_proj_margin",
    "adj_net_diff_short",
    "adj_net_diff_long",
    "sl_net_diff_l8",
    "season_net_diff",
    "home_away_split_net_diff",
    "efg_net_diff",
    "tov_net_diff",
    "orb_net_diff",
    "ftr_net_diff",
    "paint_net_diff",
    "rest_diff",
    "home_b2b",
    "away_b2b",
    "b2b_diff",
    "games_4d_diff",
    "games_6d_diff",
    "travel_km_diff",
    "high_alt_visitor_fatigue",
    "neutral_site_flag",
    "is_playoff",
    "own_3p_luck_diff",
    "opp_3p_luck_diff",
    "home_games_played_season",
    "away_games_played_season",
    "tov_pressure_diff",
    "orb_glass_diff",
    "three_pt_var_idx",
    "same_opp_rematch_prev_margin",
    "home_first_back_long_road",
    "away_road_trip_depth",
]

FUNDAMENTAL_TOTAL_FEATURES: List[str] = [
    "phys_proj_total",
    "phys_exp_pace",
    "lg_avg_total_pit",
    "lg_avg_pace_pit",
    "pace_sum_short",
    "pace_sum_long",
    "adj_ortg_sum_short",
    "adj_drtg_sum_short",
    "adj_ortg_sum_long",
    "adj_drtg_sum_long",
    "sl_ortg_sum_l8",
    "sl_drtg_sum_l8",
    "season_pts_sum",
    "season_opp_pts_sum",
    "l5_pts_sum",
    "l5_opp_pts_sum",
    "efg_sum",
    "opp_efg_sum",
    "tov_rate_sum",
    "orb_rate_sum",
    "ftr_match_avg",
    "ftr_clash_sum",
    "tpar_sum",
    "three_pt_var_idx",
    "fb_rate_sum",
    "paint_rate_sum",
    "own_3p_luck_sum",
    "opp_3p_luck_sum",
    "abs_elo_diff",
    "home_b2b",
    "away_b2b",
    "both_b2b",
    "rest_sum",
    "games_4d_sum",
    "travel_km_sum",
    "high_alt_visitor_fatigue",
    "same_opp_rematch_flag",
    "is_playoff",
]

# 异方差波动率预测特征（用于预测单场动态 sigma_margin / sigma_total）
VARIANCE_FEATURES: List[str] = [
    "phys_exp_pace",
    "tpar_sum",
    "three_pt_var_idx",
    "ftr_clash_sum",
    "abs_elo_diff",
    "combined_margin_vol",
    "combined_total_vol",
    "home_b2b",
    "away_b2b",
    "is_playoff",
]

# 市场开盘格局特征（严格仅用开盘价，绝不使用收盘价）
MARKET_OPEN_FEATURES: List[str] = [
    "mkt_open_spread_home",
    "mkt_open_fair_spread_home",
    "mkt_open_total",
    "mkt_open_fair_total",
    "mkt_open_home_win_prob",
    "mkt_open_abs_spread",
]

# 前置红队诊断辅助列（非模型强依赖，用于风控闸门与诊断）
DIAGNOSTIC_COLS: List[str] = [
    "h_l5_opp_ppg",
    "a_l5_opp_ppg",
    "h_season_opp_ppg",
    "a_season_opp_ppg",
    "h_l5_total_med",
    "a_l5_total_med",
    "lg_team_ppg_pit",
    "h_sl_ortg_l8",
    "h_sl_drtg_l8",
    "a_sl_ortg_l8",
    "a_sl_drtg_l8",
    "h_pace_short",
    "a_pace_short",
    "h_ftr_pct",
    "a_ftr_pct",
    "h_efg_pct",
    "a_efg_pct",
    "h_tov_pct",
    "a_tov_pct",
    "h_orb_pct",
    "a_orb_pct",
    "h_ast_rate",
    "a_ast_rate",
    "h_stl_rate",
    "a_stl_rate",
    "h_blk_rate",
    "a_blk_rate",
    "h_pf_rate",
    "a_pf_rate",
    "h_paint_rate",
    "a_paint_rate",
]


def _soft_damp_blowout(val: float, center: float, knee: float = 24.0) -> float:
    """对单场垃圾时间极端狂胜/惨败的百回合效率偏离做 Huber 软阻尼，防止单场替补互刷污染 8 场 EWMA。"""
    diff = val - center
    if abs(diff) <= knee:
        return val
    return center + math.copysign(knee + 0.35 * (abs(diff) - knee), diff)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


@dataclass
class _TeamState:
    elo: float = 1500.0
    season: int = 0
    games_in_season: int = 0

    # EWMA 状态（短期 alpha=0.18 ~ 8场，长期 alpha=0.06 ~ 22场）
    adj_ortg_s: float = 114.0
    adj_drtg_s: float = 114.0
    adj_pace_s: float = 99.0
    adj_ortg_l: float = 114.0
    adj_drtg_l: float = 114.0
    adj_pace_l: float = 99.0
    efg_ewm: float = 0.540
    opp_efg_ewm: float = 0.540
    tov_ewm: float = 0.135
    opp_tov_ewm: float = 0.135
    orb_ewm: float = 0.245
    opp_orb_ewm: float = 0.245
    ftr_ewm: float = 0.255
    opp_ftr_ewm: float = 0.255
    tpar_ewm: float = 0.395
    opp_tpar_ewm: float = 0.395
    fb_ewm: float = 14.0
    paint_ewm: float = 49.0
    opp_paint_ewm: float = 49.0
    tp_base_ewm: float = 0.362
    # V5.0 新增技术统计百回合速率 EWMA（助攻、抢断、盖帽、犯规、利用失误得分）
    ast_ewm: float = 26.0
    stl_ewm: float = 7.6
    blk_ewm: float = 5.0
    pf_ewm: float = 19.2
    tov_pts_ewm: float = 17.0
    opp_tov_pts_ewm: float = 17.0

    # 当季累计（含主客场拆分）
    s_pts_sum: float = 0.0
    s_opp_pts_sum: float = 0.0
    s_net_sum: float = 0.0
    s_home_n: int = 0
    s_home_net_sum: float = 0.0
    s_away_n: int = 0
    s_away_net_sum: float = 0.0

    # 近期窗口队列（用于精确 L5 / L8 三分回归与中位数/波动率）
    recent_box: Deque[dict] = field(default_factory=lambda: deque(maxlen=12))
    recent_dates: Deque[pd.Timestamp] = field(default_factory=lambda: deque(maxlen=10))
    last_arena: Optional[str] = None
    consec_road_games: int = 0
    last_opp: Optional[str] = None
    last_margin: float = 0.0


def _shrink_season_state(st: _TeamState, new_season: int, lg_ortg: float, lg_pace: float) -> None:
    """跨赛季均值回归（避免用上赛季旧阵容极端值直接外推新赛季）。"""
    if st.season == new_season:
        return
    if st.season != 0:
        st.elo = 0.72 * st.elo + 0.28 * 1500.0
        st.adj_ortg_s = 0.55 * st.adj_ortg_l + 0.45 * lg_ortg
        st.adj_drtg_s = 0.55 * st.adj_drtg_l + 0.45 * lg_ortg
        st.adj_pace_s = 0.60 * st.adj_pace_l + 0.40 * lg_pace
        st.adj_ortg_l = 0.65 * st.adj_ortg_l + 0.35 * lg_ortg
        st.adj_drtg_l = 0.65 * st.adj_drtg_l + 0.35 * lg_ortg
        st.adj_pace_l = 0.70 * st.adj_pace_l + 0.30 * lg_pace
    st.season = new_season
    st.games_in_season = 0
    st.s_pts_sum = 0.0
    st.s_opp_pts_sum = 0.0
    st.s_net_sum = 0.0
    st.s_home_n = 0
    st.s_home_net_sum = 0.0
    st.s_away_n = 0
    st.s_away_net_sum = 0.0
    st.recent_box.clear()
    st.recent_dates.clear()
    st.last_arena = None
    st.consec_road_games = 0
    st.last_opp = None
    st.last_margin = 0.0


def _compute_shot_luck_window(st: _TeamState, lg_ortg: float, lg_3p: float, window: int = 8) -> dict:
    """复刻并严谨化 V2.1 三分手感均值回归（Own 40% + Opp 65%）。"""
    games = list(st.recent_box)[-window:]
    if not games:
        return {
            "sl_ortg": st.adj_ortg_l,
            "sl_drtg": st.adj_drtg_l,
            "own_3p_luck": 0.0,
            "opp_3p_luck": 0.0,
            "l5_pts": lg_ortg * 0.99,
            "l5_opp_pts": lg_ortg * 0.99,
            "l5_tot_med": 2.0 * lg_ortg * 0.99,
            "margin_vol": 13.5,
            "total_vol": 18.5,
        }

    pts = sum(g["my_pts"] for g in games)
    opp_pts = sum(g["opp_pts"] for g in games)
    poss = max(sum(g["my_poss"] for g in games), 1.0)
    opp_poss = max(sum(g["opp_poss"] for g in games), 1.0)
    tpm = sum(g["my_tpm"] for g in games)
    tpa = max(sum(g["my_tpa"] for g in games), 1.0)
    otpm = sum(g["opp_tpm"] for g in games)
    otpa = max(sum(g["opp_tpa"] for g in games), 1.0)

    # 锚点 = 本队长期三分基线与联盟均值的折中
    anchor_own = 0.5 * st.tp_base_ewm + 0.5 * lg_3p
    anchor_opp = lg_3p

    rec_3p = tpm / tpa
    rec_o3p = otpm / otpa
    # 正 luck 表示近期手感偏烫（后续大概率回调变冷）
    own_luck_pts_per100 = ((rec_3p - anchor_own) * tpa * 3.0 / poss) * 100.0
    opp_luck_pts_per100 = ((rec_o3p - anchor_opp) * otpa * 3.0 / opp_poss) * 100.0

    # V2.1 去运气修正：本队回拉 40%，对手回拉 65%
    adj_own_delta = (anchor_own - rec_3p) * tpa * 3.0 * 0.40
    adj_opp_delta = (anchor_opp - rec_o3p) * otpa * 3.0 * 0.65
    sl_ortg_raw = ((pts + adj_own_delta) / poss) * 100.0
    sl_drtg_raw = ((opp_pts + adj_opp_delta) / opp_poss) * 100.0

    # 小样本贝叶斯向长期对手调整效率收缩（n < 8 时避免波动放大）
    w = len(games) / (len(games) + 4.0)
    sl_ortg = w * sl_ortg_raw + (1.0 - w) * st.adj_ortg_l
    sl_drtg = w * sl_drtg_raw + (1.0 - w) * st.adj_drtg_l

    l5 = games[-5:]
    l5_pts = float(np.mean([g.get("reg_my_pts", g["my_pts"]) for g in l5]))
    l5_opp_pts = float(np.mean([g.get("reg_opp_pts", g["opp_pts"]) for g in l5]))
    l5_tot_med = float(np.median([g.get("reg_my_pts", g["my_pts"]) + g.get("reg_opp_pts", g["opp_pts"]) for g in l5]))

    all_g = list(st.recent_box)
    if len(all_g) >= 4:
        margin_vol = float(np.std([g["my_pts"] - g["opp_pts"] for g in all_g], ddof=1))
        total_vol = float(np.std([g["my_pts"] + g["opp_pts"] for g in all_g], ddof=1))
    else:
        margin_vol = 13.5
        total_vol = 18.5

    return {
        "sl_ortg": float(sl_ortg),
        "sl_drtg": float(sl_drtg),
        "own_3p_luck": float(own_luck_pts_per100),
        "opp_3p_luck": float(opp_luck_pts_per100),
        "l5_pts": l5_pts,
        "l5_opp_pts": l5_opp_pts,
        "l5_tot_med": l5_tot_med,
        "margin_vol": margin_vol,
        "total_vol": total_vol,
    }


def _schedule_features(
    st: _TeamState,
    tipoff_utc: pd.Timestamp,
    arena_team: str,
    team_geo: Dict[str, Tuple[float, float, float]],
) -> Tuple[float, float, float, float, float]:
    """返回 (rest_days, is_b2b, games_last_4d, games_last_6d, travel_km)。"""
    if not st.recent_dates:
        return 4.0, 0.0, 0.0, 0.0, 0.0

    last_ts = st.recent_dates[-1]
    hours_diff = (tipoff_utc - last_ts).total_seconds() / 3600.0
    # NBA 跨日按美东赛程换算：<= 32 小时为背靠背（rest_days = 1）
    if hours_diff <= 32.0:
        rest_days = 1.0
    else:
        rest_days = min(7.0, round(hours_diff / 24.0))
    is_b2b = 1.0 if rest_days <= 1.0 else 0.0

    g_4d = sum(1 for ts in st.recent_dates if 0.0 < (tipoff_utc - ts).total_seconds() <= 4.0 * 86400.0 + 14400.0)
    g_6d = sum(1 for ts in st.recent_dates if 0.0 < (tipoff_utc - ts).total_seconds() <= 6.0 * 86400.0 + 14400.0)

    travel_km = 0.0
    if st.last_arena and st.last_arena in team_geo and arena_team in team_geo:
        if st.last_arena != arena_team:
            lat1, lon1, _ = team_geo[st.last_arena]
            lat2, lon2, _ = team_geo[arena_team]
            travel_km = _haversine_km(lat1, lon1, lat2, lon2)

    return float(rest_days), float(is_b2b), float(g_4d), float(g_6d), float(travel_km)


def _extract_row_features(
    row: dict,
    states: Dict[str, _TeamState],
    lg_state: dict,
    team_geo: Dict[str, Tuple[float, float, float]],
) -> dict:
    h_team = str(row["home_team"])
    a_team = str(row["away_team"])
    season = int(row["season_end_year"])
    tip_ts = pd.Timestamp(row["tipoff_utc"])
    neutral = bool(row.get("neutral_site", False))
    is_po = 1.0 if int(row.get("season_type", 2)) == 3 else 0.0

    lg_n = lg_state["n"]
    lg_ortg = lg_state["ortg_sum"] / lg_n if lg_n >= 20 else 114.0
    lg_pace = lg_state["pace_sum"] / lg_n if lg_n >= 20 else 99.0
    lg_ppg = lg_state["ppg_sum"] / lg_n if lg_n >= 20 else 113.5
    lg_3p = lg_state["tp_sum"] / lg_n if lg_n >= 20 else 0.362

    h_st = states.setdefault(h_team, _TeamState(adj_ortg_s=lg_ortg, adj_drtg_s=lg_ortg, adj_pace_s=lg_pace, adj_ortg_l=lg_ortg, adj_drtg_l=lg_ortg, adj_pace_l=lg_pace))
    a_st = states.setdefault(a_team, _TeamState(adj_ortg_s=lg_ortg, adj_drtg_s=lg_ortg, adj_pace_s=lg_pace, adj_ortg_l=lg_ortg, adj_drtg_l=lg_ortg, adj_pace_l=lg_pace))
    _shrink_season_state(h_st, season, lg_ortg, lg_pace)
    _shrink_season_state(a_st, season, lg_ortg, lg_pace)

    h_sl = _compute_shot_luck_window(h_st, lg_ortg, lg_3p, window=8)
    a_sl = _compute_shot_luck_window(a_st, lg_ortg, lg_3p, window=8)

    # 赛季场均得分/失分（带小样本先验收缩）
    prior_k = 6.0
    h_s_ppg = (h_st.s_pts_sum + prior_k * lg_ppg) / (h_st.games_in_season + prior_k)
    h_s_opp = (h_st.s_opp_pts_sum + prior_k * lg_ppg) / (h_st.games_in_season + prior_k)
    a_s_ppg = (a_st.s_pts_sum + prior_k * lg_ppg) / (a_st.games_in_season + prior_k)
    a_s_opp = (a_st.s_opp_pts_sum + prior_k * lg_ppg) / (a_st.games_in_season + prior_k)
    h_s_net = h_s_ppg - h_s_opp
    a_s_net = a_s_ppg - a_s_opp

    # 主客场拆分（经验贝叶斯收缩至球队整体净胜）
    h_home_split = (h_st.s_home_net_sum + 10.0 * h_s_net) / (h_st.s_home_n + 10.0)
    a_away_split = (a_st.s_away_net_sum + 10.0 * a_s_net) / (a_st.s_away_n + 10.0)

    # 赛程与旅途物理特征
    arena = h_team
    h_rest, h_b2b, h_4d, h_6d, h_km = _schedule_features(h_st, tip_ts, arena, team_geo)
    a_rest, a_b2b, a_4d, a_6d, a_km = _schedule_features(a_st, tip_ts, arena, team_geo)
    home_elev = team_geo.get(h_team, (0.0, 0.0, 0.0))[2]
    high_alt_fatigue = 1.0 if (not neutral and home_elev >= 1200.0 and a_rest <= 2.0) else 0.0

    # V3.2 赛程情景因子（长连客归来首战腿软 / 客队连客深度 / 5天内同对手二番战复仇回归）
    h_first_back_long_road = 1.0 if (not neutral and h_st.consec_road_games >= 3) else 0.0
    a_road_depth = float(min(6, a_st.consec_road_games + (0 if neutral else 1)))
    is_rematch_5d = (
        1.0
        if (
            h_st.last_opp == a_team
            and len(h_st.recent_dates) > 0
            and 0.0 < (tip_ts - h_st.recent_dates[-1]).total_seconds() <= 5.5 * 86400.0
        )
        else 0.0
    )
    rematch_prev_margin = float(np.clip(h_st.last_margin, -35.0, 35.0)) if is_rematch_5d > 0.5 else 0.0

    # V3.2 非线性球风相克交叉项（罚球对撞、三分互射高方差、造失误压迫差、前板冲抢差）
    ftr_clash_sum = (h_st.ftr_ewm * a_st.opp_ftr_ewm + a_st.ftr_ewm * h_st.opp_ftr_ewm) * 100.0
    three_pt_var_idx = (h_st.tpar_ewm * a_st.opp_tpar_ewm + a_st.tpar_ewm * h_st.opp_tpar_ewm) * 100.0
    tov_pressure_diff = (a_st.tov_ewm * h_st.opp_tov_ewm - h_st.tov_ewm * a_st.opp_tov_ewm) * 100.0
    orb_glass_diff = (h_st.orb_ewm * a_st.opp_orb_ewm - a_st.orb_ewm * h_st.opp_orb_ewm) * 100.0

    # V5.0 高阶技术对位因子（传导球助失质量、活球抢断压迫、护筐盖帽vs禁区冲击、犯规纪律vs造罚球、失误转化得分、弱旅B2B崩盘不对称）
    ast_tov_quality_diff = (h_st.ast_ewm - 150.0 * h_st.tov_ewm) - (a_st.ast_ewm - 150.0 * a_st.tov_ewm)
    live_ball_stl_clash_diff = (h_st.stl_ewm * a_st.tov_ewm - a_st.stl_ewm * h_st.tov_ewm) * 10.0
    rim_blk_paint_clash_diff = (h_st.blk_ewm * a_st.paint_ewm - a_st.blk_ewm * h_st.paint_ewm) / 50.0
    foul_discipline_clash_diff = (h_st.ftr_ewm * a_st.pf_ewm - a_st.ftr_ewm * h_st.pf_ewm)
    pts_off_tov_net_diff = (h_st.tov_pts_ewm - h_st.opp_tov_pts_ewm) - (a_st.tov_pts_ewm - a_st.opp_tov_pts_ewm)
    h_weak_b2b_drag = max(0.0, -h_s_net - 3.5) * h_b2b
    a_weak_b2b_drag = max(0.0, -a_s_net - 3.5) * a_b2b
    b2b_weak_roster_asymmetry_diff = a_weak_b2b_drag - h_weak_b2b_drag
    foul_pf_ftr_sum = h_st.ftr_ewm * a_st.pf_ewm + a_st.ftr_ewm * h_st.pf_ewm
    tov_pts_pace_sum = h_st.tov_pts_ewm + a_st.tov_pts_ewm
    tactical_clash_diff = (
        18.0 * ((h_st.efg_ewm - h_st.opp_efg_ewm) - (a_st.efg_ewm - a_st.opp_efg_ewm))
        + 12.0 * ((h_st.opp_tov_ewm - h_st.tov_ewm) - (a_st.opp_tov_ewm - a_st.tov_ewm))
        + 8.0 * ((h_st.orb_ewm - h_st.opp_orb_ewm) - (a_st.orb_ewm - a_st.opp_orb_ewm))
        + 0.35 * rim_blk_paint_clash_diff
        + 0.35 * pts_off_tov_net_diff
    )

    # V2.1 升级版乘性对手调整攻防物理基准（50% 长期对手调整 + 50% 近期去三分运气效率）
    h_blend_pace = 0.50 * h_st.adj_pace_l + 0.50 * h_st.adj_pace_s
    a_blend_pace = 0.50 * a_st.adj_pace_l + 0.50 * a_st.adj_pace_s
    h_blend_ortg = 0.55 * h_st.adj_ortg_l + 0.45 * h_sl["sl_ortg"]
    h_blend_drtg = 0.55 * h_st.adj_drtg_l + 0.45 * h_sl["sl_drtg"]
    a_blend_ortg = 0.55 * a_st.adj_ortg_l + 0.45 * a_sl["sl_ortg"]
    a_blend_drtg = 0.55 * a_st.adj_drtg_l + 0.45 * a_sl["sl_drtg"]

    exp_pace = (h_blend_pace * a_blend_pace) / max(lg_pace, 70.0)
    hca_eff = 0.0 if neutral else 1.15
    exp_h_ortg = (h_blend_ortg * a_blend_drtg) / max(lg_ortg, 80.0) + hca_eff
    exp_a_ortg = (a_blend_ortg * h_blend_drtg) / max(lg_ortg, 80.0) - hca_eff

    ftr_match_avg = 0.25 * (h_st.ftr_ewm + a_st.opp_ftr_ewm + a_st.ftr_ewm + h_st.opp_ftr_ewm) * 100.0
    ftr_adj = (ftr_match_avg - 25.5) * 0.20

    phys_home_pts = exp_pace * exp_h_ortg / 100.0 + 0.5 * ftr_adj
    phys_away_pts = exp_pace * exp_a_ortg / 100.0 + 0.5 * ftr_adj
    phys_total = phys_home_pts + phys_away_pts
    phys_margin = phys_home_pts - phys_away_pts

    # 市场开盘格局（严格仅使用 dk_open_*，禁止使用 dk_close_*）
    open_sp = row.get("dk_open_spread_home")
    open_sp = float(open_sp) if open_sp is not None and pd.notna(open_sp) else np.nan
    open_sp_h_dec = row.get("dk_open_spread_home_dec")
    open_sp_a_dec = row.get("dk_open_spread_away_dec")
    if math.isfinite(open_sp):
        open_fair_sp = odds_to_fair_spread_home(
            open_sp,
            float(open_sp_h_dec) if pd.notna(open_sp_h_dec) else None,
            float(open_sp_a_dec) if pd.notna(open_sp_a_dec) else None,
        )
    else:
        open_fair_sp = np.nan

    open_tot = row.get("dk_open_total")
    open_tot = float(open_tot) if open_tot is not None and pd.notna(open_tot) else np.nan
    open_o_dec = row.get("dk_open_over_dec")
    open_u_dec = row.get("dk_open_under_dec")
    if math.isfinite(open_tot):
        open_fair_tot = odds_to_fair_total(
            open_tot,
            float(open_o_dec) if pd.notna(open_o_dec) else None,
            float(open_u_dec) if pd.notna(open_u_dec) else None,
        )
    else:
        open_fair_tot = np.nan

    open_h_ml = row.get("dk_open_home_ml_dec")
    open_a_ml = row.get("dk_open_away_ml_dec")
    if pd.notna(open_h_ml) and pd.notna(open_a_ml) and float(open_h_ml) > 1.01 and float(open_a_ml) > 1.01:
        try:
            open_h_wp = devig_two_way(float(open_h_ml), float(open_a_ml), method="power").prob_a
        except ValueError:
            open_h_wp = np.nan
    else:
        open_h_wp = np.nan

    return {
        # Margin 基本面特征
        "elo_diff": (h_st.elo - a_st.elo) + (0.0 if neutral else 65.0),
        "phys_proj_margin": phys_margin,
        "adj_net_diff_short": (h_st.adj_ortg_s - h_st.adj_drtg_s) - (a_st.adj_ortg_s - a_st.adj_drtg_s),
        "adj_net_diff_long": (h_st.adj_ortg_l - h_st.adj_drtg_l) - (a_st.adj_ortg_l - a_st.adj_drtg_l),
        "sl_net_diff_l8": (h_sl["sl_ortg"] - h_sl["sl_drtg"]) - (a_sl["sl_ortg"] - a_sl["sl_drtg"]),
        "season_net_diff": h_s_net - a_s_net,
        "home_away_split_net_diff": h_home_split - a_away_split,
        "efg_net_diff": (h_st.efg_ewm - h_st.opp_efg_ewm) - (a_st.efg_ewm - a_st.opp_efg_ewm),
        "tov_net_diff": (h_st.opp_tov_ewm - h_st.tov_ewm) - (a_st.opp_tov_ewm - a_st.tov_ewm),
        "orb_net_diff": (h_st.orb_ewm - h_st.opp_orb_ewm) - (a_st.orb_ewm - a_st.opp_orb_ewm),
        "ftr_net_diff": (h_st.ftr_ewm - h_st.opp_ftr_ewm) - (a_st.ftr_ewm - a_st.opp_ftr_ewm),
        "paint_net_diff": (h_st.paint_ewm - h_st.opp_paint_ewm) - (a_st.paint_ewm - a_st.opp_paint_ewm),
        "rest_diff": h_rest - a_rest,
        "home_b2b": h_b2b,
        "away_b2b": a_b2b,
        "b2b_diff": h_b2b - a_b2b,
        "games_4d_diff": h_4d - a_4d,
        "games_6d_diff": h_6d - a_6d,
        "travel_km_diff": (h_km - a_km) / 1000.0,
        "high_alt_visitor_fatigue": high_alt_fatigue,
        "neutral_site_flag": 1.0 if neutral else 0.0,
        "is_playoff": is_po,
        "own_3p_luck_diff": h_sl["own_3p_luck"] - a_sl["own_3p_luck"],
        "opp_3p_luck_diff": h_sl["opp_3p_luck"] - a_sl["opp_3p_luck"],
        "home_games_played_season": float(h_st.games_in_season),
        "away_games_played_season": float(a_st.games_in_season),
        "tov_pressure_diff": tov_pressure_diff,
        "orb_glass_diff": orb_glass_diff,
        "three_pt_var_idx": three_pt_var_idx,
        "same_opp_rematch_prev_margin": rematch_prev_margin,
        "home_first_back_long_road": h_first_back_long_road,
        "away_road_trip_depth": a_road_depth,
        "ast_tov_quality_diff": ast_tov_quality_diff,
        "live_ball_stl_clash_diff": live_ball_stl_clash_diff,
        "rim_blk_paint_clash_diff": rim_blk_paint_clash_diff,
        "foul_discipline_clash_diff": foul_discipline_clash_diff,
        "pts_off_tov_net_diff": pts_off_tov_net_diff,
        "b2b_weak_roster_asymmetry_diff": b2b_weak_roster_asymmetry_diff,
        "tactical_clash_diff": tactical_clash_diff,
        # Total 基本面特征
        "phys_proj_total": phys_total,
        "phys_exp_pace": exp_pace,
        "lg_avg_total_pit": 2.0 * lg_ppg,
        "lg_avg_pace_pit": lg_pace,
        "pace_sum_short": h_st.adj_pace_s + a_st.adj_pace_s,
        "pace_sum_long": h_st.adj_pace_l + a_st.adj_pace_l,
        "adj_ortg_sum_short": h_st.adj_ortg_s + a_st.adj_ortg_s,
        "adj_drtg_sum_short": h_st.adj_drtg_s + a_st.adj_drtg_s,
        "adj_ortg_sum_long": h_st.adj_ortg_l + a_st.adj_ortg_l,
        "adj_drtg_sum_long": h_st.adj_drtg_l + a_st.adj_drtg_l,
        "sl_ortg_sum_l8": h_sl["sl_ortg"] + a_sl["sl_ortg"],
        "sl_drtg_sum_l8": h_sl["sl_drtg"] + a_sl["sl_drtg"],
        "season_pts_sum": h_s_ppg + a_s_ppg,
        "season_opp_pts_sum": h_s_opp + a_s_opp,
        "l5_pts_sum": h_sl["l5_pts"] + a_sl["l5_pts"],
        "l5_opp_pts_sum": h_sl["l5_opp_pts"] + a_sl["l5_opp_pts"],
        "efg_sum": h_st.efg_ewm + a_st.efg_ewm,
        "opp_efg_sum": h_st.opp_efg_ewm + a_st.opp_efg_ewm,
        "tov_rate_sum": h_st.tov_ewm + a_st.tov_ewm,
        "orb_rate_sum": h_st.orb_ewm + a_st.orb_ewm,
        "ftr_match_avg": ftr_match_avg,
        "ftr_clash_sum": ftr_clash_sum,
        "tpar_sum": h_st.tpar_ewm + a_st.tpar_ewm,
        "fb_rate_sum": h_st.fb_ewm + a_st.fb_ewm,
        "paint_rate_sum": h_st.paint_ewm + a_st.paint_ewm,
        "own_3p_luck_sum": h_sl["own_3p_luck"] + a_sl["own_3p_luck"],
        "opp_3p_luck_sum": h_sl["opp_3p_luck"] + a_sl["opp_3p_luck"],
        "abs_elo_diff": abs((h_st.elo - a_st.elo) + (0.0 if neutral else 65.0)),
        "both_b2b": 1.0 if (h_b2b > 0.5 and a_b2b > 0.5) else 0.0,
        "rest_sum": h_rest + a_rest,
        "games_4d_sum": h_4d + a_4d,
        "travel_km_sum": (h_km + a_km) / 1000.0,
        "same_opp_rematch_flag": is_rematch_5d,
        "foul_pf_ftr_sum": foul_pf_ftr_sum,
        "tov_pts_pace_sum": tov_pts_pace_sum,
        # 方差特征
        "combined_margin_vol": 0.5 * (h_sl["margin_vol"] + a_sl["margin_vol"]),
        "combined_total_vol": 0.5 * (h_sl["total_vol"] + a_sl["total_vol"]),
        # 市场开盘格局
        "mkt_open_spread_home": open_sp,
        "mkt_open_fair_spread_home": open_fair_sp,
        "mkt_open_total": open_tot,
        "mkt_open_fair_total": open_fair_tot,
        "mkt_open_home_win_prob": open_h_wp,
        "mkt_open_abs_spread": abs(open_sp) if math.isfinite(open_sp) else np.nan,
        # 红队诊断列
        "h_l5_opp_ppg": h_sl["l5_opp_pts"],
        "a_l5_opp_ppg": a_sl["l5_opp_pts"],
        "h_season_opp_ppg": h_s_opp,
        "a_season_opp_ppg": a_s_opp,
        "h_l5_total_med": h_sl["l5_tot_med"],
        "a_l5_total_med": a_sl["l5_tot_med"],
        "lg_team_ppg_pit": lg_ppg,
        "h_sl_ortg_l8": h_sl["sl_ortg"],
        "h_sl_drtg_l8": h_sl["sl_drtg"],
        "a_sl_ortg_l8": a_sl["sl_ortg"],
        "a_sl_drtg_l8": a_sl["sl_drtg"],
        "h_pace_short": h_st.adj_pace_s,
        "a_pace_short": a_st.adj_pace_s,
        "h_ftr_pct": h_st.ftr_ewm * 100.0,
        "a_ftr_pct": a_st.ftr_ewm * 100.0,
        "h_efg_pct": h_st.efg_ewm * 100.0,
        "a_efg_pct": a_st.efg_ewm * 100.0,
        "h_tov_pct": h_st.tov_ewm * 100.0,
        "a_tov_pct": a_st.tov_ewm * 100.0,
        "h_orb_pct": h_st.orb_ewm * 100.0,
        "a_orb_pct": a_st.orb_ewm * 100.0,
        "h_ast_rate": h_st.ast_ewm,
        "a_ast_rate": a_st.ast_ewm,
        "h_stl_rate": h_st.stl_ewm,
        "a_stl_rate": a_st.stl_ewm,
        "h_blk_rate": h_st.blk_ewm,
        "a_blk_rate": a_st.blk_ewm,
        "h_pf_rate": h_st.pf_ewm,
        "a_pf_rate": a_st.pf_ewm,
        "h_paint_rate": h_st.paint_ewm,
        "a_paint_rate": a_st.paint_ewm,
    }


def _update_states_after_batch(
    batch_rows: List[dict],
    states: Dict[str, _TeamState],
    lg_state: dict,
) -> None:
    """在同一开球时间戳所有比赛的特征全部提取完毕后，再批量回写赛果与 Box Score 状态。"""
    alpha_s = 0.18
    alpha_l = 0.06

    for row in batch_rows:
        h_team = str(row["home_team"])
        a_team = str(row["away_team"])
        season = int(row["season_end_year"])
        tip_ts = pd.Timestamp(row["tipoff_utc"])
        neutral = bool(row.get("neutral_site", False))

        # 跨赛季切换滚动联盟基准（保留少量上季先验平滑前 20 场）
        if lg_state["season"] != season:
            if lg_state["n"] > 0:
                prev_ortg = lg_state["ortg_sum"] / lg_state["n"]
                prev_pace = lg_state["pace_sum"] / lg_state["n"]
                prev_ppg = lg_state["ppg_sum"] / lg_state["n"]
                prev_3p = lg_state["tp_sum"] / lg_state["n"]
                k = 20.0
                lg_state["n"] = k
                lg_state["ortg_sum"] = prev_ortg * k
                lg_state["pace_sum"] = prev_pace * k
                lg_state["ppg_sum"] = prev_ppg * k
                lg_state["tp_sum"] = prev_3p * k
            lg_state["season"] = season

        lg_ortg = lg_state["ortg_sum"] / max(lg_state["n"], 1.0)
        lg_pace = lg_state["pace_sum"] / max(lg_state["n"], 1.0)

        h_st = states[h_team]
        a_st = states[a_team]

        # 保存更新前的对手实力用于本场对手调整
        pre_h_ortg, pre_h_drtg, pre_h_pace = h_st.adj_ortg_l, h_st.adj_drtg_l, h_st.adj_pace_l
        pre_a_ortg, pre_a_drtg, pre_a_pace = a_st.adj_ortg_l, a_st.adj_drtg_l, a_st.adj_pace_l

        h_pts = float(row["home_pts"])
        a_pts = float(row["away_pts"])
        margin = h_pts - a_pts
        h_ortg = float(row["h_ortg"])
        a_ortg = float(row["a_ortg"])
        pace_48 = float(row["pace_48"])

        # 对手调整单场表现（剥离对手攻防强弱与节奏快慢 + V5.0 垃圾时间极端惨案 Huber 软阻尼）
        h_adj_o_game = _soft_damp_blowout(h_ortg - (pre_a_drtg - lg_ortg), lg_ortg, knee=25.0)
        h_adj_d_game = _soft_damp_blowout(a_ortg - (pre_a_ortg - lg_ortg), lg_ortg, knee=25.0)
        a_adj_o_game = _soft_damp_blowout(a_ortg - (pre_h_drtg - lg_ortg), lg_ortg, knee=25.0)
        a_adj_d_game = _soft_damp_blowout(h_ortg - (pre_h_ortg - lg_ortg), lg_ortg, knee=25.0)
        h_adj_pace_game = pace_48 - 0.5 * (pre_a_pace - lg_pace)
        a_adj_pace_game = pace_48 - 0.5 * (pre_h_pace - lg_pace)
        g_mins = max(48.0, float(row.get("game_minutes") or 48.0))
        reg_scale = 48.0 / g_mins

        # 更新 MOV-Elo（FiveThirtyEight NBA 经典阻尼公式）
        h_elo_eff = h_st.elo + (0.0 if neutral else 65.0)
        elo_diff = h_elo_eff - a_st.elo
        exp_h = 1.0 / (1.0 + 10.0 ** (-elo_diff / 400.0))
        act_h = 1.0 if margin > 0 else 0.0
        mov_mult = ((abs(margin) + 3.0) ** 0.8) / (7.5 + 0.006 * abs(elo_diff))
        k_elo = 20.0 * mov_mult
        delta_elo = k_elo * (act_h - exp_h)
        h_st.elo += delta_elo
        a_st.elo -= delta_elo

        # 更新主/客队 EWMA & 窗口（含助攻/抢断/盖帽/犯规/利用失误得分百回合技术速率与48分钟规整比分）
        h_poss_v = max(float(row["h_poss"]), 1.0)
        a_poss_v = max(float(row["a_poss"]), 1.0)
        h_fb_r = (float(row.get("h_fb_pts") or 14.0) / h_poss_v) * 100.0
        a_fb_r = (float(row.get("a_fb_pts") or 14.0) / a_poss_v) * 100.0
        h_pa_r = (float(row.get("h_paint_pts") or 49.0) / h_poss_v) * 100.0
        a_pa_r = (float(row.get("a_paint_pts") or 49.0) / a_poss_v) * 100.0
        h_ast_r = (float(row.get("h_ast") or 25.0) / h_poss_v) * 100.0
        a_ast_r = (float(row.get("a_ast") or 25.0) / a_poss_v) * 100.0
        h_stl_r = (float(row.get("h_stl") or 7.5) / a_poss_v) * 100.0
        a_stl_r = (float(row.get("a_stl") or 7.5) / h_poss_v) * 100.0
        h_blk_r = (float(row.get("h_blk") or 5.0) / a_poss_v) * 100.0
        a_blk_r = (float(row.get("a_blk") or 5.0) / h_poss_v) * 100.0
        h_pf_r = (float(row.get("h_pf") or 19.0) / a_poss_v) * 100.0
        a_pf_r = (float(row.get("a_pf") or 19.0) / h_poss_v) * 100.0
        h_tov_pts_r = (float(row.get("h_tov_pts") or 16.5) / h_poss_v) * 100.0
        a_tov_pts_r = (float(row.get("a_tov_pts") or 16.5) / a_poss_v) * 100.0

        def _upd(st: _TeamState, opp_team: str, my_pts: float, op_pts: float, is_home: bool, adj_o: float, adj_d: float, adj_p: float,
                 my_efg: float, op_efg: float, my_tov: float, op_tov: float, my_orb: float, op_orb: float,
                 my_ftr: float, op_ftr: float, my_tpar: float, op_tpar: float, my_3p: float,
                 my_fb: float, my_pa: float, op_pa: float,
                 my_ast: float, my_stl: float, my_blk: float, my_pf: float, my_tp_off: float, op_tp_off: float,
                 box_entry: dict) -> None:
            # V5.1 垃圾时间惨案降噪：当48分钟规整分差>=24分时，末节多为第三阵容互刷，适度压降投射与短线节奏更新权重防污染
            reg_abs_m = abs(my_pts - op_pts) * reg_scale
            gb_damp = 0.72 if reg_abs_m >= 24.0 else 1.0
            a_s_shoot = alpha_s * gb_damp
            st.adj_ortg_s = (1 - alpha_s) * st.adj_ortg_s + alpha_s * adj_o
            st.adj_drtg_s = (1 - alpha_s) * st.adj_drtg_s + alpha_s * adj_d
            st.adj_pace_s = (1 - a_s_shoot) * st.adj_pace_s + a_s_shoot * adj_p
            st.adj_ortg_l = (1 - alpha_l) * st.adj_ortg_l + alpha_l * adj_o
            st.adj_drtg_l = (1 - alpha_l) * st.adj_drtg_l + alpha_l * adj_d
            st.adj_pace_l = (1 - alpha_l) * st.adj_pace_l + alpha_l * adj_p

            st.efg_ewm = (1 - a_s_shoot) * st.efg_ewm + a_s_shoot * my_efg
            st.opp_efg_ewm = (1 - a_s_shoot) * st.opp_efg_ewm + a_s_shoot * op_efg
            st.tov_ewm = (1 - alpha_s) * st.tov_ewm + alpha_s * my_tov
            st.opp_tov_ewm = (1 - alpha_s) * st.opp_tov_ewm + alpha_s * op_tov
            st.orb_ewm = (1 - alpha_s) * st.orb_ewm + alpha_s * my_orb
            st.opp_orb_ewm = (1 - alpha_s) * st.opp_orb_ewm + alpha_s * op_orb
            st.ftr_ewm = (1 - alpha_s) * st.ftr_ewm + alpha_s * my_ftr
            st.opp_ftr_ewm = (1 - alpha_s) * st.opp_ftr_ewm + alpha_s * op_ftr
            st.tpar_ewm = (1 - a_s_shoot) * st.tpar_ewm + a_s_shoot * my_tpar
            st.opp_tpar_ewm = (1 - a_s_shoot) * st.opp_tpar_ewm + a_s_shoot * op_tpar
            st.fb_ewm = (1 - alpha_s) * st.fb_ewm + alpha_s * my_fb
            st.paint_ewm = (1 - alpha_s) * st.paint_ewm + alpha_s * my_pa
            st.opp_paint_ewm = (1 - alpha_s) * st.opp_paint_ewm + alpha_s * op_pa
            st.ast_ewm = (1 - alpha_s) * st.ast_ewm + alpha_s * my_ast
            st.stl_ewm = (1 - alpha_s) * st.stl_ewm + alpha_s * my_stl
            st.blk_ewm = (1 - alpha_s) * st.blk_ewm + alpha_s * my_blk
            st.pf_ewm = (1 - alpha_s) * st.pf_ewm + alpha_s * my_pf
            st.tov_pts_ewm = (1 - alpha_s) * st.tov_pts_ewm + alpha_s * my_tp_off
            st.opp_tov_pts_ewm = (1 - alpha_s) * st.opp_tov_pts_ewm + alpha_s * op_tp_off
            if math.isfinite(my_3p):
                tp_a = 0.06 * gb_damp
                st.tp_base_ewm = (1.0 - tp_a) * st.tp_base_ewm + tp_a * my_3p

            # 48 分钟规整得分（剥离单场双加时虚高总分噪音）
            reg_my_pts = my_pts * reg_scale
            reg_op_pts = op_pts * reg_scale
            st.games_in_season += 1
            st.s_pts_sum += reg_my_pts
            st.s_opp_pts_sum += reg_op_pts
            st.s_net_sum += (reg_my_pts - reg_op_pts)
            if is_home:
                st.s_home_n += 1
                st.s_home_net_sum += (reg_my_pts - reg_op_pts)
            else:
                st.s_away_n += 1
                st.s_away_net_sum += (reg_my_pts - reg_op_pts)

            st.recent_box.append(box_entry)
            st.recent_dates.append(tip_ts)
            st.last_arena = h_team
            st.consec_road_games = 0 if (is_home or neutral) else (st.consec_road_games + 1)
            st.last_opp = opp_team
            st.last_margin = my_pts - op_pts

        _upd(
            h_st, a_team, h_pts, a_pts, True, h_adj_o_game, h_adj_d_game, h_adj_pace_game,
            float(row["h_efg"]), float(row["a_efg"]), float(row["h_tov_rate"]), float(row["a_tov_rate"]),
            float(row["h_orb_rate"]), float(row["a_orb_rate"]), float(row["h_ftr"]), float(row["a_ftr"]),
            float(row["h_tpar"]), float(row["a_tpar"]), float(row["h_3pp"]) if pd.notna(row["h_3pp"]) else 0.362,
            h_fb_r, h_pa_r, a_pa_r,
            h_ast_r, h_stl_r, h_blk_r, h_pf_r, h_tov_pts_r, a_tov_pts_r,
            {
                "my_pts": h_pts, "opp_pts": a_pts,
                "reg_my_pts": h_pts * reg_scale, "reg_opp_pts": a_pts * reg_scale,
                "my_poss": float(row["h_poss"]), "opp_poss": float(row["a_poss"]),
                "my_tpm": float(row["h_tpm"]), "my_tpa": float(row["h_tpa"]),
                "opp_tpm": float(row["a_tpm"]), "opp_tpa": float(row["a_tpa"]),
                "opp_drtg_diff": pre_a_drtg - lg_ortg, "opp_ortg_diff": pre_a_ortg - lg_ortg,
            },
        )
        _upd(
            a_st, h_team, a_pts, h_pts, False, a_adj_o_game, a_adj_d_game, a_adj_pace_game,
            float(row["a_efg"]), float(row["h_efg"]), float(row["a_tov_rate"]), float(row["h_tov_rate"]),
            float(row["a_orb_rate"]), float(row["h_orb_rate"]), float(row["a_ftr"]), float(row["h_ftr"]),
            float(row["a_tpar"]), float(row["h_tpar"]), float(row["a_3pp"]) if pd.notna(row["a_3pp"]) else 0.362,
            a_fb_r, a_pa_r, h_pa_r,
            a_ast_r, a_stl_r, a_blk_r, a_pf_r, a_tov_pts_r, h_tov_pts_r,
            {
                "my_pts": a_pts, "opp_pts": h_pts,
                "reg_my_pts": a_pts * reg_scale, "reg_opp_pts": h_pts * reg_scale,
                "my_poss": float(row["a_poss"]), "opp_poss": float(row["h_poss"]),
                "my_tpm": float(row["a_tpm"]), "my_tpa": float(row["a_tpa"]),
                "opp_tpm": float(row["h_tpm"]), "opp_tpa": float(row["h_tpa"]),
                "opp_drtg_diff": pre_h_drtg - lg_ortg, "opp_ortg_diff": pre_h_ortg - lg_ortg,
            },
        )

        # 更新联盟滚动统计（ppg_sum 同步按 48 分钟规整，保证与球队 s_pts_sum 同一量纲）
        lg_state["n"] += 2.0
        lg_state["ortg_sum"] += h_ortg + a_ortg
        lg_state["pace_sum"] += 2.0 * pace_48
        lg_state["ppg_sum"] += (h_pts + a_pts) * reg_scale
        h3 = float(row["h_3pp"]) if pd.notna(row["h_3pp"]) else 0.362
        a3 = float(row["a_3pp"]) if pd.notna(row["a_3pp"]) else 0.362
        lg_state["tp_sum"] += h3 + a3


def _load_team_geo() -> Dict[str, Tuple[float, float, float]]:
    aliases = json.loads(ALIASES_PATH.read_text(encoding="utf-8"))
    return {
        abbr: (float(m["lat"]), float(m["lon"]), float(m["elev_m"]))
        for abbr, m in aliases["nba_teams"].items()
    }


def build_point_in_time_features(
    df: pd.DataFrame,
    return_final_state: bool = False,
) -> pd.DataFrame | Tuple[pd.DataFrame, Dict[str, _TeamState], dict]:
    """对历史主表构建严格防时间泄露的特征表（支持返回最新状态供实时推理复用）。"""
    work = df.copy()
    work["tipoff_utc"] = pd.to_datetime(work["tipoff_utc"], utc=True)
    work = work.sort_values(["tipoff_utc", "event_id"]).reset_index(drop=True)

    team_geo = _load_team_geo()
    states: Dict[str, _TeamState] = {}
    lg_state = {"season": 0, "n": 0.0, "ortg_sum": 0.0, "pace_sum": 0.0, "ppg_sum": 0.0, "tp_sum": 0.0}

    feat_records: List[dict] = []
    # 按精确 tipoff_utc 批次遍历，保证同一开球时刻的比赛完全隔离
    records = work.to_dict("records")
    n = len(records)
    i = 0
    while i < n:
        cur_ts = records[i]["tipoff_utc"]
        j = i
        while j < n and records[j]["tipoff_utc"] == cur_ts:
            j += 1
        batch = records[i:j]

        for r in batch:
            feat_records.append(_extract_row_features(r, states, lg_state, team_geo))
        _update_states_after_batch(batch, states, lg_state)
        i = j

    feat_df = pd.DataFrame(feat_records, index=work.index)
    out = pd.concat([work, feat_df], axis=1)
    if return_final_state:
        return out, states, lg_state
    return out


def build_single_live_feature_row(
    home_team: str,
    away_team: str,
    tipoff_utc: pd.Timestamp,
    season_end_year: int,
    states: Dict[str, _TeamState],
    lg_state: dict,
    neutral_site: bool = False,
    season_type: int = 2,
    dk_open_spread_home: Optional[float] = None,
    dk_open_spread_home_dec: Optional[float] = None,
    dk_open_spread_away_dec: Optional[float] = None,
    dk_open_total: Optional[float] = None,
    dk_open_over_dec: Optional[float] = None,
    dk_open_under_dec: Optional[float] = None,
    dk_open_home_ml_dec: Optional[float] = None,
    dk_open_away_ml_dec: Optional[float] = None,
    pending_schedule: Optional[List[dict]] = None,
) -> pd.DataFrame:
    """用截止昨日的真实球队状态为今日尚未开赛的 NBA 场次生成一行点时特征（零状态污染，并自动感知尚未完赛/未入库的前序背靠背赛程）。"""
    import copy

    team_geo = _load_team_geo()
    # 深拷贝涉及的两队状态，避免推理修改全局 states
    local_states = {}
    if home_team in states:
        local_states[home_team] = copy.deepcopy(states[home_team])
    if away_team in states:
        local_states[away_team] = copy.deepcopy(states[away_team])

    if pending_schedule:
        lg_n = lg_state["n"]
        lg_ortg = lg_state["ortg_sum"] / lg_n if lg_n >= 20 else 114.0
        lg_pace = lg_state["pace_sum"] / lg_n if lg_n >= 20 else 99.0
        target_ts = pd.Timestamp(tipoff_utc)
        if target_ts.tzinfo is None:
            target_ts = target_ts.tz_localize("UTC")
        for tm in (home_team, away_team):
            st_tm = local_states.get(tm)
            if st_tm is None:
                continue
            _shrink_season_state(st_tm, int(season_end_year), lg_ortg, lg_pace)
            last_known = st_tm.recent_dates[-1] if st_tm.recent_dates else None
            intervening: List[Tuple[pd.Timestamp, dict]] = []
            seen_eids = set()
            for g in pending_schedule:
                if g.get("home_team") != tm and g.get("away_team") != tm:
                    continue
                eid = str(g.get("event_id") or "")
                if eid and eid in seen_eids:
                    continue
                g_ts = pd.Timestamp(g["tipoff_utc"])
                if g_ts.tzinfo is None:
                    g_ts = g_ts.tz_localize("UTC")
                if (last_known is None or g_ts > last_known + pd.Timedelta(hours=6)) and (
                    g_ts < target_ts - pd.Timedelta(hours=6)
                ):
                    if eid:
                        seen_eids.add(eid)
                    intervening.append((g_ts, g))
            intervening.sort(key=lambda x: x[0])
            for g_ts, g in intervening:
                is_h_g = g.get("home_team") == tm
                st_tm.recent_dates.append(g_ts)
                st_tm.last_arena = str(g.get("home_team") or tm)
                st_tm.consec_road_games = (
                    0 if (is_h_g or bool(g.get("neutral_site", False))) else (st_tm.consec_road_games + 1)
                )
                st_tm.last_opp = str(g.get("away_team") if is_h_g else g.get("home_team"))

    row = {
        "home_team": home_team,
        "away_team": away_team,
        "season_end_year": season_end_year,
        "season_type": season_type,
        "tipoff_utc": tipoff_utc,
        "neutral_site": neutral_site,
        "dk_open_spread_home": dk_open_spread_home,
        "dk_open_spread_home_dec": dk_open_spread_home_dec,
        "dk_open_spread_away_dec": dk_open_spread_away_dec,
        "dk_open_total": dk_open_total,
        "dk_open_over_dec": dk_open_over_dec,
        "dk_open_under_dec": dk_open_under_dec,
        "dk_open_home_ml_dec": dk_open_home_ml_dec,
        "dk_open_away_ml_dec": dk_open_away_ml_dec,
    }
    feats = _extract_row_features(row, local_states, lg_state, team_geo)
    return pd.DataFrame([feats])
