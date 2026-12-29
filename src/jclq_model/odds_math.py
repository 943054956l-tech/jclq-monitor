"""竞彩篮球（JCLQ）全玩法赔率数学、分布概率与评价指标引擎。

覆盖四大竞彩玩法：
1. 胜负（SF）：无平局二分类，P(主胜) + P(客胜) = 1；
2. 让分胜负（RFSF）：主队视角让分 h（h<0 主让分，h>0 主受让），支持 .5 盘与整数走水盘；
3. 大小分（DXF）：总分盘 L，支持 .5 盘与整数走水盘；
4. 胜分差（SFC）：12 档严格闭合分布（客胜1-5..26+ / 主胜1-5..26+），与胜负概率严格一致。

同时提供：
- 双边/多边幂次去水（Power De-Vig）与精确公允盘口反演；
- 单关 / 二串一 / 胜分差荷兰式双档覆盖（Dutching）精确有效赔率、EV 与凯利仓位；
- Log-Loss、Brier、ECE、12 档 RPS 与 Bootstrap 95% 置信区间统计检验。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import t as student_t

SFC_BUCKETS: Tuple[str, ...] = (
    "客胜1-5",
    "客胜6-10",
    "客胜11-15",
    "客胜16-20",
    "客胜21-25",
    "客胜26+",
    "主胜1-5",
    "主胜6-10",
    "主胜11-15",
    "主胜16-20",
    "主胜21-25",
    "主胜26+",
)

# 每个分差档位对应的真实整数净胜分 (margin = home_pts - away_pts) 闭区间 [lo, hi]
SFC_RANGES: Dict[str, Tuple[int, int]] = {
    "客胜1-5": (-5, -1),
    "客胜6-10": (-10, -6),
    "客胜11-15": (-15, -11),
    "客胜16-20": (-20, -16),
    "客胜21-25": (-25, -21),
    "客胜26+": (-999, -26),
    "主胜1-5": (1, 5),
    "主胜6-10": (6, 10),
    "主胜11-15": (11, 15),
    "主胜16-20": (16, 20),
    "主胜21-25": (21, 25),
    "主胜26+": (26, 999),
}


@dataclass(frozen=True)
class TwoWayDeVig:
    odds_a: float
    odds_b: float
    prob_a: float
    prob_b: float
    fair_odds_a: float
    fair_odds_b: float
    overround: float
    return_rate: float


@dataclass(frozen=True)
class LineEval:
    p_win: float
    p_push: float
    p_lose: float
    eff_win_prob: float
    fair_odds: float
    ev: float
    kelly_full: float


@dataclass(frozen=True)
class DutchingEval:
    selections: Tuple[str, ...]
    odds_list: Tuple[float, ...]
    probs_list: Tuple[float, ...]
    stake_weights: Tuple[float, ...]
    effective_odds: float
    joint_prob: float
    ev: float
    kelly_full: float


def american_to_decimal(us_odds: float) -> float:
    if not math.isfinite(us_odds) or abs(us_odds) < 100.0:
        raise ValueError(f"非法美式赔率: {us_odds}")
    if us_odds < 0:
        return 1.0 + 100.0 / abs(us_odds)
    return 1.0 + us_odds / 100.0


def devig_two_way(odds_a: float, odds_b: float, method: str = "power") -> TwoWayDeVig:
    """双边赔率去水（默认 power 幂次法，更符合热门/冷门偏差修正）。"""
    if (
        not math.isfinite(odds_a)
        or not math.isfinite(odds_b)
        or odds_a <= 1.0
        or odds_b <= 1.0
    ):
        raise ValueError(f"非法双边赔率: ({odds_a}, {odds_b})")

    raw_a = 1.0 / odds_a
    raw_b = 1.0 / odds_b
    overround = raw_a + raw_b
    if overround < 0.98 or overround > 1.28:
        raise ValueError(f"双边赔率返还率超界: overround={overround:.4f} ({odds_a}, {odds_b})")

    if method == "proportional" or abs(overround - 1.0) < 1e-9:
        pa = raw_a / overround
        pb = raw_b / overround
    elif method == "power":
        lo, hi = 0.2, 6.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if (raw_a ** mid) + (raw_b ** mid) > 1.0:
                lo = mid
            else:
                hi = mid
        k = 0.5 * (lo + hi)
        pa = raw_a ** k
        pb = raw_b ** k
        s = pa + pb
        pa /= s
        pb /= s
    else:
        raise ValueError(f"未知去水方法: {method}")

    if abs((pa + pb) - 1.0) > 1e-9:
        raise AssertionError(f"去水概率未闭合: {pa + pb}")

    return TwoWayDeVig(
        odds_a=odds_a,
        odds_b=odds_b,
        prob_a=pa,
        prob_b=pb,
        fair_odds_a=1.0 / pa,
        fair_odds_b=1.0 / pb,
        overround=overround,
        return_rate=1.0 / overround,
    )


def devig_multi_way(odds_list: Sequence[float], method: str = "power") -> np.ndarray:
    """多边赔率去水（如胜分差 12 档赔率）。"""
    arr = np.asarray(odds_list, dtype=np.float64)
    if np.any(~np.isfinite(arr)) or np.any(arr <= 1.0):
        raise ValueError("多边赔率包含非法值")
    raw = 1.0 / arr
    overround = float(raw.sum())
    if overround < 0.98 or overround > 1.65:
        raise ValueError(f"多边赔率返还率异常: overround={overround:.4f}")
    if method == "proportional" or abs(overround - 1.0) < 1e-9:
        p = raw / overround
    elif method == "power":
        lo, hi = 0.2, 8.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if float(np.sum(raw ** mid)) > 1.0:
                lo = mid
            else:
                hi = mid
        k = 0.5 * (lo + hi)
        p = raw ** k
        p /= p.sum()
    else:
        raise ValueError(f"未知去水方法: {method}")
    return p


def _t_cdf(x: float, mu: float, sigma: float, df: float) -> float:
    s = max(float(sigma), 1e-6)
    z = (float(x) - float(mu)) / s
    return float(student_t.cdf(z, df=df))


def _t_ppf(p: float, df: float) -> float:
    pc = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    return float(student_t.ppf(pc, df=df))


def odds_to_fair_total(
    line: float,
    over_odds: Optional[float],
    under_odds: Optional[float],
    sigma_total: float = 18.8,
    df_total: float = 18.0,
) -> float:
    """将双边大小分盘口与水位精确反演为 50/50 公允总分中枢。"""
    if over_odds is None or under_odds is None or not (math.isfinite(over_odds) and math.isfinite(under_odds)):
        return float(line)
    if over_odds <= 1.01 or under_odds <= 1.01:
        return float(line)
    dv = devig_two_way(over_odds, under_odds, method="power")
    # P(T > L) = p_over => (L - mu)/sigma = t_ppf(1 - p_over) => mu = L + sigma * t_ppf(p_over)
    return float(line + sigma_total * _t_ppf(dv.prob_a, df=df_total))


def odds_to_fair_spread_home(
    spread_home: float,
    home_odds: Optional[float],
    away_odds: Optional[float],
    sigma_margin: float = 13.8,
    df_margin: float = 16.0,
) -> float:
    """将双边让分盘口（主队视角）与水位精确反演为 50/50 公允主让盘口。"""
    if home_odds is None or away_odds is None or not (math.isfinite(home_odds) and math.isfinite(away_odds)):
        return float(spread_home)
    if home_odds <= 1.01 or away_odds <= 1.01:
        return float(spread_home)
    dv = devig_two_way(home_odds, away_odds, method="power")
    # P(M > -h) = p_home_cover => mu_M = -h + sigma_M * t_ppf(p_home_cover) => h_fair = -mu_M
    return float(spread_home - sigma_margin * _t_ppf(dv.prob_a, df=df_margin))


def moneyline_prob_to_implied_margin(
    p_home_win: float,
    sigma_margin: float = 13.8,
    df_margin: float = 16.0,
) -> float:
    """由胜负去水主胜概率反推隐含预期净胜分 mu_M。"""
    return float(sigma_margin * _t_ppf(p_home_win, df=df_margin))


def solve_market_implied_sigma(
    fair_spread_home: Optional[float],
    ext_home_win_prob: Optional[float],
    df_margin: float = 24.0,
    min_sigma: float = 10.5,
    max_sigma: float = 16.8,
) -> Optional[float]:
    """V5.1 由外盘『去水公允让分』与『去水独赢主胜率』联立反解单场期权隐含波动率 sigma_mkt。

    数学原理：P(M > 0) = p_home => t_ppf(p_home, df) = mu_M / sigma_mkt = (-fair_spread_home) / sigma_mkt。
    仅在 |fair_spread_home| >= 2.5 且独赢与让分强弱方向一致时求解，避免平手盘附近分母趋零奇异值。
    """
    if fair_spread_home is None or ext_home_win_prob is None:
        return None
    if not (math.isfinite(fair_spread_home) and math.isfinite(ext_home_win_prob)):
        return None
    h = float(fair_spread_home)
    p = float(ext_home_win_prob)
    if abs(h) < 2.5 or not (0.08 <= p <= 0.92):
        return None
    mu_mkt = -h
    if (mu_mkt > 0 and p <= 0.52) or (mu_mkt < 0 and p >= 0.48):
        return None
    q = _t_ppf(p, df=max(float(df_margin), 6.0))
    if abs(q) < 0.12 or (mu_mkt * q) <= 0:
        return None
    sig_imp = mu_mkt / q
    return float(np.clip(sig_imp, min_sigma, max_sigma))


@dataclass(frozen=True)
class JclqSpreadIntrinsicEval:
    return_rate: float
    overround: float
    jclq_fair_spread_home: float
    breakeven_prob_diff_vs_170: float  # >0 表示赔率高于1.70带来保本率减免，<0 表示砍水抬高保本率
    trader_skew_against_pts: float     # >0 表示体彩压低对侧水位、用高水诱买我方（隐含线朝对侧偏斜）
    juice_equiv_pts: float             # 折算为等效让分安全垫分值（正为红利，负为额外所需补偿）
    is_symmetric_low_vig: bool         # 如 1.75/1.75 或 1.75/1.72 对称高返还良心盘
    is_asymmetric_high_water_bait: bool  # 如我方 >=1.75 而对侧 <=1.65 体彩偏水严防对侧


def analyze_jclq_spread_intrinsic_odds(
    spread_home: float,
    rfsf_home_sp: Optional[float],
    rfsf_away_sp: Optional[float],
    side: str,
    sigma_eff: float = 13.5,
    df_margin: float = 24.0,
) -> Optional[JclqSpreadIntrinsicEval]:
    """V5.1 深度剖析竞彩让分赔率本身（返还率、去水隐含中心线、保本率净水等效点差与偏水诱盘识别）。"""
    side_u = side.lower()
    my_sp = rfsf_home_sp if side_u == "home" else rfsf_away_sp
    opp_sp = rfsf_away_sp if side_u == "home" else rfsf_home_sp
    if my_sp is None or not math.isfinite(my_sp) or my_sp <= 1.01:
        return None
    my_sp_f = float(my_sp)
    be_diff = (1.0 / 1.70) - (1.0 / my_sp_f)  # 1.75 -> +1.68%, 1.65 -> -1.78%, 1.60 -> -3.68%
    # NBA/FIBA 在 50% 附近每 1 分让分约对应 (pdf_0 / sigma_eff) 胜率密度
    dp_per_pt = max(0.022, float(student_t.pdf(0.0, df=max(df_margin, 6.0))) / max(sigma_eff, 8.5))

    if opp_sp is not None and math.isfinite(opp_sp) and float(opp_sp) > 1.01:
        opp_sp_f = float(opp_sp)
        overround = (1.0 / my_sp_f) + (1.0 / opp_sp_f)
        ret_rate = 1.0 / overround
        h_sp = my_sp_f if side_u == "home" else opp_sp_f
        a_sp = opp_sp_f if side_u == "home" else my_sp_f
        try:
            jc_fair_sp = odds_to_fair_spread_home(spread_home, h_sp, a_sp, sigma_margin=sigma_eff, df_margin=df_margin)
        except ValueError:
            jc_fair_sp = float(spread_home)
        # 对买主胜：jc_fair_sp > spread_home 代表体彩隐含主队没那么强（朝对侧偏斜 > 0）
        skew_against = (jc_fair_sp - float(spread_home)) if side_u == "home" else (float(spread_home) - jc_fair_sp)
        is_sym_low_vig = (ret_rate >= 0.862) and (my_sp_f >= 1.73) and (opp_sp_f >= 1.69)
        is_bait = (my_sp_f >= 1.75) and (opp_sp_f <= 1.65) and (my_sp_f - opp_sp_f >= 0.095)
    else:
        overround = 1.1765
        ret_rate = 0.85
        jc_fair_sp = float(spread_home)
        skew_against = 0.0
        is_sym_low_vig = False
        is_bait = False

    raw_equiv = be_diff / dp_per_pt
    if is_bait:
        # 体彩压低对侧水位严防对侧、用高水吸引我方时，严禁把高水当成安全垫减免，反而扣除偏水警示折价
        juice_equiv = -min(0.40, 0.35 * max(0.0, skew_against))
    elif raw_equiv >= 0:
        # 对称高返还盘（如 1.75/1.75）释放 65% 低抽水红利，普通微高水保守释放 30%
        juice_equiv = min(0.35, raw_equiv * (0.65 if is_sym_low_vig else 0.30))
    else:
        # 砍水侧（如 1.65 / 1.60）：按真实保本胜率增幅连续折算所需额外安全垫（1.65 约 -0.58分，1.60 约 -1.20分）
        juice_equiv = max(-1.35, raw_equiv)

    return JclqSpreadIntrinsicEval(
        return_rate=round(ret_rate, 4),
        overround=round(overround, 4),
        jclq_fair_spread_home=round(jc_fair_sp, 3),
        breakeven_prob_diff_vs_170=round(be_diff, 5),
        trader_skew_against_pts=round(skew_against, 3),
        juice_equiv_pts=round(juice_equiv, 3),
        is_symmetric_low_vig=is_sym_low_vig,
        is_asymmetric_high_water_bait=is_bait,
    )


def analyze_cross_market_sf_rfsf(
    spread_home: Optional[float],
    rfsf_home_sp: Optional[float],
    rfsf_away_sp: Optional[float],
    sf_home_sp: Optional[float],
    sf_away_sp: Optional[float],
    side: str,
    sigma_eff: float = 13.5,
    df_margin: float = 24.0,
) -> float:
    """V5.1 同场竞彩『胜负(SF) vs 让分(RFSF)』跨玩法内在一致性裂口（正值代表体彩自家 SF 已先砍水认同我方让分方向）。"""
    if (
        spread_home is None or rfsf_home_sp is None or rfsf_away_sp is None
        or sf_home_sp is None or sf_away_sp is None
    ):
        return 0.0
    if min(rfsf_home_sp, rfsf_away_sp, sf_home_sp, sf_away_sp) <= 1.01:
        return 0.0
    try:
        dv_sf = devig_two_way(float(sf_home_sp), float(sf_away_sp), method="power")
        # 极低赔区间（<1.08）受保底赔率截断失真，仅在 0.10 <= p_sf <= 0.90 区间做跨玩法反演
        if not (0.10 <= dv_sf.prob_a <= 0.90):
            return 0.0
        sf_imp_spread_home = -moneyline_prob_to_implied_margin(dv_sf.prob_a, sigma_margin=sigma_eff, df_margin=df_margin)
        rfsf_fair_home = odds_to_fair_spread_home(
            float(spread_home), float(rfsf_home_sp), float(rfsf_away_sp), sigma_margin=sigma_eff, df_margin=df_margin
        )
    except ValueError:
        return 0.0
    # 买主胜：若 sf_imp_spread_home 比 rfsf_fair_home 更负（主队更强），差值 rfsf_fair_home - sf_imp_spread_home > 0
    gap = (rfsf_fair_home - sf_imp_spread_home) if side.lower() == "home" else (sf_imp_spread_home - rfsf_fair_home)
    return round(float(np.clip(gap, -5.0, 5.0)), 3)


def analyze_sfc_implied_cover(
    sfc_sp_map: Optional[Dict[str, float]],
    spread_home: Optional[float],
    side: str,
) -> Tuple[Optional[float], Optional[float]]:
    """V5.2 由竞彩同场 12 档胜分差(SFC)赔率幂律去水反推体彩早盘原始定价的 (我方独赢率, 我方穿盘率)。"""
    if not sfc_sp_map or len(sfc_sp_map) < 12:
        return None, None
    try:
        odds12 = [float(sfc_sp_map[k]) for k in SFC_BUCKETS]
        if any((not math.isfinite(o) or o <= 1.01) for o in odds12):
            return None, None
        p12 = devig_multi_way(odds12, method="power")
    except (KeyError, ValueError, TypeError):
        return None, None
    h_win = float(sum(p12[6:]))
    my_win = h_win if side.lower() == "home" else (1.0 - h_win)
    if spread_home is None or not math.isfinite(spread_home):
        return round(my_win, 4), None
    need_m = -float(spread_home)
    h_cov = 0.0
    for idx, bname in enumerate(SFC_BUCKETS):
        lo, hi = SFC_RANGES[bname]
        if hi < need_m:
            continue
        if lo > need_m:
            h_cov += float(p12[idx])
        else:
            ints = [m for m in range(int(lo), int(min(hi, 40)) + 1) if m != 0]
            hits = [m for m in ints if m > need_m]
            h_cov += float(p12[idx]) * (len(hits) / max(len(ints), 1))
    my_cov = h_cov if side.lower() == "home" else (1.0 - h_cov)
    return round(my_win, 4), round(my_cov, 4)


def margin_to_moneyline_probs(
    mu_margin: float,
    sigma_margin: float,
    df_margin: float = 16.0,
) -> Tuple[float, float]:
    """返回 (P(主胜), P(客胜))，严格闭合为 1.0。"""
    p_away = _t_cdf(0.0, mu_margin, sigma_margin, df_margin)
    p_home = 1.0 - p_away
    return float(p_home), float(p_away)


# V4.4 实证校准（1517 场 NBA 完赛分差 vs 连续 Student-t 经验贝叶斯收缩比）：
# 因 NBA 终场无平局且最后 24 秒落后 1-2 分方执行战术犯规，|M|=1,2 出现显著凹陷（-16%），
# 概率质量向 3-8 分关键卡盘带迁移（其中 7 分与 8 分密度较连续分布高出 14%~18%）。
NBA_KEY_MARGIN_WEIGHTS: Dict[int, float] = {
    1: 0.84,
    2: 0.84,
    3: 1.03,
    4: 1.06,
    5: 1.05,
    6: 1.07,
    7: 1.18,
    8: 1.14,
    9: 0.99,
    10: 1.07,
}


def margin_to_discrete_pmf(
    mu_margin: float,
    sigma_margin: float,
    df_margin: float = 16.0,
    max_abs_margin: int = 65,
) -> Dict[int, float]:
    """生成经 NBA 终场犯规战术关键数字（3/5/6/7/8分）校准的严格闭合整数净胜分分布 P(M = m)。

    严格满足：
    1. P(M = 0) = 0；
    2. sum_{m >= 1} P(M = m) == P(主胜)，sum_{m <= -1} P(M = m) == P(客胜)，总和严格 = 1.0；
    3. 完美镜像对称：P(M = +k | mu) == P(M = -k | -mu)。
    """
    p_home_total, p_away_total = margin_to_moneyline_probs(mu_margin, sigma_margin, df_margin)
    pmf: Dict[int, float] = {}

    # 常规时间打平（连续分布 [-0.5, 0.0) 与 (0.0, +0.5] 区间）进入 5 分钟加时赛，
    # 加时完赛分差集中在 ±1..±6 分而非均匀散落至 ±25 分惨案，消除 ±1.5/±2.5 浅盘的连续-离散反演断层。
    ot_home_mass = max(0.0, _t_cdf(0.5, mu_margin, sigma_margin, df_margin) - _t_cdf(0.0, mu_margin, sigma_margin, df_margin))
    ot_away_mass = max(0.0, _t_cdf(0.0, mu_margin, sigma_margin, df_margin) - _t_cdf(-0.5, mu_margin, sigma_margin, df_margin))
    ot_share = {1: 0.25, 2: 0.25, 3: 0.20, 4: 0.14, 5: 0.10, 6: 0.06}

    pos_raw: List[float] = []
    neg_raw: List[float] = []
    for k in range(1, max_abs_margin + 1):
        w_k = NBA_KEY_MARGIN_WEIGHTS.get(k, 1.03)
        if k < max_abs_margin:
            rp = max(0.0, _t_cdf(k + 0.5, mu_margin, sigma_margin, df_margin) - _t_cdf(k - 0.5, mu_margin, sigma_margin, df_margin))
            rn = max(0.0, _t_cdf(-k + 0.5, mu_margin, sigma_margin, df_margin) - _t_cdf(-k - 0.5, mu_margin, sigma_margin, df_margin))
        else:
            rp = max(0.0, 1.0 - _t_cdf(max_abs_margin - 0.5, mu_margin, sigma_margin, df_margin))
            rn = max(0.0, _t_cdf(-max_abs_margin + 0.5, mu_margin, sigma_margin, df_margin))
        ot_w = ot_share.get(k, 0.0)
        pos_raw.append(rp * w_k + ot_home_mass * ot_w)
        neg_raw.append(rn * w_k + ot_away_mass * ot_w)

    pos_sum = sum(pos_raw)
    neg_sum = sum(neg_raw)
    for idx, k in enumerate(range(1, max_abs_margin + 1)):
        pmf[k] = (pos_raw[idx] * (p_home_total / pos_sum)) if pos_sum > 1e-12 else (p_home_total / max_abs_margin)
        pmf[-k] = (neg_raw[idx] * (p_away_total / neg_sum)) if neg_sum > 1e-12 else (p_away_total / max_abs_margin)
    return pmf


def evaluate_spread_bet(
    mu_margin: float,
    sigma_margin: float,
    spread_home: float,
    side: str,
    odds: float,
    df_margin: float = 16.0,
    key_number_calibration: bool = False,
) -> LineEval:
    """计算让分胜负精确胜/走/负概率、公允赔率、EV 与满凯利。

    side: 'home'（让分主胜，需 margin + spread_home > 0）或 'away'（让分客胜，需 margin + spread_home < 0）。
    key_number_calibration: 对 NBA 启用 3/5/6/7/8 分关键卡盘数字离散实证校准。
    """
    side_u = side.lower()
    if side_u not in ("home", "away"):
        raise ValueError(f"非法让分方向: {side}")
    if odds <= 1.0 or not math.isfinite(odds):
        raise ValueError(f"非法赔率: {odds}")

    target = -float(spread_home)  # home covers iff M > target
    is_integer_line = abs(target - round(target)) < 1e-6

    if key_number_calibration:
        pmf = margin_to_discrete_pmf(mu_margin, sigma_margin, df_margin)
        if is_integer_line:
            t_int = int(round(target))
            p_push = float(pmf.get(t_int, 0.0))
            p_home_win = float(sum(p for m, p in pmf.items() if m > t_int))
            p_away_win = max(0.0, 1.0 - p_home_win - p_push)
        else:
            p_push = 0.0
            p_home_win = float(sum(p for m, p in pmf.items() if m > target))
            p_away_win = max(0.0, 1.0 - p_home_win)
    elif is_integer_line:
        p_home_win = 1.0 - _t_cdf(target + 0.5, mu_margin, sigma_margin, df_margin)
        p_away_win = _t_cdf(target - 0.5, mu_margin, sigma_margin, df_margin)
        p_push = max(0.0, 1.0 - p_home_win - p_away_win)
    else:
        p_home_win = 1.0 - _t_cdf(target, mu_margin, sigma_margin, df_margin)
        p_away_win = 1.0 - p_home_win
        p_push = 0.0

    p_win = p_home_win if side_u == "home" else p_away_win
    p_lose = p_away_win if side_u == "home" else p_home_win

    denom = p_win + p_lose
    eff_p = (p_win / denom) if denom > 1e-12 else 0.0
    fair_odds = (1.0 / eff_p) if eff_p > 1e-12 else float("inf")
    profit_mult = odds - 1.0
    ev = p_win * profit_mult - p_lose
    kelly = max(0.0, ev / profit_mult) if profit_mult > 1e-9 else 0.0

    return LineEval(
        p_win=float(p_win),
        p_push=float(p_push),
        p_lose=float(p_lose),
        eff_win_prob=float(eff_p),
        fair_odds=float(fair_odds),
        ev=float(ev),
        kelly_full=float(kelly),
    )


def evaluate_total_bet(
    mu_total: float,
    sigma_total: float,
    total_line: float,
    side: str,
    odds: float,
    df_total: float = 18.0,
) -> LineEval:
    """计算大小分精确胜/走/负概率、公允赔率、EV 与满凯利。"""
    side_u = side.lower()
    if side_u not in ("over", "under"):
        raise ValueError(f"非法大小分方向: {side}")
    if odds <= 1.0 or not math.isfinite(odds):
        raise ValueError(f"非法赔率: {odds}")

    line = float(total_line)
    is_integer_line = abs(line - round(line)) < 1e-6

    if is_integer_line:
        p_over = 1.0 - _t_cdf(line + 0.5, mu_total, sigma_total, df_total)
        p_under = _t_cdf(line - 0.5, mu_total, sigma_total, df_total)
        p_push = max(0.0, 1.0 - p_over - p_under)
    else:
        p_over = 1.0 - _t_cdf(line, mu_total, sigma_total, df_total)
        p_under = 1.0 - p_over
        p_push = 0.0

    p_win = p_over if side_u == "over" else p_under
    p_lose = p_under if side_u == "over" else p_over

    denom = p_win + p_lose
    eff_p = (p_win / denom) if denom > 1e-12 else 0.0
    fair_odds = (1.0 / eff_p) if eff_p > 1e-12 else float("inf")
    profit_mult = odds - 1.0
    ev = p_win * profit_mult - p_lose
    kelly = max(0.0, ev / profit_mult) if profit_mult > 1e-9 else 0.0

    return LineEval(
        p_win=float(p_win),
        p_push=float(p_push),
        p_lose=float(p_lose),
        eff_win_prob=float(eff_p),
        fair_odds=float(fair_odds),
        ev=float(ev),
        kelly_full=float(kelly),
    )


def margin_to_sfc_probs(
    mu_margin: float,
    sigma_margin: float,
    df_margin: float = 16.0,
) -> Dict[str, float]:
    """将预期净胜分分布精确离散为竞彩篮球 12 档胜分差分布（严格剔除 M=0 平局且与胜负概率一致）。"""
    p_home_total, p_away_total = margin_to_moneyline_probs(mu_margin, sigma_margin, df_margin)

    # 客胜 6 档 (M <= -1)：用连续区间 [-5.5, -0.5], [-10.5, -5.5], ..., (-inf, -25.5] 并归一化至 p_away_total
    away_edges = [(-5.5, -0.5), (-10.5, -5.5), (-15.5, -10.5), (-20.5, -15.5), (-25.5, -20.5)]
    away_raw = []
    for lo, hi in away_edges:
        w = max(0.0, _t_cdf(hi, mu_margin, sigma_margin, df_margin) - _t_cdf(lo, mu_margin, sigma_margin, df_margin))
        away_raw.append(w)
    away_raw.append(max(0.0, _t_cdf(-25.5, mu_margin, sigma_margin, df_margin)))
    away_sum = sum(away_raw)
    if away_sum > 1e-12:
        away_probs = [w * (p_away_total / away_sum) for w in away_raw]
    else:
        away_probs = [p_away_total / 6.0] * 6

    # 主胜 6 档 (M >= 1)：[0.5, 5.5], [5.5, 10.5], ..., [25.5, +inf) 并归一化至 p_home_total
    home_edges = [(0.5, 5.5), (5.5, 10.5), (10.5, 15.5), (15.5, 20.5), (20.5, 25.5)]
    home_raw = []
    for lo, hi in home_edges:
        w = max(0.0, _t_cdf(hi, mu_margin, sigma_margin, df_margin) - _t_cdf(lo, mu_margin, sigma_margin, df_margin))
        home_raw.append(w)
    home_raw.append(max(0.0, 1.0 - _t_cdf(25.5, mu_margin, sigma_margin, df_margin)))
    home_sum = sum(home_raw)
    if home_sum > 1e-12:
        home_probs = [w * (p_home_total / home_sum) for w in home_raw]
    else:
        home_probs = [p_home_total / 6.0] * 6

    all_probs = away_probs + home_probs
    out = {k: float(v) for k, v in zip(SFC_BUCKETS, all_probs)}
    total_mass = sum(out.values())
    if abs(total_mass - 1.0) > 1e-7:
        raise AssertionError(f"胜分差 12 档概率未闭合: {total_mass}")
    return out


def actual_margin_to_sfc_index(margin: int) -> int:
    """将真实主队净胜分 (home_pts - away_pts, 非零) 映射为 SFC_BUCKETS 下标 0..11。"""
    if margin == 0:
        raise ValueError("篮球终场净胜分不可为 0")
    for idx, name in enumerate(SFC_BUCKETS):
        lo, hi = SFC_RANGES[name]
        if lo <= margin <= hi:
            return idx
    raise ValueError(f"无法映射净胜分: {margin}")


def evaluate_dutching_combo(
    selections: Sequence[str],
    odds_list: Sequence[float],
    probs_list: Sequence[float],
) -> DutchingEval:
    """互斥多选等赔率荷兰式覆盖（如胜分差双区间容错单关）。

    等返还权重 w_i = O_eff / O_i，其中 O_eff = 1 / sum(1 / O_i)。
    任意命中 1 项均获得统一回报倍数 O_eff。
    """
    if len(selections) == 0 or len(selections) != len(odds_list) or len(selections) != len(probs_list):
        raise ValueError("荷兰式覆盖参数长度不一致")
    inv_sum = 0.0
    for o in odds_list:
        if o <= 1.0 or not math.isfinite(o):
            raise ValueError(f"非法赔率: {o}")
        inv_sum += 1.0 / o
    eff_odds = 1.0 / inv_sum
    weights = tuple(eff_odds / o for o in odds_list)
    joint_prob = float(sum(probs_list))
    if joint_prob > 1.0 + 1e-6:
        raise ValueError(f"互斥选项联合概率超 1.0: {joint_prob}")
    joint_prob = min(joint_prob, 1.0)
    ev = joint_prob * eff_odds - 1.0
    kelly = max(0.0, ev / (eff_odds - 1.0)) if eff_odds > 1.0 else 0.0
    return DutchingEval(
        selections=tuple(selections),
        odds_list=tuple(float(o) for o in odds_list),
        probs_list=tuple(float(p) for p in probs_list),
        stake_weights=tuple(float(w) for w in weights),
        effective_odds=float(eff_odds),
        joint_prob=joint_prob,
        ev=float(ev),
        kelly_full=float(kelly),
    )


def settle_binary_bet(hit: bool, odds: float, push: bool = False, stake: float = 1.0) -> float:
    """结算二元注单净盈亏（不含本金）。"""
    if push:
        return 0.0
    return stake * (odds - 1.0) if hit else -stake


def binary_log_loss(y_true: np.ndarray, p_pred: np.ndarray, eps: float = 1e-6) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(p_pred, dtype=np.float64), eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def brier_score(y_true: np.ndarray, p_pred: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(p_pred, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(p_pred, dtype=np.float64)
    if len(y) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(mask):
            ece += (mask.sum() / n) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def multiclass_log_loss(y_idx: np.ndarray, prob_matrix: np.ndarray, eps: float = 1e-6) -> float:
    idx = np.asarray(y_idx, dtype=int)
    p = np.clip(prob_matrix[np.arange(len(idx)), idx], eps, 1.0)
    return float(-np.mean(np.log(p)))


def sfc_ranked_probability_score(y_idx: np.ndarray, prob_matrix: np.ndarray) -> float:
    """按净胜分从大客胜(-26+)到大主胜(+26+)有序排列计算 12 档 RPS，越小越好。"""
    # SFC_BUCKETS 顺序为 客1-5..客26+, 主1-5..主26+；有序排列应为 客26+, 客21-25, ..., 客1-5, 主1-5, ..., 主26+
    order = [5, 4, 3, 2, 1, 0, 6, 7, 8, 9, 10, 11]
    inv_order = {orig: new_i for new_i, orig in enumerate(order)}
    p_ord = prob_matrix[:, order]
    cdf_p = np.cumsum(p_ord, axis=1)
    y_ord = np.array([inv_order[int(v)] for v in y_idx], dtype=int)
    cdf_y = np.zeros_like(cdf_p)
    for r, yi in enumerate(y_ord):
        cdf_y[r, yi:] = 1.0
    return float(np.mean(np.mean((cdf_p[:, :-1] - cdf_y[:, :-1]) ** 2, axis=1)))


def bootstrap_mean_ci(
    values: Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """返回 (点估计均值, CI下界, CI上界)。"""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    mean_v = float(arr.mean())
    if len(arr) < 5:
        return mean_v, mean_v, mean_v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = arr[idx].mean(axis=1)
    lo = float(np.quantile(boots, alpha / 2.0))
    hi = float(np.quantile(boots, 1.0 - alpha / 2.0))
    return mean_v, lo, hi
