"""竞彩篮球（JCLQ）严格滚动时间前推回测（Walk-Forward Validation）与 >=1.70x 策略归因引擎。

严格防泄露纪律：
1. 特征由 `build_point_in_time_features` 严格按开球时间戳点时生成；
2. Layer 1 (Model A) 与 Layer 2 (Model B) 每 21 天扩展窗口重训，仅使用 `tipoff_utc < block_start`；
3. Layer 3 (Model C 市场锚定校准器) 采用严格嵌套滚动：仅使用历史样本外 Model B 预测 + DraftKings 开盘线拟合，
   严禁使用收盘线作为特征！
4. 完整输出：
   - 回归精度（Margin/Total MAE, RMSE）与概率精度（SF/RFSF/DXF Log-Loss, Brier, ECE + 12档胜分差 RPS）；
   - Bootstrap 95% 置信区间；
   - >=1.70 倍单关与二串一实盘回测（含真实 DraftKings 开盘实战 + 竞彩 1.70 水位滞后错价模拟 + CLV）；
   - V2.1 前置红队一票否决消融检验 & 分片误差归因；
   - `reports/walk_forward_backtest_report.md`、`reports/backtest_summary.json`、`reports/oos_predictions.csv`。
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from jclq_model.features import build_point_in_time_features
from jclq_model.models import (
    BasketballFundamentalSuite,
    MarketAnchoredCalibrator,
)
from jclq_model.odds_math import (
    SFC_BUCKETS,
    actual_margin_to_sfc_index,
    binary_log_loss,
    bootstrap_mean_ci,
    brier_score,
    devig_two_way,
    evaluate_spread_bet,
    evaluate_total_bet,
    expected_calibration_error,
    margin_to_moneyline_probs,
    margin_to_sfc_probs,
    multiclass_log_loss,
    odds_to_fair_spread_home,
    odds_to_fair_total,
    sfc_ranked_probability_score,
)

ROOT_DIR = Path(__file__).resolve().parents[2]
MASTER_CSV = ROOT_DIR / "data" / "clean" / "nba_master.csv"
REPORTS_DIR = ROOT_DIR / "reports"
OOS_CSV = REPORTS_DIR / "oos_predictions.csv"
SUMMARY_JSON = REPORTS_DIR / "backtest_summary.json"
REPORT_MD = REPORTS_DIR / "walk_forward_backtest_report.md"


def _compute_prob_block(
    df: pd.DataFrame,
    mu_m_col: str,
    sig_m_col: str,
    df_m_col: str,
    mu_t_col: str,
    sig_t_col: str,
    df_t_col: str,
    prefix: str,
) -> pd.DataFrame:
    """将均值/波动率/自由度批量转换为胜负、让分（相对开盘与收盘）、大小分与 12 档胜分差概率。"""
    n = len(df)
    p_sf_h = np.full(n, np.nan)
    p_sp_open_h = np.full(n, np.nan)
    p_sp_close_h = np.full(n, np.nan)
    p_tot_open_o = np.full(n, np.nan)
    p_tot_close_o = np.full(n, np.nan)
    sfc_mat = np.zeros((n, 12), dtype=np.float64)

    mu_m = df[mu_m_col].to_numpy(dtype=np.float64)
    sig_m = df[sig_m_col].to_numpy(dtype=np.float64)
    df_m = df[df_m_col].to_numpy(dtype=np.float64)
    mu_t = df[mu_t_col].to_numpy(dtype=np.float64)
    sig_t = df[sig_t_col].to_numpy(dtype=np.float64)
    df_t = df[df_t_col].to_numpy(dtype=np.float64)

    sp_open = df["dk_open_spread_home"].to_numpy(dtype=np.float64)
    sp_close = df["dk_close_spread_home"].to_numpy(dtype=np.float64)
    tot_open = df["dk_open_total"].to_numpy(dtype=np.float64)
    tot_close = df["dk_close_total"].to_numpy(dtype=np.float64)

    for i in range(n):
        if not (math.isfinite(mu_m[i]) and math.isfinite(sig_m[i])):
            continue
        ph, _ = margin_to_moneyline_probs(mu_m[i], sig_m[i], df_m[i])
        p_sf_h[i] = ph
        sfc_d = margin_to_sfc_probs(mu_m[i], sig_m[i], df_m[i])
        for j, b in enumerate(SFC_BUCKETS):
            sfc_mat[i, j] = sfc_d[b]
        if math.isfinite(sp_open[i]):
            p_sp_open_h[i] = evaluate_spread_bet(mu_m[i], sig_m[i], sp_open[i], "home", 2.0, df_m[i]).eff_win_prob
        if math.isfinite(sp_close[i]):
            p_sp_close_h[i] = evaluate_spread_bet(mu_m[i], sig_m[i], sp_close[i], "home", 2.0, df_m[i]).eff_win_prob
        if math.isfinite(mu_t[i]) and math.isfinite(sig_t[i]):
            if math.isfinite(tot_open[i]):
                p_tot_open_o[i] = evaluate_total_bet(mu_t[i], sig_t[i], tot_open[i], "over", 2.0, df_t[i]).eff_win_prob
            if math.isfinite(tot_close[i]):
                p_tot_close_o[i] = evaluate_total_bet(mu_t[i], sig_t[i], tot_close[i], "over", 2.0, df_t[i]).eff_win_prob

    out = pd.DataFrame(
        {
            f"{prefix}_p_sf_h": p_sf_h,
            f"{prefix}_p_sp_open_h": p_sp_open_h,
            f"{prefix}_p_sp_close_h": p_sp_close_h,
            f"{prefix}_p_tot_open_o": p_tot_open_o,
            f"{prefix}_p_tot_close_o": p_tot_close_o,
        },
        index=df.index,
    )
    for j in range(12):
        out[f"{prefix}_sfc_{j}"] = sfc_mat[:, j]
    return out


def _eval_model_metrics(sub: pd.DataFrame, prefix: str, mu_m_col: str, mu_t_col: str) -> dict:
    y_m = sub["margin"].to_numpy(dtype=np.float64)
    y_t = sub["total_pts"].to_numpy(dtype=np.float64)
    y_hw = sub["home_win"].to_numpy(dtype=np.float64)
    y_sfc = np.array([actual_margin_to_sfc_index(int(m)) for m in sub["margin"]], dtype=int)

    pred_m = sub[mu_m_col].to_numpy(dtype=np.float64)
    pred_t = sub[mu_t_col].to_numpy(dtype=np.float64)
    mae_m = float(np.mean(np.abs(y_m - pred_m)))
    rmse_m = float(np.sqrt(np.mean((y_m - pred_m) ** 2)))
    mae_t = float(np.mean(np.abs(y_t - pred_t)))
    rmse_t = float(np.sqrt(np.mean((y_t - pred_t) ** 2)))

    p_sf = sub[f"{prefix}_p_sf_h"].to_numpy(dtype=np.float64)
    sf_ll = binary_log_loss(y_hw, p_sf)
    sf_br = brier_score(y_hw, p_sf)
    sf_ece = expected_calibration_error(y_hw, p_sf, n_bins=10)
    sf_acc = float(np.mean((p_sf >= 0.5) == (y_hw > 0.5)))

    sfc_mat = sub[[f"{prefix}_sfc_{j}" for j in range(12)]].to_numpy(dtype=np.float64)
    sfc_ll = multiclass_log_loss(y_sfc, sfc_mat)
    sfc_rps = sfc_ranked_probability_score(y_sfc, sfc_mat)

    # 让分与大小分（相对收盘线非走水样本）
    sp_mask = sub["dk_close_spread_home"].notna() & ((sub["margin"] + sub["dk_close_spread_home"]).abs() > 1e-6)
    if sp_mask.sum() >= 30:
        y_sp = ((sub.loc[sp_mask, "margin"] + sub.loc[sp_mask, "dk_close_spread_home"]) > 0).astype(float).to_numpy()
        p_sp = sub.loc[sp_mask, f"{prefix}_p_sp_close_h"].to_numpy(dtype=np.float64)
        sp_ll = binary_log_loss(y_sp, p_sp)
        sp_br = brier_score(y_sp, p_sp)
    else:
        sp_ll, sp_br = float("nan"), float("nan")

    tot_mask = sub["dk_close_total"].notna() & ((sub["total_pts"] - sub["dk_close_total"]).abs() > 1e-6)
    if tot_mask.sum() >= 30:
        y_to = ((sub.loc[tot_mask, "total_pts"] - sub.loc[tot_mask, "dk_close_total"]) > 0).astype(float).to_numpy()
        p_to = sub.loc[tot_mask, f"{prefix}_p_tot_close_o"].to_numpy(dtype=np.float64)
        tot_ll = binary_log_loss(y_to, p_to)
        tot_br = brier_score(y_to, p_to)
    else:
        tot_ll, tot_br = float("nan"), float("nan")

    return {
        "n": int(len(sub)),
        "margin_mae": round(mae_m, 3),
        "margin_rmse": round(rmse_m, 3),
        "total_mae": round(mae_t, 3),
        "total_rmse": round(rmse_t, 3),
        "sf_acc": round(sf_acc, 4),
        "sf_logloss": round(sf_ll, 5),
        "sf_brier": round(sf_br, 5),
        "sf_ece": round(sf_ece, 5),
        "rfsf_logloss": round(sp_ll, 5) if math.isfinite(sp_ll) else None,
        "dxf_logloss": round(tot_ll, 5) if math.isfinite(tot_ll) else None,
        "sfc_logloss": round(sfc_ll, 5),
        "sfc_rps": round(sfc_rps, 5),
    }


def _summarize_bets(pnls: List[float], odds: List[float], hits: List[int], clvs: List[float]) -> dict:
    n = len(pnls)
    if n == 0:
        return {
            "n": 0, "win_rate": 0.0, "avg_odds": 0.0, "net_units": 0.0,
            "roi_pct": 0.0, "roi_ci95": [0.0, 0.0], "avg_clv_pct": 0.0, "max_dd": 0.0,
        }
    arr = np.asarray(pnls, dtype=np.float64)
    cum = np.cumsum(arr)
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    max_dd = float(np.max(peak - cum)) if len(cum) > 0 else 0.0
    roi_m, roi_lo, roi_hi = bootstrap_mean_ci(arr * 100.0, n_boot=2000, seed=42)
    return {
        "n": n,
        "win_rate": round(float(np.mean(hits)) * 100.0, 2),
        "avg_odds": round(float(np.mean(odds)), 3),
        "net_units": round(float(arr.sum()), 2),
        "roi_pct": round(roi_m, 2),
        "roi_ci95": [round(roi_lo, 2), round(roi_hi, 2)],
        "avg_clv_pct": round(float(np.nanmean(clvs)) * 100.0, 2) if clvs and np.any(np.isfinite(clvs)) else 0.0,
        "max_dd": round(max_dd, 2),
    }


def _simulate_ge170_strategies(oos_odds: pd.DataFrame, min_odds: float = 1.70) -> Dict[str, dict]:
    """严格样本外回测多组 >=1.70x 推荐策略（真实 DK 开盘 + 竞彩 1.70 水位滞后错价 + 二串一）。"""
    results: Dict[str, dict] = {}

    # 预先计算每场收盘去水公允概率，用于精准计算 CLV
    close_fair_sp_h = np.full(len(oos_odds), np.nan)
    close_fair_tot_o = np.full(len(oos_odds), np.nan)
    close_fair_ml_h = np.full(len(oos_odds), np.nan)
    for i, r in enumerate(oos_odds.itertuples(index=False)):
        if pd.notna(r.dk_close_spread_home_dec) and pd.notna(r.dk_close_spread_away_dec):
            try:
                close_fair_sp_h[i] = devig_two_way(float(r.dk_close_spread_home_dec), float(r.dk_close_spread_away_dec)).prob_a
            except ValueError:
                pass
        if pd.notna(r.dk_close_over_dec) and pd.notna(r.dk_close_under_dec):
            try:
                close_fair_tot_o[i] = devig_two_way(float(r.dk_close_over_dec), float(r.dk_close_under_dec)).prob_a
            except ValueError:
                pass
        if pd.notna(r.dk_close_home_ml_dec) and pd.notna(r.dk_close_away_ml_dec):
            try:
                close_fair_ml_h[i] = devig_two_way(float(r.dk_close_home_ml_dec), float(r.dk_close_away_ml_dec)).prob_a
            except ValueError:
                pass

    # -------- 策略组 1：真实 DraftKings 开盘全玩法单关 (>=1.70x, Model C) --------
    for ev_th in (0.01, 0.02, 0.03):
        pnls, odds_l, hits, clvs = [], [], [], []
        for idx, r in enumerate(oos_odds.itertuples(index=False)):
            cands = []
            # SF 开盘 1.70 <= odds <= 3.20（剔除极端高赔超级冷门长尾失真）
            if pd.notna(r.dk_open_home_ml_dec) and min_odds <= float(r.dk_open_home_ml_dec) <= 3.20 and pd.notna(r.c_p_sf_h):
                p = float(r.c_p_sf_h)
                o = float(r.dk_open_home_ml_dec)
                ev = p * o - 1.0
                if ev >= ev_th and p >= 0.35:
                    clv = (o * close_fair_ml_h[idx] - 1.0) if math.isfinite(close_fair_ml_h[idx]) else np.nan
                    cands.append((ev, o, int(r.margin > 0), False, clv))
            if pd.notna(r.dk_open_away_ml_dec) and min_odds <= float(r.dk_open_away_ml_dec) <= 3.20 and pd.notna(r.c_p_sf_h):
                p = 1.0 - float(r.c_p_sf_h)
                o = float(r.dk_open_away_ml_dec)
                ev = p * o - 1.0
                if ev >= ev_th and p >= 0.35:
                    clv = (o * (1.0 - close_fair_ml_h[idx]) - 1.0) if math.isfinite(close_fair_ml_h[idx]) else np.nan
                    cands.append((ev, o, int(r.margin < 0), False, clv))

            # RFSF 开盘 >= 1.70
            if pd.notna(r.dk_open_spread_home) and pd.notna(r.dk_open_spread_home_dec) and pd.notna(r.dk_open_spread_away_dec):
                sp = float(r.dk_open_spread_home)
                for side, o_raw in [("home", float(r.dk_open_spread_home_dec)), ("away", float(r.dk_open_spread_away_dec))]:
                    if o_raw < min_odds:
                        continue
                    le = evaluate_spread_bet(float(r.mu_margin_c), float(r.sigma_margin_c), sp, side, o_raw, float(r.df_margin_c))
                    if le.ev >= ev_th:
                        diff = float(r.margin) + sp
                        push = abs(diff) < 1e-6
                        hit = int(diff > 0) if side == "home" else int(diff < 0)
                        # CLV: 开盘买在 sp 上，相对于收盘公允让分的真实隐含胜率
                        if pd.notna(r.dk_close_spread_home):
                            cf_sp = odds_to_fair_spread_home(
                                float(r.dk_close_spread_home),
                                float(r.dk_close_spread_home_dec) if pd.notna(r.dk_close_spread_home_dec) else None,
                                float(r.dk_close_spread_away_dec) if pd.notna(r.dk_close_spread_away_dec) else None,
                            )
                            # 收盘隐含 mu_M = -cf_sp
                            p_close_at_open_line = evaluate_spread_bet(-cf_sp, float(r.sigma_margin_c), sp, side, o_raw, float(r.df_margin_c)).eff_win_prob
                            clv = o_raw * p_close_at_open_line - 1.0
                        else:
                            clv = np.nan
                        cands.append((le.ev, o_raw, hit, push, clv))

            # DXF 开盘 >= 1.70（内置 V2.1 买小硬否决：避开 1-3 浅盘 / 13+ 深盘 / 漏勺）
            if pd.notna(r.dk_open_total) and pd.notna(r.dk_open_over_dec) and pd.notna(r.dk_open_under_dec):
                tl = float(r.dk_open_total)
                abs_sp = abs(float(r.dk_open_spread_home)) if pd.notna(r.dk_open_spread_home) else 6.0
                sieve = (float(r.h_l5_opp_ppg) >= float(r.lg_team_ppg_pit) + 7.5) or (float(r.a_l5_opp_ppg) >= float(r.lg_team_ppg_pit) + 7.5)
                for side, o_raw in [("over", float(r.dk_open_over_dec)), ("under", float(r.dk_open_under_dec))]:
                    if o_raw < min_odds:
                        continue
                    if side == "under" and (abs_sp <= 3.0 or abs_sp >= 13.0 or sieve):
                        continue
                    le = evaluate_total_bet(float(r.mu_total_c), float(r.sigma_total_c), tl, side, o_raw, float(r.df_total_c))
                    if le.ev >= ev_th:
                        diff = float(r.total_pts) - tl
                        push = abs(diff) < 1e-6
                        hit = int(diff > 0) if side == "over" else int(diff < 0)
                        if pd.notna(r.dk_close_total):
                            cf_tot = odds_to_fair_total(
                                float(r.dk_close_total),
                                float(r.dk_close_over_dec) if pd.notna(r.dk_close_over_dec) else None,
                                float(r.dk_close_under_dec) if pd.notna(r.dk_close_under_dec) else None,
                            )
                            p_close_at_open_line = evaluate_total_bet(cf_tot, float(r.sigma_total_c), tl, side, o_raw, float(r.df_total_c)).eff_win_prob
                            clv = o_raw * p_close_at_open_line - 1.0
                        else:
                            clv = np.nan
                        cands.append((le.ev, o_raw, hit, push, clv))

            if cands:
                # 每场只选最优 1 个 >=1.70x 腿
                cands.sort(key=lambda x: x[0], reverse=True)
                _, o_best, hit, push, clv = cands[0]
                if not push:
                    pnls.append((o_best - 1.0) if hit else -1.0)
                    odds_l.append(o_best)
                    hits.append(hit)
                    clvs.append(clv)

        results[f"DK_Open_Single_GE170_EV{int(ev_th*100)}"] = _summarize_bets(pnls, odds_l, hits, clvs)

    # -------- 策略组 2：竞彩 1.70 水位（85% 返奖）零线差平盘 vs 滞后错价（1.5+ / 2.0+ 分）压力测试 --------
    # Scenario A: 竞彩平盘（零滞后，直接挂收盘线 @ 1.70）
    flat_pnls, flat_odds, flat_hits, flat_clvs = [], [], [], []
    # Scenario B: 竞彩滞后错价单关（竞彩挂开盘线 @ 1.70，外围顺势向我方移盘 >= lag_pts 且 Model B 盲测同向 + V2.1 红队零禁区）
    lag_buckets: Dict[str, Tuple[List[float], List[float], List[int], List[float]]] = {
        "JCLQ_170_LagGE15_Single": ([], [], [], []),
        "JCLQ_170_LagGE20_Single": ([], [], [], []),
        "JCLQ_170_LagGE25_Single": ([], [], [], []),
    }
    # 按比赛日收集当日最优滞后腿，用于测试竞彩核心二串一 (2.89x >= 1.70x)
    daily_lag_legs: Dict[str, List[Tuple[float, float, int, float]]] = {}
    daily_all_legs_dk: Dict[str, List[Tuple[float, float, int, float]]] = {}

    for r in oos_odds.itertuples(index=False):
        day = str(r.date_et)
        abs_sp = abs(float(r.dk_close_spread_home)) if pd.notna(r.dk_close_spread_home) else 6.0
        sieve = (float(r.h_l5_opp_ppg) >= float(r.lg_team_ppg_pit) + 7.5) or (float(r.a_l5_opp_ppg) >= float(r.lg_team_ppg_pit) + 7.5)

        # (A) 零线差平盘测试：Model B 盲测偏离收盘线 >= 2.5 分直接盲买 1.70
        if pd.notna(r.dk_close_total) and abs(float(r.total_pts) - float(r.dk_close_total)) > 1e-6:
            tl_c = float(r.dk_close_total)
            diff_b = float(r.mu_total_b) - tl_c
            if abs(diff_b) >= 2.5:
                side = "over" if diff_b > 0 else "under"
                if not (side == "under" and (abs_sp <= 3.0 or abs_sp >= 13.0 or sieve)):
                    hit = int(float(r.total_pts) > tl_c) if side == "over" else int(float(r.total_pts) < tl_c)
                    flat_pnls.append(0.70 if hit else -1.0)
                    flat_odds.append(1.70)
                    flat_hits.append(hit)
                    flat_clvs.append(-0.15)  # 平盘买 1.70 相对 50% 收盘隐含 CLV = 1.70*0.5 - 1 = -15%

        # (B) 竞彩滞后错价测试（大小分 + 让分双线）：竞彩停留在开盘线 @ 1.70，外围顺势移动形成真实滞后线差
        # 大小分滞后
        if pd.notna(r.dk_open_total) and pd.notna(r.dk_close_total) and abs(float(r.total_pts) - float(r.dk_open_total)) > 1e-6:
            tl_open = float(r.dk_open_total)
            cf_tot = odds_to_fair_total(
                float(r.dk_close_total),
                float(r.dk_close_over_dec) if pd.notna(r.dk_close_over_dec) else None,
                float(r.dk_close_under_dec) if pd.notna(r.dk_close_under_dec) else None,
            )
            lag_t = cf_tot - tl_open  # 正=外围升盘利好大；负=外围降盘利好小
            blind_t = float(r.mu_total_b) - tl_open
            for side, fav_lag, fav_blind in [("over", lag_t, blind_t), ("under", -lag_t, -blind_t)]:
                if side == "under" and (abs_sp <= 3.0 or abs_sp >= 13.0 or sieve):
                    continue
                if fav_lag >= 1.5 and fav_blind >= 0.0:
                    hit = int(float(r.total_pts) > tl_open) if side == "over" else int(float(r.total_pts) < tl_open)
                    p_clv = evaluate_total_bet(cf_tot, float(r.sigma_total_c), tl_open, side, 1.70, float(r.df_total_c)).eff_win_prob
                    clv = 1.70 * p_clv - 1.0
                    for key, th in [("JCLQ_170_LagGE15_Single", 1.5), ("JCLQ_170_LagGE20_Single", 2.0), ("JCLQ_170_LagGE25_Single", 2.5)]:
                        if fav_lag >= th:
                            p_l, o_l, h_l, c_l = lag_buckets[key]
                            p_l.append(0.70 if hit else -1.0)
                            o_l.append(1.70)
                            h_l.append(hit)
                            c_l.append(clv)
                    daily_lag_legs.setdefault(day, []).append((fav_lag, 1.70, hit, clv))

        # 让分滞后
        if pd.notna(r.dk_open_spread_home) and pd.notna(r.dk_close_spread_home) and abs(float(r.margin) + float(r.dk_open_spread_home)) > 1e-6:
            sp_open = float(r.dk_open_spread_home)
            cf_sp = odds_to_fair_spread_home(
                float(r.dk_close_spread_home),
                float(r.dk_close_spread_home_dec) if pd.notna(r.dk_close_spread_home_dec) else None,
                float(r.dk_close_spread_away_dec) if pd.notna(r.dk_close_spread_away_dec) else None,
            )
            # 买主让分有利滞后 = sp_open - cf_sp（例：竞彩 -3.5 vs 外围 -5.5 => +2.0）
            lag_h = sp_open - cf_sp
            blind_h = float(r.mu_margin_b) + sp_open
            for side, fav_lag, fav_blind in [("home", lag_h, blind_h), ("away", -lag_h, -blind_h)]:
                if fav_lag >= 1.5 and fav_blind >= 0.0:
                    diff = float(r.margin) + sp_open
                    hit = int(diff > 0) if side == "home" else int(diff < 0)
                    p_clv = evaluate_spread_bet(-cf_sp, float(r.sigma_margin_c), sp_open, side, 1.70, float(r.df_margin_c)).eff_win_prob
                    clv = 1.70 * p_clv - 1.0
                    for key, th in [("JCLQ_170_LagGE15_Single", 1.5), ("JCLQ_170_LagGE20_Single", 2.0), ("JCLQ_170_LagGE25_Single", 2.5)]:
                        if fav_lag >= th:
                            p_l, o_l, h_l, c_l = lag_buckets[key]
                            p_l.append(0.70 if hit else -1.0)
                            o_l.append(1.70)
                            h_l.append(hit)
                            c_l.append(clv)
                    daily_lag_legs.setdefault(day, []).append((fav_lag, 1.70, hit, clv))

        # 收集每日最优 DK 开盘全玩法腿（含 1.30+ 稳胆，供每日精选二串一 >= 1.70x 检验）
        best_dk_leg = None
        if pd.notna(r.dk_open_home_ml_dec) and pd.notna(r.dk_open_away_ml_dec) and pd.notna(r.c_p_sf_h):
            for p_s, o_s, hit_s in [
                (float(r.c_p_sf_h), float(r.dk_open_home_ml_dec), int(r.margin > 0)),
                (1.0 - float(r.c_p_sf_h), float(r.dk_open_away_ml_dec), int(r.margin < 0)),
            ]:
                if 1.25 <= o_s <= 2.40 and p_s >= 0.45:
                    ev_s = p_s * o_s - 1.0
                    if ev_s >= 0.015 and (best_dk_leg is None or ev_s > best_dk_leg[0]):
                        best_dk_leg = (ev_s, o_s, hit_s, ev_s)
        if pd.notna(r.dk_open_spread_home) and pd.notna(r.dk_open_spread_home_dec) and pd.notna(r.dk_open_spread_away_dec):
            sp_o = float(r.dk_open_spread_home)
            if abs(float(r.margin) + sp_o) > 1e-6:
                for side, o_s in [("home", float(r.dk_open_spread_home_dec)), ("away", float(r.dk_open_spread_away_dec))]:
                    le = evaluate_spread_bet(float(r.mu_margin_c), float(r.sigma_margin_c), sp_o, side, o_s, float(r.df_margin_c))
                    hit_s = int(float(r.margin) + sp_o > 0) if side == "home" else int(float(r.margin) + sp_o < 0)
                    if le.ev >= 0.015 and (best_dk_leg is None or le.ev > best_dk_leg[0]):
                        best_dk_leg = (le.ev, o_s, hit_s, le.ev)
        if best_dk_leg is not None:
            daily_all_legs_dk.setdefault(day, []).append(best_dk_leg)

    results["JCLQ_170_FlatZeroLag_StressTest"] = _summarize_bets(flat_pnls, flat_odds, flat_hits, flat_clvs)
    for k, (p_l, o_l, h_l, c_l) in lag_buckets.items():
        results[k] = _summarize_bets(p_l, o_l, h_l, c_l)

    # 每日精选滞后二串一 (1.70 × 1.70 = 2.89x >= 1.70x)
    p2_pnls, p2_odds, p2_hits, p2_clvs = [], [], [], []
    for day, legs in sorted(daily_lag_legs.items()):
        # 同日选最强 2 场不同滞后腿（>= 2.0 分优先，至少 >= 1.5 分）
        legs_sorted = sorted(legs, key=lambda x: x[0], reverse=True)
        if len(legs_sorted) >= 2 and legs_sorted[0][0] >= 2.0 and legs_sorted[1][0] >= 1.5:
            comb = legs_sorted[0][1] * legs_sorted[1][1]
            assert comb >= min_odds
            hit = int(legs_sorted[0][2] == 1 and legs_sorted[1][2] == 1)
            p2_pnls.append((comb - 1.0) if hit else -1.0)
            p2_odds.append(comb)
            p2_hits.append(hit)
            p2_clvs.append(0.5 * (legs_sorted[0][3] + legs_sorted[1][3]))
    results["JCLQ_Parlay2x1_289x_LagResonance"] = _summarize_bets(p2_pnls, p2_odds, p2_hits, p2_clvs)

    # 每日精选混合玩法二串一 (DK Open SF/RFSF, Combined >= 1.70x)
    dkp_pnls, dkp_odds, dkp_hits, dkp_clvs = [], [], [], []
    for day, legs in sorted(daily_all_legs_dk.items()):
        legs_sorted = sorted(legs, key=lambda x: x[0], reverse=True)
        if len(legs_sorted) >= 2:
            best_pair = None
            for i in range(min(len(legs_sorted), 5)):
                for j in range(i + 1, min(len(legs_sorted), 5)):
                    comb = legs_sorted[i][1] * legs_sorted[j][1]
                    if comb >= min_odds:
                        score = legs_sorted[i][0] + legs_sorted[j][0]
                        if best_pair is None or score > best_pair[0]:
                            best_pair = (score, comb, int(legs_sorted[i][2] == 1 and legs_sorted[j][2] == 1), 0.5 * (legs_sorted[i][3] + legs_sorted[j][3]))
            if best_pair is not None:
                _, comb, hit, clv = best_pair
                assert comb >= min_odds
                dkp_pnls.append((comb - 1.0) if hit else -1.0)
                dkp_odds.append(comb)
                dkp_hits.append(hit)
                dkp_clvs.append(clv)
    results["DK_Open_Parlay2x1_GE170_MixedMarkets"] = _summarize_bets(dkp_pnls, dkp_odds, dkp_hits, dkp_clvs)

    return results


def _slice_and_veto_ablation(oos_all: pd.DataFrame, oos_odds: pd.DataFrame) -> dict:
    """分片误差归因 + V2.1 前置红队否决消融实验。"""
    slices = []
    # 1. 按让分盘口结构分片（浅盘 / 中盘 / 深盘）
    sub_sp = oos_odds.dropna(subset=["dk_close_spread_home", "dk_close_total"]).copy()
    sub_sp["abs_sp"] = sub_sp["dk_close_spread_home"].abs()
    for label, mask in [
        ("极浅盘(|让分|<=3.0)", sub_sp["abs_sp"] <= 3.0),
        ("常规中盘(3.5~9.5)", (sub_sp["abs_sp"] > 3.0) & (sub_sp["abs_sp"] < 10.0)),
        ("中深盘(10.0~12.5)", (sub_sp["abs_sp"] >= 10.0) & (sub_sp["abs_sp"] < 13.0)),
        ("大深盘(|让分|>=13.0)", sub_sp["abs_sp"] >= 13.0),
        ("含背靠背(B2B)", (sub_sp["home_b2b"] > 0.5) | (sub_sp["away_b2b"] > 0.5)),
        ("双休整(非B2B)", (sub_sp["home_b2b"] < 0.5) & (sub_sp["away_b2b"] < 0.5)),
    ]:
        g = sub_sp[mask]
        if len(g) < 15:
            continue
        over_rate = float((g["total_pts"] > g["dk_close_total"]).mean())
        ot_rate = float((g["n_ot"] > 0).mean())
        slices.append(
            {
                "slice": label,
                "n": int(len(g)),
                "ot_rate_pct": round(ot_rate * 100.0, 1),
                "over_hit_pct": round(over_rate * 100.0, 1),
                "model_b_margin_mae": round(float(np.mean(np.abs(g["margin"] - g["mu_margin_b"]))), 2),
                "model_c_margin_mae": round(float(np.mean(np.abs(g["margin"] - g["mu_margin_c"]))), 2),
                "model_b_total_mae": round(float(np.mean(np.abs(g["total_pts"] - g["mu_total_b"]))), 2),
                "model_c_total_mae": round(float(np.mean(np.abs(g["total_pts"] - g["mu_total_c"]))), 2),
            }
        )

    # 2. V2.1 买小分前置红队禁区消融测试（对比触发禁区 vs 清洁场次的实际小分命中率）
    under_cands = sub_sp[sub_sp["mu_total_b"] < sub_sp["dk_close_total"] - 0.5].copy()
    under_cands["under_hit"] = (under_cands["total_pts"] < under_cands["dk_close_total"]).astype(int)
    under_cands["is_vetoed"] = (
        (under_cands["abs_sp"] <= 3.0)
        | (under_cands["abs_sp"] >= 13.0)
        | (under_cands["h_l5_opp_ppg"] >= under_cands["lg_team_ppg_pit"] + 7.5)
        | (under_cands["a_l5_opp_ppg"] >= under_cands["lg_team_ppg_pit"] + 7.5)
    )
    veto_ablation = {
        "under_vetoed_n": int(under_cands["is_vetoed"].sum()),
        "under_vetoed_hit_pct": round(float(under_cands.loc[under_cands["is_vetoed"], "under_hit"].mean()) * 100.0, 2)
        if under_cands["is_vetoed"].sum() > 0 else None,
        "under_clean_n": int((~under_cands["is_vetoed"]).sum()),
        "under_clean_hit_pct": round(float(under_cands.loc[~under_cands["is_vetoed"], "under_hit"].mean()) * 100.0, 2)
        if (~under_cands["is_vetoed"]).sum() > 0 else None,
    }
    return {"slices": slices, "veto_ablation": veto_ablation}


def run_walk_forward_backtest(
    retrain_days: int = 21,
    cal_retrain_days: int = 28,
    min_odds: float = 1.70,
) -> dict:
    if not MASTER_CSV.exists():
        raise FileNotFoundError(f"缺少干净主表: {MASTER_CSV}")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[backtest] 读取主表并构建严格点时防泄露特征...")
    raw_df = pd.read_csv(MASTER_CSV, dtype={"event_id": str})
    feat_df = build_point_in_time_features(raw_df)
    feat_df["tipoff_utc"] = pd.to_datetime(feat_df["tipoff_utc"], utc=True)
    feat_df = feat_df.sort_values(["tipoff_utc", "event_id"]).reset_index(drop=True)

    # Step 1: 严格时间滚动评估 Layer 1 (Model A) 与 Layer 2 (Model B)
    # 使用 2023-24 整季作初始训练集，从 2024-10-22 (2024-25 赛季揭幕) 开始严格样本外滚动前推！
    oos_start = pd.Timestamp("2024-10-22T00:00:00Z")
    max_ts = feat_df["tipoff_utc"].max()

    pred_chunks: List[pd.DataFrame] = []
    last_suite: Optional[BasketballFundamentalSuite] = None
    cur = oos_start
    block_idx = 0
    while cur <= max_ts:
        nxt = cur + pd.Timedelta(days=retrain_days)
        train_slice = feat_df[feat_df["tipoff_utc"] < cur]
        test_slice = feat_df[(feat_df["tipoff_utc"] >= cur) & (feat_df["tipoff_utc"] < nxt)]
        if len(test_slice) > 0 and len(train_slice) >= 600:
            block_idx += 1
            suite = BasketballFundamentalSuite.fit(train_slice, seed=42 + block_idx)
            last_suite = suite
            preds = suite.predict(test_slice)
            # 简单基线（训练集主场均净胜 + 滚动联盟均总分）
            preds["mu_margin_naive"] = float(train_slice["margin"].mean())
            preds["sigma_margin_naive"] = float(train_slice["margin"].std())
            preds["df_margin_naive"] = 30.0
            preds["mu_total_naive"] = test_slice["lg_avg_total_pit"].to_numpy(dtype=np.float64)
            preds["sigma_total_naive"] = float(train_slice["total_pts"].std())
            preds["df_total_naive"] = 30.0
            pred_chunks.append(pd.concat([test_slice, preds], axis=1))
        cur = nxt

    oos_all = pd.concat(pred_chunks, axis=0).sort_values(["tipoff_utc", "event_id"]).reset_index(drop=True)
    print(f"[backtest] Layer 1 & 2 严格样本外完成：{len(oos_all)} 场（共 {block_idx} 个滚动窗口）")

    # Step 2: 嵌套样本外滚动拟合 Layer 3 (Model C 市场锚定校准器)
    # 严格仅在包含 DraftKings 开盘盘口的样本上滚动前推，前 150 场作初始嵌套校准暖机
    odds_mask = (
        oos_all["mkt_open_fair_spread_home"].notna()
        & oos_all["mkt_open_fair_total"].notna()
        & oos_all["dk_close_spread_home"].notna()
        & oos_all["dk_close_total"].notna()
    )
    odds_rows = oos_all[odds_mask].copy().reset_index(drop=True)
    print(f"[backtest] 含完整 DraftKings 开+收盘盘口的严格样本外场次：{len(odds_rows)} 场")

    # 初始化 Model C 列
    for col in ("mu_margin_c", "sigma_margin_c", "df_margin_c", "mu_total_c", "sigma_total_c", "df_total_c"):
        oos_all[col] = np.nan

    cal_evolution = []
    if len(odds_rows) >= 220:
        cal_start_ts = odds_rows.iloc[150]["tipoff_utc"]
        c_cur = cal_start_ts
        while c_cur <= odds_rows["tipoff_utc"].max():
            c_nxt = c_cur + pd.Timedelta(days=cal_retrain_days)
            cal_train = oos_all[odds_mask & (oos_all["tipoff_utc"] < c_cur)]
            cal_test_mask = odds_mask & (oos_all["tipoff_utc"] >= c_cur) & (oos_all["tipoff_utc"] < c_nxt)
            if cal_test_mask.sum() > 0:
                cal = MarketAnchoredCalibrator.fit(cal_train, min_samples=80)
                sub = oos_all.loc[cal_test_mask]
                out_c = cal.predict(
                    sub["mu_margin_b"].to_numpy(),
                    sub["sigma_margin_b"].to_numpy(),
                    sub["mkt_open_fair_spread_home"].to_numpy(),
                    sub["mu_total_b"].to_numpy(),
                    sub["sigma_total_b"].to_numpy(),
                    sub["mkt_open_fair_total"].to_numpy(),
                )
                for k, arr in out_c.items():
                    oos_all.loc[cal_test_mask, k] = arr
                cal_evolution.append(
                    {
                        "window_start": str(c_cur.date()),
                        "train_n": int(len(cal_train)),
                        "w_model_margin": round(cal.w_model_margin, 4),
                        "bias_margin": round(cal.bias_margin, 3),
                        "w_model_total": round(cal.w_model_total, 4),
                        "bias_total": round(cal.bias_total, 3),
                    }
                )
            c_cur = c_nxt

    # 补充市场开盘/收盘基准分布列（便于同批对比 Log-Loss / RPS）
    oos_all["mu_margin_dk_open"] = -oos_all["mkt_open_fair_spread_home"]
    oos_all["mu_total_dk_open"] = oos_all["mkt_open_fair_total"]
    oos_all["mu_margin_dk_close"] = [
        -odds_to_fair_spread_home(r.dk_close_spread_home, r.dk_close_spread_home_dec, r.dk_close_spread_away_dec)
        if pd.notna(r.dk_close_spread_home) else np.nan
        for r in oos_all.itertuples(index=False)
    ]
    oos_all["mu_total_dk_close"] = [
        odds_to_fair_total(r.dk_close_total, r.dk_close_over_dec, r.dk_close_under_dec)
        if pd.notna(r.dk_close_total) else np.nan
        for r in oos_all.itertuples(index=False)
    ]

    # 计算所有模型概率
    prob_blocks = [
        _compute_prob_block(oos_all, "mu_margin_naive", "sigma_margin_naive", "df_margin_naive", "mu_total_naive", "sigma_total_naive", "df_total_naive", "naive"),
        _compute_prob_block(oos_all, "mu_margin_a", "sigma_margin_a", "df_margin_a", "mu_total_a", "sigma_total_a", "df_total_a", "a"),
        _compute_prob_block(oos_all, "mu_margin_b", "sigma_margin_b", "df_margin_b", "mu_total_b", "sigma_total_b", "df_total_b", "b"),
        _compute_prob_block(oos_all, "mu_margin_c", "sigma_margin_c", "df_margin_c", "mu_total_c", "sigma_total_c", "df_total_c", "c"),
        _compute_prob_block(oos_all, "mu_margin_dk_open", "sigma_margin_c", "df_margin_c", "mu_total_dk_open", "sigma_total_c", "df_total_c", "dko"),
        _compute_prob_block(oos_all, "mu_margin_dk_close", "sigma_margin_c", "df_margin_c", "mu_total_dk_close", "sigma_total_c", "df_total_c", "dkc"),
    ]
    oos_full = pd.concat([oos_all] + prob_blocks, axis=1)

    # 汇总准确度指标（1. 全量样本外 2425-2627；2. 嵌套含盘口同批样本外）
    metrics_all = {
        "Naive_Baseline": _eval_model_metrics(oos_full, "naive", "mu_margin_naive", "mu_total_naive"),
        "Model_A_Physics_Ridge": _eval_model_metrics(oos_full, "a", "mu_margin_a", "mu_total_a"),
        "Model_B_Fundamental_Hybrid": _eval_model_metrics(oos_full, "b", "mu_margin_b", "mu_total_b"),
    }

    oos_nested = oos_full[oos_full["mu_margin_c"].notna() & oos_full["mu_total_c"].notna()].copy().reset_index(drop=True)
    metrics_nested = {
        "Naive_Baseline": _eval_model_metrics(oos_nested, "naive", "mu_margin_naive", "mu_total_naive"),
        "Model_A_Physics_Ridge": _eval_model_metrics(oos_nested, "a", "mu_margin_a", "mu_total_a"),
        "Model_B_Fundamental_Hybrid": _eval_model_metrics(oos_nested, "b", "mu_margin_b", "mu_total_b"),
        "Model_C_Market_Anchored": _eval_model_metrics(oos_nested, "c", "mu_margin_c", "mu_total_c"),
        "Market_DK_Open": _eval_model_metrics(oos_nested, "dko", "mu_margin_dk_open", "mu_total_dk_open"),
        "Market_DK_Close": _eval_model_metrics(oos_nested, "dkc", "mu_margin_dk_close", "mu_total_dk_close"),
    }

    # Bootstrap 95% CI：检验 Model C vs DK Open 在 SF Log-Loss 与 Margin MAE 上的差值
    ll_diff_c_vs_dko = []
    for r in oos_nested.itertuples(index=False):
        y = float(r.home_win)
        pc = float(np.clip(r.c_p_sf_h, 1e-6, 1 - 1e-6))
        po = float(np.clip(r.dko_p_sf_h, 1e-6, 1 - 1e-6))
        ll_c = -(y * math.log(pc) + (1 - y) * math.log(1 - pc))
        ll_o = -(y * math.log(po) + (1 - y) * math.log(1 - po))
        ll_diff_c_vs_dko.append(ll_c - ll_o)
    ll_delta_m, ll_delta_lo, ll_delta_hi = bootstrap_mean_ci(ll_diff_c_vs_dko, n_boot=2000)

    # >=1.70x 策略回测与分片归因
    strat_results = _simulate_ge170_strategies(oos_nested, min_odds=min_odds)
    diag = _slice_and_veto_ablation(oos_full, oos_nested)

    # 保存明细表与 JSON 摘要
    keep_cols = [
        "event_id", "season_end_year", "date_et", "tipoff_utc", "home_team", "away_team",
        "home_pts", "away_pts", "margin", "total_pts", "n_ot",
        "dk_open_spread_home", "dk_close_spread_home", "dk_open_total", "dk_close_total",
        "mu_margin_a", "mu_total_a", "mu_margin_b", "sigma_margin_b", "mu_total_b", "sigma_total_b",
        "mu_margin_c", "sigma_margin_c", "mu_total_c", "sigma_total_c",
        "b_p_sf_h", "c_p_sf_h", "dko_p_sf_h", "dkc_p_sf_h",
    ]
    oos_full[keep_cols].to_csv(OOS_CSV, index=False, encoding="utf-8")

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "oos_all_n": int(len(oos_full)),
        "oos_nested_n": int(len(oos_nested)),
        "min_odds_constraint": min_odds,
        "metrics_all_oos": metrics_all,
        "metrics_nested_oos": metrics_nested,
        "bootstrap_c_minus_dkopen_sf_logloss": {
            "mean": round(ll_delta_m, 5),
            "ci95": [round(ll_delta_lo, 5), round(ll_delta_hi, 5)],
        },
        "calibrator_evolution": cal_evolution,
        "strategies_ge170": strat_results,
        "diagnostics": diag,
        "feature_importance": last_suite.feature_importance if last_suite else {},
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # 渲染详细中文回测报告
    md = [
        "# 竞彩篮球（JCLQ）量化预测模型 · 严格滚动时间前推回测报告",
        "",
        f"- 生成时间（UTC）：`{summary['generated_utc']}`",
        f"- 严格样本外总样本：**`{len(oos_full)}` 场**（2024-25 至 2026-27，每 `{retrain_days}` 天扩展窗口重训）",
        f"- 含 DraftKings 开+收盘完整盘口嵌套样本外：**`{len(oos_nested)}` 场**（Layer 3 市场锚定每 `{cal_retrain_days}` 天嵌套重训，严禁收盘线入特征）",
        f"- 核心硬约束：所有推荐策略强制要求 **`effective_odds >= {min_odds:.2f}x`**",
        "",
        "## 一、预测准确度与概率校准对决（严格同批样本外）",
        "",
        "### 1) 全量纯基本面样本外（2024-25 ~ 2026-27，零市场赔率输入）",
        "",
        "| 模型 | 样本量 | 净胜分 MAE ↓ | 净胜分 RMSE ↓ | 总分 MAE ↓ | 总分 RMSE ↓ | 胜负准确率 ↑ | 胜负 Log-Loss ↓ | 胜负 ECE ↓ | 12档胜分差 RPS ↓ |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in metrics_all.items():
        md.append(
            f"| {name} | {m['n']} | {m['margin_mae']:.2f} | {m['margin_rmse']:.2f} | {m['total_mae']:.2f} | {m['total_rmse']:.2f} "
            f"| {m['sf_acc']*100:.2f}% | {m['sf_logloss']:.5f} | {m['sf_ece']:.4f} | {m['sfc_rps']:.5f} |"
        )

    md.extend([
        "",
        "### 2) 嵌套含盘口同批样本外（含 Layer 3 市场锚定 Model C vs DraftKings 开/收盘基准）",
        "",
        "| 模型 | 样本量 | 净胜分 MAE ↓ | 总分 MAE ↓ | 胜负 Log-Loss ↓ | 胜负 Brier ↓ | 胜负 ECE ↓ | 让分 Log-Loss ↓ | 大小分 Log-Loss ↓ | 12档胜分差 RPS ↓ |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name, m in metrics_nested.items():
        rfsf_s = f"{m['rfsf_logloss']:.5f}" if m["rfsf_logloss"] is not None else "-"
        dxf_s = f"{m['dxf_logloss']:.5f}" if m["dxf_logloss"] is not None else "-"
        md.append(
            f"| {name} | {m['n']} | {m['margin_mae']:.2f} | {m['total_mae']:.2f} | {m['sf_logloss']:.5f} | {m['sf_brier']:.5f} "
            f"| {m['sf_ece']:.4f} | {rfsf_s} | {dxf_s} | {m['sfc_rps']:.5f} |"
        )

    md.extend([
        "",
        f"> **Bootstrap 95% 置信区间检验（Model C − DK Open 胜负 Log-Loss）**：均值 `{ll_delta_m:+.5f}`，`95% CI = [{ll_delta_lo:+.5f}, {ll_delta_hi:+.5f}]`（负值代表 Model C 优于纯开盘市场）。",
        "",
        "### 3) Layer 3 嵌套滚动市场锚定权重演化（验证基本面模型增量信息权重）",
        "",
        "| 窗口起始日 | 嵌套训练样本 | 让分模型权重 w_M | 让分偏置 | 总分模型权重 w_T | 总分偏置 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for ev in cal_evolution:
        md.append(
            f"| {ev['window_start']} | {ev['train_n']} | {ev['w_model_margin']:.4f} | {ev['bias_margin']:+.3f} "
            f"| {ev['w_model_total']:.4f} | {ev['bias_total']:+.3f} |"
        )

    md.extend([
        "",
        f"## 二、>={min_odds:.2f} 倍推荐策略实战回测与 CLV 检验（含 Bootstrap 95% CI）",
        "",
        "| 策略名称 | 注数 | 胜率 | 均赔 | 净盈亏(U) | ROI(%) | ROI 95% CI(%) | 平均CLV(%) | 最大回撤(U) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
    ])
    for sname, s in strat_results.items():
        md.append(
            f"| {sname} | {s['n']} | {s['win_rate']:.2f}% | {s['avg_odds']:.3f} | {s['net_units']:+.2f} "
            f"| {s['roi_pct']:+.2f}% | [{s['roi_ci95'][0]:+.1f}%, {s['roi_ci95'][1]:+.1f}%] | {s['avg_clv_pct']:+.2f}% | {s['max_dd']:.2f} |"
        )

    md.extend([
        "",
        "## 三、分片误差归因与 V2.1 前置红队否决消融实验",
        "",
        "| 分片维度 | 样本量 | 加时率 | 实际大分率 | Model B 净胜MAE | Model C 净胜MAE | Model B 总分MAE | Model C 总分MAE |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for sl in diag["slices"]:
        md.append(
            f"| {sl['slice']} | {sl['n']} | {sl['ot_rate_pct']:.1f}% | {sl['over_hit_pct']:.1f}% "
            f"| {sl['model_b_margin_mae']:.2f} | {sl['model_c_margin_mae']:.2f} | {sl['model_b_total_mae']:.2f} | {sl['model_c_total_mae']:.2f} |"
        )

    va = diag["veto_ablation"]
    md.extend([
        "",
        "### V2.1 买小分前置红队禁区消融验证",
        f"- 触发 V2.1 买小禁区（极浅盘≤3 / 大深盘≥13 / 近5漏勺）场次：`n={va['under_vetoed_n']}`，实际小分命中率 = **`{va['under_vetoed_hit_pct']}%`**",
        f"- 通过 V2.1 红队清洁场次：`n={va['under_clean_n']}`，实际小分命中率 = **`{va['under_clean_hit_pct']}%`**",
    ])

    if last_suite and last_suite.feature_importance:
        fi = last_suite.feature_importance
        md.extend(["", "## 四、可解释性核心特征权重（标准化绝对系数）", ""])
        md.append("- **净胜分物理主塔权重**：" + "、".join(f"`{k}`({v:.2f})" for k, v in fi.get("margin_core_std_coef", [])[:8]))
        md.append("- **总分物理主塔权重**：" + "、".join(f"`{k}`({v:.2f})" for k, v in fi.get("total_core_std_coef", [])[:8]))
        md.append("- **净胜分残差修正 Top 6**：" + "、".join(f"`{k}`({v:.2f})" for k, v in fi.get("margin_resid_top10", [])[:6]))
        md.append("- **总分残差修正 Top 6**：" + "、".join(f"`{k}`({v:.2f})" for k, v in fi.get("total_resid_top10", [])[:6]))

    REPORT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[backtest] 回测报告已生成: {REPORT_MD}")
    return summary


if __name__ == "__main__":
    run_walk_forward_backtest()
