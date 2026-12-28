"""基于真实归档竞彩篮球（JCLQ）历史官方盘口与真实 SP 的微观结构与策略检验引擎（V3.2）。

数据来源：
- `data/jclq_archive/jclq_historical_lines.csv`（cpbao 官方历史归档的真实竞彩 SF/RFSF/DXF/12档SFC 盘口与 SP）；
- `reports/oos_predictions.csv`（严格 Walk-Forward 样本外生成的盲测均值 `mu_margin_b / mu_total_b` 与校准分布）。

核心微观结构实证：
1. 无门槛全买真实竞彩让分（验证 15% 官方抽水吞噬效应）；
2. 真实竞彩“0 线差平盘高水诱盘（|外围 - 竞彩| <= 0.5 且 SP >= 1.74）”真实亏损率；
3. 真实竞彩“砍水不调盘防线（滞后 >= 2.0 分但体彩已砍水至 SP <= 1.68）” vs “未砍水真滞后（SP >= 1.70）”；
4. V3.2 日度真实打票规则（平日 RFSF/DXF 须双达标 2串1 起投、SFC 可单关、缺腿即空仓 PASS，硬底线 >= 1.70x）。
"""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from jclq_model.features import build_point_in_time_features
from jclq_model.odds_math import SFC_BUCKETS, actual_margin_to_sfc_index, bootstrap_mean_ci, odds_to_fair_spread_home, odds_to_fair_total
from jclq_model.ticket_optimizer import MatchMarketContext, optimize_tickets_over_min_odds

ROOT_DIR = Path(__file__).resolve().parents[2]
MASTER_CSV = ROOT_DIR / "data" / "clean" / "nba_master.csv"
JCLQ_HIST_CSV = ROOT_DIR / "data" / "jclq_archive" / "jclq_historical_lines.csv"
OOS_CSV = ROOT_DIR / "reports" / "oos_predictions.csv"
REAL_REPORT_MD = ROOT_DIR / "reports" / "real_jclq_historical_backtest.md"


def run_real_jclq_backtest() -> dict:
    if not JCLQ_HIST_CSV.exists() or not OOS_CSV.exists():
        raise RuntimeError("请先运行 backfill_jclq_history.ps1 与 backtest.py。")

    jdf = pd.read_csv(JCLQ_HIST_CSV, dtype={"mk": str, "match_date": str})
    j_nba = jdf[(jdf["league"] == "NBA") & jdf["away_abbr"].notna() & jdf["home_abbr"].notna() & jdf["rfsf_home_sp"].notna()].copy()

    oos = pd.read_csv(OOS_CSV, dtype={"event_id": str})
    feat_full = build_point_in_time_features(pd.read_csv(MASTER_CSV, dtype={"event_id": str}))
    diag_cols = [
        "event_id", "h_l5_opp_ppg", "a_l5_opp_ppg", "h_season_opp_ppg", "a_season_opp_ppg",
        "h_l5_total_med", "a_l5_total_med", "h_ftr_pct", "a_ftr_pct", "lg_team_ppg_pit",
        "dk_open_spread_home_dec", "dk_open_spread_away_dec", "dk_open_over_dec", "dk_open_under_dec",
        "dk_close_spread_home_dec", "dk_close_spread_away_dec", "dk_close_over_dec", "dk_close_under_dec",
    ]
    extra_cols = [c for c in diag_cols if c == "event_id" or c not in oos.columns]
    if len(extra_cols) > 1:
        oos = oos.merge(feat_full[extra_cols], on="event_id", how="left")
    oos["date_et_clean"] = oos["date_et"].astype(str).str.replace("-", "", regex=False)

    oos_idx: Dict[Tuple[str, str, str], pd.Series] = {}
    for _, row in oos.iterrows():
        oos_idx[(str(row["date_et_clean"]), str(row["away_team"]), str(row["home_team"]))] = row

    matched_rows: List[Tuple[pd.Series, pd.Series]] = []
    for _, jrow in j_nba.iterrows():
        md = str(jrow["match_date"])
        aw, hm = str(jrow["away_abbr"]), str(jrow["home_abbr"])
        orow = oos_idx.get((md, aw, hm))
        if orow is None and len(md) == 8:
            dt = pd.to_datetime(md, format="%Y%m%d")
            for shift in (1, -1):
                alt = (dt + timedelta(days=shift)).strftime("%Y%m%d")
                if (alt, aw, hm) in oos_idx:
                    orow = oos_idx[(alt, aw, hm)]
                    break
        if orow is not None:
            matched_rows.append((jrow, orow))

    all_rfsf_flat_pnl: List[float] = []
    flat_high_water_pnl: List[float] = []
    slashed_water_lag_pnl: List[float] = []
    rfsf_goodwater_lag_pnl: List[float] = []
    dxf_goodwater_lag_pnl: List[float] = []
    combined_goodwater_lag_pnl: List[float] = []
    by_date_contexts: Dict[str, List[Tuple[MatchMarketContext, pd.Series]]] = {}

    for jrow, orow in matched_rows:
        act_margin = float(orow["margin"])
        act_total = float(orow["total_pts"])

        dk_sp_c = orow.get("dk_close_spread_home")
        dk_tot_c = orow.get("dk_close_total")
        ext_fair_sp = (
            odds_to_fair_spread_home(
                float(dk_sp_c),
                float(orow["dk_close_spread_home_dec"]) if pd.notna(orow.get("dk_close_spread_home_dec")) else None,
                float(orow["dk_close_spread_away_dec"]) if pd.notna(orow.get("dk_close_spread_away_dec")) else None,
            )
            if pd.notna(dk_sp_c)
            else None
        )
        ext_fair_tot = (
            odds_to_fair_total(
                float(dk_tot_c),
                float(orow["dk_close_over_dec"]) if pd.notna(orow.get("dk_close_over_dec")) else None,
                float(orow["dk_close_under_dec"]) if pd.notna(orow.get("dk_close_under_dec")) else None,
            )
            if pd.notna(dk_tot_c)
            else None
        )
        dk_sp_o = float(orow["dk_open_spread_home"]) if pd.notna(orow.get("dk_open_spread_home")) else ext_fair_sp
        dk_tot_o = float(orow["dk_open_total"]) if pd.notna(orow.get("dk_open_total")) else ext_fair_tot

        jsp = float(jrow["spread_home"]) if pd.notna(jrow.get("spread_home")) else None
        rf_a = float(jrow["rfsf_away_sp"]) if pd.notna(jrow.get("rfsf_away_sp")) else None
        rf_h = float(jrow["rfsf_home_sp"]) if pd.notna(jrow.get("rfsf_home_sp")) else None
        jtot = float(jrow["total_line"]) if pd.notna(jrow.get("total_line")) else None
        dx_o = float(jrow["dxf_over_sp"]) if pd.notna(jrow.get("dxf_over_sp")) else None
        dx_u = float(jrow["dxf_under_sp"]) if pd.notna(jrow.get("dxf_under_sp")) else None

        mu_m_b = float(orow["mu_margin_b"])
        mu_t_b = float(orow["mu_total_b"])

        if jsp is not None and ext_fair_sp is not None and rf_h is not None and rf_a is not None:
            pick_h = (mu_m_b + jsp) > 0
            sp_pick = rf_h if pick_h else rf_a
            win_pick = ((act_margin + jsp) > 0) if pick_h else ((act_margin + jsp) < 0)
            all_rfsf_flat_pnl.append((sp_pick - 1.0) if win_pick else -1.0)

            if abs(ext_fair_sp - jsp) <= 0.5:
                if rf_h >= 1.74 and rf_a <= 1.66:
                    flat_high_water_pnl.append((rf_h - 1.0) if (act_margin + jsp > 0) else -1.0)
                elif rf_a >= 1.74 and rf_h <= 1.66:
                    flat_high_water_pnl.append((rf_a - 1.0) if (act_margin + jsp < 0) else -1.0)

            eh = jsp - ext_fair_sp
            if eh >= 2.0 and (mu_m_b + jsp) >= 0.0:
                pnl = (rf_h - 1.0) if (act_margin + jsp > 0) else -1.0
                if rf_h >= 1.70:
                    rfsf_goodwater_lag_pnl.append(pnl)
                    combined_goodwater_lag_pnl.append(pnl)
                else:
                    slashed_water_lag_pnl.append(pnl)
            elif (-eh) >= 2.0 and (mu_m_b + jsp) <= 0.0:
                pnl = (rf_a - 1.0) if (act_margin + jsp < 0) else -1.0
                if rf_a >= 1.70:
                    rfsf_goodwater_lag_pnl.append(pnl)
                    combined_goodwater_lag_pnl.append(pnl)
                else:
                    slashed_water_lag_pnl.append(pnl)

        if jtot is not None and ext_fair_tot is not None and dx_o is not None and dx_u is not None:
            if abs(ext_fair_tot - jtot) <= 0.5:
                if dx_o >= 1.74 and dx_u <= 1.66:
                    flat_high_water_pnl.append((dx_o - 1.0) if (act_total > jtot) else -1.0)
                elif dx_u >= 1.74 and dx_o <= 1.66:
                    flat_high_water_pnl.append((dx_u - 1.0) if (act_total < jtot) else -1.0)

            et = ext_fair_tot - jtot
            if et >= 2.5 and (mu_t_b - jtot) >= 0.0:
                pnl = (dx_o - 1.0) if (act_total > jtot) else -1.0
                if dx_o >= 1.70:
                    dxf_goodwater_lag_pnl.append(pnl)
                    combined_goodwater_lag_pnl.append(pnl)
                else:
                    slashed_water_lag_pnl.append(pnl)
            elif (-et) >= 2.5 and (mu_t_b - jtot) <= 0.0:
                pnl = (dx_u - 1.0) if (act_total < jtot) else -1.0
                if dx_u >= 1.70:
                    dxf_goodwater_lag_pnl.append(pnl)
                    combined_goodwater_lag_pnl.append(pnl)
                else:
                    slashed_water_lag_pnl.append(pnl)

        sfc_map = {}
        try:
            sfc_map = {k: float(v) for k, v in json.loads(str(jrow.get("sfc_json") or "{}")).items()}
        except Exception:
            pass

        mu_m_cal = 0.10 * mu_m_b + 0.90 * (-ext_fair_sp) if ext_fair_sp is not None else float(orow["mu_margin_c"])
        mu_t_cal = 0.12 * mu_t_b + 0.88 * ext_fair_tot if ext_fair_tot is not None else float(orow["mu_total_c"])

        ctx = MatchMarketContext(
            code=str(jrow["code"] or jrow["mk"]),
            league="NBA",
            away_team=str(jrow["away_cn"]),
            home_team=str(jrow["home_cn"]),
            tip_cst=str(jrow.get("tip_cst") or ""),
            cutoff_cst=str(jrow.get("cutoff_cst") or ""),
            hours_to_tip=10.0,
            sf_away_sp=float(jrow["sf_away_sp"]) if pd.notna(jrow.get("sf_away_sp")) else None,
            sf_home_sp=float(jrow["sf_home_sp"]) if pd.notna(jrow.get("sf_home_sp")) else None,
            spread_home=jsp,
            rfsf_away_sp=rf_a,
            rfsf_home_sp=rf_h,
            total_line=jtot,
            dxf_over_sp=dx_o,
            dxf_under_sp=dx_u,
            sfc_sp_map=sfc_map,
            ext_source="DraftKings",
            ext_open_spread_home=dk_sp_o,
            ext_fair_spread_home=ext_fair_sp,
            ext_spread_move=(ext_fair_sp - dk_sp_o) if (ext_fair_sp is not None and dk_sp_o is not None) else 0.0,
            ext_open_total=dk_tot_o,
            ext_fair_total=ext_fair_tot,
            ext_total_move=(ext_fair_tot - dk_tot_o) if (ext_fair_tot is not None and dk_tot_o is not None) else 0.0,
            mu_margin_blind=mu_m_b,
            mu_total_blind=mu_t_b,
            mu_margin_cal=mu_m_cal,
            sigma_margin=float(orow["sigma_margin_c"]),
            df_margin=25.0,
            mu_total_cal=mu_t_cal,
            sigma_total=float(orow["sigma_total_c"]),
            df_total=25.0,
            h_l5_opp_ppg=float(orow["h_l5_opp_ppg"]),
            a_l5_opp_ppg=float(orow["a_l5_opp_ppg"]),
            h_season_opp_ppg=float(orow["h_season_opp_ppg"]),
            a_season_opp_ppg=float(orow["a_season_opp_ppg"]),
            h_l5_total_med=float(orow["h_l5_total_med"]),
            a_l5_total_med=float(orow["a_l5_total_med"]),
            h_ftr_pct=float(orow["h_ftr_pct"]),
            a_ftr_pct=float(orow["a_ftr_pct"]),
            lg_team_ppg=float(orow["lg_team_ppg_pit"]),
            single_allowed_markets={"SFC"},
            data_verified=True,
        )
        by_date_contexts.setdefault(str(jrow["match_date"]), []).append((ctx, orow))

    daily_tickets_pnl: List[float] = []
    pass_days = 0
    bet_days = 0
    v5_pure_rfsf_sf_pnl: List[float] = []
    v5_pass_days = 0
    v5_bet_days = 0

    def _eval_leg_hit(p_code: str, ln: float | None, orw: pd.Series) -> bool:
        am, at = float(orw["margin"]), float(orw["total_pts"])
        if p_code == "RFSF_HOME":
            return (am + float(ln)) > 0
        if p_code == "RFSF_AWAY":
            return (am + float(ln)) < 0
        if p_code == "DXF_OVER":
            return at > float(ln)
        if p_code == "DXF_UNDER":
            return at < float(ln)
        if p_code == "SF_HOME":
            return am > 0
        return am < 0

    for md_key in sorted(by_date_contexts.keys()):
        pairs = by_date_contexts[md_key]
        ctxs = [c for c, _ in pairs]
        omap = {c.code: o for c, o in pairs}
        opt = optimize_tickets_over_min_odds(ctxs, min_odds=1.70, nba_only=True)
        prim = opt["primary_recommendation"]
        if prim is None:
            pass_days += 1
        else:
            bet_days += 1
            if prim.mode == "PARLAY_2X1":
                all_hit = all(_eval_leg_hit(lg.pick_code, lg.line, omap[lg.code]) for lg in prim.legs)
                daily_tickets_pnl.append((prim.effective_odds - 1.0) if all_hit else -1.0)
            elif prim.mode == "SFC_DUTCHING" and prim.sfc_dutch is not None:
                orw = omap[prim.sfc_match_code]
                act_b = SFC_BUCKETS[actual_margin_to_sfc_index(float(orw["margin"]))]
                hit = act_b in prim.sfc_dutch.selections
                daily_tickets_pnl.append((prim.effective_odds - 1.0) if hit else -1.0)

        # V5.0 实战主轨（100% 剔除大小分 exclude_dxf=True，仅纯【胜负+让分】双达标或 B预案错价主腿×独赢稳胆）
        opt_v5 = optimize_tickets_over_min_odds(ctxs, min_odds=1.70, nba_only=True, exclude_dxf=True)
        prim_v5 = opt_v5["primary_recommendation"]
        if prim_v5 is not None and prim_v5.mode == "PARLAY_2X1":
            v5_bet_days += 1
            all_hit_v5 = all(_eval_leg_hit(lg.pick_code, lg.line, omap[lg.code]) for lg in prim_v5.legs)
            v5_pure_rfsf_sf_pnl.append((prim_v5.effective_odds - 1.0) if all_hit_v5 else -1.0)
        else:
            wl_v5 = opt_v5.get("buy_watchlist") or {}
            pb_list = wl_v5.get("plan_b_anchor_pairs") or []
            if pb_list:
                pb0 = pb_list[0]
                r0 = (wl_v5.get("ready_single_legs") or [None])[0]
                if r0 is not None:
                    v5_bet_days += 1
                    h1 = _eval_leg_hit(str(pb0["leg1_pick_code"]), r0.get("line"), omap[str(pb0["leg1_code"])])
                    h2 = _eval_leg_hit(str(pb0["leg2_pick_code"]), 0.0, omap[str(pb0["leg2_code"])])
                    v5_pure_rfsf_sf_pnl.append((float(pb0["combined_odds"]) - 1.0) if (h1 and h2) else -1.0)
                else:
                    v5_pass_days += 1
            else:
                v5_pass_days += 1

    def _fmt_bucket(name: str, pnls: List[float]) -> str:
        if not pnls:
            return f"| {name} | 0 | - | 0.00U | - | - |"
        arr = np.asarray(pnls, dtype=np.float64)
        wins = int((arr > 0).sum())
        wr = wins / len(arr) * 100.0
        net = float(arr.sum())
        roi = net / len(arr) * 100.0
        if len(arr) >= 8:
            _, lo, hi = bootstrap_mean_ci(arr, n_boot=2000, seed=42)
            ci_s = f"[{lo*100:+.1f}%, {hi*100:+.1f}%]"
        else:
            ci_s = "样本<8"
        return f"| {name} | {len(arr)} | {wins}/{len(arr)} (**{wr:.1f}%**) | `{net:+.2f}U` | **`{roi:+.2f}%`** | `{ci_s}` |"

    lines = [
        "# 真实竞彩篮球（JCLQ）历史官方盘口与真实 SP 微观结构回测报告（V3.2）",
        "",
        f"- 精确对齐含完整 SP 的真实竞彩 NBA 完赛场次：**`{len(matched_rows)}` 场**（覆盖 `{len(by_date_contexts)}` 个真实销售日）",
        "- 盘口来源：`cpbao` 历史归档真实体彩中心官方让分、大小分与高低水位 SP（如 `1.60/1.81`、`1.65/1.75`、`1.70/1.70`）",
        "",
        "## 一、真实竞彩盘口四大微观结构实证（核心发现：体彩“砍水防线” vs “未砍水真滞后”）",
        "",
        "| 策略 / 真实竞彩盘口分桶 | 样本数 | 命中/总数 (胜率) | 累计净盈亏 (1U) | 真实 SP ROI | Bootstrap 95% CI |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        _fmt_bucket("1. 基准：无门槛全买真实竞彩让分 (0线差过滤)", all_rfsf_flat_pnl),
        _fmt_bucket("2. 陷阱A：真实竞彩 0线差平盘高水诱盘 (SP >= 1.74)", flat_high_water_pnl),
        _fmt_bucket("3. 陷阱B：体彩“砍水不调盘”防线 (线差达标但 SP <= 1.68)", slashed_water_lag_pnl),
        _fmt_bucket("4. 真错价A：NBA 让分未砍水真滞后 (滞后>=2.0分 & SP>=1.70)", rfsf_goodwater_lag_pnl),
        _fmt_bucket("5. 真错价B：NBA 大小分未砍水真滞后 (滞后>=2.5分 & SP>=1.70)", dxf_goodwater_lag_pnl),
        _fmt_bucket("6. 真错价合计：未砍水真滞后总池 (SP >= 1.70)", combined_goodwater_lag_pnl),
        _fmt_bucket(f"7. 旧版含大小分日度2串1 (含DXF, 空仓{pass_days}天/出手{bet_days}天)", daily_tickets_pnl),
        _fmt_bucket(f"8. V5.0 实战主轨纯【胜负+让分】2串1 (exclude_dxf=True, 空仓{v5_pass_days}天/出手{v5_bet_days}天)", v5_pure_rfsf_sf_pnl),
        "",
    ]
    REAL_REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return {"matched_games": len(matched_rows), "report_path": str(REAL_REPORT_MD)}


if __name__ == "__main__":
    run_real_jclq_backtest()
