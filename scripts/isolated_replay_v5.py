"""V5.0 严格隔离赛果（Zero-Leakage Point-in-Time）历史实盘日全盘重演回测引擎。

方法论铁律：
1. 对账本中全部 10 个真实下注日（2026-12-16 至 2026-12-27），设定精确黄金出票截断时刻 T_bet(D)：
   - 凡 Git 历史存有当日停售前黄金窗口 `last_monitor_state.json` 快照（12-17, 12-18, 12-20, 12-22, 12-23, 12-25, 12-26, 12-27 共 8 天），
     直接读取当日停售前那一刻的真实在售全盘 SP、实时外围多庄共识线与当时伤停名单；
   - 早期未存 Git 监控快照的 2 天（12-16, 12-21），读取 `jclq_historical_lines.csv` 竞彩官方盘口 + 严格赛前 `dk_open_*` 初盘（绝不使用 `dk_close_*` 收盘线！）。
2. 物理隔离未来赛果（断言校验）：
   - 将 `nba_master.csv` 严格截断至 `tipoff_utc < T_bet_utc(D) - 2.5h`（当日及未来所有比赛 100% 物理抹除）；
   - 仅用截断后的历史完赛库重算点时特征、重训 V5.0 Layer 1+2 (`BasketballFundamentalSuite`) 与嵌套样本外 Layer 3 (`MarketAnchoredCalibrator`)、重建截止前一日的球员轮换档案 (`build_player_profiles`)；
   - 将 `intraday_snapshots.jsonl` 严格截断至 `ts <= T_bet_utc(D)`，提取当时真实可见的外盘日内极值与短线斜率。
3. 在完全未知赛果状态下锁定 V5.0 每日主推方案（及 12-27 大盘日多单矩阵），最后一步才解封真实完赛比分清算红黑与 ROI！
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from jclq_model.features import build_point_in_time_features, build_single_live_feature_row
from jclq_model.live_predict import _apply_nba_recent_form, _build_nba_team_fundamentals
from jclq_model.market_monitor import INTRADAY_JSONL, JCLQ_HIST_CSV
from jclq_model.models import BasketballFundamentalSuite, MarketAnchoredCalibrator
from jclq_model.odds_math import devig_two_way, odds_to_fair_spread_home, odds_to_fair_total
from jclq_model.player_injury import audit_team_injuries, build_player_profiles
from jclq_model.ticket_optimizer import (
    MatchMarketContext,
    build_disjoint_parlay_portfolio,
    optimize_tickets_over_min_odds,
    summarize_top_unique_pick,
)

CST = timezone(timedelta(hours=8))
MASTER_CSV = ROOT / "data" / "clean" / "nba_master.csv"
LEAGUES_CFG = json.loads((ROOT / "configs" / "leagues.json").read_text(encoding="utf-8"))
ALIASES_CFG = json.loads((ROOT / "configs" / "team_aliases.json").read_text(encoding="utf-8"))

# 账本全部 10 个实盘比赛日及对应停售前黄金出票时间点（零事后挑时间）
REPLAY_DAYS: List[Tuple[str, str, Optional[str]]] = [
    ("2026-12-16", "2026-12-16 21:15:00", None),       # 周三 21:36停售
    ("2026-12-17", "2026-12-17 20:23:10", "b83b40b"),  # 周四 停售前真实快照
    ("2026-12-18", "2026-12-18 20:59:00", "ba67c5c"),  # 周五 停售前真实快照
    ("2026-12-20", "2026-12-20 21:12:55", "ab9add1"),  # 周日 盯盘提醒真实快照
    ("2026-12-21", "2026-12-21 21:15:00", None),       # 周一 21:36停售
    ("2026-12-22", "2026-12-22 14:42:45", "4ed5f65"),  # 周二 首次买点提醒真实快照
    ("2026-12-23", "2026-12-23 21:34:00", "9de6beb"),  # 周三 停售前真实快照
    ("2026-12-25", "2026-12-25 21:34:00", "022c98b"),  # 周五 停售前真实快照
    ("2026-12-26", "2026-12-26 21:20:15", "589ecc3"),  # 周六 21:20黄金出票点真实快照
    ("2026-12-27", "2026-12-27 21:21:35", "7d3fb76"),  # 周日 21:20终审出票邮件真实快照
]


def _cn_to_nba_abbr_map() -> Dict[str, str]:
    mp: Dict[str, str] = {}
    for abbr, meta in ALIASES_CFG.get("nba_teams", {}).items():
        mp[abbr.upper()] = abbr
        if meta.get("cn"):
            mp[str(meta["cn"]).strip()] = abbr
        for al in meta.get("aliases", []):
            mp[str(al).strip()] = abbr
    return mp


def _reconstruct_injury_items_from_snapshot(core_inj: dict, side_prefix: str) -> List[dict]:
    items: List[dict] = []
    if not isinstance(core_inj, dict):
        return items
    for raw_k, raw_v in core_inj.items():
        k_str = str(raw_k)
        if ":" in k_str:
            pfx, pname = k_str.split(":", 1)
            if pfx != side_prefix:
                continue
        else:
            continue
        v_up = str(raw_v).upper()
        if "OUT" in v_up or "DOUBTFUL" in v_up:
            st, tab = "Out", "O"
            sc = ""
        elif "GTD" in v_up or "QUESTIONABLE" in v_up:
            st, tab = "Questionable", "Q"
            sc = ""
        elif "LIMITED" in v_up:
            st, tab = "Probable", "P"
            sc = "minutes limit"
        elif "RETURN" in v_up or "PROBABLE" in v_up or "AVAILABLE" in v_up:
            st, tab = "Probable", "P"
            sc = "probable to play"
        else:
            continue
        items.append({"name": pname.strip(), "status": st, "type_abbr": tab, "short_comment": sc})
    return items


def _intraday_dynamics_before(mk_or_code: str, code_short: str, cutoff_ts: float) -> dict:
    sps: List[Tuple[float, float]] = []
    if not INTRADAY_JSONL.exists():
        return {}
    with INTRADAY_JSONL.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            ts = float(rec.get("ts", 0.0))
            if ts > cutoff_ts or (cutoff_ts - ts) > 16 * 3600.0:
                continue
            if rec.get("code") not in (mk_or_code, code_short):
                continue
            if rec.get("ext_sp") is not None:
                sps.append((ts, float(rec["ext_sp"])))
    if not sps:
        return {}
    sps.sort(key=lambda x: x[0])
    vals = [v for _, v in sps]
    cur = vals[-1]
    short_ref = next((v for t, v in reversed(sps[:-1]) if 10 * 60 <= (cutoff_ts - t) <= 55 * 60), None)
    late_ref = next((v for t, v in sps if 10 * 60 <= (cutoff_ts - t) <= 240 * 60), None)
    return {
        "intraday_min_sp": round(min(vals), 2),
        "intraday_max_sp": round(max(vals), 2),
        "short_sp_vel": round(cur - short_ref, 2) if short_ref is not None else None,
        "late_sp_steam": round(cur - late_ref, 2) if late_ref is not None else None,
    }


def _fit_v5_strictly_past(past_master: pd.DataFrame) -> Tuple[BasketballFundamentalSuite, MarketAnchoredCalibrator, dict, dict]:
    feat_df, states, lg_state = build_point_in_time_features(past_master, return_final_state=True)
    suite = BasketballFundamentalSuite.fit(feat_df, seed=42)
    # 嵌套样本外拟合 Layer 3（取最近 480 场作为严格样本外校准集，绝不偷看未来）
    if len(feat_df) > 900:
        tr_sub = feat_df.iloc[:-480].copy()
        va_sub = feat_df.iloc[-480:].copy()
        suite_sub = BasketballFundamentalSuite.fit(tr_sub, seed=42)
        oof_va = pd.concat([va_sub, suite_sub.predict(va_sub)], axis=1)
        cal = MarketAnchoredCalibrator.fit(oof_va)
    else:
        cal = MarketAnchoredCalibrator()
    return suite, cal, states, lg_state


def _fetch_all_actual_scores_after_lock(full_master: pd.DataFrame) -> Dict[Tuple[str, str], Tuple[int, int]]:
    """仅在全部盲测推单锁定完毕后调用！汇总真实完赛比分 `(away_pts, home_pts)`。"""
    scores: Dict[Tuple[str, str], Tuple[int, int]] = {}
    # 1. 从 nba_master.csv 匹配 JCLQ 归档
    jdf = pd.read_csv(JCLQ_HIST_CSV, dtype={"mk": str, "match_date": str})
    m_idx: Dict[Tuple[str, str, str], Tuple[int, int]] = {}
    for r in full_master.itertuples():
        d_s = str(r.date_et).replace("-", "")
        m_idx[(d_s, str(r.away_team), str(r.home_team))] = (int(r.away_pts), int(r.home_pts))

    for r in jdf.itertuples():
        md = str(r.match_date)
        if md < "20261215":
            continue
        aw, hm = str(r.away_abbr or ""), str(r.home_abbr or "")
        if r.league == "NBA" and aw and hm:
            hit = m_idx.get((md, aw, hm))
            if hit is None and len(md) == 8:
                dt = datetime.strptime(md, "%Y%m%d")
                for sh in (1, -1):
                    alt = (dt + timedelta(days=sh)).strftime("%Y%m%d")
                    if (alt, aw, hm) in m_idx:
                        hit = m_idx[(alt, aw, hm)]
                        break
            if hit is not None:
                scores[(md, str(r.code))] = hit

    # 2. 补充 ESPN 2026-12-27 / 12-28 NBA 最新完赛比分（含尚未合入 nba_master.csv 的周日场次）
    cn_map = _cn_to_nba_abbr_map()
    espn_27: Dict[Tuple[str, str], Tuple[int, int, str]] = {}
    for d_q in ("20261226", "20261227", "20261228"):
        try:
            er = requests.get(
                f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d_q}", timeout=8
            ).json()
            for ev in er.get("events", []):
                st_name = ev.get("status", {}).get("type", {}).get("name", "")
                comps = ev["competitions"][0]["competitors"]
                hm_c = next(c for c in comps if c["homeAway"] == "home")
                aw_c = next(c for c in comps if c["homeAway"] == "away")
                hab = cn_map.get(hm_c["team"]["abbreviation"], hm_c["team"]["abbreviation"])
                aab = cn_map.get(aw_c["team"]["abbreviation"], aw_c["team"]["abbreviation"])
                espn_27[(d_q, aab, hab)] = (int(aw_c.get("score") or 0), int(hm_c.get("score") or 0), st_name)
        except Exception:
            pass

    for md_q in ("20261226", "20261227"):
        for r in jdf[jdf["match_date"] == md_q].itertuples():
            if r.league == "NBA" and r.away_abbr and r.home_abbr:
                for d_try in (md_q, "20261227", "20261228"):
                    ep = espn_27.get((d_try, str(r.away_abbr), str(r.home_abbr)))
                    if ep and ep[2] == "STATUS_FINAL" and (md_q, str(r.code)) not in scores:
                        scores[(md_q, str(r.code))] = (ep[0], ep[1])
                        break

    # 3. 补充 live.500.com 非 NBA（欧篮/西篮/德篮/澳篮）及已知台账完赛比分
    for d_str in ("2026-12-22", "2026-12-26", "2026-12-27"):
        md = d_str.replace("-", "")
        try:
            resp = requests.get(f"https://live.500.com/lq.php?c=jc&e={d_str}", timeout=8)
            txt = resp.content.decode("gb18030", errors="replace")
            for m in re.finditer(r'\[(周[一二三四五六日]\d{3})[^\]]*?\]', txt):
                pass
            # 解析表格行里的完赛比分
            from bs4 import BeautifulSoup
            sp = BeautifulSoup(txt, "html.parser")
            for tr in sp.find_all("tr"):
                t_s = " ".join(tr.get_text(" ", strip=True).split())
                mc = re.search(r"(周[一二三四五六日]\d{3})", t_s)
                ms = re.search(r"\b(\d{2,3})\s*[-:]\s*(\d{2,3})\b", t_s)
                if mc and ms and "完" in t_s:
                    scores.setdefault((md, mc.group(1)), (int(ms.group(1)), int(ms.group(2))))
        except Exception:
            pass

    # 台账已核实非 NBA 完赛兜底
    known_non_nba = {
        ("20261222", "周二302"): (90, 71),
        ("20261227", "周日307"): (89, 78),
        ("20261227", "周日311"): (96, 81),
        ("20261227", "周日312"): (80, 84),
        ("20261227", "周日314"): (107, 89),
    }
    for k, v in known_non_nba.items():
        scores.setdefault(k, v)
    return scores, espn_27


def _grade_leg(pick_code: str, line: Optional[float], away_pts: int, home_pts: int) -> bool:
    margin = home_pts - away_pts
    tot = home_pts + away_pts
    if pick_code == "SF_HOME":
        return margin > 0
    if pick_code == "SF_AWAY":
        return margin < 0
    if pick_code == "RFSF_HOME":
        return (margin + float(line or 0.0)) > 0
    if pick_code == "RFSF_AWAY":
        return (margin + float(line or 0.0)) < 0
    if pick_code == "DXF_OVER":
        return tot > float(line or 0.0)
    if pick_code == "DXF_UNDER":
        return tot < float(line or 0.0)
    raise ValueError(f"Unknown pick_code: {pick_code}")


def run_isolated_replay() -> None:
    full_master = pd.read_csv(MASTER_CSV, dtype={"event_id": str})
    full_master["tipoff_utc"] = pd.to_datetime(full_master["tipoff_utc"], utc=True)
    jdf_all = pd.read_csv(JCLQ_HIST_CSV, dtype={"mk": str, "match_date": str})
    cn_map = _cn_to_nba_abbr_map()

    # 构建 (date_et_clean, away, home) -> dk_open 字典（仅限 12-16 与 12-21 无 Git 监控快照日使用赛前初盘，绝不用收盘盘口！）
    open_odds_idx: Dict[Tuple[str, str, str], pd.Series] = {}
    for _, r in full_master.iterrows():
        d_c = str(r["date_et"]).replace("-", "")
        open_odds_idx[(d_c, str(r["away_team"]), str(r["home_team"]))] = r

    locked_daily_predictions: List[dict] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_master_p = Path(tmp_dir) / "past_master.csv"

        for day_str, bet_time_str, git_hash in REPLAY_DAYS:
            t_bet_cst = datetime.strptime(bet_time_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=CST)
            t_bet_utc = t_bet_cst.astimezone(timezone.utc)
            md_clean = day_str.replace("-", "")

            # 1. 严格物理截断：仅保留出票前至少 2.5 小时已开球完赛的历史比赛
            past_master = full_master[full_master["tipoff_utc"] < (t_bet_utc - pd.Timedelta(hours=2.5))].copy()
            assert not past_master.empty and past_master["tipoff_utc"].max() < t_bet_utc, "未来赛果隔离失败！"
            # 额外断言：当日晚间/次日凌晨的所有比赛 0 场出现在训练集中
            assert int((past_master["tipoff_utc"] >= t_bet_utc).sum()) == 0

            past_master.to_csv(tmp_master_p, index=False, encoding="utf-8")
            suite_d, cal_d, states_d, lg_state_d = _fit_v5_strictly_past(past_master)
            profiles_d = build_player_profiles(tmp_master_p)
            nba_fund_d = _build_nba_team_fundamentals(tmp_master_p)

            contexts_d: List[MatchMarketContext] = []
            src_mode = ""

            if git_hash is not None:
                blob = json.loads(
                    subprocess.check_output(
                        ["git", "show", f"{git_hash}:data/monitor_state/last_monitor_state.json"],
                        cwd=str(ROOT),
                        text=True,
                        encoding="utf-8",
                    )
                )
                src_mode = f"Git实时快照({git_hash} @ {blob.get('scan_time_cst', bet_time_str)[:16]})"
                # 补齐早期 V3 快照可能未存 sf_away_sp/sf_home_sp 的情况（从 jclq_historical_lines 对齐同场 SP）
                j_day = {
                    str(r.code): r
                    for r in jdf_all[jdf_all["match_date"] == md_clean].itertuples()
                }

                for mk_k, m in (blob.get("matches") or {}).items():
                    code = str(m["code"])
                    lg = str(m["league"])
                    away_cn, home_cn = str(m["matchup"]).split("@", 1)
                    jr = j_day.get(code)
                    sf_a = m.get("sf_away_sp") if m.get("sf_away_sp") is not None else (float(jr.sf_away_sp) if (jr and pd.notna(jr.sf_away_sp)) else None)
                    sf_h = m.get("sf_home_sp") if m.get("sf_home_sp") is not None else (float(jr.sf_home_sp) if (jr and pd.notna(jr.sf_home_sp)) else None)
                    single_mkts = {"SFC"}
                    if jr and pd.notna(jr.single_markets) and str(jr.single_markets).strip():
                        single_mkts = set(str(jr.single_markets).split(",")) | {"SFC"}

                    lg_base = LEAGUES_CFG["league_baselines"].get(
                        lg, {"team_ppg_baseline": 85.0, "margin_std_prior": 12.0, "total_std_prior": 15.5}
                    )
                    dyn = _intraday_dynamics_before(str(mk_k), code, t_bet_utc.timestamp())

                    ctx = MatchMarketContext(
                        code=code,
                        league=lg,
                        away_team=away_cn,
                        home_team=home_cn,
                        tip_cst=str(m.get("tip_cst") or (jr.tip_cst if jr else "")),
                        cutoff_cst=str(m.get("cutoff_cst") or ""),
                        hours_to_tip=10.0,
                        sf_away_sp=float(sf_a) if sf_a is not None else None,
                        sf_home_sp=float(sf_h) if sf_h is not None else None,
                        spread_home=float(m["jclq_spread"]) if m.get("jclq_spread") is not None else None,
                        rfsf_away_sp=float(m["rfsf_away_sp"]) if m.get("rfsf_away_sp") is not None else None,
                        rfsf_home_sp=float(m["rfsf_home_sp"]) if m.get("rfsf_home_sp") is not None else None,
                        total_line=float(m["jclq_total"]) if m.get("jclq_total") is not None else None,
                        dxf_over_sp=float(m["dxf_over_sp"]) if m.get("dxf_over_sp") is not None else None,
                        dxf_under_sp=float(m["dxf_under_sp"]) if m.get("dxf_under_sp") is not None else None,
                        ext_source=str(m.get("ext_source") or "MultiBook"),
                        ext_open_spread_home=float(m["ext_open_spread"]) if m.get("ext_open_spread") is not None else (
                            round(float(m["ext_fair_spread"]) - float(m["ext_spread_move"]), 2)
                            if (m.get("ext_fair_spread") is not None and m.get("ext_spread_move") is not None)
                            else None
                        ),
                        ext_fair_spread_home=float(m["ext_fair_spread"]) if m.get("ext_fair_spread") is not None else None,
                        ext_spread_move=float(m["ext_spread_move"]) if m.get("ext_spread_move") is not None else 0.0,
                        ext_fair_total=float(m["ext_fair_total"]) if m.get("ext_fair_total") is not None else None,
                        ext_total_move=float(m["ext_total_move"]) if m.get("ext_total_move") is not None else 0.0,
                        ext_home_win_prob=float(m["ext_home_win_prob"]) if m.get("ext_home_win_prob") is not None else None,
                        ext_n_books=int(m.get("ext_n_books") or 1),
                        ext_book_std=float(m.get("ext_book_std") or 0.0),
                        ext_num_bets=int(m.get("ext_num_bets") or 0),
                        sp_home_ticket_pct=m.get("sp_home_ticket_pct"),
                        sp_home_money_pct=m.get("sp_home_money_pct"),
                        late_spread_steam=dyn.get("late_sp_steam"),
                        short_spread_vel=dyn.get("short_sp_vel"),
                        intraday_min_ext_sp=dyn.get("intraday_min_sp"),
                        intraday_max_ext_sp=dyn.get("intraday_max_sp"),
                        b2b_tag=str(m.get("b2b_tag") or ""),
                        fund_summary=str(m.get("fund_summary") or ""),
                        injury_summary=str(m.get("injury_summary") or ""),
                        single_allowed_markets=single_mkts,
                    )

                    a_abbr = m.get("away_abbr") or (jr.away_abbr if (jr and pd.notna(jr.away_abbr)) else None) or cn_map.get(away_cn)
                    h_abbr = m.get("home_abbr") or (jr.home_abbr if (jr and pd.notna(jr.home_abbr)) else None) or cn_map.get(home_cn)

                    if lg == "NBA" and a_abbr and h_abbr:
                        tip_approx = pd.Timestamp(t_bet_utc + timedelta(hours=11))
                        feat_row = build_single_live_feature_row(
                            home_team=str(h_abbr),
                            away_team=str(a_abbr),
                            tipoff_utc=tip_approx,
                            season_end_year=2027,
                            states=states_d,
                            lg_state=lg_state_d,
                            dk_open_spread_home=ctx.ext_open_spread_home,
                            dk_open_total=ctx.ext_fair_total,
                        )
                        pred_b = suite_d.predict(feat_row).iloc[0]
                        ctx.away_b2b = float(feat_row["away_b2b"].iloc[0]) >= 0.5
                        ctx.home_b2b = float(feat_row["home_b2b"].iloc[0]) >= 0.5
                        if ctx.away_b2b and ctx.home_b2b:
                            ctx.b2b_tag = "双B2B"
                        elif ctx.away_b2b:
                            ctx.b2b_tag = "客B2B"
                        elif ctx.home_b2b:
                            ctx.b2b_tag = "主B2B"

                        af_n, hf_n = nba_fund_d.get(str(a_abbr)), nba_fund_d.get(str(h_abbr))
                        _apply_nba_recent_form(ctx, af_n, hf_n)
                        if af_n and hf_n:
                            ctx.fund_summary = (
                                f"{af_n['record']}(Net{af_n['net']:+.1f},L8:{af_n['l8']}{',B2B' if ctx.away_b2b else ''}) @ "
                                f"{hf_n['record']}(Net{hf_n['net']:+.1f},L8:{hf_n['l8']}{',B2B' if ctx.home_b2b else ''})"
                            )

                        core_inj = m.get("core_injuries") or {}
                        cov_ok = bool(m.get("injury_status") == "verified" or core_inj)
                        a_items = _reconstruct_injury_items_from_snapshot(core_inj, "客")
                        h_items = _reconstruct_injury_items_from_snapshot(core_inj, "主")
                        a_inj = audit_team_injuries(str(a_abbr), profiles_d.get(str(a_abbr), {}), a_items, espn_team_covered=cov_ok)
                        h_inj = audit_team_injuries(str(h_abbr), profiles_d.get(str(h_abbr), {}), h_items, espn_team_covered=cov_ok)

                        # 若早期(12-17/18)快照未存 core_injuries 字典但存了当时伤停修正后的 blind_margin，保留当时已观测到的净伤停差额防漏伤情
                        if not core_inj and m.get("blind_margin") is not None:
                            inj_delta_m = float(np.clip(float(m["blind_margin"]) - float(pred_b["mu_margin_b"]), -6.5, 6.5)) * 0.65
                            inj_delta_t = 0.0
                        else:
                            inj_delta_m = h_inj.delta_team_margin_pts - a_inj.delta_team_margin_pts
                            inj_delta_t = h_inj.delta_total_pts + a_inj.delta_total_pts

                        adj_m = float(pred_b["mu_margin_b"]) + inj_delta_m
                        adj_t = float(pred_b["mu_total_b"]) + inj_delta_t
                        adj_sig_m = math.sqrt(float(pred_b["sigma_margin_b"]) ** 2 + h_inj.gtd_sigma_add_pts ** 2 + a_inj.gtd_sigma_add_pts ** 2)

                        ctx.mu_margin_blind = round(adj_m, 2)
                        ctx.mu_total_blind = round(adj_t, 2)
                        ctx.home_gtd_exposure_pts = h_inj.gtd_exposure_pts
                        ctx.away_gtd_exposure_pts = a_inj.gtd_exposure_pts
                        ctx.away_fresh_injury_loss_pts = round(max(0.0, -float(a_inj.delta_team_margin_pts)), 2)
                        ctx.home_fresh_injury_loss_pts = round(max(0.0, -float(h_inj.delta_team_margin_pts)), 2)
                        ctx.h_ftr_pct = round(float(feat_row["h_ftr_pct"].iloc[0]), 1)
                        ctx.a_ftr_pct = round(float(feat_row["a_ftr_pct"].iloc[0]), 1)
                        ctx.h_l5_opp_ppg = round(float(feat_row["h_l5_opp_ppg"].iloc[0]), 1)
                        ctx.a_l5_opp_ppg = round(float(feat_row["a_l5_opp_ppg"].iloc[0]), 1)
                        ctx.h_season_opp_ppg = round(float(feat_row["h_season_opp_ppg"].iloc[0]), 1)
                        ctx.a_season_opp_ppg = round(float(feat_row["a_season_opp_ppg"].iloc[0]), 1)
                        ctx.h_l5_total_med = round(float(feat_row["h_l5_total_med"].iloc[0]), 1)
                        ctx.a_l5_total_med = round(float(feat_row["a_l5_total_med"].iloc[0]), 1)
                        ctx.lg_team_ppg = round(float(feat_row["lg_team_ppg_pit"].iloc[0]), 2)

                        cal_out = cal_d.predict(
                            np.array([adj_m]),
                            np.array([adj_sig_m]),
                            np.array([ctx.ext_fair_spread_home if ctx.ext_fair_spread_home is not None else np.nan]),
                            np.array([adj_t]),
                            np.array([float(pred_b["sigma_total_b"])]),
                            np.array([ctx.ext_fair_total if ctx.ext_fair_total is not None else np.nan]),
                            n_books=ctx.ext_n_books,
                            book_std=ctx.ext_book_std,
                        )
                        ctx.mu_margin_cal = round(float(cal_out["mu_margin_c"][0]), 2)
                        ctx.sigma_margin = round(float(cal_out["sigma_margin_c"][0]), 2)
                        ctx.df_margin = round(float(cal_out["df_margin_c"][0]), 2)
                        ctx.mu_total_cal = round(float(cal_out["mu_total_c"][0]), 2)
                        ctx.sigma_total = round(float(cal_out["sigma_total_c"][0]), 2)
                        ctx.df_total = round(float(cal_out["df_total_c"][0]), 2)
                        ctx.data_verified = ctx.ext_fair_spread_home is not None
                    else:
                        # 非 NBA 场次：使用快照已记录的多庄盘口与近况 + V5.0 总分节奏缩放方差
                        if m.get("blind_margin") is not None and (ctx.ext_fair_spread_home is not None or ctx.ext_home_win_prob is not None):
                            ctx.away_recent_streak = int(m.get("away_recent_streak") or 0)
                            ctx.home_recent_streak = int(m.get("home_recent_streak") or 0)
                            ctx.away_b2b = "客" in ctx.b2b_tag or "双B2B" in ctx.b2b_tag
                            ctx.home_b2b = "主" in ctx.b2b_tag or "双B2B" in ctx.b2b_tag
                            ctx.mu_margin_blind = float(m["blind_margin"])
                            ctx.mu_total_blind = float(m.get("blind_total") or 170.0)
                            ref_tot = float(ctx.ext_fair_total or ctx.total_line or ctx.mu_total_blind or 170.0)
                            p_sc = math.sqrt(float(np.clip(ref_tot / 170.0, 0.82, 1.22)))
                            ctx.sigma_margin = round(float(lg_base.get("margin_std_prior", 11.8)) * p_sc, 2)
                            ctx.sigma_total = round(float(lg_base.get("total_std_prior", 15.2)) * p_sc, 2)
                            ctx.df_margin = 18.0
                            ctx.df_total = 20.0
                            ctx.mu_margin_cal = (
                                round(0.84 * (-ctx.ext_fair_spread_home) + 0.16 * ctx.mu_margin_blind, 2)
                                if ctx.ext_fair_spread_home is not None
                                else ctx.mu_margin_blind
                            )
                            ctx.mu_total_cal = (
                                round(0.82 * ctx.ext_fair_total + 0.18 * ctx.mu_total_blind, 2)
                                if ctx.ext_fair_total is not None
                                else ctx.mu_total_blind
                            )
                            ctx.data_verified = True
                    contexts_d.append(ctx)

            else:
                # 12-16 与 12-21：使用 jclq_historical_lines.csv + 严格赛前 dk_open_* 初盘（绝不使用收盘盘口！）
                src_mode = "竞彩历史库 + 赛前DK初盘(零终盘泄露)"
                j_rows = jdf_all[jdf_all["match_date"] == md_clean]
                for jr in j_rows.itertuples():
                    if jr.league != "NBA" or not jr.away_abbr or not jr.home_abbr:
                        continue
                    aw, hm = str(jr.away_abbr), str(jr.home_abbr)
                    orow = open_odds_idx.get((md_clean, aw, hm))
                    if orow is None:
                        dt = datetime.strptime(md_clean, "%Y%m%d")
                        for sh in (1, -1):
                            alt = (dt + timedelta(days=sh)).strftime("%Y%m%d")
                            if (alt, aw, hm) in open_odds_idx:
                                orow = open_odds_idx[(alt, aw, hm)]
                                break
                    if orow is None or pd.isna(orow.get("dk_open_spread_home")):
                        continue
                    open_fair_sp = odds_to_fair_spread_home(
                        float(orow["dk_open_spread_home"]),
                        float(orow["dk_open_spread_home_dec"]) if pd.notna(orow.get("dk_open_spread_home_dec")) else None,
                        float(orow["dk_open_spread_away_dec"]) if pd.notna(orow.get("dk_open_spread_away_dec")) else None,
                    )
                    open_fair_tot = (
                        odds_to_fair_total(
                            float(orow["dk_open_total"]),
                            float(orow["dk_open_over_dec"]) if pd.notna(orow.get("dk_open_over_dec")) else None,
                            float(orow["dk_open_under_dec"]) if pd.notna(orow.get("dk_open_under_dec")) else None,
                        )
                        if pd.notna(orow.get("dk_open_total"))
                        else None
                    )
                    open_wp = None
                    if pd.notna(orow.get("dk_open_home_ml_dec")) and pd.notna(orow.get("dk_open_away_ml_dec")):
                        try:
                            open_wp = float(devig_two_way(float(orow["dk_open_home_ml_dec"]), float(orow["dk_open_away_ml_dec"]), method="power").prob_a)
                        except ValueError:
                            pass

                    tip_approx = pd.Timestamp(t_bet_utc + timedelta(hours=11))
                    feat_row = build_single_live_feature_row(
                        home_team=hm, away_team=aw, tipoff_utc=tip_approx, season_end_year=2027,
                        states=states_d, lg_state=lg_state_d,
                        dk_open_spread_home=float(orow["dk_open_spread_home"]),
                        dk_open_total=open_fair_tot,
                    )
                    pred_b = suite_d.predict(feat_row).iloc[0]
                    cal_out = cal_d.predict(
                        np.array([float(pred_b["mu_margin_b"])]),
                        np.array([float(pred_b["sigma_margin_b"])]),
                        np.array([open_fair_sp]),
                        np.array([float(pred_b["mu_total_b"])]),
                        np.array([float(pred_b["sigma_total_b"])]),
                        np.array([open_fair_tot if open_fair_tot is not None else np.nan]),
                        n_books=1,
                        book_std=0.0,
                    )
                    ctx = MatchMarketContext(
                        code=str(jr.code),
                        league="NBA",
                        away_team=str(jr.away_cn),
                        home_team=str(jr.home_cn),
                        tip_cst=str(jr.tip_cst or ""),
                        cutoff_cst=str(jr.cutoff_cst or ""),
                        hours_to_tip=10.0,
                        sf_away_sp=float(jr.sf_away_sp) if pd.notna(jr.sf_away_sp) else None,
                        sf_home_sp=float(jr.sf_home_sp) if pd.notna(jr.sf_home_sp) else None,
                        spread_home=float(jr.spread_home) if pd.notna(jr.spread_home) else None,
                        rfsf_away_sp=float(jr.rfsf_away_sp) if pd.notna(jr.rfsf_away_sp) else None,
                        rfsf_home_sp=float(jr.rfsf_home_sp) if pd.notna(jr.rfsf_home_sp) else None,
                        total_line=float(jr.total_line) if pd.notna(jr.total_line) else None,
                        dxf_over_sp=float(jr.dxf_over_sp) if pd.notna(jr.dxf_over_sp) else None,
                        dxf_under_sp=float(jr.dxf_under_sp) if pd.notna(jr.dxf_under_sp) else None,
                        ext_source="DK_Open",
                        ext_open_spread_home=open_fair_sp,
                        ext_fair_spread_home=open_fair_sp,
                        ext_spread_move=0.0,
                        ext_fair_total=open_fair_tot,
                        ext_home_win_prob=open_wp,
                        ext_n_books=1,
                        mu_margin_blind=round(float(pred_b["mu_margin_b"]), 2),
                        mu_total_blind=round(float(pred_b["mu_total_b"]), 2),
                        mu_margin_cal=round(float(cal_out["mu_margin_c"][0]), 2),
                        sigma_margin=round(float(cal_out["sigma_margin_c"][0]), 2),
                        df_margin=round(float(cal_out["df_margin_c"][0]), 2),
                        mu_total_cal=round(float(cal_out["mu_total_c"][0]), 2),
                        sigma_total=round(float(cal_out["sigma_total_c"][0]), 2),
                        df_total=round(float(cal_out["df_total_c"][0]), 2),
                        away_b2b=float(feat_row["away_b2b"].iloc[0]) >= 0.5,
                        home_b2b=float(feat_row["home_b2b"].iloc[0]) >= 0.5,
                        single_allowed_markets={"SFC"},
                        data_verified=True,
                    )
                    af_n, hf_n = nba_fund_d.get(aw), nba_fund_d.get(hm)
                    _apply_nba_recent_form(ctx, af_n, hf_n)
                    if af_n and hf_n:
                        ctx.fund_summary = f"{af_n['record']}(Net{af_n['net']:+.1f},L8:{af_n['l8']}) @ {hf_n['record']}(Net{hf_n['net']:+.1f},L8:{hf_n['l8']})"
                    contexts_d.append(ctx)

            # 在 100% 未知当日赛果状态下运行 V5.0 选单！
            opt_strict = optimize_tickets_over_min_odds(contexts_d, min_odds=1.70, must_bet=False, exclude_dxf=True)
            opt_must = optimize_tickets_over_min_odds(contexts_d, min_odds=1.70, must_bet=True, exclude_dxf=True)
            top_strict = summarize_top_unique_pick(opt_strict)
            top_must = summarize_top_unique_pick(opt_must)
            portfolio_d = build_disjoint_parlay_portfolio(contexts_d, min_odds=1.70, max_tickets=3, exclude_dxf=True)

            # 提取唯一主推票（优先严格A/B主推或B预案，若当日无满格则取 portfolio 第1顺位或 MustBet 首选）
            prim_tkt = opt_must.get("primary_recommendation")
            locked_legs: List[dict] = []
            eff_odds = 0.0
            channel_lbl = ""
            rec_rmb = 100
            if prim_tkt is not None and prim_tkt.legs:
                eff_odds = float(prim_tkt.effective_odds)
                channel_lbl = str(opt_must.get("verdict"))
                rec_rmb = 200 if (opt_strict.get("primary_recommendation") is not None and prim_tkt.tier == "A") else 100
                for g in prim_tkt.legs:
                    locked_legs.append(
                        {"code": g.code, "matchup": g.matchup, "market": g.market, "pick_code": g.pick_code,
                         "pick_label": g.pick_label, "line": g.line, "sp": g.sp}
                    )
            elif portfolio_d:
                tk0 = portfolio_d[0]
                eff_odds = float(tk0["effective_odds"])
                channel_lbl = str(tk0["channel"])
                rec_rmb = int(tk0.get("recommended_stake_rmb", 100))
                locked_legs = list(tk0["legs"])

            locked_daily_predictions.append(
                {
                    "date": day_str,
                    "md_clean": md_clean,
                    "src_mode": src_mode,
                    "n_on_sale": len(contexts_d),
                    "n_verified": sum(1 for c in contexts_d if c.data_verified),
                    "strict_has_pick": opt_strict.get("primary_recommendation") is not None or bool((opt_strict.get("buy_watchlist") or {}).get("plan_b_anchor_pairs")),
                    "strict_title": top_strict["title"],
                    "channel": channel_lbl,
                    "effective_odds": round(eff_odds, 4),
                    "rec_rmb": rec_rmb,
                    "legs": locked_legs,
                    "portfolio": portfolio_d,
                }
            )

    # ================== 所有盲测预测已 100% 锁定！现在才允许解封完赛比分做核验 ==================
    scores_map, espn_27_live = _fetch_all_actual_scores_after_lock(full_master)

    print("=== V5.0 严格隔离赛果（点时截断重训 + 零未来数据）10个实盘日全量盲测复核结果 ===")
    settled_days = 0
    win_days = 0
    strict_settled = 0
    strict_wins = 0
    leg_total = 0
    leg_wins = 0
    flat_1u_pnl = 0.0
    sized_rmb_stake = 0.0
    sized_rmb_ret = 0.0

    for item in locked_daily_predictions:
        md = item["md_clean"]
        legs = item["legs"]
        leg_strs = []
        all_settled = True
        all_won = True
        for lg in legs:
            sc = scores_map.get((md, lg["code"]))
            if sc is None:
                all_settled = False
                leg_strs.append(f"{lg['code']} {lg['matchup']} {lg['market']} {lg['pick_label']}@{lg['sp']:.2f} [⏳进行中]")
            else:
                aw_p, hm_p = sc
                hit = _grade_leg(lg["pick_code"], lg.get("line"), aw_p, hm_p)
                leg_total += 1
                if hit:
                    leg_wins += 1
                else:
                    all_won = False
                icon = "✅" if hit else "❌"
                leg_strs.append(f"{lg['code']} {lg['matchup']} {lg['market']} {lg['pick_label']}@{lg['sp']:.2f} [{aw_p}-{hm_p} {icon}]")

        if not legs:
            st_lbl = "PASS"
        elif not all_settled:
            st_lbl = "⏳待完赛"
        else:
            settled_days += 1
            if all_won:
                win_days += 1
                flat_1u_pnl += (item["effective_odds"] - 1.0)
                sized_rmb_stake += item["rec_rmb"]
                sized_rmb_ret += round(item["rec_rmb"] * item["effective_odds"], 2)
                st_lbl = f"✅红单 (+{item['effective_odds']-1.0:.2f}U / +{item['rec_rmb']*(item['effective_odds']-1.0):.2f}元)"
            else:
                flat_1u_pnl -= 1.0
                sized_rmb_stake += item["rec_rmb"]
                st_lbl = f"❌黑单 (-1.00U / -{item['rec_rmb']:.2f}元)"
            if item["strict_has_pick"]:
                strict_settled += 1
                if all_won:
                    strict_wins += 1

        print(
            f"[{item['date']}] ({item['src_mode']} | 在售已核{item['n_verified']}/{item['n_on_sale']}场) "
            f"通道={item['channel']} | 建议仓={item['rec_rmb']}元 | 赔率={item['effective_odds']:.2f}x\n"
            f"   👉 V5.0唯一主推: {' × '.join(leg_strs)}  ==>  {st_lbl}"
        )
        if item["date"] == "2026-12-27" and item["portfolio"]:
            print("   --- [2026-12-27 周日大盘日 V5.0 多单互不重叠矩阵盲测结果] ---")
            for tk in item["portfolio"]:
                p_strs = []
                tk_set = True
                tk_win = True
                for plg in tk["legs"]:
                    psc = scores_map.get((md, plg["code"]))
                    if psc is None:
                        tk_set = False
                        p_strs.append(f"{plg['code']} {plg['matchup']} {plg['market']} {plg['pick_label']}@{plg['sp']:.2f}[⏳]")
                    else:
                        ph = _grade_leg(plg["pick_code"], plg.get("line"), psc[0], psc[1])
                        if not ph:
                            tk_win = False
                        p_strs.append(f"{plg['code']} {plg['matchup']} {plg['market']} {plg['pick_label']}@{plg['sp']:.2f}[{psc[0]}-{psc[1]}{'✅' if ph else '❌'}]")
                tk_res = "⏳待完赛" if not tk_set else ("✅红单" if tk_win else "❌黑单")
                print(f"      * {tk['slot_title']} (建议{tk['recommended_stake_rmb']}元, {tk['effective_odds']:.2f}x): {' × '.join(p_strs)} => {tk_res}")

    print("\n=== V5.0 隔离赛果总汇总 ===")
    if settled_days > 0:
        print(f"每日唯一主推(不空仓口径): {win_days}/{settled_days} 红 ({win_days/settled_days*100:.1f}%) | 平注1U净利={flat_1u_pnl:+.2f}U (ROI={flat_1u_pnl/settled_days*100:+.2f}%)")
        print(f"安全垫动态建议仓位口径: 累计投 {sized_rmb_stake:.2f}元 | 回收 {sized_rmb_ret:.2f}元 | 净利={sized_rmb_ret-sized_rmb_stake:+.2f}元 (ROI={(sized_rmb_ret-sized_rmb_stake)/max(sized_rmb_stake,1)*100:+.2f}%)")
    if strict_settled > 0:
        print(f"其中达严格A/B满格或B预案日: {strict_wins}/{strict_settled} 红 ({strict_wins/strict_settled*100:.1f}%)")
    if leg_total > 0:
        print(f"单腿总命中率: {leg_wins}/{leg_total} ({leg_wins/leg_total*100:.1f}%)")
    for k_ep, v_ep in espn_27_live.items():
        if "LAC" in k_ep:
            print(f"LIVE PHI@LAC status: {v_ep}")


if __name__ == "__main__":
    run_isolated_replay()
