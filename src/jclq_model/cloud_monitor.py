"""竞彩篮球云端巡检、差异提醒及公开数据归档。"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import smtplib
import ssl
import time
from datetime import datetime, timedelta, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from jclq_model.cloud_clock import (
    MANUAL_CLOSED_DATE_CST, final_due, hours, in_hours, next_wake, record_scan, save_json, shift_end, resume_at, recent_moves, movement_report,
)
from jclq_model.official import confirm_markets, fetch_board, fetch_pending_finals
from jclq_model.dx_feed import supplement
from jclq_model.publish import publish
from jclq_model.review_alerts import record_and_review
from jclq_model.data_audit import run_audit
from jclq_model.features import build_single_live_feature_row
from jclq_model.fetch_data import run_fetch
from jclq_model.live_predict import (
    CPBAO_URL,
    MASTER_CSV,
    _apply_nba_recent_form,
    _build_nba_team_fundamentals,
    _fit_production_models,
    _load_configs,
    fetch_espn_live_nba,
    fetch_jclq_live_dual_source,
)
from jclq_model.market_monitor import (
    INTRADAY_JSONL,
    archive_jclq_rows_to_history,
    enrich_context_with_euro_asia,
    fetch_500_euro_asian_consensus,
    fetch_multibook_nba_consensus,
    prune_intraday_snapshots,
    record_and_compute_intraday_steam,
)
from jclq_model.player_injury import (
    audit_team_injuries,
    build_player_profiles,
    fetch_live_nba_injuries,
    summarize_injury_coverage,
    sync_season_player_boxscores,
)
from jclq_model.ticket_optimizer import (
    MatchMarketContext,
    RecommendedTicket,
    build_disjoint_parlay_portfolio,
    format_ticket_punch_guide,
    optimize_tickets_over_min_odds,
    summarize_dxf_buy_pick,
    summarize_top_unique_pick,
)

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / "data" / "raw"
STATE_DIR = ROOT_DIR / "data" / "monitor_state"
STATE_JSON = STATE_DIR / "last_monitor_state.json"
CST = timezone(timedelta(hours=8))


def _download_cpbao_snapshots(raw_dir: Path) -> Tuple[Optional[str], Optional[str]]:
    """实时抓取 cpbao 混合过关与单关页面快照；若网络失败返回 (None, None) 以触发 500.com 热备源（绝不静默复用过期旧网页！）。"""
    raw_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    slate_p = raw_dir / "cpbao_live_latest.html"
    try:
        r = requests.get(CPBAO_URL, headers=headers, timeout=15)
        r.raise_for_status()
        if len(r.content) < 2000:
            raise RuntimeError(f"cpbao 响应内容异常偏短 ({len(r.content)} bytes)")
        slate_p.write_bytes(r.content)
    except Exception as exc:
        print(f"[cloud_monitor] 主源 cpbao 实时抓取失败 ({exc})，将自动切换 500.com 热备源...")
        return None, None

    for pt in ("SF", "RFSF", "DXF", "SFC"):
        # 旧单关文件即使存在也不能证明本轮可售。
        target = raw_dir / f"cpbao_single_{pt}.html"
        target.write_bytes(b"")
        try:
            rs = requests.get(
                f"https://www.cpbao.com/jclq/scheme!editNew.action?playType={pt}&passMode=SINGLE",
                headers=headers,
                timeout=12,
            )
            if rs.status_code == 200 and "passMode=SINGLE" in rs.url:
                target.write_bytes(rs.content)
        except Exception:
            pass
    return str(slate_p), str(raw_dir)


def _parse_scan_time_cst(scan_time_str: str) -> datetime:
    s = (scan_time_str or "").replace("CST", "").strip()
    if s:
        try:
            dt = datetime.strptime(s[:19], "%Y-%m-%d %H:%M:%S")
            return dt.replace(tzinfo=CST)
        except Exception:
            pass
    return datetime.now(CST)


def _parse_cutoff_dt_cst(cutoff_str: str, ref_now_cst: datetime) -> Optional[datetime]:
    """解析场次停售时间（支持 `MM-DD HH:MM`、`YYYY-MM-DD HH:MM` 或 `HH:MM`）。"""
    s = (cutoff_str or "").strip()
    if not s:
        return None
    m_full = re.search(r"(\d{4})-(\d{2})-(\d{2})\s+(\d{2}):(\d{2})", s)
    if m_full:
        yr, mo, dd, hh, mi = map(int, m_full.groups())
        return datetime(yr, mo, dd, hh, mi, tzinfo=CST)
    m_md = re.search(r"(\d{2})-(\d{2})\s+(\d{2}):(\d{2})", s)
    if m_md:
        mo, dd, hh, mi = map(int, m_md.groups())
        yr = ref_now_cst.year
        if ref_now_cst.month == 12 and mo == 1:
            yr += 1
        return datetime(yr, mo, dd, hh, mi, tzinfo=CST)
    m_hm = re.search(r"^(\d{2}):(\d{2})$", s)
    if m_hm:
        hh, mi = map(int, m_hm.groups())
        return datetime(ref_now_cst.year, ref_now_cst.month, ref_now_cst.day, hh, mi, tzinfo=CST)
    return None


def compute_minutes_to_today_cutoff(matches: Dict[str, dict], ref_now_cst: datetime) -> Optional[float]:
    """动态识别当日主流场次（优先 NBA）真实停售倒计时（完美兼容工作日 21:36 与周末 22:36/23:00）。"""
    today_cutoffs: List[datetime] = []
    nba_cutoffs: List[datetime] = []
    for m in matches.values():
        cdt = _parse_cutoff_dt_cst(str(m.get("cutoff_cst") or ""), ref_now_cst)
        if cdt is None:
            continue
        # 仅纳入今日即将停售（距今 -15 分钟 ~ +14 小时内）的档期
        diff_min = (cdt - ref_now_cst).total_seconds() / 60.0
        if cdt.date() == ref_now_cst.date() and -15.0 <= diff_min <= 840.0:
            today_cutoffs.append(cdt)
            if m.get("league") == "NBA":
                nba_cutoffs.append(cdt)
    pool = nba_cutoffs if nba_cutoffs else today_cutoffs
    if not pool:
        return None
    target_cutoff = max(pool)
    return round((target_cutoff - ref_now_cst).total_seconds() / 60.0, 1)


def _ticket_signature(tkt: Optional[RecommendedTicket]) -> str:
    if tkt is None:
        return "PASS"
    if tkt.mode == "SFC_DUTCHING" and tkt.sfc_dutch is not None:
        return f"SFC:{tkt.sfc_match_code}:{'+'.join(tkt.sfc_dutch.selections)}"
    legs_s = "|".join(f"{lg.code}:{lg.pick_code}:{lg.line}:{lg.sp:.2f}" for lg in sorted(tkt.legs, key=lambda x: x.code))
    return f"{tkt.mode}:{legs_s}"


def _serialize_ticket(tkt: Optional[RecommendedTicket], verdict: str, pass_reason: str = "") -> dict:
    if tkt is None:
        return {
            "verdict": verdict,
            "signature": "PASS",
            "mode": "PASS",
            "effective_odds": 0.0,
            "tier": "PASS",
            "stake_units": 0.0,
            "joint_prob": 0.0,
            "ev": 0.0,
            "summary": pass_reason or "空仓观望 (0.00U)",
            "punch_guide": "",
            "clv_redline": "",
            "legs": [],
        }
    return {
        "verdict": verdict,
        "signature": _ticket_signature(tkt),
        "mode": tkt.mode,
        "effective_odds": tkt.effective_odds,
        "tier": tkt.tier,
        "stake_units": tkt.stake_units,
        "joint_prob": tkt.joint_prob,
        "ev": tkt.ev,
        "summary": tkt.rationale,
        "punch_guide": format_ticket_punch_guide(tkt),
        "clv_redline": tkt.clv_redline,
        "legs": [
            {
                "code": lg.code,
                "matchup": lg.matchup,
                "market": lg.market,
                "pick_code": lg.pick_code,
                "line": lg.line,
                "pick_label": lg.pick_label,
                "sp": lg.sp,
                "prob": round(lg.model_prob, 4),
                "ev": round(lg.ev, 4),
                "ext_edge": round(lg.ext_edge_pts, 2) if lg.ext_edge_pts is not None else None,
            }
            for lg in tkt.legs
        ],
    }


def _compute_player_injury_diffs(pm: dict, cm: dict) -> List[str]:
    """提取两轮快照间 NBA 全量核心轮换伤停逐人变更列表。"""
    if cm.get("league") != "NBA":
        return []
    if "unknown" in (pm.get("injury_status"), cm.get("injury_status")):
        return []  # 名单缺失不等于复出，恢复抓取也不等于新伤。
    c_map = cm.get("core_injuries")
    p_map = pm.get("core_injuries")
    if isinstance(c_map, dict) and isinstance(p_map, dict):
        all_p_keys = list(dict.fromkeys(list(c_map.keys()) + list(p_map.keys())))
        p_diffs: List[str] = []
        for pk in all_p_keys:
            old_st = p_map.get(pk)
            new_st = c_map.get(pk)
            if old_st == new_st:
                continue
            if old_st and new_st and old_st.startswith("OLD_OUT") and new_st.startswith("OLD_OUT"):
                continue
            if old_st is None and new_st and new_st.startswith("OLD_OUT"):
                continue
            p_diffs.append(f"{pk}: {old_st or '正常出战'} → {new_st or '移出伤病名单(出战)'}")
        return p_diffs
    if cm.get("injury_summary") != pm.get("injury_summary"):
        return [f"由「{pm.get('injury_summary') or '无'}」变为「{cm.get('injury_summary') or '无'}」"]
    return []


def _explain_jclq_spread_or_water_reason(
    pm: dict,
    cm: dict,
    p_diffs: List[str],
    *,
    is_water_only: bool = False,
) -> str:
    """定量归因竞彩让分调盘或调水的微观市场原因（区分伤停驱动、体彩被动补洞、国内散户买歪彩池、海内外共振）。"""
    jc_now = cm.get("jclq_spread")
    jc_prev = pm.get("jclq_spread")
    ext_now = cm.get("ext_fair_spread")
    ext_prev = pm.get("ext_fair_spread")
    if pm.get("ext_sp_source") != cm.get("ext_sp_source"):
        return "两轮外盘让分来源不同，只记录本轮竞彩变化。"
    desp = (ext_now - ext_prev) if (ext_now is not None and ext_prev is not None) else 0.0
    flash_list = cm.get("flash_news") or []

    if p_diffs:
        fl_s = f"；快讯:{flash_list[0]}" if flash_list else ""
        return f"【原因剖析①·球星伤停催化】同期核心伤停变化（{p_diffs[0]}{fl_s}），体彩风控跟随最新出勤预期调整盘赔"
    if flash_list:
        return f"【原因剖析①·赛前实时快讯驱动】最新伤病动态（{flash_list[0]}），触发盘口重估"

    if jc_now is not None and ext_now is not None:
        curr_gap = jc_now - ext_now
        prev_gap = (jc_prev - ext_prev) if (jc_prev is not None and ext_prev is not None) else curr_gap
        if not is_water_only:
            if abs(curr_gap) < abs(prev_gap) - 0.35:
                done_note = "，错价已抹平请勿再追打" if abs(curr_gap) <= 0.85 else f"（剩余线差 {abs(curr_gap):.1f} 分）"
                return (
                    f"【原因剖析⑤·体彩被动追赶美盘补洞】此前竞彩较外盘偏离 {abs(prev_gap):.1f} 分，"
                    f"体彩向多庄共识({ext_now:+.1f})收拢消除敞口{done_note}"
                )
            if abs(curr_gap) > abs(prev_gap) + 0.45 and abs(desp) < 0.55:
                return (
                    f"【原因剖析③·国内散户人气买歪封闭彩池】外盘多庄稳定在 {ext_now:+.1f} 未跟进，"
                    f"属国内资金单边追捧热门方迫使体彩平衡彩池，反而砸出 {abs(curr_gap):.1f} 分反向错价"
                )
            if abs(desp) >= 0.55 and (jc_now - (jc_prev or jc_now)) * desp > 0:
                return f"【原因剖析②·海内外资金同向共振】外盘共识同步移至 {ext_now:+.1f}，机构与彩池资金一致倾斜"
        else:
            if abs(curr_gap) >= 1.2:
                return (
                    f"【原因剖析④·体彩先砍水控赔试探防线】外盘现为 {ext_now:+.1f}（与竞彩差 {abs(curr_gap):.1f} 分），"
                    f"体彩先调水位控制赔付成本，若差价继续扩大极易 15-30 分钟内正式调盘补洞"
                )
            return f"【原因剖析：封闭奖池注额平衡】外盘({ext_now:+.1f})与竞彩基本贴合，属体彩常规平衡双边投注量微调水位"

    return "【原因剖析：体彩封闭奖池常规平衡双边注额波动】"


def _explain_jclq_total_reason(pm: dict, cm: dict, p_diffs: List[str], *, is_water_only: bool = False) -> str:
    """定量归因竞彩大小分调线或调水原因。"""
    jc_now = cm.get("jclq_total")
    jc_prev = pm.get("jclq_total")
    ext_now = cm.get("ext_fair_total")
    ext_prev = pm.get("ext_fair_total")
    if pm.get("ext_tot_source") != cm.get("ext_tot_source"):
        return "两轮外盘总分来源不同，只记录本轮竞彩变化。"
    detot = (ext_now - ext_prev) if (ext_now is not None and ext_prev is not None) else 0.0

    if p_diffs:
        return f"【原因剖析：伤停影响攻防节奏】同期核心伤停变动（{p_diffs[0]}），触发总分预期重估"
    if jc_now is not None and ext_now is not None:
        curr_gap = ext_now - jc_now
        prev_gap = (ext_prev - jc_prev) if (ext_prev is not None and jc_prev is not None) else curr_gap
        if not is_water_only:
            if abs(curr_gap) < abs(prev_gap) - 0.35:
                return f"【原因剖析：体彩跟进美盘补洞】向美盘总分共识({ext_now:.1f})靠拢修正滞后（剩余差 {abs(curr_gap):.1f} 分）"
            if abs(curr_gap) > abs(prev_gap) + 0.45 and abs(detot) < 0.65:
                return f"【原因剖析：国内彩池单边追大/追小买偏】美盘稳定在 {ext_now:.1f} 未动，国内注额失衡把竞彩买出 {abs(curr_gap):.1f} 分错价"
        return f"【原因剖析：对标美盘({ext_now:.1f})与彩池注额分布做赔付平衡（现差 {abs(curr_gap):.1f} 分）】"
    return "【原因剖析：体彩常规平衡大小分双边注额】"


def _explain_us_move_reason(pm: dict, cm: dict, p_diffs: List[str], *, is_total: bool = False) -> str:
    """定量归因美国 6 大庄家共识急动或首次开盘的原因（结合实时伤停、B2B 背靠背疲劳、庄家离散度与竞彩滞后）。"""
    b2b = str(cm.get("b2b_tag") or "")
    n_bk = cm.get("ext_n_tot_books" if is_total else "ext_n_books") or 1
    std_bk = cm.get("ext_tot_book_std" if is_total else "ext_book_std") or 0.0
    if cm.get("ext_tot_source" if is_total else "ext_sp_source") in ("dxvs", "500"):
        return f"本轮汇总 {n_bk} 家外盘，跨庄标准差 {std_bk:.2f}。变动原因待核。"
    flash_list = cm.get("flash_news") or []

    if p_diffs:
        fl_s = f"；快讯:{flash_list[0]}" if flash_list else ""
        return f"【原因剖析①·外盘响应球星伤停突变】受 {p_diffs[0]}{fl_s} 直接催化，{n_bk}家持牌庄迅速重定价"
    if flash_list:
        return f"【原因剖析①·赛前实时快讯先行催化】RotoWire最新快讯（{flash_list[0]}），{n_bk}家外盘抢先调盘"

    if not is_total:
        desp = (cm.get("ext_fair_spread") or 0.0) - (pm.get("ext_fair_spread") or 0.0)
        gap = abs((cm.get("jclq_spread") or 0.0) - (cm.get("ext_fair_spread") or 0.0)) if cm.get("jclq_spread") is not None else 0.0
        if ("客" in b2b and desp < -0.5) or ("主" in b2b and desp > 0.5):
            return (
                f"【原因剖析②·背靠背({b2b})体能折损发酵、外盘先行体彩滞后】{n_bk}家外盘集体向以逸待劳方倾斜"
                f"（跨庄分歧仅 {std_bk:.2f}），当前竞彩滞后 {gap:.1f} 分"
            )
        return (
            f"【原因剖析②·外盘多庄先行变盘、体彩滞后未动】{n_bk}家持牌庄同向移盘（跨庄标准差 {std_bk:.2f}，"
            f"机构大单或首发风声驱动），与竞彩拉开 {gap:.1f} 分滞后空间"
        )

    gap_t = abs((cm.get("ext_fair_total") or 0.0) - (cm.get("jclq_total") or 0.0)) if cm.get("jclq_total") is not None else 0.0
    b2b_note = f"（叠加{b2b}赛程节奏预期）" if b2b else ""
    return f"【原因剖析：美盘多庄同步修正节奏/效率预期{b2b_note}】现与竞彩总分相差 {gap_t:.1f} 分"


def summarize_match_market_diagnosis(m: dict) -> str:
    """为邮件全景表生成每场 NBA 比赛当前的『盘口走势与原因诊断』一句话摘要。"""
    b2b = str(m.get("b2b_tag") or "")
    prefix = f"[{b2b}] " if b2b else ""
    jc_sp = m.get("jclq_spread")
    jc_open = m.get("open_jclq_spread")
    ext_sp = m.get("ext_fair_spread")
    ext_move = m.get("ext_spread_move")

    if ext_sp is None:
        return f"{prefix}本轮缺少可核实的外盘让分"

    parts: List[str] = []
    if jc_open is not None and jc_sp is not None and abs(jc_sp - jc_open) >= 0.5:
        parts.append(f"竞彩初{jc_open:+.1f}→现{jc_sp:+.1f}")
    if ext_move is not None and abs(ext_move) >= 0.5:
        parts.append(f"外盘较初盘动{ext_move:+.1f}")

    if jc_sp is not None:
        gap = jc_sp - ext_sp
        if abs(gap) >= 1.8:
            side_fav = "主队受让/浅让偏优" if gap > 0 else "客队受让/浅让偏优"
            if jc_open is not None and abs(jc_sp - jc_open) >= 1.5 and (ext_move is None or abs(ext_move) < 0.8):
                reason = f"竞彩变动后与外盘相差 {abs(gap):.1f} 分({side_fav})"
            else:
                reason = f"竞彩与外盘相差 {abs(gap):.1f} 分({side_fav})"
        elif abs(gap) >= 0.8:
            low_water = min(m.get("rfsf_away_sp") or 1.70, m.get("rfsf_home_sp") or 1.70)
            if low_water <= 1.66:
                reason = f"差 {abs(gap):.1f} 分，但体彩已压低水({low_water:.2f})提前设防"
            else:
                reason = f"竞彩与外盘相差 {abs(gap):.1f} 分"
        else:
            reason = f"竞彩与外盘接近，差 {abs(gap):.1f} 分"
        parts.append(reason)

    num_b = int(m.get("ext_num_bets") or 0)
    sp_ht = m.get("sp_home_ticket_pct")
    sp_hm = m.get("sp_home_money_pct")
    if num_b >= 500 and sp_ht is not None and sp_hm is not None:
        h_diff = float(sp_hm) - float(sp_ht)
        if abs(h_diff) >= 12.0:
            side_cn = "主队" if h_diff > 0 else "客队"
            t_show = float(sp_ht) if h_diff > 0 else (100.0 - float(sp_ht))
            m_show = float(sp_hm) if h_diff > 0 else (100.0 - float(sp_hm))
            parts.append(f"💰聪明钱向{side_cn}(票{t_show:.0f}%/钱{m_show:.0f}%)")

    return prefix + (" ｜ ".join(parts) if parts else "盘口平稳")


def _visible_pair(state: dict):
    """邮件展示的首选配对。只跟踪两腿和盘口，不因估计胜率或同盘口水位抖动刷屏。"""
    if (state.get("strict") or {}).get("signature", "PASS") != "PASS":
        return None
    watch = state.get("buy_watchlist") or {}
    if not watch.get("ready_single_legs"):
        return None
    for key, name in (("plan_b_anchor_pairs", "B首选"), ("rush_pair_suggestions", "抢盘参考")):
        if not watch.get(key):
            continue
        pair = watch[key][0]
        legs = []
        for prefix in ("leg1_", "leg2_"):
            label = str(pair.get(prefix + "label") or "").split(" @", 1)[0]
            legs.append([pair.get(prefix + "code"), pair.get(prefix + "matchup"),
                         label or pair.get(prefix + "pick_code"), pair.get(prefix + "line")])
        return {"name": name, "legs": legs}
    return None


def _pair_note(pair):
    return pair["name"] + " " + " × ".join(f"{code} {label or ''}".strip()
                                         for code, _, label, _ in pair["legs"])


def _dxf_buy_key(state: Optional[dict]) -> Optional[str]:
    """提取含大小分轨中真正涉及 DXF 达标腿的买点去重签名（忽略同盘口水位微抖，且严禁将未达标抢盘配对或D级凑数单当作大小分买点报警）。"""
    if not state:
        return None
    dxf_ref = state.get("dxf_reference") or {}
    ch_str = str(dxf_ref.get("channel") or "")
    tier_str = str(dxf_ref.get("tier") or "")
    if (
        dxf_ref.get("has_pick")
        and dxf_ref.get("has_dxf")
        and not ch_str.startswith("先手抢盘")
        and tier_str != "D"
    ):
        sig = str(dxf_ref.get("signature") or "").strip()
        if sig and sig != "PASS":
            parts = []
            for seg in sig.split("|"):
                seg_clean = re.sub(r"\s*@\d+(?:\.\d+)?$", "", seg.strip())
                seg_clean = re.sub(r":\d+\.\d{2}$", "", seg_clean)
                parts.append(seg_clean)
            return f"PAIR:{'|'.join(sorted(parts))}"
    dxf_wl = state.get("dxf_watchlist") or {}
    dxf_ready = [
        r for r in (dxf_wl.get("ready_single_legs") or [])
        if isinstance(r, dict) and r.get("market") == "DXF" and r.get("key")
    ]
    if dxf_ready:
        r0 = dxf_ready[0]
        return f"READY:{r0['key']}:{r0.get('line')}"
    return None


def _dxf_buy_note(state: Optional[dict]) -> str:
    if not state:
        return "上一轮大小分买点"
    dxf_ref = state.get("dxf_reference") or {}
    if dxf_ref.get("has_pick") and dxf_ref.get("has_dxf"):
        p_str = f"，预计胜率 {dxf_ref['prob']*100:.1f}%" if dxf_ref.get("prob", 0.0) > 0 else ""
        return f"{dxf_ref.get('channel', '大小分方案')}（{dxf_ref.get('odds', 0.0):.2f}倍{p_str}）：{dxf_ref.get('title', '')}"
    dxf_wl = state.get("dxf_watchlist") or {}
    dxf_ready = [
        r for r in (dxf_wl.get("ready_single_legs") or [])
        if isinstance(r, dict) and r.get("market") == "DXF"
    ]
    if dxf_ready:
        r0 = dxf_ready[0]
        return (
            f"{r0.get('code')} {r0.get('matchup')} {r0.get('market')} {r0.get('pick_label')} "
            f"@{r0.get('sp', 0.0):.2f}（外围优势 {r0.get('ext_edge_pts') or 0.0:+.1f} 分）"
        )
    return "上一轮大小分买点"


def diff_monitor_states(
    prev: Optional[dict],
    curr: dict,
    *,
    buy_only: bool = False,
    final_heartbeat_on_pass: bool = True,
) -> Tuple[List[str], str]:
    """对比前后两次盯盘快照，返回 `(高价值买点异动列表, 邮件标题标签)`。

    - `buy_only=False`（默认）：V4.0 买点狙击沙盘模式（含准买点临门一脚/伤停突变/砍水抢盘/终审简报）；
    - `buy_only=True`（高信噪比买点静默模式）：白天无买点 100% 保持静默！
      仅在 ① 正式买点成型/切换 ② 一缺一铁腿就位/补洞失效 ③ 已出买点紧急撤单 ④ 每晚停售前黄金窗口定心丸终审汇报（每日仅1封）时发信。
    """
    changes: List[str] = []
    curr["last_final_digest_date"] = (prev or {}).get("last_final_digest_date", "")
    scan_dt = _parse_scan_time_cst(str(curr.get("scan_time_cst") or ""))
    due = final_due(scan_dt, prev)
    prior = prev or {}
    same_day = str(prior.get("scan_time_cst") or "")[:10] == scan_dt.date().isoformat()
    if buy_only:
        # 旧快照兼容。发信失败时上层保留原快照，下一轮仍与上次成功通知对照。
        old_pair = prior.get("notified_pair", _visible_pair(prior))
        new_pair = _visible_pair(curr) if curr.get("n_on_sale") else None
        curr["notified_pair"] = new_pair
        old_dxf = prior.get("notified_dxf_key")
        new_dxf = _dxf_buy_key(curr) if curr.get("n_on_sale") else None
        curr["notified_dxf_key"] = new_dxf
        curr["notified_dxf_note"] = _dxf_buy_note(curr) if new_dxf else ""
    if curr.get("n_on_sale", 0) == 0:
        if buy_only and same_day and prior.get("n_on_sale") and (
            old_pair or old_dxf or (prior.get("strict") or {}).get("signature", "PASS") != "PASS"
            or (prior.get("buy_watchlist") or {}).get("ready_single_legs")
        ):
            old_dxf_txt = prior.get("notified_dxf_note") or _dxf_buy_note(prior)
            previous = _pair_note(old_pair) if old_pair else (f"大小分买点({old_dxf_txt})" if old_dxf else "上一轮方案")
            changes.append(f"🚨 本轮未查到在售场次，{previous} 已无法核实，请停止沿用。")
        if buy_only and due and final_heartbeat_on_pass:
            curr["last_final_digest_date"] = scan_dt.date().isoformat()
            changes.append(f"⏰ {scan_dt:%H:%M} 终审，本轮未查到在售场次，暂停推送组合。")
            return changes, "🚨紧急撤单终审" if len(changes) > 1 else "停售前定心丸终审"
        return (changes, "🚨紧急撤单预警") if changes else ([], "")

    prev_m = (prev or {}).get("matches", {})
    curr_m = curr.get("matches", {})
    is_new_slate_day = bool(prev_m) and (len(set(curr_m.keys()) & set(prev_m.keys())) == 0)

    n_nba_curr = sum(1 for m in curr_m.values() if m.get("league") == "NBA")
    use_nba_only = bool(curr.get("nba_only", n_nba_curr >= 4))
    curr_wl = curr.get("buy_watchlist") or {}
    curr_ready = curr_wl.get("ready_single_legs") or []
    curr_sniper = curr_wl.get("sniper_watchlist") or []

    # 首次建档或跨日全新档期上架（避免把昨日已完赛方案误报成“撤单预警”！）
    if not prev or prev.get("n_on_sale", 0) == 0 or is_new_slate_day:
        if buy_only:
            if due and (final_heartbeat_on_pass or curr["strict"]["signature"] != "PASS"):
                # 开机首扫或换盘也要做当晚终审，不把旧档期当作待撤单。
                baseline = {"n_on_sale": curr["n_on_sale"], "matches": curr_m,
                            "strict": {"signature": "PASS"},
                            "last_final_digest_date": curr["last_final_digest_date"]}
                return diff_monitor_states(baseline, curr, buy_only=True,
                                           final_heartbeat_on_pass=final_heartbeat_on_pass)
            if curr["strict"]["signature"] != "PASS":
                changes.append(f"🎯 【正式买点成型】新一轮开盘即出现 V3.7 严格达标主推票：{curr['strict']['summary']}")
                return changes, "🎯正式买点触发"
            if curr_ready:
                r0 = curr_ready[0]
                changes.append(
                    f"🟢 【一缺一铁腿就位·可先手抢盘】{r0['code']} {r0['matchup']} {r0['market']} {r0['pick_label']} "
                    f"@{r0['sp']:.2f} 已100%突破硬门槛（外围优势 {r0.get('ext_edge_pts') or 0.0:+.1f} 分），谨防体彩补洞调盘！"
                )
                return changes, "🟢一缺一抢盘预警"
            if new_dxf:
                if new_dxf.startswith("PAIR:"):
                    changes.append(f"🎯 【大小分买点触发】{_dxf_buy_note(curr)}")
                    return changes, "🎯大小分买点触发"
                changes.append(f"🟢 【大小分一缺一铁腿就位】{_dxf_buy_note(curr)}，静候搭子配对 2串1！")
                return changes, "🟢大小分铁腿就位"
            return [], ""
        changes.append(f"🆕 新一轮竞彩篮球开盘上架：当前在售 {curr['n_on_sale']} 场（其中 NBA {n_nba_curr} 场）")
        if curr["strict"]["signature"] != "PASS":
            changes.append(f"🎯 首扫即发现 V3.6 严格达标主推票：{curr['strict']['summary']}")
        else:
            if curr_ready:
                r0 = curr_ready[0]
                changes.append(
                    f"🟢 首扫已就位 {len(curr_ready)} 条【一缺一】达标铁腿：{r0['code']} {r0['matchup']} "
                    f"{r0['market']} {r0['pick_label']} @{r0['sp']:.2f}（静候第2腿冲线即可配对 2串1）"
                )
            if curr_sniper:
                s0 = curr_sniper[0]
                if s0.get("status") != "WAIT_US_OPEN":
                    changes.append(
                        f"🎯 今日头号准买点靶心：{s0['code']} {s0['matchup']} {s0['pick_label']} @{s0['sp']:.2f} "
                        f"（距买点还差 {s0['shortfall_pts']:.1f} 分 ｜ 触发条件：{s0['trigger_formula']}）"
                    )
                else:
                    changes.append(
                        f"⏳ 今日头号待开盘伏击靶心：{s0['code']} {s0['matchup']} {s0['pick_label']} @{s0['sp']:.2f} "
                        f"（{s0['trigger_formula']}）"
                    )
        return changes, "新盘上架初扫"

    # 1. 核心推荐票状态变化（最高优先级）
    prev_sig = prev.get("strict", {}).get("signature", "PASS")
    curr_sig = curr.get("strict", {}).get("signature", "PASS")
    urgent_withdraw = False
    if prev_sig != curr_sig:
        if prev_sig == "PASS" and curr_sig != "PASS":
            changes.append(f"🎯 【重磅买点成型】新出现 V3.6 严格达标推荐票：{curr['strict']['summary']}")
        elif prev_sig != "PASS" and curr_sig == "PASS":
            urgent_withdraw = True
            changes.append("🚨 【紧急撤单/避险预警】原严格达标票本轮已不再入选，当前严格方案为 PASS，请停止沿用原票。")
        else:
            changes.append(f"🔄 【主推切换】严格主推组合已更新为：{curr['strict']['summary']}")

    if buy_only:
        # 仍保持早盘基准线与市场诊断摘要连续更新，供后续买点邮件与人工查询使用
        for mk, cm in curr_m.items():
            pm = prev_m.get(mk)
            if not pm:
                continue
            if cm.get("open_jclq_spread") is None:
                cm["open_jclq_spread"] = pm.get("open_jclq_spread", pm.get("jclq_spread"))
            if cm.get("open_jclq_total") is None:
                cm["open_jclq_total"] = pm.get("open_jclq_total", pm.get("jclq_total"))
            cm["market_diagnosis"] = summarize_match_market_diagnosis(cm)

        today_tag = scan_dt.date().isoformat()
        mins_to_cutoff = compute_minutes_to_today_cutoff(curr_m, scan_dt)

        prev_wl_bo = prev.get("buy_watchlist") or {}
        prev_ready_bo = {r["key"]: r for r in (prev_wl_bo.get("ready_single_legs") or []) if isinstance(r, dict) and "key" in r}
        curr_ready_bo = {r["key"]: r for r in curr_ready if isinstance(r, dict) and "key" in r}
        ready_added = False
        ready_dropped = False
        if curr_sig == "PASS":
            for rk, r_item in curr_ready_bo.items():
                if rk not in prev_ready_bo:
                    ready_added = True
                    changes.append(
                        f"🟢 【一缺一铁腿就位·可先手抢盘】{r_item['code']} {r_item['matchup']} {r_item['market']} {r_item['pick_label']} "
                        f"@{r_item['sp']:.2f} 已100%突破硬门槛（外围优势 {r_item.get('ext_edge_pts') or 0.0:+.1f} 分），随时可能被体彩补洞调盘！"
                    )
            if prev_sig == "PASS":
                for rk, r_old in prev_ready_bo.items():
                    if rk not in curr_ready_bo:
                        ready_dropped = True
                        changes.append(
                            f"⚠️ 【一缺一铁腿补洞失效】原已就位铁腿 {r_old['code']} {r_old['matchup']} {r_old['pick_label']} 已被体彩调盘或美盘收拢，请勿再追打！"
                        )

        pair_changed = old_pair != new_pair
        if pair_changed and curr_sig == "PASS":
            if old_pair:
                if old_pair["name"] == "B首选" and (not new_pair or new_pair["name"] != "B首选"):
                    urgent_withdraw = True
                changes.append(f"原{_pair_note(old_pair)} 已不再列为首选，请停止沿用原组合。")
            if new_pair:
                changes.append(f"当前{_pair_note(new_pair)}。"
                               + ("第二腿尚未达标，仅供观察。" if new_pair["name"] == "抢盘参考" else ""))

        dxf_changed = old_dxf != new_dxf
        dxf_added = False
        dxf_dropped = False
        if dxf_changed:
            if old_dxf and not new_dxf:
                dxf_dropped = True
                old_dxf_txt = prior.get("notified_dxf_note") or _dxf_buy_note(prior)
                changes.append(f"⚠️ 【大小分买点失效/撤单提醒】原大小分买点 {old_dxf_txt} 本轮已不再达标，请停止沿用。")
            elif not old_dxf and new_dxf:
                dxf_added = True
                if new_dxf.startswith("PAIR:"):
                    changes.append(f"🎯 【大小分买点触发】{_dxf_buy_note(curr)}")
                else:
                    changes.append(f"🟢 【大小分一缺一铁腿就位】{_dxf_buy_note(curr)}，静候搭子配对 2串1！")
            else:
                dxf_added = True
                changes.append(f"🔄 【大小分买点切换】最新大小分达标方案已更新为：{_dxf_buy_note(curr)}")

        if due:
            rem_txt = f"距主档停售约 {mins_to_cutoff:.0f} 分钟" if mins_to_cutoff and mins_to_cutoff > 0 else "请核实各场停售时间"
            if curr_sig != "PASS":
                changes.insert(0, f"⏰ 【{scan_dt.strftime('%H:%M')} 停售前最终买点确认】{rem_txt}，以出票时的盘口和赔率为准。")
                curr["last_final_digest_date"] = today_tag
                return changes, "停售前买点终审"
            if final_heartbeat_on_pass:
                pf_list = curr.get("ticket_portfolio") or []
                pb_pairs = curr_wl.get("plan_b_anchor_pairs") or []
                anc_list = curr_wl.get("safe_ml_anchors") or []
                if pf_list:
                    b_hint = f"；已为你直接定死今晚全部【{len(pf_list)}张 2串1 实票打票单（不用选，逐张照打即可）】"
                elif pb_pairs:
                    b_hint = f"；但已就位【B预案：{pb_pairs[0]['leg1_code']}×{pb_pairs[0]['leg2_code']}={pb_pairs[0]['combined_odds']:.2f}倍】供选投"
                elif anc_list:
                    b_hint = f"；已筛出零背靠背独赢稳胆储备【{anc_list[0]['code']} {anc_list[0]['pick_label']} @{anc_list[0]['sp']:.2f}】"
                else:
                    b_hint = "，本轮没有符合条件的备选组合"
                changes.insert(
                    0,
                    f"⏰ 【{scan_dt.strftime('%H:%M')} 黄金出票点终审方案推送】本轮核查在售 {len(curr_m)} 场，{rem_txt}。"
                    f"当前严格模式无双错价 A 预案{b_hint}！",
                )
                curr["last_final_digest_date"] = today_tag
                return changes, "🚨紧急撤单终审" if urgent_withdraw or ready_dropped or dxf_dropped else "停售前定心丸终审"

        curr["last_final_digest_date"] = prev.get("last_final_digest_date", "")
        if urgent_withdraw:
            return changes, "🚨紧急撤单预警"
        if prev_sig != curr_sig:
            return changes, "🎯正式买点触发"
        if ready_added:
            return changes, "🟢一缺一抢盘预警"
        if ready_dropped:
            return changes, "⚠️一缺一补洞提醒"
        if pair_changed:
            return changes, "配对更新" if new_pair else "配对失效"
        if dxf_added:
            return changes, ("🎯大小分买点触发" if (new_dxf or "").startswith("PAIR:") else "🟢大小分铁腿就位")
        if dxf_dropped:
            return changes, "⚠️大小分买点失效"
        # 只提示有外盘支撑的显著砍水，单纯水位噪声保持静默。
        for key, cm in curr_m.items():
            pm = prev_m.get(key, {})
            if use_nba_only and cm.get("league") != "NBA":
                continue
            line = cm.get("jclq_spread")
            fair = cm.get("ext_fair_spread")
            if line is None or fair is None or line != pm.get("jclq_spread"):
                continue
            home = line > fair
            field = "rfsf_home_sp" if home else "rfsf_away_sp"
            old, new = pm.get(field), cm.get(field)
            if old and new and round(old-new, 2) >= 0.05 and abs(line-fair) >= (2 if new >= 1.70 else 3):
                side = "主" if home else "客"
                changes.append(f"{cm.get('code', key)} 让分{side}赔 {old:.2f}→{new:.2f}，盘口暂未动。仅作变盘提醒，请等待达标信号。")
        if changes:
            return changes, "🔥体彩砍水抢盘警报"
        return [], ""

    # 1B. V3.6 买点沙盘状态跃迁：『一缺一』新铁腿就位 & 准买点闯入 <=0.5 分临门一脚狙击区
    prev_wl = prev.get("buy_watchlist") or {}
    prev_ready_map = {r["key"]: r for r in (prev_wl.get("ready_single_legs") or []) if isinstance(r, dict) and "key" in r}
    curr_ready_map = {r["key"]: r for r in curr_ready if isinstance(r, dict) and "key" in r}
    buy_radar_upgraded = False

    if curr_sig == "PASS":
        for rk, r_item in curr_ready_map.items():
            if rk not in prev_ready_map:
                buy_radar_upgraded = True
                changes.append(
                    f"🟢 [一缺一铁腿就位] {r_item['code']} {r_item['matchup']} {r_item['market']} {r_item['pick_label']} "
                    f"@{r_item['sp']:.2f} 已100%达标（外围优势 {r_item.get('ext_edge_pts') or 0.0:+.1f} 分），静候第2条准买点冲线配对 2串1！"
                )
        if prev_sig == "PASS":
            for rk, r_old in prev_ready_map.items():
                if rk not in curr_ready_map:
                    changes.append(
                        f"⚠️ [一缺一单腿退坡] 原已就位单腿 {r_old['code']} {r_old['matchup']} {r_old['pick_label']} 因盘口收拢暂退回准买点观察区"
                    )

    prev_sniper_map = {s["key"]: s for s in (prev_wl.get("sniper_watchlist") or []) if isinstance(s, dict) and "key" in s}
    for s_item in curr_sniper:
        if not isinstance(s_item, dict):
            continue
        sf_now = s_item.get("shortfall_pts")
        if s_item.get("status") == "SNIPER_NEAR" and sf_now is not None and sf_now <= 0.5:
            p_s = prev_sniper_map.get(s_item["key"])
            prev_sf = p_s.get("shortfall_pts") if (p_s and p_s.get("status") != "WAIT_US_OPEN") else 9.9
            if prev_sf is None or prev_sf > 0.5:
                buy_radar_upgraded = True
                changes.append(
                    f"🎯 [临门一脚准买点预警] {s_item['code']} {s_item['matchup']} {s_item['market']} {s_item['pick_label']} "
                    f"@{s_item['sp']:.2f} 距正式买点仅差 {sf_now:.1f} 分（{s_item['curr_vs_ext']}）！冲线条件：{s_item['trigger_formula']}"
                )

    # 2. 逐场检查（当 NBA >= 4 场启用 nba_only 时，100% 物理屏蔽德篮/西篮/欧篮等非 NBA 小联赛异动垃圾邮件！）
    new_codes = [
        m["code"]
        for mk, m in curr_m.items()
        if mk not in prev_m and (not use_nba_only or m.get("league") == "NBA")
    ]
    if new_codes:
        changes.append(f"➕ 新增开售主力场次：{', '.join(new_codes)}")

    rush_lock_triggered = False
    for mk, cm in curr_m.items():
        pm = prev_m.get(mk)
        if not pm:
            continue
        # 始终维护早盘基准线与市场诊断摘要
        if cm.get("open_jclq_spread") is None:
            cm["open_jclq_spread"] = pm.get("open_jclq_spread", pm.get("jclq_spread"))
        if cm.get("open_jclq_total") is None:
            cm["open_jclq_total"] = pm.get("open_jclq_total", pm.get("jclq_total"))
        cm["market_diagnosis"] = summarize_match_market_diagnosis(cm)

        if use_nba_only and cm.get("league") != "NBA":
            continue

        label = f"{cm['code']} {cm['matchup']}"
        p_diffs = _compute_player_injury_diffs(pm, cm)

        # 2A. 竞彩让分调盘 >= 1.0 分 + “先砍水即将缩盘”抢盘警报 / “升水解锁低门槛”利好（彻底静音 0 错价常规 0.05 调水噪音！）
        sp_line_unchanged = (
            cm.get("jclq_spread") is not None
            and pm.get("jclq_spread") is not None
            and abs(cm["jclq_spread"] - pm["jclq_spread"]) < 0.05
        )
        if cm.get("jclq_spread") is not None and pm.get("jclq_spread") is not None:
            dsp = cm["jclq_spread"] - pm["jclq_spread"]
            if abs(dsp) >= 0.95:
                why_sp = _explain_jclq_spread_or_water_reason(pm, cm, p_diffs, is_water_only=False)
                changes.append(
                    f"🚨 [竞彩调让分] {label}：主让从 {pm['jclq_spread']:+.1f} 调整为 {cm['jclq_spread']:+.1f} ({dsp:+.1f}分) ｜ {why_sp}"
                )

        for k_sp, s_name, is_home_side in [
            ("rfsf_away_sp", "让分客SP", False),
            ("rfsf_home_sp", "让分主SP", True),
        ]:
            if cm.get(k_sp) and pm.get(k_sp) and abs(cm[k_sp] - pm[k_sp]) >= 0.05:
                water_drop = pm[k_sp] - cm[k_sp]
                side_edge = 0.0
                if cm.get("jclq_spread") is not None and cm.get("ext_fair_spread") is not None:
                    raw_eh = cm["jclq_spread"] - cm["ext_fair_spread"]
                    side_edge = raw_eh if is_home_side else (-raw_eh)
                if sp_line_unchanged and water_drop >= 0.05 and side_edge >= 1.5 and cm[k_sp] >= 1.65:
                    rush_lock_triggered = True
                    changes.append(
                        f"🔥 [体彩砍水即将缩盘·抢盘倒计时] {label}：{s_name}从 {pm[k_sp]:.2f} 猛砍至 {cm[k_sp]:.2f} "
                        f"且盘口暂未动（外围仍领先 {side_edge:+.1f} 分） ｜ 【原因剖析】美盘大幅领先迫使体彩先砍水控赔，极可能 15-30 分钟内正式缩盘！"
                    )
                elif sp_line_unchanged and pm[k_sp] < 1.69 and cm[k_sp] >= 1.70 and side_edge >= 1.3:
                    buy_radar_upgraded = True
                    changes.append(
                        f"🟢 [体彩升水解锁标准门槛] {label}：{s_name}从砍水防线 {pm[k_sp]:.2f} 回升至 {cm[k_sp]:.2f} "
                        f"（当前外围优势 {side_edge:+.1f} 分，准入门槛立降 1.0 分至 2.0 分）！"
                    )

        # 2B. 竞彩大小分调线与砍水抢盘检测（静音无错价死盘的 0.05 水位微抖与 <1.5分 平盘微调）
        tot_line_unchanged = (
            cm.get("jclq_total") is not None
            and pm.get("jclq_total") is not None
            and abs(cm["jclq_total"] - pm["jclq_total"]) < 0.05
        )
        if cm.get("jclq_total") is not None and pm.get("jclq_total") is not None:
            dtot = cm["jclq_total"] - pm["jclq_total"]
            curr_t_gap = abs((cm.get("ext_fair_total") or cm["jclq_total"]) - cm["jclq_total"])
            prev_t_gap = abs((pm.get("ext_fair_total") or pm["jclq_total"]) - pm["jclq_total"])
            if abs(dtot) >= 1.45 or (abs(dtot) >= 0.95 and (curr_t_gap >= 1.5 or prev_t_gap >= 1.5 or cm.get("ext_fair_total") is None)):
                why_tot = _explain_jclq_total_reason(pm, cm, p_diffs, is_water_only=False)
                changes.append(
                    f"🚨 [竞彩调总分] {label}：总分线从 {pm['jclq_total']:.1f} 调整为 {cm['jclq_total']:.1f} ({dtot:+.1f}分) ｜ {why_tot}"
                )

        for k_sp, s_name, is_over in [
            ("dxf_over_sp", "大分SP", True),
            ("dxf_under_sp", "小分SP", False),
        ]:
            if cm.get(k_sp) and pm.get(k_sp) and abs(cm[k_sp] - pm[k_sp]) >= 0.05:
                water_drop = pm[k_sp] - cm[k_sp]
                side_edge = 0.0
                if cm.get("jclq_total") is not None and cm.get("ext_fair_total") is not None:
                    raw_et = cm["ext_fair_total"] - cm["jclq_total"]
                    side_edge = raw_et if is_over else (-raw_et)
                if tot_line_unchanged and water_drop >= 0.05 and side_edge >= 2.0 and cm[k_sp] >= 1.65:
                    rush_lock_triggered = True
                    changes.append(
                        f"🔥 [体彩总分砍水即将调线·抢盘警报] {label}：{s_name}从 {pm[k_sp]:.2f} 猛砍至 {cm[k_sp]:.2f} "
                        f"且总分线 {cm['jclq_total']:.1f} 暂未动（外围差 {side_edge:+.1f} 分） ｜ 【原因剖析】体彩已启动砍水防线，即将跟随美盘调高/调低总分线！"
                    )
                elif tot_line_unchanged and pm[k_sp] < 1.69 and cm[k_sp] >= 1.70 and side_edge >= 1.8:
                    buy_radar_upgraded = True
                    changes.append(
                        f"🟢 [体彩总分升水解锁标准门槛] {label}：{s_name}从 {pm[k_sp]:.2f} 回升至 {cm[k_sp]:.2f} "
                        f"（当前外围优势 {side_edge:+.1f} 分，总分准入门槛立降至 2.5 分）！"
                    )

        # 2C. 美盘首次挂牌开盘（仅在开盘裂口 >= 1.5 分或总分裂口 >= 2.0 分时告警，0 裂口贴合开盘静默存档）或外围多庄共识急动
        same_sp = pm.get("ext_sp_source") == cm.get("ext_sp_source")
        same_tot = pm.get("ext_tot_source") == cm.get("ext_tot_source")
        if pm.get("ext_fair_spread") is None and cm.get("ext_fair_spread") is not None:
            jc_s = cm.get("jclq_spread")
            gap_open = (jc_s - cm["ext_fair_spread"]) if jc_s is not None else 0.0
            tot_gap_open = (
                abs((cm.get("ext_fair_total") or 0.0) - cm["jclq_total"])
                if (cm.get("jclq_total") is not None and cm.get("ext_fair_total") is not None)
                else 0.0
            )
            if abs(gap_open) >= 1.5 or tot_gap_open >= 2.0:
                b2b_s = f"（涉{cm.get('b2b_tag')}赛程与最新伤停定价）" if cm.get("b2b_tag") else ""
                gap_verdict = (
                    f"一开盘即与竞彩({jc_s:+.1f})产生 {abs(gap_open):.1f} 分显著裂口！"
                    if abs(gap_open) >= 1.5
                    else f"总分首开与竞彩({cm.get('jclq_total')})产生 {tot_gap_open:.1f} 分显著裂口！"
                )
                headline = ("美盘正式开盘落位" if cm.get("league") == "NBA" and
                            cm.get("ext_sp_source") in ("US", None) else "外盘报价可用")
                changes.append(
                    f"🆕 [{headline}] {label} 本轮 {cm.get('ext_n_books', 0)} 家主队让分 {cm['ext_fair_spread']:+.1f} / "
                    f"总分 {cm.get('ext_fair_total') or '-'} ｜ 【原因剖析】本轮首次取得有效让分{b2b_s}，{gap_verdict}"
                )
        elif same_sp and cm.get("ext_fair_spread") is not None and pm.get("ext_fair_spread") is not None:
            desp = cm["ext_fair_spread"] - pm["ext_fair_spread"]
            if abs(desp) >= 0.95:
                why_us = _explain_us_move_reason(pm, cm, p_diffs, is_total=False)
                changes.append(
                    f"📈 [外盘让分异动] {label} 公允让分从 {pm['ext_fair_spread']:+.1f} 移至 {cm['ext_fair_spread']:+.1f} "
                    f"({desp:+.1f}分，当前竞彩 {cm['jclq_spread']}) ｜ {why_us}"
                )

        if same_tot and cm.get("ext_fair_total") is not None and pm.get("ext_fair_total") is not None:
            detot = cm["ext_fair_total"] - pm["ext_fair_total"]
            curr_tg = abs(cm["ext_fair_total"] - (cm.get("jclq_total") or cm["ext_fair_total"]))
            prev_tg = abs(pm["ext_fair_total"] - (pm.get("jclq_total") or pm["ext_fair_total"]))
            if abs(detot) >= 1.95 or (abs(detot) >= 1.45 and (curr_tg >= 1.8 or prev_tg >= 1.8)):
                why_ust = _explain_us_move_reason(pm, cm, p_diffs, is_total=True)
                changes.append(
                    f"📈 [外盘总分异动] {label} 公允总分从 {pm['ext_fair_total']:.1f} 移至 {cm['ext_fair_total']:.1f} "
                    f"({detot:+.1f}分，当前竞彩 {cm['jclq_total']}) ｜ {why_ust}"
                )

        # 2D. 未砍水正向让分错价 (>=1.8分) 与 未砍水大小分错价 (>=2.2分) 突破预警
        if (same_sp or pm.get("ext_fair_spread") is None) and (cm.get("best_unslashed_rfsf_edge") or 0.0) >= 1.8 and (pm.get("best_unslashed_rfsf_edge") or 0.0) < 1.8:
            changes.append(
                f"💎 [新让分错价浮现] {label}：未砍水让分正向滞后突破 {cm['best_unslashed_rfsf_edge']:+.1f} 分！"
            )
        if (same_tot or pm.get("ext_fair_total") is None) and (cm.get("best_unslashed_dxf_edge") or 0.0) >= 2.2 and (pm.get("best_unslashed_dxf_edge") or 0.0) < 2.2:
            changes.append(
                f"💎 [新总分错价浮现] {label}：未砍水大小分正向滞后突破 {cm['best_unslashed_dxf_edge']:+.1f} 分！"
            )

        # 2E. NBA 全量核心轮换伤停逐人比对
        if cm["league"] == "NBA" and p_diffs:
            if isinstance(cm.get("core_injuries"), dict) and isinstance(pm.get("core_injuries"), dict):
                changes.append(f"🏥 [球星伤停突变] {label}：{'；'.join(p_diffs)}")
            else:
                changes.append(f"🏥 [伤停状态变更] {label}：{p_diffs[0]}")

    today_tag = scan_dt.date().isoformat()
    mins_to_cutoff = compute_minutes_to_today_cutoff(curr_m, scan_dt)
    if due:
        rem_txt = f"{int(round(mins_to_cutoff))} 分钟" if mins_to_cutoff is not None else "不足 30 分钟"
        changes.insert(0, f"⏰ 【{scan_dt.strftime('%H:%M')} 停售前黄金窗口终审定稿】距今日主档停售仅剩约 {rem_txt}！")
        curr["last_final_digest_date"] = today_tag
        return changes, ("🚨紧急撤单终审" if urgent_withdraw else "停售前终审定稿")

    curr["last_final_digest_date"] = prev.get("last_final_digest_date", "")
    if urgent_withdraw:
        tag = "🚨紧急撤单预警"
    elif prev_sig != curr_sig:
        tag = "🎯正式买点触发"
    elif rush_lock_triggered:
        tag = "🔥体彩砍水抢盘警报"
    elif buy_radar_upgraded:
        tag = "🎯准买点狙击预警"
    elif changes:
        tag = "主力盘口与伤停异动"
    else:
        tag = ""
    return changes, tag


def _coverage_warnings(curr: dict) -> List[str]:
    notes = []
    games = curr.get("n_on_sale", 0)
    verified = (curr.get("coverage") or {}).get("official")
    if games and verified == 0:
        notes.append("官方未核实，暂停单关。第三方过关报价仅供核查，请以实际开售和票面为准。")
    elif games and verified is not None and verified < games:
        notes.append(f"官方仅核对 {verified}/{games} 场，未核实场次的第三方报价仅供核查。")
    health = curr.get("source_health") or {}
    dx = health.get("dxvs") or {}
    if games and dx.get("quoted"):
        notes.append(f"大象比分有 {dx['quoted']}/{games} 场至少一项竞彩报价与主表相符，"
                     f"另有 {dx['conflicts']} 项不同或不完整。第三方单关标记仅作核对。")
    if health.get("injury_unknown"):
        notes.append(f"NBA 有 {health['injury_unknown']} 场伤停资料未核全，仍可能有临场变动。")
    if health.get("conflicts"):
        notes.append(f"数据源差异记录 {health['conflicts']}，请复核盘口和赔率。")
    return notes


def _external_summary(m):
    parts = []
    for label, key, src, count, fmt in (
        ("让", "ext_fair_spread", "ext_sp_source", "ext_n_books", "+.1f"),
        ("总", "ext_fair_total", "ext_tot_source", "ext_n_tot_books", ".1f"),
        ("主胜", "ext_home_win_prob", "ext_wp_source", "ext_n_wp_books", ".1%"),
    ):
        if m.get(key) is None:
            continue
        source = {"dxvs": "大象比分", "500": "500", "US": "美盘"}.get(m.get(src), "外盘")
        books = f" {m[count]}家" if m.get(count) else ""
        parts.append(f"{label} {m[key]:{fmt}} ({source}{books})")
    return " / ".join(parts) or "待核"


def _build_email_html(curr: dict, changes: List[str], tag: str) -> Tuple[str, str, str]:
    """构建手机端清晰易读的 HTML + 纯文本双格式盯盘邮件（V3.6 明确可能买点狙击沙盘版）。"""
    strict = curr["strict"]
    mb = curr["must_bet"]
    src_note = curr.get("jclq_source", "cpbao.com")
    wl = curr.get("buy_watchlist") or {}
    ready_legs = wl.get("ready_single_legs") or []
    sniper_list = wl.get("sniper_watchlist") or []
    rush_pairs = wl.get("rush_pair_suggestions") or []
    plan_b_pairs = wl.get("plan_b_anchor_pairs") or []
    safe_anchors = wl.get("safe_ml_anchors") or []
    portfolio = curr.get("ticket_portfolio") or []
    is_ticket_time_email = ("终审" in tag) or (tag == "手动巡检")
    show_portfolio_box = bool(portfolio) and (is_ticket_time_email or strict["signature"] != "PASS")
    warnings = _coverage_warnings(curr)
    warning_html = "".join(
        f'<p style="color:#9a3412;background:#fff7ed;padding:8px;"><b>{html.escape(w)}</b></p>' for w in warnings
    )

    # 邮件标题直击当前买点进度；到了黄金出票点终审时直接标明定死几张实票照单直打！
    dxf_ref_head = curr.get("dxf_reference") or {}
    has_dxf_buy = bool(dxf_ref_head.get("has_pick") and dxf_ref_head.get("has_dxf"))
    if strict["signature"] != "PASS":
        subject_verdict = f"✅正式买点 {strict['mode']} ({strict['effective_odds']:.2f}x)"
    elif is_ticket_time_email and portfolio:
        subject_verdict = f"🎟️直接照单打票！今晚共定死{len(portfolio)}张2串1实票"
    elif ready_legs:
        subject_verdict = f"严格PASS | 🟢已就位{len(ready_legs)}腿(一缺一)"
    elif has_dxf_buy:
        subject_verdict = f"主轨PASS | 🎯大小分买点已就位({dxf_ref_head.get('odds', 0.0):.2f}x)"
    elif sniper_list and sniper_list[0].get("status") != "WAIT_US_OPEN":
        subject_verdict = f"严格PASS | 🎯头号准买点差{sniper_list[0]['shortfall_pts']:.1f}分"
    else:
        subject_verdict = "严格PASS观望"
    if warnings:
        subject_verdict = "资料待核 | " + subject_verdict
    subject = f"【竞彩篮球盯盘·{tag}】{subject_verdict} ({curr['scan_time_cst'][:16]})"

    # 常规盘中预警保持高纪律：早盘（距停售 >3 小时）绝不提前输出非严格应急打票条；仅晚间临盘或黄金出票点终审才兜底展示 MustBet 首选！
    min_to_cut = curr.get("minutes_to_today_cutoff")
    is_early_preview = isinstance(min_to_cut, (int, float)) and float(min_to_cut) > 180.0 and not is_ticket_time_email
    mb_ev = float(mb.get("ev", 0.0) or 0.0)
    show_mb_box = (
        strict["signature"] == "PASS"
        and mb["signature"] != "PASS"
        and not is_early_preview
        and (mb_ev >= -0.045 or (is_ticket_time_email and not show_portfolio_box))
    )

    txt_lines = [
        f"=== 竞彩篮球云端盯盘 ({curr['scan_time_cst']}) ===",
        f"当前在售：{curr['n_on_sale']} 场 | 竞彩数据源：{src_note}",
        *warnings,
        "",
        "【一、本次触发异动明细】",
    ]
    for c in changes:
        txt_lines.append(f"  * {c}")
    txt_lines.extend(["", "【二、严格模式当前决策】"])
    if strict["signature"] != "PASS":
        txt_lines.append(f"  ✅ 正式方案：{strict['tier']}级 ({strict['stake_units']:.2f}U) | 赔率 {strict['effective_odds']:.2f}x | 模型估计 EV {strict['ev']:+.2%} | {strict['summary']}")
        txt_lines.append(f"  {strict['punch_guide']}")
        txt_lines.append(f"  撤单红线：{strict['clv_redline']}")
    else:
        txt_lines.append(f"  🛑 严格双错价门槛状态 (PASS · 0.00U)：{strict['summary']}")

    if show_portfolio_box:
        txt_lines.extend([
            "",
            f"【🧾 今晚最终直出打票清单（不用你选！一共就打下面这 {len(portfolio)} 张 2串1 实票，场次互不重叠）】",
        ])
        for tk in portfolio:
            txt_lines.append(
                f"  ★ {tk['slot_title']} [{tk['channel']}]："
                f"赔率 {tk['effective_odds']:.2f}x ｜ 预计命中率 {tk['joint_prob']*100:.1f}%"
            )
            for lg_d in tk["legs"]:
                txt_lines.append(
                    f"    - [{lg_d['league']}] {lg_d['code']} {lg_d['matchup']} → {lg_d['market']} {lg_d['pick_label']} @{lg_d['sp']:.2f} "
                    f"(单腿胜率 {lg_d['prob']*100:.1f}% ｜ {lg_d['ext_vs_jclq']} ｜ {lg_d['fund_note']})"
                )
                if lg_d.get("audit_line"):
                    txt_lines.append(f"      🔍 自动双审：{lg_d['audit_line']}")
            txt_lines.append(
                f"    {tk['punch_guide']} ｜ 买50元奖金={tk['payout_50']:.2f}元 / 买100元奖金={tk['payout_100']:.2f}元"
            )
            if tk.get("stake_rule_note"):
                txt_lines.append(f"    💰 仓位风控：{tk['stake_rule_note']}")
            txt_lines.append(f"    撤单红线：{tk['clv_redline']}")

    txt_lines.extend(["", "【三、🎯 今日明确可能买点狙击沙盘（何时出手一目了然）】"])
    if ready_legs:
        txt_lines.append("  [🟢 已100%达标就位单腿（一缺一待配对）]")
        for r in ready_legs:
            txt_lines.append(
                f"    - {r['code']} {r['matchup']} → {r['market']} {r['pick_label']} @{r['sp']:.2f} "
                f"(外围优 {r.get('ext_edge_pts') or 0.0:+.1f}分 / 胜率 {r['model_prob']*100:.1f}%) ｜ {r['status_note']}"
            )
        if rush_pairs and strict["signature"] == "PASS":
            rp = rush_pairs[0]
            txt_lines.append(
                f"    ⚡ [防补洞先手抢盘最优配对 · 第二腿未达标，仅供观察]：{rp['leg1_code']} {rp['leg1_label']} × "
                f"{rp['leg2_code']} {rp['leg2_label']} = {rp['combined_odds']:.2f}倍 "
                f"(50元奖金={rp['payout_50']:.2f}元 / 100元奖金={rp['payout_100']:.2f}元)"
            )
        if plan_b_pairs and strict["signature"] == "PASS":
            pb = plan_b_pairs[0]
            txt_lines.append(
                f"    🛡️ [B预案 · 主腿 × 独赢搭子]：{pb['leg1_code']} {pb['leg1_label']} × "
                f"{pb['leg2_code']} {pb['leg2_label']} = {pb['combined_odds']:.2f}倍 "
                f"(搭子估计胜率{pb['leg2_win_prob']*100:.1f}% ｜ 50元奖金={pb['payout_50']:.2f}元 / 100元奖金={pb['payout_100']:.2f}元)"
            )
    elif not (is_ticket_time_email and show_portfolio_box) and safe_anchors and strict["signature"] == "PASS":
        anc0 = safe_anchors[0]
        txt_lines.append(
            f"  [🛡️ B预案独赢候选]：{anc0['code']} {anc0['matchup']} "
            f"{anc0['pick_label']} @{anc0['sp']:.2f} (估计胜率{anc0['true_win_prob']*100:.1f}% ｜ {anc0['reason']})"
        )
    if sniper_list:
        txt_lines.append("  [🎯 重点盯防可能买点 & 白纸黑字触发价格线]")
        for idx, s in enumerate(sniper_list, 1):
            gap_str = (
                f"距买点差 {s['shortfall_pts']:.1f} 分 (进度{s['progress_pct']}%)"
                if s.get("status") != "WAIT_US_OPEN"
                else "⏳ 待下午美盘首开定锚"
            )
            txt_lines.append(
                f"    #{idx} {s['code']} {s['matchup']} → 【{s['market']} {s['pick_label']} @{s['sp']:.2f}】({s['curr_vs_ext']}) ｜ {gap_str}"
            )
            txt_lines.append(f"       👉 明确买点触发线：{s['trigger_formula']}")
            txt_lines.append(f"       ⚡ 催化关注：{s['catalyst_note']}")
    if not ready_legs and not sniper_list and strict["signature"] == "PASS":
        txt_lines.append("  * 当前没有可展示的候选，缺失的市场数据不作判断。")

    if show_mb_box:
        txt_lines.extend([
            "",
            f"【四、应急参考，不计入正式方案（模型估计 EV {mb_ev:+.1%}）】",
            f"  💡 备选方案：赔率 {mb['effective_odds']:.2f}x | {mb['summary']}",
            f"  {mb['punch_guide']}",
        ])

    dxf_ref = curr.get("dxf_reference") or {}
    main_up = curr.get("main_unique_pick") or {}
    if dxf_ref:
        txt_lines.append("")
        if not dxf_ref.get("has_pick"):
            txt_lines.append("【附：含大小分全玩法参考版（仅供参考·不作主推）】同样为 PASS 空仓观望。")
        elif main_up and dxf_ref.get("signature") == main_up.get("signature"):
            txt_lines.append("【附：含大小分全玩法参考版（仅供参考·不作主推）】与主轨首选一致，无大小分入选。")
        else:
            txt_lines.append(
                f"【🎯 大小分买点方案（含大小分参考版 · 已达 >=2.5分 硬门槛）】({dxf_ref.get('channel')} · {dxf_ref.get('odds', 0.0):.2f}倍) {dxf_ref.get('title')}"
            )
            if dxf_ref.get("punch_guide"):
                txt_lines.append(f"  参考按键：{dxf_ref.get('punch_guide')}")

    chg_li = "".join(f"<li style='margin:6px 0;'>{html.escape(c)}</li>" for c in changes)
    if strict["signature"] != "PASS":
        legs_html = "".join(
            f"<li><b>{html.escape(lg['code'])} {html.escape(lg['matchup'])}</b> → "
            f"<span style='color:#b91c1c;font-weight:bold;'>{html.escape(lg['market'])} {html.escape(lg['pick_label'])} @ {lg['sp']:.2f}</span> "
            f"(胜率 {lg['prob']*100:.1f}%, 外围差 {lg['ext_edge'] if lg['ext_edge'] is not None else '-'} 分)</li>"
            for lg in strict["legs"]
        )
        strict_box = f"""
        <div style="background:#ecfdf5;border-left:5px solid #059669;padding:12px 16px;margin:14px 0;border-radius:6px;">
          <h3 style="margin:0 0 8px 0;color:#065f46;">⭐ 正式方案（{strict['tier']} 级 · {strict['stake_units']:.2f}U · {strict['effective_odds']:.2f} 倍 · 模型估计 EV {strict['ev']:+.2%}）</h3>
          <ul style="margin:6px 0;padding-left:20px;">{legs_html}</ul>
          <p style="margin:8px 0;background:#fff7ed;padding:8px 10px;border:1px dashed #ea580c;border-radius:4px;color:#9a3412;font-size:14px;">
            {html.escape(strict['punch_guide'])}
          </p>
          <p style="margin:4px 0;font-size:12px;color:#374151;"><b>撤单红线：</b>{html.escape(strict['clv_redline'])}</p>
        </div>
        """
    elif is_ticket_time_email and show_portfolio_box:
        strict_box = ""
    else:
        strict_box = f"""
        <div style="background:#fef2f2;border-left:5px solid #dc2626;padding:12px 16px;margin:14px 0;border-radius:6px;">
          <h3 style="margin:0 0 6px 0;color:#991b1b;">🛑 当前时刻决策：暂未成单，空仓等待下方买点触发（PASS · 0.00U）</h3>
          <p style="margin:0;font-size:13px;color:#374151;">{html.escape(strict['summary'])}</p>
        </div>
        """

    # 构建 V3.6 核心组件：🎯 今日明确可能买点狙击沙盘 HTML（出票时刻已有直出实票清单时隐藏冗余预案框，避免选择干扰！）
    ready_html = ""
    if not (is_ticket_time_email and show_portfolio_box) and ready_legs and strict["signature"] == "PASS":
        r_items_html = "".join(
            f"<li style='margin:6px 0;'>"
            f"<b>{html.escape(r['code'])} {html.escape(r['matchup'])}</b> → "
            f"<span style='color:#047857;font-weight:bold;'>{html.escape(r['market'])} {html.escape(r['pick_label'])} @ {r['sp']:.2f}</span> "
            f"（外围已领先 <b>{r.get('ext_edge_pts') or 0.0:+.1f} 分</b> ≥ 门槛 {r.get('req_edge_pts', 2.0):.1f} 分，单腿胜率 {r['model_prob']*100:.1f}%）"
            f"<br><span style='font-size:12px;color:#065f46;'>{html.escape(r['status_note'])} ｜ 预备按键：{html.escape(r['button_guide'])}</span>"
            f"</li>"
            for r in ready_legs
        )
        plan_b_box = (
            f"<div style='margin-top:8px;background:#f0fdf4;padding:9px 12px;border:2px solid #15803d;border-radius:4px;font-size:13px;color:#14532d;'>"
            f"<b>⭐ 【当前唯一主推方案 · B预案】（一缺一错价主腿 × 零B2B硬基本面不让分独赢稳胆 · {plan_b_pairs[0]['combined_odds']:.2f} 倍 · {plan_b_pairs[0].get('recommended_tier', 'B')}级 {plan_b_pairs[0].get('recommended_stake_units', 0.5):.2f}U）：</b><br>"
            f"<span style='color:#b91c1c;font-weight:bold;'>{html.escape(plan_b_pairs[0].get('stake_cap_note', ''))}</span><br>"
            f"• 主腿（盘口错价）：{html.escape(plan_b_pairs[0]['leg1_button'])}<br>"
            f"• 独赢搭子（估计胜率 {plan_b_pairs[0]['leg2_win_prob']*100:.1f}%）：{html.escape(plan_b_pairs[0]['leg2_button'])}<br>"
            f"<span style='font-size:12px;color:#166534;'>依据：{html.escape(plan_b_pairs[0]['leg2_reason'])}</span><br>"
            f"• <b>奖金防呆校验码：投 50元(25倍) = <code>{plan_b_pairs[0]['payout_50']:.2f} 元</code> ｜ 投 100元(50倍) = <code>{plan_b_pairs[0]['payout_100']:.2f} 元</code></b></div>"
            if plan_b_pairs
            else ""
        )
        rush_pair_box = ""
        if rush_pairs:
            rp = rush_pairs[0]
            gtd_tag = f"我方GTD估计敞口 {rp['leg2_my_gtd_pts']:.1f}分"
            rush_title = f"💡 防体彩补洞抢盘参考 · 第二腿未达标，仅供观察（{gtd_tag} · {rp['combined_odds']:.2f} 倍）"
            rush_pair_box = (
                f"<div style='margin-top:8px;background:#fff7ed;padding:9px 12px;border:1px dashed #ea580c;border-radius:4px;font-size:13px;color:#9a3412;'>"
                f"<b>{rush_title}</b><br>"
                f"• 第一腿（已达标）：{html.escape(rp['leg1_button'])}<br>"
                f"• 第二腿（最稳准买点，仅差 {rp['leg2_shortfall_pts']:.1f} 分）：{html.escape(rp['leg2_button'])}<br>"
                f"• <b>奖金防呆校验码：投 50元(25倍) = <code>{rp['payout_50']:.2f} 元</code> ｜ 投 100元(50倍) = <code>{rp['payout_100']:.2f} 元</code></b>"
                f"</div>"
            )
        ready_html = f"""
        <div style="background:#ecfdf5;border:1px solid #6ee7b7;border-left:5px solid #10b981;padding:10px 14px;margin:12px 0;border-radius:6px;">
          <b style="color:#065f46;font-size:14px;">🟢 已100%达标就位单腿（【一缺一】铁腿，谨防体彩随时调盘补洞）：</b>
          <ul style="margin:6px 0 0 0;padding-left:20px;font-size:13px;color:#1f2937;">{r_items_html}</ul>
          {plan_b_box}
          {rush_pair_box}
        </div>
        """
    elif not (is_ticket_time_email and show_portfolio_box) and safe_anchors and strict["signature"] == "PASS":
        anc0 = safe_anchors[0]
        ready_html = f"""
        <div style="background:#f0f9ff;border:1px solid #bae6fd;border-left:5px solid #0284c7;padding:9px 14px;margin:12px 0;border-radius:6px;font-size:13px;color:#0c4a6e;">
          <b>🛡️ 今日硬基本面独赢稳胆储备（零背靠背·待任一NBA主腿冲线即可配对 B预案 ≥1.50x）：</b>
          <b>{html.escape(anc0['code'])} {html.escape(anc0['matchup'])} → {html.escape(anc0['pick_label'])} @ {anc0['sp']:.2f}</b>
          （估计胜率 <b>{anc0['true_win_prob']*100:.1f}%</b> ｜ {html.escape(anc0['reason'])}）
        </div>
        """

    sniper_html = ""
    if sniper_list:
        s_rows = []
        for s in sniper_list:
            st = s.get("status")
            if st == "SNIPER_NEAR":
                badge = f"<span style='background:#dc2626;color:#fff;padding:2px 6px;border-radius:4px;font-size:11px;font-weight:bold;'>🔥临门一脚 差{s['shortfall_pts']:.1f}分</span>"
            elif st == "WAIT_US_OPEN":
                badge = "<span style='background:#7c3aed;color:#fff;padding:2px 6px;border-radius:4px;font-size:11px;'>⏳待美盘首开伏击</span>"
            else:
                badge = f"<span style='background:#d97706;color:#fff;padding:2px 6px;border-radius:4px;font-size:11px;'>差 {s['shortfall_pts']:.1f} 分 ({s['progress_pct']}%)</span>"

            edge_info = (
                f"{html.escape(s['curr_vs_ext'])}<br>"
                f"<span style='color:#4b5563;font-size:11px;'>现优 {s['current_edge_pts']:+.1f} 分 / 准入门槛 {s['req_edge_pts']:.1f} 分</span>"
                if s.get("current_edge_pts") is not None
                else f"{html.escape(s['curr_vs_ext'])}<br><span style='color:#6d28d9;font-size:11px;'>准入门槛 {s['req_edge_pts']:.1f} 分</span>"
            )
            s_rows.append(
                f"<tr>"
                f"<td style='padding:7px;border:1px solid #fde68a;'>"
                f"<b>{html.escape(s['code'])} {html.escape(s['matchup'])}</b><br>"
                f"<span style='color:#b45309;font-weight:bold;'>{html.escape(s['market'])} {html.escape(s['pick_label'])} @ {s['sp']:.2f}</span>"
                f"</td>"
                f"<td style='padding:7px;border:1px solid #fde68a;font-size:12px;'>{edge_info}</td>"
                f"<td style='padding:7px;border:1px solid #fde68a;white-space:nowrap;text-align:center;'>{badge}</td>"
                f"<td style='padding:7px;border:1px solid #fde68a;font-size:12px;'>"
                f"<b style='color:#991b1b;'>{html.escape(s['trigger_formula'])}</b><br>"
                f"<span style='color:#4b5563;font-size:11px;'>⚡ 催化：{html.escape(s['catalyst_note'])}</span>"
                f"</td>"
                f"</tr>"
            )
        sniper_html = f"""
        <div style="background:#fffbeb;border:1px solid #fcd34d;border-left:5px solid #f59e0b;padding:12px 14px;margin:14px 0;border-radius:6px;">
          <h3 style="margin:0 0 6px 0;color:#92400e;font-size:15px;">🎯 今日明确可能买点狙击沙盘（满足触发条件云端将立即发信提醒出单）</h3>
          <table style="border-collapse:collapse;width:100%;font-size:13px;background:#ffffff;">
            <thead>
              <tr style="background:#fef3c7;text-align:left;color:#78350f;">
                <th style="padding:6px;border:1px solid #fde68a;">潜在买点方向</th>
                <th style="padding:6px;border:1px solid #fde68a;">当前竞彩 vs 美盘</th>
                <th style="padding:6px;border:1px solid #fde68a;text-align:center;">距买点差距</th>
                <th style="padding:6px;border:1px solid #fde68a;">👉 白纸黑字买点触发红线 & 催化剂</th>
              </tr>
            </thead>
            <tbody>{''.join(s_rows)}</tbody>
          </table>
        </div>
        """
    elif not ready_legs and strict["signature"] == "PASS":
        sniper_html = """
        <div style="background:#f9fafb;border:1px solid #e5e7eb;padding:10px 14px;margin:12px 0;border-radius:6px;font-size:13px;color:#4b5563;">
          🎯 <b>买点狙击沙盘：</b>本轮无可展示的候选，缺失的市场数据不作判断。
        </div>
        """

    portfolio_html = ""
    if show_portfolio_box:
        cards_html = []
        for tk in portfolio:
            t_legs_li = "".join(
                f"<li style='margin:5px 0;'>"
                f"<span style='background:#e0f2fe;color:#0369a1;padding:1px 6px;border-radius:3px;font-size:11px;font-weight:bold;'>{html.escape(lg_d['league'])}</span> "
                f"<b>{html.escape(lg_d['code'])} {html.escape(lg_d['matchup'])}</b> → "
                f"<span style='color:#b91c1c;font-weight:bold;'>{html.escape(lg_d['market'])} {html.escape(lg_d['pick_label'])} @ {lg_d['sp']:.2f}</span> "
                f"（预计胜率 <b>{lg_d['prob']*100:.1f}%</b> ｜ {html.escape(lg_d['ext_vs_jclq'])}）"
                f"<br><span style='font-size:12px;color:#4b5563;'>原始战绩/伤停：{html.escape(lg_d['fund_note'])}</span>"
                + (
                    f"<br><span style='font-size:11.5px;color:#065f46;background:#ecfdf5;padding:1px 5px;border-radius:3px;'>"
                    f"🔍 定单前正反双审：{html.escape(str(lg_d['audit_line']))}</span>"
                    if lg_d.get("audit_line")
                    else ""
                )
                + f"</li>"
                for lg_d in tk["legs"]
            )
            cards_html.append(
                f"<div style='background:#ffffff;border:1.5px solid #16a34a;border-radius:6px;padding:10px 14px;margin:10px 0;'>"
                f"<div style='font-size:14px;font-weight:bold;color:#14532d;'>"
                f"🎟️ {html.escape(tk['slot_title'])} "
                f"<span style='font-size:12px;background:#dcfce7;color:#166534;padding:2px 7px;border-radius:4px;'>"
                f"{html.escape(tk['channel'])} · {tk['effective_odds']:.2f} 倍 · 联合胜率 {tk['joint_prob']*100:.1f}% · 建议 {tk['tier']}级({tk['stake_units']:.2f}U)"
                f"</span></div>"
                f"<ul style='margin:6px 0;padding-left:20px;font-size:13px;color:#1f2937;'>{t_legs_li}</ul>"
                f"<div style='background:#fff7ed;border:1px dashed #ea580c;border-radius:4px;padding:7px 10px;font-size:13px;color:#9a3412;'>"
                f"{html.escape(tk['punch_guide'])}<br>"
                f"<b>💰 奖金防呆核对：投 50元(25倍) = <code>{tk['payout_50']:.2f} 元</code> ｜ 投 100元(50倍) = <code>{tk['payout_100']:.2f} 元</code></b>"
                f"</div>"
                f"<div style='margin-top:5px;font-size:11.5px;color:#6b7280;'><b>撤单红线：</b>{html.escape(tk['clv_redline'])}</div>"
                f"</div>"
            )
        portfolio_html = f"""
        <div style="background:#f0fdf4;border:2px solid #15803d;border-left:6px solid #15803d;padding:12px 16px;margin:14px 0;border-radius:8px;">
          <h3 style="margin:0 0 4px 0;color:#14532d;font-size:16px;">🧾 今晚最终直出打票单（不用选！直接照单打完下面这 {len(portfolio)} 张 2串1 实票）</h3>
          <p style="margin:0 0 8px 0;font-size:12.5px;color:#166534;">
            以下不是备选方案，而是按你“今天场次多、拆成多个独立二串一分散买”锁定的最终实票组合：<b>共 {len(portfolio)} 张票，每张票各打一单，{2*len(portfolio)} 场比赛 100% 不重复（任一场爆冷绝不连累另一张票）</b>。
          </p>
          {''.join(cards_html)}
        </div>
        """

    mb_html = ""
    if show_mb_box:
        mb_legs = "".join(
            f"<li><b>{html.escape(lg['code'])} {html.escape(lg['matchup'])}</b> → "
            f"<b>{html.escape(lg['market'])} {html.escape(lg['pick_label'])} @ {lg['sp']:.2f}</b> "
            f"(胜率 {lg['prob']*100:.1f}%, 外围差 {lg['ext_edge'] if lg['ext_edge'] is not None else '-'} 分)</li>"
            for lg in mb["legs"]
        )
        mb_html = f"""
        <div style="background:#eff6ff;border-left:5px solid #2563eb;padding:12px 16px;margin:14px 0;border-radius:6px;">
          <h3 style="margin:0 0 8px 0;color:#1e40af;">💡 应急参考，不计入正式方案（{mb['effective_odds']:.2f} 倍 · 模型估计 EV {mb_ev:+.1%}）</h3>
          <ul style="margin:6px 0;padding-left:20px;">{mb_legs}</ul>
          <p style="margin:8px 0;background:#fff7ed;padding:8px 10px;border:1px dashed #ea580c;border-radius:4px;color:#9a3412;font-size:14px;">
            {html.escape(mb['punch_guide'])}
          </p>
        </div>
        """
    elif strict["signature"] == "PASS" and mb["signature"] != "PASS" and not show_portfolio_box:
        mb_html = (
            f"<p style='margin:6px 0;font-size:12px;color:#6b7280;'>"
            f"🛡️ 防误导保护：当前全盘强行凑单最高期望仅为 <b>EV {mb_ev*100:+.1f}%</b>（低于 -4.5% 警戒线），已自动屏蔽负 EV 应急买单框，严守资金回撤纪律。"
            f"</p>"
        )

    rows_tr = []
    for mk in sorted(curr["matches"].keys()):
        m = curr["matches"][mk]
        if m["league"] != "NBA":
            continue
        sp_s = f"{m['jclq_spread']:+.1f} ({m['rfsf_away_sp'] or '-'}/{m['rfsf_home_sp'] or '-'})" if m["jclq_spread"] is not None else "-"
        tot_s = f"{m['jclq_total']:.1f} ({m['dxf_over_sp'] or '-'}/{m['dxf_under_sp'] or '-'})" if m["jclq_total"] is not None else "-"
        ext_s = _external_summary(m)
        bl_s = f"{m['blind_margin']:+.1f} / {m['blind_total']:.1f}" if m["blind_margin"] is not None else "-"
        diag_s = m.get("market_diagnosis") or summarize_match_market_diagnosis(m)
        rows_tr.append(
            f"<tr>"
            f"<td style='padding:6px;border:1px solid #e5e7eb;white-space:nowrap;'><b>{html.escape(m['code'])}</b><br>{html.escape(m['matchup'])}</td>"
            f"<td style='padding:6px;border:1px solid #e5e7eb;'>{html.escape(sp_s)}</td>"
            f"<td style='padding:6px;border:1px solid #e5e7eb;'>{html.escape(tot_s)}</td>"
            f"<td style='padding:6px;border:1px solid #e5e7eb;'>{html.escape(ext_s)}</td>"
            f"<td style='padding:6px;border:1px solid #e5e7eb;'>{html.escape(bl_s)}</td>"
            f"<td style='padding:6px;border:1px solid #e5e7eb;font-size:12px;color:#1e3a8a;'>{html.escape(diag_s)}</td>"
            f"<td style='padding:6px;border:1px solid #e5e7eb;font-size:12px;color:#4b5563;'>{html.escape(m.get('injury_summary') or '-')}</td>"
            f"</tr>"
        )

    nba_table = ""
    if rows_tr:
        nba_table = f"""
        <h4 style="margin:16px 0 8px 0;color:#111827;">📊 在售 NBA 盘口 vs 多源美盘 vs 盘口变化原因诊断 & 全量伤停一览</h4>
        <table style="border-collapse:collapse;width:100%;font-size:13px;">
          <thead>
            <tr style="background:#f3f4f6;text-align:left;">
              <th style="padding:6px;border:1px solid #e5e7eb;">场次</th>
              <th style="padding:6px;border:1px solid #e5e7eb;">竞彩让分(客/主)</th>
              <th style="padding:6px;border:1px solid #e5e7eb;">竞彩总分(大/小)</th>
              <th style="padding:6px;border:1px solid #e5e7eb;">多源美盘共识</th>
              <th style="padding:6px;border:1px solid #e5e7eb;">盲测(净/总)</th>
              <th style="padding:6px;border:1px solid #e5e7eb;">盘口走势与原因剖析</th>
              <th style="padding:6px;border:1px solid #e5e7eb;">全量球星伤停净值(按战力倒序)</th>
            </tr>
          </thead>
          <tbody>{''.join(rows_tr)}</tbody>
        </table>
        """

    non_nba_rows_tr = []
    if not curr.get("nba_only", False):
        for mk in sorted(curr["matches"].keys()):
            m = curr["matches"][mk]
            if m["league"] == "NBA":
                continue
            sp_s = f"{m['jclq_spread']:+.1f} ({m['rfsf_away_sp'] or '-'}/{m['rfsf_home_sp'] or '-'})" if m["jclq_spread"] is not None else "-"
            tot_s = f"{m['jclq_total']:.1f} ({m['dxf_over_sp'] or '-'}/{m['dxf_under_sp'] or '-'})" if m["jclq_total"] is not None else "-"
            ext_s = _external_summary(m)
            fnd_s = m.get("fund_summary") or "-"
            inj_s = m.get("injury_summary") or "-"
            non_nba_rows_tr.append(
                f"<tr>"
                f"<td style='padding:6px;border:1px solid #e5e7eb;white-space:nowrap;'><b>{html.escape(m['code'])}</b> ({html.escape(m['league'])})<br>{html.escape(m['matchup'])}</td>"
                f"<td style='padding:6px;border:1px solid #e5e7eb;'>{html.escape(sp_s)}</td>"
                f"<td style='padding:6px;border:1px solid #e5e7eb;'>{html.escape(tot_s)}</td>"
                f"<td style='padding:6px;border:1px solid #e5e7eb;'>{html.escape(ext_s)}</td>"
                f"<td style='padding:6px;border:1px solid #e5e7eb;font-size:12px;'>{html.escape(fnd_s)}</td>"
                f"<td style='padding:6px;border:1px solid #e5e7eb;font-size:12px;color:#991b1b;'>{html.escape(inj_s)}</td>"
                f"</tr>"
            )
    non_nba_table = ""
    if non_nba_rows_tr:
        non_nba_table = f"""
        <h4 style="margin:16px 0 8px 0;color:#111827;">🌍 在售非 NBA 场次欧亚多庄实盘对标 & 跨国背靠背排雷一览</h4>
        <table style="border-collapse:collapse;width:100%;font-size:12px;">
          <thead>
            <tr style="background:#f3f4f6;text-align:left;">
              <th style="padding:6px;border:1px solid #e5e7eb;">场次</th>
              <th style="padding:6px;border:1px solid #e5e7eb;">竞彩让分</th>
              <th style="padding:6px;border:1px solid #e5e7eb;">竞彩总分</th>
              <th style="padding:6px;border:1px solid #e5e7eb;">欧亚8庄共识</th>
              <th style="padding:6px;border:1px solid #e5e7eb;">近10场真实战绩与连胜败</th>
              <th style="padding:6px;border:1px solid #e5e7eb;">跨赛背靠背/排雷标记</th>
            </tr>
          </thead>
          <tbody>{''.join(non_nba_rows_tr)}</tbody>
        </table>
        """

    dxf_ref_html = ""
    if dxf_ref:
        if not dxf_ref.get("has_pick"):
            ref_inner = "含大小分全玩法版当前同样为 <b>PASS 空仓观望</b>（全盘含大小分亦无达标买点）。"
        elif main_up and dxf_ref.get("signature") == main_up.get("signature"):
            ref_inner = f"与主轨首选<b>一致</b>（{html.escape(str(dxf_ref.get('title') or ''))} · {dxf_ref.get('odds', 0.0):.2f} 倍，本轮无大小分入选）。"
        else:
            p_tag = f"，预计胜率 {dxf_ref['prob']*100:.1f}%" if dxf_ref.get("prob", 0.0) > 0 else ""
            ref_inner = (
                f"<b>{html.escape(str(dxf_ref.get('channel') or ''))} · {dxf_ref.get('odds', 0.0):.2f} 倍{p_tag}：</b>"
                f"{html.escape(str(dxf_ref.get('title') or ''))}<br>"
                f"<span style='font-size:12px;color:#6b7280;'>参考按键：{html.escape(str(dxf_ref.get('punch_guide') or ''))}</span>"
            )
        dxf_box_style = (
            "background:#ecfdf5;border:1.5px solid #10b981;border-left:5px solid #059669;padding:10px 14px;margin:12px 0;border-radius:6px;font-size:13px;color:#065f46;"
            if (dxf_ref.get("has_pick") and dxf_ref.get("has_dxf"))
            else "background:#f8fafc;border:1px dashed #cbd5e1;border-left:4px solid #64748b;padding:9px 14px;margin:10px 0;border-radius:6px;font-size:12.5px;color:#475569;"
        )
        dxf_box_title = (
            "🎯 【大小分买点方案 · 含大小分参考版（已突破 >=2.5分 大小分硬门槛）】：</b>"
            if (dxf_ref.get("has_pick") and dxf_ref.get("has_dxf"))
            else "📋 【含大小分全玩法参考版 · 状态同步】：</b>"
        )
        dxf_ref_html = f"""
        <div style="{dxf_box_style}">
          <b>{dxf_box_title}<br>{ref_inner}
        </div>
        """

    html_body = f"""
    <div style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,'PingFang SC','Microsoft YaHei',sans-serif;max-width:880px;margin:0 auto;color:#1f2937;">
      <h2 style="margin:0 0 4px 0;color:#111827;">🏀 竞彩篮球双轨买点盯盘通知（胜负让分主轨 + 大小分买点同步提醒）</h2>
      {warning_html}
      <p style="margin:0 0 12px 0;font-size:12px;color:#6b7280;">扫描时间：{html.escape(curr['scan_time_cst'])} ｜ 当前在售：{curr['n_on_sale']} 场 ｜ 数据源：{html.escape(src_note)}</p>
      <div style="background:#fffbeb;border:1px solid #fde68a;padding:10px 14px;border-radius:6px;">
        <b style="color:#92400e;">🔔 本次触发提醒原因：</b>
        <ul style="margin:6px 0 0 0;padding-left:20px;font-size:13px;color:#78350f;">{chg_li}</ul>
      </div>
      {strict_box}
      {portfolio_html}
      {ready_html}
      {dxf_ref_html}
      {sniper_html}
      {mb_html}
      {nba_table}
      {non_nba_table}
      <p style="margin-top:16px;font-size:11px;color:#9ca3af;">由 GitHub Actions JCLQ-V4.0 全维买点狙击引擎驱动（美盘6庄+欧亚8庄双通道 + 实时快讯排雷 + A/B双轨选票 + 临盘3分钟冲刺）。</p>
    </div>
    """
    return subject, "\n".join(txt_lines), html_body


def send_monitor_email(subject: str, text_body: str, html_body: str) -> bool:
    try:
        return _smtp(subject, text_body, html_body)
    except (OSError, ValueError, smtplib.SMTPException) as exc:
        print(f"::warning::邮件未确认，保留上轮通知基线 {type(exc).__name__}")
        return False


def _smtp(subject: str, text_body: str, html_body: str) -> bool:
    """通过环境变量配置的 SMTP SSL/STARTTLS 发送盯盘告警邮件。"""
    host = os.environ.get("SMTP_HOST", "").strip()
    port_str = os.environ.get("SMTP_PORT", "465").strip() or "465"
    user = os.environ.get("SMTP_USER", "").strip()
    pwd = os.environ.get("SMTP_PASS", "").strip()
    notify_to = os.environ.get("NOTIFY_EMAIL", "").strip() or user

    if not host or not user or not pwd:
        print("[cloud_monitor] 未检测到完整 SMTP 环境变量 (SMTP_HOST/SMTP_USER/SMTP_PASS)，跳过发信仅保存状态。")
        return False

    port = int(port_str)
    recipients = [addr.strip() for addr in notify_to.replace(";", ",").split(",") if addr.strip()]
    if not recipients:
        return False
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = user
    msg["To"] = ", ".join(recipients)
    msg.attach(MIMEText(text_body, "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    ctx = ssl.create_default_context()
    if port == 465:
        with smtplib.SMTP_SSL(host, port, context=ctx, timeout=20) as server:
            server.login(user, pwd)
            refused = server.sendmail(user, recipients, msg.as_string())
    else:
        with smtplib.SMTP(host, port, timeout=20) as server:
            server.ehlo()
            server.starttls(context=ctx)
            server.ehlo()
            server.login(user, pwd)
            refused = server.sendmail(user, recipients, msg.as_string())

    if refused:
        print("::warning::SMTP 未接受全部收件人")
        return False
    print("[monitor] SMTP 已接受邮件")
    return True


def _unavailable(now: datetime, prev: Optional[dict], buy_only: bool):
    baseline = dict(prev or {})
    summary = {"n_on_sale": None, "error": "source", "email_sent": False}
    if buy_only and final_due(now, prev):
        note = f"{now:%Y-%m-%d %H:%M} 北京时间终审，数据源暂不可用，无法核实在售盘口。请勿沿用旧方案。"
        sent = send_monitor_email("【竞彩篮球终审】本轮数据不可用", note, f"<p>{note}</p>")
        summary.update(email_sent=sent, mail_failed=not sent)
        if sent:
            baseline["last_final_digest_date"] = now.date().isoformat()
            save_json(STATE_JSON, baseline)
    return baseline, summary


def _execute_single_scan_with_models(
    *,
    min_odds: float,
    leagues_cfg: dict,
    aliases_cfg: dict,
    suite,
    calibrator,
    final_states,
    final_lg_state,
    player_profiles: dict,
    today_et: str,
    prev_state: Optional[dict],
    slate_html_path: Optional[str],
    single_html_dir: Optional[str],
    force_notify: bool,
    buy_only: bool = False,
) -> Tuple[dict, dict]:
    """复用已拟合模型单次秒级扫描全网盘口与伤停（耗时仅约 2.5 秒，支持 3 分钟高频冲刺循环）。"""
    now_cst = datetime.now(CST)
    now_cst_str = now_cst.strftime("%Y-%m-%d %H:%M:%S CST")

    used_slate_html = slate_html_path
    used_single_dir = single_html_dir
    if not used_slate_html:
        used_slate_html, used_single_dir = _download_cpbao_snapshots(RAW_DIR)

    source_health = {}
    try:
        all_rows, single_whitelist, src_label = fetch_jclq_live_dual_source(
            aliases_cfg,
            include_ended=True,
            slate_html_path=used_slate_html,
            single_html_dir=used_single_dir,
            cross_check=not slate_html_path,
            source_health=source_health,
        )
    except Exception as exc:
        print(f"::warning::双源暂不可用，本轮保留上一份有效快照 {type(exc).__name__}")
        baseline, summary = _unavailable(now_cst, prev_state, buy_only)
        summary["source_health"] = source_health
        return baseline, summary

    def on_sale(r):
        if r["ended"]:
            return False
        cutoff = _parse_cutoff_dt_cst(r.get("cutoff_cst"), now_cst)
        tip = r.get("tip_utc")
        return (cutoff is None or cutoff > now_cst) and (tip is None or tip > now_cst)

    jclq_rows = [r for r in all_rows if on_sale(r)]
    if single_whitelist is not None:
        for r in all_rows:
            if "single_allowed_markets" not in r:
                r["single_allowed_markets"] = sorted(single_whitelist.get(r["mk"], set()))

    archive_jclq_rows_to_history(all_rows, snapshot_tag="cloud_monitor")
    prune_intraday_snapshots(keep_days=14)
    history = recent_moves(INTRADAY_JSONL, now_cst)
    requested = bool(jclq_rows and not slate_html_path)
    board = fetch_board(now_cst, health=source_health) if requested else None
    n_matched = sum((r["code"], r.get("tip_utc")) in (board or {}) for r in jclq_rows)
    source_health["official"] = (
        "not_requested" if not requested else "unavailable" if board is None else
        "empty" if not board else "unmatched" if not n_matched else
        "partial" if n_matched < len(jclq_rows) else "ok")
    source_health["domestic_games"] = len(jclq_rows)
    # 仅保留第三方原始行供交叉核价。官方许可仍由 confirm_markets 单独裁决。
    primary_rows = {r["code"]: dict(r) for r in jclq_rows}
    jclq_rows = [r for r in jclq_rows if confirm_markets(r, board)]

    pending_nba_sched: List[dict] = []
    espn_live = fetch_espn_live_nba(aliases_cfg, days_ahead=2, recent_schedule_out=pending_nba_sched)
    multibook_live = fetch_multibook_nba_consensus(espn_fallback=espn_live, days_ahead=2)
    live_injuries = fetch_live_nba_injuries(source_health=source_health)

    # 监控范围覆盖当期所有非 NBA 比赛，选票阶段仍沿用原模型的联赛优先级。
    ea_targets = set()
    ea_fund_meta: Dict[str, dict] = {}
    for r in jclq_rows:
        if r["league"] != "NBA":
            ea_targets.add(r["code"])
            ea_fund_meta[r["code"]] = {"tip_cst": r["tip_cst"], "league": r["league"], "league_cn": r.get("league_cn", "")}
        else:
            mb_hit = multibook_live.get((r.get("away_abbr"), r.get("home_abbr")))
            if not mb_hit or (mb_hit.get("fair_sp_now") is None and mb_hit.get("fair_tot_now") is None):
                ea_targets.add(r["code"])
    euro_asia_live = fetch_500_euro_asian_consensus(ea_targets, fetch_fundamentals_meta=ea_fund_meta) if ea_targets else {}
    comparisons = {}

    def fill_backup(active_rows):
        nonlocal euro_asia_live, comparisons
        try:
            elapsed = (datetime.now(CST) - now_cst).total_seconds()
            remaining = (hours(now_cst)[1] - datetime.now(CST)).total_seconds()
            if min(135 - elapsed, remaining) < 8:
                source_health["dxvs"] = {"issues": {"budget": 1}}
                return
            euro_asia_live, comparisons = supplement(
                [primary_rows[r["code"]] for r in active_rows], euro_asia_live, ea_targets, source_health,
                budget=min(135 - elapsed, remaining - 8), cross_check_form=True)
        except Exception as exc:
            source_health["dxvs"] = {"issues": {type(exc).__name__: 1}}
            print(f"::warning title=JCLQ DX::备用源暂不可用 {type(exc).__name__}")

    # V4.6 取消非 NBA 小联赛延迟隔离：全盘在选票与出票邮件生成前统一完成欧亚多庄实盘与近10场基本面补全。
    defer = False
    if requested and jclq_rows and not defer:
        fill_backup(jclq_rows)
        # 长轮询期间已停售的场次不带入后续流程。
        if ea_targets:
            now_cst = datetime.now(CST)
            jclq_rows = [r for r in jclq_rows if on_sale(r)]
    nba_fund_map = _build_nba_team_fundamentals(MASTER_CSV)

    contexts: List[MatchMarketContext] = []
    matches_state: Dict[str, dict] = {}

    def snapshot(ctx, r, b2b_tag, injury_status, core_inj_dict):
        best_unslashed_rfsf = 0.0
        if ctx.spread_home is not None and ctx.ext_fair_spread_home is not None:
            eh = ctx.spread_home - ctx.ext_fair_spread_home
            if eh > 0 and (ctx.rfsf_home_sp or 0.0) >= 1.70:
                best_unslashed_rfsf = round(eh, 2)
            elif (-eh) > 0 and (ctx.rfsf_away_sp or 0.0) >= 1.70:
                best_unslashed_rfsf = round(-eh, 2)

        best_unslashed_dxf = 0.0
        if ctx.total_line is not None and ctx.ext_fair_total is not None:
            et = ctx.ext_fair_total - ctx.total_line
            if et > 0 and (ctx.dxf_over_sp or 0.0) >= 1.70:
                best_unslashed_dxf = round(et, 2)
            elif (-et) > 0 and (ctx.dxf_under_sp or 0.0) >= 1.70:
                best_unslashed_dxf = round(-et, 2)

        mk_key = str(r.get("mk") or ctx.code)
        sources = {key: getattr(ctx, key, None) for key in ("ext_sp_source", "ext_tot_source", "ext_wp_source")}
        moves = movement_report(history.get(mk_key, {}), ctx.ext_fair_spread_home, ctx.ext_fair_total, **sources)
        # 优先使用最新 15 分钟的实际变动，不被数小时前的同向大幅移动掩盖。
        near = moves.get("15", {})
        ctx.late_spread_steam = near.get("ext_sp", ctx.late_spread_steam)
        ctx.late_total_steam = near.get("ext_tot", ctx.late_total_steam)
        prev_mk_obj = ((prev_state or {}).get("matches") or {}).get(mk_key, {})
        m_obj = {
            "mk": mk_key,
            "moves_minutes": moves,
            "official_id": r["official_id"],
            "official_status": r["official_status"],
            "official_blocked": r.get("official_blocked", []),
            "third_party_comparison": comparisons.get(r["code"]),
            "tipoff_utc": r["tip_utc"].isoformat() if r.get("tip_utc") is not None else None,
            "home_abbr": r.get("home_abbr"),
            "away_abbr": r.get("away_abbr"),
            "single_allowed_markets": sorted(ctx.single_allowed_markets),
            "sf_home_sp": ctx.sf_home_sp,
            "sf_away_sp": ctx.sf_away_sp,
            "sfc_sp_map": ctx.sfc_sp_map,
            "code": ctx.code,
            "league": ctx.league,
            "matchup": f"{ctx.away_team}@{ctx.home_team}",
            "cutoff_cst": ctx.cutoff_cst,
            "b2b_tag": b2b_tag,
            "open_jclq_spread": prev_mk_obj.get("open_jclq_spread", ctx.spread_home),
            "open_jclq_total": prev_mk_obj.get("open_jclq_total", ctx.total_line),
            "jclq_spread": ctx.spread_home,
            "rfsf_away_sp": ctx.rfsf_away_sp,
            "rfsf_home_sp": ctx.rfsf_home_sp,
            "jclq_total": ctx.total_line,
            "dxf_over_sp": ctx.dxf_over_sp,
            "dxf_under_sp": ctx.dxf_under_sp,
            "ext_fair_spread": ctx.ext_fair_spread_home,
            "ext_source": ctx.ext_source,
            **sources,
            "ext_n_tot_books": getattr(ctx, "ext_n_tot_books", 0),
            "ext_tot_book_std": getattr(ctx, "ext_tot_book_std", 0.0),
            "ext_n_wp_books": getattr(ctx, "ext_n_wp_books", 0),
            "ext_home_win_prob": ctx.ext_home_win_prob,
            "ext_books_detail": ctx.ext_books_detail,
            "ext_open_spread": ctx.ext_open_spread_home,
            "ext_spread_move": ctx.ext_spread_move,
            "short_spread_vel": ctx.short_spread_vel,
            "late_spread_steam": ctx.late_spread_steam,
            "intraday_min_ext_sp": ctx.intraday_min_ext_sp,
            "intraday_max_ext_sp": ctx.intraday_max_ext_sp,
            "ext_open_total": ctx.ext_open_total,
            "ext_fair_total": ctx.ext_fair_total,
            "ext_total_move": ctx.ext_total_move,
            "short_total_vel": ctx.short_total_vel,
            "late_total_steam": ctx.late_total_steam,
            "intraday_min_ext_tot": ctx.intraday_min_ext_tot,
            "intraday_max_ext_tot": ctx.intraday_max_ext_tot,
            "home_gtd_total_upside_pts": ctx.home_gtd_total_upside_pts,
            "away_gtd_total_upside_pts": ctx.away_gtd_total_upside_pts,
            "ext_n_books": ctx.ext_n_books,
            "ext_book_std": ctx.ext_book_std,
            "ext_num_bets": ctx.ext_num_bets,
            "sp_home_ticket_pct": ctx.sp_home_ticket_pct,
            "sp_home_money_pct": ctx.sp_home_money_pct,
            "tot_over_ticket_pct": ctx.tot_over_ticket_pct,
            "tot_over_money_pct": ctx.tot_over_money_pct,
            "blind_margin": ctx.mu_margin_blind,
            "blind_total": ctx.mu_total_blind,
            "best_unslashed_rfsf_edge": best_unslashed_rfsf,
            "best_unslashed_dxf_edge": best_unslashed_dxf,
            "injury_summary": ctx.injury_summary,
            "injury_status": injury_status,
            "away_recent_streak": ctx.away_recent_streak or None,
            "home_recent_streak": ctx.home_recent_streak or None,
            "fund_summary": ctx.fund_summary,
            "flash_news": ctx.flash_news_notes[:3],
            "core_injuries": core_inj_dict,
        }
        m_obj["market_diagnosis"] = summarize_match_market_diagnosis(m_obj)
        matches_state[mk_key] = m_obj

    for r in jclq_rows:
        lg = r["league"]
        lg_base = leagues_cfg["league_baselines"].get(lg, {"team_ppg_baseline": 85.0, "margin_std_prior": 12.0, "total_std_prior": 15.5})
        prev_mk_init = ((prev_state or {}).get("matches") or {}).get(r["mk"] or r["code"], {})
        ctx = MatchMarketContext(
            code=r["code"],
            league=lg,
            away_team=r["away_cn"],
            home_team=r["home_cn"],
            tip_cst=r["tip_cst"],
            cutoff_cst=r["cutoff_cst"],
            hours_to_tip=r["hours_to_tip"],
            sf_away_sp=r["sf_away_sp"],
            sf_home_sp=r["sf_home_sp"],
            spread_home=r["spread_home"],
            rfsf_away_sp=r["rfsf_away_sp"],
            rfsf_home_sp=r["rfsf_home_sp"],
            total_line=r["total_line"],
            dxf_over_sp=r["dxf_over_sp"],
            dxf_under_sp=r["dxf_under_sp"],
            open_jclq_spread=prev_mk_init.get("open_jclq_spread", r["spread_home"]),
            open_jclq_total=prev_mk_init.get("open_jclq_total", r["total_line"]),
            sfc_sp_map=r["sfc_sp_map"],
            lg_team_ppg=float(lg_base.get("team_ppg_baseline", 85.0)),
            data_verified=False,
            ext_n_books=0,
        )
        ctx.single_allowed_markets = set(r.get("single_allowed_markets") or ())

        core_inj_dict: Dict[str, str] = {}
        injury_status = "unknown" if lg == "NBA" else "not_applicable"
        if lg == "NBA":
            ctx.injury_summary = "伤停待核（球队未匹配）"
        b2b_tag = ""
        if lg == "NBA" and r["away_abbr"] and r["home_abbr"]:
            a_abbr, h_abbr = r["away_abbr"], r["home_abbr"]
            espn_info = espn_live.get((a_abbr, h_abbr))
            mb_info = multibook_live.get((a_abbr, h_abbr))
            tip_utc = espn_info["tipoff_utc"] if espn_info else (r["tip_utc"] or pd.Timestamp.now(tz="UTC"))
            season_yr = espn_info["season_end_year"] if espn_info else 2027

            feat_row = build_single_live_feature_row(
                home_team=h_abbr, away_team=a_abbr, tipoff_utc=tip_utc, season_end_year=season_yr,
                states=final_states, lg_state=final_lg_state,
                neutral_site=espn_info["neutral_site"] if espn_info else False,
                season_type=espn_info["season_type"] if espn_info else 2,
                dk_open_spread_home=espn_info["open_sp"] if espn_info else None,
                dk_open_spread_home_dec=espn_info["open_sp_h_dec"] if espn_info else None,
                dk_open_spread_away_dec=espn_info["open_sp_a_dec"] if espn_info else None,
                dk_open_total=espn_info["open_tot"] if espn_info else None,
                dk_open_over_dec=espn_info["open_o_dec"] if espn_info else None,
                dk_open_under_dec=espn_info["open_u_dec"] if espn_info else None,
                dk_open_home_ml_dec=espn_info["open_h_ml"] if espn_info else None,
                dk_open_away_ml_dec=espn_info["open_a_ml"] if espn_info else None,
                pending_schedule=pending_nba_sched,
            )
            a_b2b = float(feat_row["away_b2b"].iloc[0]) >= 0.5
            h_b2b = float(feat_row["home_b2b"].iloc[0]) >= 0.5
            ctx.away_b2b = a_b2b
            ctx.home_b2b = h_b2b
            if a_b2b and h_b2b:
                b2b_tag = "双B2B"
            elif a_b2b:
                b2b_tag = "客B2B"
            elif h_b2b:
                b2b_tag = "主B2B"
            ctx.b2b_tag = b2b_tag
            af_n = nba_fund_map.get(a_abbr)
            hf_n = nba_fund_map.get(h_abbr)
            _apply_nba_recent_form(ctx, af_n, hf_n)
            if af_n and hf_n:
                ctx.fund_summary = f"{af_n['record']}(Net{af_n['net']:+.1f},L8:{af_n['l8']}) @ {hf_n['record']}(Net{hf_n['net']:+.1f},L8:{hf_n['l8']})"
                for rec_s, attr_n in ((af_n["record"], "away_season_win_rate"), (hf_n["record"], "home_season_win_rate")):
                    if "-" in str(rec_s):
                        ws, ls = str(rec_s).split("-", 1)
                        if ws.isdigit() and ls.isdigit() and (int(ws) + int(ls)) >= 10:
                            setattr(ctx, attr_n, round(int(ws) / float(int(ws) + int(ls)), 4))
            pred_b = suite.predict(feat_row).iloc[0]
            a_b2b_c = float(feat_row["away_b2b"].iloc[0]) >= 0.5
            h_b2b_c = float(feat_row["home_b2b"].iloc[0]) >= 0.5
            a_cov = a_abbr in (source_health.get("injury_teams") or ())
            h_cov = h_abbr in (source_health.get("injury_teams") or ())
            a_inj = audit_team_injuries(a_abbr, player_profiles.get(a_abbr, {}), live_injuries.get(a_abbr, []), espn_team_covered=a_cov, is_team_b2b=a_b2b_c)
            h_inj = audit_team_injuries(h_abbr, player_profiles.get(h_abbr, {}), live_injuries.get(h_abbr, []), espn_team_covered=h_cov, is_team_b2b=h_b2b_c)
            ctx.flash_news_notes = a_inj.flash_alerts + h_inj.flash_alerts
            adj_blind_m = float(pred_b["mu_margin_b"]) + (h_inj.delta_team_margin_pts - a_inj.delta_team_margin_pts)
            adj_blind_t = float(pred_b["mu_total_b"]) + (h_inj.delta_total_pts + a_inj.delta_total_pts)
            adj_sig_m_b = float(np.sqrt(float(pred_b["sigma_margin_b"]) ** 2 + h_inj.gtd_sigma_add_pts ** 2 + a_inj.gtd_sigma_add_pts ** 2))

            ctx.mu_margin_blind = round(adj_blind_m, 2)
            ctx.mu_total_blind = round(adj_blind_t, 2)
            ctx.creator_wipeout_flag = bool(h_inj.creator_wipeout or a_inj.creator_wipeout)
            ctx.home_gtd_exposure_pts = h_inj.gtd_exposure_pts
            ctx.away_gtd_exposure_pts = a_inj.gtd_exposure_pts
            ctx.home_gtd_total_upside_pts = h_inj.gtd_total_upside_pts
            ctx.away_gtd_total_upside_pts = a_inj.gtd_total_upside_pts
            ctx.away_fresh_injury_loss_pts = round(max(0.0, -float(a_inj.delta_team_margin_pts)), 2)
            ctx.home_fresh_injury_loss_pts = round(max(0.0, -float(h_inj.delta_team_margin_pts)), 2)

            injury_status, ctx.injury_summary = summarize_injury_coverage(
                source_health, player_profiles, live_injuries, a_abbr, h_abbr, (a_inj, h_inj))
            for pk, pv in a_inj.core_status_map.items():
                core_inj_dict[f"客:{pk}"] = pv
            for pk, pv in h_inj.core_status_map.items():
                core_inj_dict[f"主:{pk}"] = pv

            ctx.lg_team_ppg = round(float(feat_row["lg_team_ppg_pit"].iloc[0]), 2)
            ctx.h_l5_opp_ppg = round(float(feat_row["h_l5_opp_ppg"].iloc[0]), 1)
            ctx.a_l5_opp_ppg = round(float(feat_row["a_l5_opp_ppg"].iloc[0]), 1)
            ctx.h_season_opp_ppg = round(float(feat_row["h_season_opp_ppg"].iloc[0]), 1)
            ctx.a_season_opp_ppg = round(float(feat_row["a_season_opp_ppg"].iloc[0]), 1)
            ctx.h_l5_total_med = round(float(feat_row["h_l5_total_med"].iloc[0]), 1)
            ctx.a_l5_total_med = round(float(feat_row["a_l5_total_med"].iloc[0]), 1)
            ctx.h_ftr_pct = round(float(feat_row["h_ftr_pct"].iloc[0]), 1)
            ctx.a_ftr_pct = round(float(feat_row["a_ftr_pct"].iloc[0]), 1)
            ctx.sl_net_diff_l8 = round(float(feat_row["sl_net_diff_l8"].iloc[0]), 2)
            ctx.form_trend_diff = round(float(feat_row["sl_net_diff_l8"].iloc[0] - feat_row["adj_net_diff_long"].iloc[0]), 2)
            ctx.three_pt_bubble_diff = round(float(feat_row["own_3p_luck_diff"].iloc[0] - feat_row["opp_3p_luck_diff"].iloc[0]), 2)
            if "tactical_clash_diff" in feat_row.columns:
                ctx.tactical_clash_diff = round(float(feat_row["tactical_clash_diff"].iloc[0]), 2)

            if mb_info and (mb_info["fair_sp_now"] is not None or mb_info["fair_tot_now"] is not None):
                ctx.ext_source = mb_info["provider"]
                ctx.ext_sp_source = "US" if mb_info["fair_sp_now"] is not None else None
                ctx.ext_tot_source = "US" if mb_info["fair_tot_now"] is not None else None
                ctx.ext_wp_source = "US" if mb_info["ext_h_wp"] is not None else None
                ctx.ext_n_tot_books = int(mb_info.get("n_tot_books") or 0)
                ctx.ext_tot_book_std = float(mb_info.get("tot_book_std") or 0.0)
                ctx.ext_open_spread_home = mb_info["open_sp"]
                ctx.ext_fair_spread_home = mb_info["fair_sp_now"]
                ctx.ext_spread_move = mb_info["sp_move"]
                ctx.ext_n_books = int(mb_info.get("n_sp_books") or 0) if ctx.ext_sp_source else 0
                ctx.ext_book_std = float(mb_info.get("sp_book_std") or 0.0)
                ctx.ext_books_detail = str(mb_info.get("sp_books_detail") or "")
                ctx.ext_open_total = mb_info["open_tot"]
                ctx.ext_fair_total = mb_info["fair_tot_now"]
                ctx.ext_total_move = mb_info["tot_move"]
                ctx.ext_home_win_prob = mb_info["ext_h_wp"]
                ctx.ext_num_bets = int(mb_info.get("num_bets") or 0)
                ctx.sp_home_ticket_pct = mb_info.get("sp_home_ticket_pct")
                ctx.sp_home_money_pct = mb_info.get("sp_home_money_pct")
                ctx.tot_over_ticket_pct = mb_info.get("tot_over_ticket_pct")
                ctx.tot_over_money_pct = mb_info.get("tot_over_money_pct")

                st_info = record_and_compute_intraday_steam(
                    code=r["mk"] or ctx.code,
                    jclq_spread=ctx.spread_home,
                    jclq_total=ctx.total_line,
                    ext_fair_spread=ctx.ext_fair_spread_home,
                    ext_fair_total=ctx.ext_fair_total,
                    ext_sp_source=ctx.ext_sp_source,
                    ext_tot_source=ctx.ext_tot_source,
                    ext_wp_source=ctx.ext_wp_source,
                )
                ctx.late_spread_steam = st_info["late_sp_steam"]
                ctx.short_spread_vel = st_info.get("short_sp_vel")
                ctx.intraday_min_ext_sp = st_info.get("intraday_min_sp")
                ctx.intraday_max_ext_sp = st_info.get("intraday_max_sp")
                ctx.late_total_steam = st_info["late_tot_steam"]
                ctx.short_total_vel = st_info.get("short_tot_vel")
                ctx.intraday_min_ext_tot = st_info.get("intraday_min_tot")
                ctx.intraday_max_ext_tot = st_info.get("intraday_max_tot")
                ctx.late_jclq_spread_move = st_info.get("late_jclq_sp_move")
                ctx.late_jclq_total_move = st_info.get("late_jclq_tot_move")
            elif r["code"] in euro_asia_live:
                enrich_context_with_euro_asia(ctx, r["mk"] or ctx.code, euro_asia_live[r["code"]], lg_base)

            cal_out = calibrator.predict(
                np.array([adj_blind_m]),
                np.array([adj_sig_m_b]),
                np.array([ctx.ext_fair_spread_home if ctx.ext_fair_spread_home is not None else np.nan]),
                np.array([adj_blind_t]),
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
            ctx.data_verified = True
        elif not defer and r["code"] in euro_asia_live:
            enrich_context_with_euro_asia(ctx, r["mk"] or ctx.code, euro_asia_live[r["code"]], lg_base)
            b2b_tag = ctx.b2b_tag

        contexts.append(ctx)

        snapshot(ctx, r, b2b_tag, injury_status, core_inj_dict)

    n_nba_on_sale = sum(1 for c in contexts if c.league == "NBA")
    source_health.pop("injury_teams", None)
    source_health["injury_unknown"] = sum(m["injury_status"] == "unknown" for m in matches_state.values())
    source_health["nba_games"] = n_nba_on_sale
    # V4.6 按用户规范取消小联赛物理隔离：NBA 与欧亚小联赛全量纳入深度分析、选单与多单互不重叠 2串1 矩阵！
    use_nba_only = False

    # V4.5/V4.6 双轨制：实战盯盘与邮件触发 100% 由【纯胜负+让分版】(exclude_dxf=True) 驱动，彻底杜绝虚高小分噪音报警；
    # 同时附带运行【含大小分全玩法参考版】(exclude_dxf=False) 与【多单互不重叠 2串1 矩阵】，随信展示供出票与对照。
    opt_strict = optimize_tickets_over_min_odds(
        contexts, min_odds=min_odds, nba_only=use_nba_only, must_bet=False, exclude_dxf=True
    )
    opt_must = optimize_tickets_over_min_odds(
        contexts, min_odds=min_odds, nba_only=use_nba_only, must_bet=True, exclude_dxf=True
    )
    opt_dxf_ref = optimize_tickets_over_min_odds(
        contexts, min_odds=min_odds, nba_only=use_nba_only, must_bet=False, exclude_dxf=False
    )
    ticket_portfolio = build_disjoint_parlay_portfolio(
        contexts, min_odds=min_odds, max_tickets=3, exclude_dxf=True
    )

    curr_state = {
        "scan_time_cst": now_cst_str,
        "last_data_refresh_et": today_et,
        "last_morning_sync_cst": (prev_state or {}).get("last_morning_sync_cst", ""),
        "last_post_west_sync_cst": (prev_state or {}).get("last_post_west_sync_cst", ""),
        "last_late_ot_sync_cst": (prev_state or {}).get("last_late_ot_sync_cst", ""),
        "jclq_source": src_label,
        "source_health": source_health,
        "n_on_sale": len(contexts),
        "nba_only": use_nba_only,
        "buy_watchlist": opt_strict.get("buy_watchlist", {"ready_single_legs": [], "sniper_watchlist": []}),
        "dxf_watchlist": opt_dxf_ref.get("buy_watchlist", {"ready_single_legs": [], "sniper_watchlist": []}),
        "strict": _serialize_ticket(opt_strict["primary_recommendation"], str(opt_strict["verdict"]), str(opt_strict["pass_reason"])),
        "must_bet": _serialize_ticket(opt_must["primary_recommendation"], str(opt_must["verdict"]), str(opt_must["pass_reason"])),
        "ticket_portfolio": ticket_portfolio,
        "main_unique_pick": summarize_top_unique_pick(opt_strict),
        "dxf_reference": summarize_dxf_buy_pick(opt_dxf_ref),
        "matches": matches_state,
    }

    verified = sum(bool(m.get("official_id")) for m in matches_state.values())

    def coverage():
        others = [c for c in contexts if c.league != "NBA"]
        return {
            "official": verified,
            "external_spread": sum(c.ext_fair_spread_home is not None for c in contexts),
            "non_nba": len(others),
            "non_nba_spread": sum(c.ext_fair_spread_home is not None for c in others),
            "non_nba_total": sum(c.ext_fair_total is not None for c in others),
            "non_nba_moneyline": sum(c.ext_home_win_prob is not None for c in others),
            "non_nba_form": sum(bool(c.fund_summary) for c in others),
        }

    curr_state["coverage"] = coverage()
    covered = curr_state["coverage"]["external_spread"]
    changes, tag = diff_monitor_states(prev_state, curr_state, buy_only=buy_only)
    if force_notify and not changes and len(contexts) > 0:
        changes = ["🔔 手动触发完整买点狙击沙盘推送"]
        tag = "手动巡检"

    email_sent = False
    if changes:
        if contexts:
            coverage_note = (f"NBA 外部让分 {covered}/{n_nba_on_sale} 场，其他联赛另行采集。"
                             if defer else f"外部让分 {covered} 场。")
            changes.append(f"本轮在售 {len(contexts)} 场，官网核对 {verified} 场。{coverage_note}"
                           "未核实官方开售的场次不推单关，缺少外盘的场次不作错价判断。")
        print(f"[cloud_monitor] 检测到 {len(changes)} 项高价值异动 ({tag}):")
        for c in changes:
            print("  -", c)
        subj, txt_b, html_b = _build_email_html(curr_state, changes, tag)
        email_sent = send_monitor_email(subj, txt_b, html_b)
    else:
        mode_note = "纯买点静默模式·无买点" if buy_only else "无高价值买点异动"
        print(f"[cloud_monitor] [{now_cst_str}] 本轮扫描{mode_note}（在售 {len(contexts)} 场 | 源={src_label}），保持静默。")

    mail_failed = bool(changes and not email_sent)
    if defer:
        if email_sent:
            save_json(STATE_JSON, curr_state)
        fill_backup(jclq_rows)
        for r, ctx in zip(jclq_rows, contexts):
            if ctx.league == "NBA":
                matches_state[r["mk"] or ctx.code]["third_party_comparison"] = comparisons.get(ctx.code)
                continue
            info = euro_asia_live.get(ctx.code)
            if info:
                lg_base = leagues_cfg["league_baselines"].get(ctx.league, {})
                enrich_context_with_euro_asia(ctx, r["mk"] or ctx.code, info, lg_base)
            snapshot(ctx, r, ctx.b2b_tag, "not_applicable", {})
        curr_state["coverage"] = coverage()
    if not mail_failed:
        save_json(STATE_JSON, curr_state)
    try:
        results = fetch_pending_finals(STATE_DIR / "alert_results.json", now_cst) if not slate_html_path else []
        note = record_and_review(curr_state, email_sent, STATE_DIR, MASTER_CSV, official_results=results)
        if note:
            print(note)
    except Exception as exc:
        print(f"::warning::本轮复盘未完成 {type(exc).__name__}")
    summary = {"n_on_sale": len(contexts), "changes": changes, "email_sent": email_sent,
               "coverage": curr_state["coverage"],
               "source_health": curr_state.get("source_health", {}),
               "mail_failed": mail_failed, "state_path": str(STATE_JSON)}
    return (prev_state or {}) if mail_failed else curr_state, summary


def run_cloud_monitor_cycle(
    min_odds: float = 1.50,
    slate_html_path: Optional[str] = None,
    single_html_dir: Optional[str] = None,
    force_notify: bool = False,
    test_email_only: bool = False,
    sprint_until_cutoff: bool = False,
    sprint_interval_sec: int = 180,
    max_sprint_minutes: int = 48,
    git_checkpoint: bool = False,
    buy_only: bool = False,
    watch_minutes: int = 0,
    watch_interval_sec: int = 600,
    scheduled: bool = False,
    handoff_after_scan: bool = False,
) -> dict:
    """执行单次云端盯盘、全天 10 分钟驻留守护循环（绕开 GitHub 高频 cron 限流）或停售前 3 分钟冲刺守护。"""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    now_cst = datetime.now(CST)
    now_cst_str = now_cst.strftime("%Y-%m-%d %H:%M:%S CST")

    if test_email_only:
        ok = send_monitor_email(
            subject=f"【竞彩篮球 V3.4 盯盘联通测试】双源热备+临盘冲刺雷达配置成功 ({now_cst_str[:16]})",
            text_body="恭喜！你的 GitHub Actions / 本地竞彩篮球 V3.4 盘口异动盯盘邮件通道已成功打通。",
            html_body=(
                "<h3>✅ 竞彩篮球 V3.4 云端盯盘邮件通道测试成功！</h3>"
                f"<p>测试时间：{html.escape(now_cst_str)}</p>"
                "<p>已启用：<b>cpbao + 500.com 双源热备</b>、<b>全量球星正文真实伤情逐人监控</b>、"
                "<b>体彩砍水即将缩盘抢盘警报</b>以及<b>停售前 45 分钟每 3 分钟高频冲刺雷达</b>。</p>"
            ),
        )
        return {"test_email_sent": ok}

    health_path = STATE_DIR / "scan_health.json"
    if not slate_html_path:
        if STATE_DIR == ROOT_DIR / "data" / "monitor_state" and now_cst.date().isoformat() == MANUAL_CLOSED_DATE_CST:
            print(f"[monitor] 今日({MANUAL_CLOSED_DATE_CST})实票已出完提前收工停盘，本班不取数不发信，明日 11:00 自动恢复巡检")
            return {"closed": True}
        first = resume_at(health_path, now_cst) if scheduled else now_cst
        if scheduled and not in_hours(now_cst) and 0 < (first - now_cst).total_seconds() <= 35 * 60:
            # GitHub 的等待计时器已完成，开盘前不拉取赛程、伤停或盘口。
            print(f"[monitor] 等待北京时间 {first:%m-%d %H:%M} 开盘")
            time.sleep(max(0, (first - datetime.now(CST)).total_seconds()))
        if first.date() != now_cst.date() or not in_hours(datetime.now(CST)):
            print("[monitor] 夜间休息，本班不取数、不发信、不写巡检记录")
            return {"closed": True}

    prev_state: Optional[dict] = None
    if STATE_JSON.exists():
        try:
            prev_state = json.loads(STATE_JSON.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RuntimeError("上轮去重记录不可读，停止发信") from exc

    today_et = (datetime.now(timezone.utc) - timedelta(hours=5)).strftime("%Y-%m-%d")
    today_cst_tag = now_cst.strftime("%Y-%m-%d")
    need_init_sync = (
        not prev_state
        or prev_state.get("last_data_refresh_et") != today_et
        or (not slate_html_path and now_cst.hour >= 11 and prev_state.get("last_morning_sync_cst") != today_cst_tag)
    )
    if need_init_sync:
        try:
            print(f"[cloud_monitor] 每日首轮/早间完赛同步最新 NBA 完赛主库 (CST={today_cst_tag}, ET={today_et})...")
            run_fetch(seasons=[2024, 2025, 2026, 2027], max_workers=16)
            run_audit()
            sync_season_player_boxscores(MASTER_CSV, max_workers=16)
            if prev_state is None:
                prev_state = {}
            if now_cst.hour >= 11:
                prev_state["last_morning_sync_cst"] = today_cst_tag
            if (now_cst.hour == 13 and now_cst.minute >= 25) or now_cst.hour >= 14:
                prev_state["last_post_west_sync_cst"] = today_cst_tag
            if (now_cst.hour == 15 and now_cst.minute >= 15) or now_cst.hour >= 16:
                prev_state["last_late_ot_sync_cst"] = today_cst_tag
        except Exception as exc:
            print(f"::warning::当日赛果同步未完成 {type(exc).__name__}")
            today_et = (prev_state or {}).get("last_data_refresh_et", "")

    leagues_cfg, aliases_cfg = _load_configs()
    suite, calibrator, final_states, final_lg_state = _fit_production_models()
    box_cache_p = sync_season_player_boxscores(MASTER_CSV, max_workers=16)
    player_profiles = build_player_profiles(MASTER_CSV, box_cache_path=box_cache_p)
    _ = _build_nba_team_fundamentals(MASTER_CSV)

    if scheduled:
        ready = datetime.now(CST)
        first = resume_at(health_path, ready)
        if not in_hours(ready) or first.date() != ready.date():
            return {"closed": True}
        print(f"[monitor] 接班准备完成，本班首轮 {first:%Y-%m-%d %H:%M:%S} 北京时间")
        time.sleep(max(0, (first - datetime.now(CST)).total_seconds()))
    round_idx = 0
    last_summary: dict = {}
    limit = watch_minutes if watch_minutes > 0 else max_sprint_minutes if sprint_until_cutoff else 0
    initial = datetime.now(CST)
    deadline = shift_end(initial) if scheduled else initial + timedelta(minutes=limit)
    retrying = False
    while True:
        round_idx += 1
        started = datetime.now(CST)
        if not slate_html_path and not in_hours(started):
            return last_summary or {"closed": True}
        if not slate_html_path and started.hour >= 11:
            day_tag = started.strftime("%Y-%m-%d")
            need_morning = (prev_state or {}).get("last_morning_sync_cst") != day_tag
            need_west = (
                ((started.hour == 13 and started.minute >= 25) or started.hour >= 14)
                and (prev_state or {}).get("last_post_west_sync_cst") != day_tag
            )
            need_late_ot = (
                ((started.hour == 15 and started.minute >= 15) or started.hour >= 16)
                and (prev_state or {}).get("last_late_ot_sync_cst") != day_tag
            )
            if need_morning or need_west or need_late_ot:
                try:
                    wave_lbl = (
                        "15:15+ 晚间双加时兜底补同步"
                        if need_late_ot
                        else ("13:25+ 美西完赛全量补同步" if need_west else "11:00+ 美东早场完赛同步")
                    )
                    print(f"[cloud_monitor] {wave_lbl} NBA 主库与球员技术统计 ({day_tag})...")
                    run_fetch(seasons=[2024, 2025, 2026, 2027], max_workers=16)
                    run_audit()
                    box_cache_p = sync_season_player_boxscores(MASTER_CSV, max_workers=16)
                    suite, calibrator, final_states, final_lg_state = _fit_production_models()
                    player_profiles = build_player_profiles(MASTER_CSV, box_cache_path=box_cache_p)
                    today_et = (datetime.now(timezone.utc) - timedelta(hours=5)).strftime("%Y-%m-%d")
                    if prev_state is None:
                        prev_state = {}
                    prev_state["last_morning_sync_cst"] = day_tag
                    if need_west:
                        prev_state["last_post_west_sync_cst"] = day_tag
                    if need_late_ot:
                        prev_state["last_late_ot_sync_cst"] = day_tag
                except Exception as exc:
                    print(f"::warning::赛果补同步未完成 {type(exc).__name__}")
        try:
            curr_state, last_summary = _execute_single_scan_with_models(
                min_odds=min_odds, leagues_cfg=leagues_cfg, aliases_cfg=aliases_cfg, suite=suite,
                calibrator=calibrator, final_states=final_states, final_lg_state=final_lg_state,
                player_profiles=player_profiles, today_et=today_et, prev_state=prev_state,
                slate_html_path=slate_html_path, single_html_dir=single_html_dir,
                force_notify=force_notify and round_idx == 1, buy_only=buy_only,
            )
        except (requests.RequestException, ValueError, KeyError, TypeError, IndexError) as exc:
            if not scheduled:
                raise
            print(f"::warning::本轮采集或解析失败 {type(exc).__name__}，保留上次确认的状态")
            curr_state = prev_state or {}
            if STATE_JSON.is_file():
                curr_state = json.loads(STATE_JSON.read_text(encoding="utf-8"))
            last_summary = {"error": "scan", "n_on_sale": None}
        prev_state = curr_state
        row = record_scan(health_path, started, last_summary)
        print(f"[monitor] {row}")
        if git_checkpoint and not publish("alert" if last_summary.get("email_sent") else "scan"):
            # 不让下一班从未同步的旧基线继续发信。工作流退出步骤会再尝试一次。
            raise RuntimeError("本轮未能保存到远端")
        if handoff_after_scan or (not scheduled and not limit):
            break
        now = datetime.now(CST)
        interval = watch_interval_sec
        if sprint_until_cutoff and not watch_minutes:
            left = compute_minutes_to_today_cutoff(prev_state.get("matches", {}), now)
            if left is not None and not 0 < left <= 120:
                break
            interval = sprint_interval_sec
        failed = bool(last_summary.get("error") or last_summary.get("mail_failed"))
        # 同一时段最多加一次重试，长时间不可达时仍按原频率采集。
        wake = next_wake(started, now, interval, sprint_interval_sec, failed and not retrying)
        retrying = wake < next_wake(started, now, interval, sprint_interval_sec, False)
        if wake > deadline or (not slate_html_path and wake >= hours(started)[1]):
            break
        print(f"[monitor] 下一次巡检 {wake:%Y-%m-%d %H:%M:%S} 北京时间")
        time.sleep(max(0, (wake - datetime.now(CST)).total_seconds()))

    return last_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="竞彩篮球 V3.6 云端买点狙击盯盘、双源热备与临盘高频冲刺雷达")
    parser.add_argument("--min-odds", type=float, default=1.50)
    parser.add_argument("--slate-html", type=str, default=None)
    parser.add_argument("--single-dir", type=str, default=None)
    parser.add_argument("--force-notify", action="store_true", help="即使无变化也强制发送当前快照邮件")
    parser.add_argument("--test-email", action="store_true", help="发送一封联通性测试邮件立即退出")
    parser.add_argument("--sprint-until-cutoff", action="store_true", help="停售前单容器每3分钟秒级高频冲刺巡检模式")
    parser.add_argument("--sprint-interval-sec", type=int, default=180, help="冲刺模式重扫间隔秒数（默认 180 秒 = 3 分钟）")
    parser.add_argument("--max-sprint-minutes", type=int, default=48, help="冲刺模式单次最大守护分钟数（默认 48 分钟）")
    parser.add_argument("--git-checkpoint", action="store_true", help="冲刺守护中每次发信后立即向 Git 提交持久化状态防丢失")
    parser.add_argument("--buy-only", action="store_true", help="极简买点静默模式：有正式买点/一缺一铁腿/撤单才发邮件，无买点100%%保持静默")
    parser.add_argument("--watch-minutes", type=int, default=0, help="单容器长驻守护时长（分钟），容器内默认每10分钟巡检并在停售前50分钟自动加密至3分钟")
    parser.add_argument("--watch-interval-sec", type=int, default=600, help="长驻守护常规重扫间隔秒数（默认 600 秒 = 10 分钟）")
    parser.add_argument("--scheduled", action="store_true", help="按北京时间选择自动班次时长")
    parser.add_argument("--handoff-after-scan", action="store_true", help="发布一轮实测后立即交班")
    args = parser.parse_args()
    if not 0 <= args.watch_minutes <= 265:
        parser.error("watch-minutes must be 0..265")
    result = run_cloud_monitor_cycle(
        min_odds=args.min_odds,
        slate_html_path=args.slate_html,
        single_html_dir=args.single_dir,
        force_notify=args.force_notify,
        test_email_only=args.test_email,
        sprint_until_cutoff=args.sprint_until_cutoff,
        sprint_interval_sec=args.sprint_interval_sec,
        max_sprint_minutes=args.max_sprint_minutes,
        git_checkpoint=args.git_checkpoint,
        buy_only=args.buy_only,
        watch_minutes=args.watch_minutes,
        watch_interval_sec=args.watch_interval_sec,
        scheduled=args.scheduled,
        handoff_after_scan=args.handoff_after_scan,
    )
    if result.get("error") or result.get("mail_failed") or result.get("test_email_sent") is False:
        raise SystemExit("最后一轮数据或邮件确认失败，请检查运行记录")


if __name__ == "__main__":
    main()
