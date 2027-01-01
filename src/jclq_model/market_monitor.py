"""多源外围共识盘口、停售前分时斜率监控（Intraday Steam）与真实竞彩单关/历史盘口归档引擎（V3.2）。

核心能力：
1. 多源持牌庄家共识定价（Multi-Book Consensus）：
   - 聚合 Action Network 多庄实时主盘（DraftKings / FanDuel / BetRivers / BetMGM / HardRock / Market Consensus + Open）
     与 ESPN 官方实时盘，严格过滤滚球盘与高水替代盘（`|美式赔率| <= 165`）；
   - 对每家庄家独立做去水公允线反解，输出跨庄公允中位线（`consensus_fair_spread_home` / `consensus_fair_total`）、
     庄家间离散度（`spread_book_std`）与有效庄家数（`n_spread_books`），彻底告别单庄噪音；
2. 停售前分时变盘斜率追踪（Intraday Steam Velocity）：
   - 每次扫描自动将盘口快照追加至 `data/jclq_archive/intraday_snapshots.jsonl`，
     自动计算过去 15–180 分钟内的临场加速移盘量（`late_spread_steam`, `late_total_steam`），
     第一时间捕捉如 `21:10 -> 21:30` 临停售顺势破位机会；
3. 竞彩官方“真实单关白名单”解析与历史真竞彩盘口归档库（`jclq_historical_lines.csv`）：
   - 精确解析竞彩 `SF / RFSF / DXF / SFC` 四大玩法真实单关开售权限（胜分差全场可单关，胜负/让分/大小分仅官方开单关场次可单关）；
   - 自动沉淀真实竞彩每日初/终盘与 12 档胜分差完整历史库，供真实竞彩盘口回测使用。
"""

from __future__ import annotations

import json
import math
import re
import time
import os
import subprocess
from types import SimpleNamespace
from collections import Counter
from email.utils import parsedate_to_datetime
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

from jclq_model.fetch_data import _american_to_decimal, _canonical_abbr, _load_configs, _parse_float
from jclq_model.odds_math import devig_two_way, odds_to_fair_spread_home, odds_to_fair_total

ROOT_DIR = Path(__file__).resolve().parents[2]
ARCHIVE_DIR = ROOT_DIR / "data" / "jclq_archive"
INTRADAY_JSONL = ARCHIVE_DIR / "intraday_snapshots.jsonl"
JCLQ_HIST_CSV = ARCHIVE_DIR / "jclq_historical_lines.csv"

ACTION_NETWORK_NBA_URL = "https://api.actionnetwork.com/web/v2/scoreboard/nba"
WUBAI_TRADE_INDEX_URL = "https://trade.500.com/jclq/?playid=313&g=2"
WUBAI_LQ_ODDS_BASE = "https://odds.500.com/lq"
NON_NBA_CACHE_JSON = ROOT_DIR / "data" / "monitor_state" / "non_nba_shuju_cache.json"
CST = timezone(timedelta(hours=8))

BOOK_NAMES: Dict[str, str] = {
    "68": "DK",
    "69": "FD",
    "71": "BR",
    "75": "MGM",
    "49": "HR",
    "15": "Cons",
}

EURO_ASIA_BOOK_MAP: Dict[str, str] = {
    "*冠": "皇冠",
    "皇冠": "皇冠",
    "B*****": "365",
    "Bet365": "365",
    "bet365": "365",
    "*门": "澳门",
    "澳门": "澳门",
    "威***": "威廉",
    "威廉希尔": "威廉",
    "立*": "立博",
    "立博": "立博",
    "伟*": "伟德",
    "韦德": "伟德",
    "易**": "易胜博",
    "易胜博": "易胜博",
    "M*************": "Mara",
    "1**********": "10BET",
    "I**********": "Inter",
}


def _extract_an_book_spread(sp_entries: List[dict], home_id: int, away_id: int) -> Optional[Tuple[float, float, str]]:
    """从 Action Network 单庄 spread 数组提取赛前全场主盘去水公允线（主队视角）。"""
    h_cand = None
    a_cand = None
    for item in sp_entries:
        if item.get("is_live") is True:
            continue
        if item.get("period") not in (None, "event"):
            continue
        val = _parse_float(item.get("value"))
        odds = _parse_float(item.get("odds"))
        if val is None or odds is None or abs(odds) > 165 or abs(odds) < 100:
            continue
        side = str(item.get("side", "")).lower()
        tid = item.get("team_id")
        if side == "home" or tid == home_id:
            if h_cand is None or abs(abs(odds) - 110) < abs(abs(h_cand[1]) - 110):
                h_cand = (val, odds)
        elif side == "away" or tid == away_id:
            if a_cand is None or abs(abs(odds) - 110) < abs(abs(a_cand[1]) - 110):
                a_cand = (val, odds)

    if h_cand is None or a_cand is None:
        return None
    if abs(h_cand[0] + a_cand[0]) > 0.55:
        return None
    h_dec = _american_to_decimal(h_cand[1])
    a_dec = _american_to_decimal(a_cand[1])
    fair_sp = odds_to_fair_spread_home(h_cand[0], h_dec, a_dec)
    return float(h_cand[0]), float(fair_sp), f"{h_cand[0]:+.1f}"


def _extract_an_book_total(tot_entries: List[dict]) -> Optional[Tuple[float, float, str]]:
    """从 Action Network 单庄 total 数组提取赛前全场主盘去水公允总分。"""
    o_cand = None
    u_cand = None
    for item in tot_entries:
        if item.get("is_live") is True:
            continue
        if item.get("period") not in (None, "event"):
            continue
        val = _parse_float(item.get("value"))
        odds = _parse_float(item.get("odds"))
        if val is None or odds is None or abs(odds) > 165 or abs(odds) < 100:
            continue
        side = str(item.get("side", "")).lower()
        if side == "over":
            if o_cand is None or abs(abs(odds) - 110) < abs(abs(o_cand[1]) - 110):
                o_cand = (val, odds)
        elif side == "under":
            if u_cand is None or abs(abs(odds) - 110) < abs(abs(u_cand[1]) - 110):
                u_cand = (val, odds)

    if o_cand is None or u_cand is None:
        return None
    if abs(o_cand[0] - u_cand[0]) > 0.55:
        return None
    o_dec = _american_to_decimal(o_cand[1])
    u_dec = _american_to_decimal(u_cand[1])
    fair_tot = odds_to_fair_total(o_cand[0], o_dec, u_dec)
    return float(o_cand[0]), float(fair_tot), f"{o_cand[0]:.1f}"


def _extract_an_bet_splits_spread(
    sp_entries: List[dict], home_id: int, away_id: int
) -> Optional[Tuple[float, float]]:
    """V4.4 从 Action Network spread 数组提取主队视角的 (散户注单人数占比%, 真金白银资金占比%)。"""
    h_t, h_m = None, None
    a_t, a_m = None, None
    for item in sp_entries:
        if item.get("is_live") is True or item.get("period") not in (None, "event"):
            continue
        bi = item.get("bet_info")
        if not isinstance(bi, dict):
            continue
        t_pct = _parse_float((bi.get("tickets") or {}).get("percent"))
        m_pct = _parse_float((bi.get("money") or {}).get("percent"))
        if t_pct is None or m_pct is None:
            continue
        side = str(item.get("side", "")).lower()
        tid = item.get("team_id")
        if side == "home" or tid == home_id:
            h_t, h_m = float(t_pct), float(m_pct)
        elif side == "away" or tid == away_id:
            a_t, a_m = float(t_pct), float(m_pct)
    if h_t is not None and h_m is not None and (h_t > 0 or h_m > 0):
        return h_t, h_m
    if a_t is not None and a_m is not None and (a_t > 0 or a_m > 0):
        return round(100.0 - a_t, 1), round(100.0 - a_m, 1)
    return None


def _extract_an_bet_splits_total(tot_entries: List[dict]) -> Optional[Tuple[float, float]]:
    """V4.4 从 Action Network total 数组提取大分视角的 (散户注单人数占比%, 真金白银资金占比%)。"""
    o_t, o_m = None, None
    u_t, u_m = None, None
    for item in tot_entries:
        if item.get("is_live") is True or item.get("period") not in (None, "event"):
            continue
        bi = item.get("bet_info")
        if not isinstance(bi, dict):
            continue
        t_pct = _parse_float((bi.get("tickets") or {}).get("percent"))
        m_pct = _parse_float((bi.get("money") or {}).get("percent"))
        if t_pct is None or m_pct is None:
            continue
        side = str(item.get("side", "")).lower()
        if side == "over":
            o_t, o_m = float(t_pct), float(m_pct)
        elif side == "under":
            u_t, u_m = float(t_pct), float(m_pct)
    if o_t is not None and o_m is not None and (o_t > 0 or o_m > 0):
        return o_t, o_m
    if u_t is not None and u_m is not None and (u_t > 0 or u_m > 0):
        return round(100.0 - u_t, 1), round(100.0 - u_m, 1)
    return None


def _extract_an_book_ml_wp(ml_entries: List[dict], home_id: int, away_id: int) -> Optional[float]:
    h_odds = None
    a_odds = None
    for item in ml_entries:
        if item.get("is_live") is True:
            continue
        if item.get("period") not in (None, "event"):
            continue
        odds = _parse_float(item.get("odds"))
        if odds is None or abs(odds) < 100:
            continue
        side = str(item.get("side", "")).lower()
        tid = item.get("team_id")
        if side == "home" or tid == home_id:
            h_odds = odds
        elif side == "away" or tid == away_id:
            a_odds = odds
    if h_odds is None or a_odds is None:
        return None
    h_dec = _american_to_decimal(h_odds)
    a_dec = _american_to_decimal(a_odds)
    if not h_dec or not a_dec:
        return None
    try:
        return float(devig_two_way(h_dec, a_dec, method="power").prob_a)
    except ValueError:
        return None


def fetch_multibook_nba_consensus(
    espn_fallback: Optional[Dict[Tuple[str, str], dict]] = None,
    days_ahead: int = 2,
) -> Dict[Tuple[str, str], dict]:
    """拉取多源主流美盘（DK / FD / BetRivers / BetMGM / Consensus）共识公允线与庄家一致性指标。"""
    _, aliases_cfg = _load_configs()
    out: Dict[Tuple[str, str], dict] = {}
    base_utc = datetime.now(timezone.utc)
    dates_to_check = [(base_utc + timedelta(days=d)).strftime("%Y%m%d") for d in range(-1, days_ahead + 1)]

    seen_game_ids: Set[int] = set()
    for dt_str in dates_to_check:
        try:
            r = requests.get(
                ACTION_NETWORK_NBA_URL,
                params={"date": dt_str},
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) JCLQQuant/3.2"},
                timeout=10,
            )
            if r.status_code != 200:
                continue
            payload = r.json()
        except Exception:
            continue

        for g in payload.get("games", []):
            gid = g.get("id")
            if gid in seen_game_ids:
                continue
            seen_game_ids.add(gid)
            status = str(g.get("status", "")).lower()
            if status not in ("scheduled", "created", "pregame"):
                continue

            home_id = g.get("home_team_id")
            away_id = g.get("away_team_id")
            t_map = {t.get("id"): t.get("abbr", "") for t in g.get("teams", [])}
            h_abbr = _canonical_abbr(t_map.get(home_id, ""), aliases_cfg)
            a_abbr = _canonical_abbr(t_map.get(away_id, ""), aliases_cfg)
            if not h_abbr or not a_abbr:
                continue

            mkts = g.get("markets", {}) or {}
            # book_id="30" 是市场初盘 (Open)
            open_sp = None
            open_tot = None
            if "30" in mkts:
                ev30 = mkts["30"].get("event", {})
                sp30 = _extract_an_book_spread(ev30.get("spread", []), home_id, away_id)
                tot30 = _extract_an_book_total(ev30.get("total", []))
                if sp30:
                    open_sp = sp30[1]
                if tot30:
                    open_tot = tot30[1]

            sp_fairs: List[float] = []
            sp_tags: List[str] = []
            tot_fairs: List[float] = []
            tot_tags: List[str] = []
            ml_wps: List[float] = []
            sp_splits: Optional[Tuple[float, float]] = None
            tot_splits: Optional[Tuple[float, float]] = None
            num_bets = int(_parse_float(g.get("num_bets")) or 0)

            for bid in ("15", "68", "69", "71", "75", "49"):
                if bid not in mkts:
                    continue
                ev_b = mkts[bid].get("event", {})
                if sp_splits is None:
                    sp_splits = _extract_an_bet_splits_spread(ev_b.get("spread", []), home_id, away_id)
                if tot_splits is None:
                    tot_splits = _extract_an_bet_splits_total(ev_b.get("total", []))

            for bid in ("68", "69", "71", "75", "49", "15"):
                if bid not in mkts:
                    continue
                bname = BOOK_NAMES.get(bid, f"B{bid}")
                ev_m = mkts[bid].get("event", {})
                sp_res = _extract_an_book_spread(ev_m.get("spread", []), home_id, away_id)
                if sp_res is not None:
                    sp_fairs.append(sp_res[1])
                    sp_tags.append(f"{bname}:{sp_res[2]}")
                tot_res = _extract_an_book_total(ev_m.get("total", []))
                if tot_res is not None:
                    tot_fairs.append(tot_res[1])
                    tot_tags.append(f"{bname}:{tot_res[2]}")
                wp_res = _extract_an_book_ml_wp(ev_m.get("moneyline", []), home_id, away_id)
                if wp_res is not None:
                    ml_wps.append(wp_res)

            if not sp_fairs and not tot_fairs:
                continue

            cons_sp = round(float(np.median(sp_fairs)), 2) if sp_fairs else None
            sp_std = round(float(np.std(sp_fairs)), 2) if len(sp_fairs) >= 2 else 0.0
            cons_tot = round(float(np.median(tot_fairs)), 2) if tot_fairs else None
            tot_std = round(float(np.std(tot_fairs)), 2) if len(tot_fairs) >= 2 else 0.0
            cons_wp = round(float(np.median(ml_wps)), 4) if ml_wps else None

            out[(a_abbr, h_abbr)] = {
                "provider": f"MultiBook({max(len(sp_fairs), len(tot_fairs))}家共识)",
                "open_sp": round(open_sp, 2) if open_sp is not None else None,
                "fair_sp_now": cons_sp,
                "sp_move": round(cons_sp - open_sp, 2) if (cons_sp is not None and open_sp is not None) else None,
                "n_sp_books": len(sp_fairs),
                "sp_book_std": sp_std,
                "sp_books_detail": "/".join(sp_tags[:4]),
                "open_tot": round(open_tot, 2) if open_tot is not None else None,
                "fair_tot_now": cons_tot,
                "tot_move": round(cons_tot - open_tot, 2) if (cons_tot is not None and open_tot is not None) else None,
                "n_tot_books": len(tot_fairs),
                "tot_book_std": tot_std,
                "tot_books_detail": "/".join(tot_tags[:4]),
                "ext_h_wp": cons_wp,
                "num_bets": num_bets,
                "sp_home_ticket_pct": sp_splits[0] if sp_splits is not None else None,
                "sp_home_money_pct": sp_splits[1] if sp_splits is not None else None,
                "tot_over_ticket_pct": tot_splits[0] if tot_splits is not None else None,
                "tot_over_money_pct": tot_splits[1] if tot_splits is not None else None,
            }

    # 用 ESPN DraftKings 补齐任何未命中场次的回退数据
    if espn_fallback:
        for key, ef in espn_fallback.items():
            if key not in out:
                out[key] = {
                    "provider": ef.get("provider") or "DraftKings(ESPN)",
                    "open_sp": ef.get("open_sp"),
                    "fair_sp_now": ef.get("fair_sp_now"),
                    "sp_move": ef.get("sp_move"),
                    "n_sp_books": 1 if ef.get("fair_sp_now") is not None else 0,
                    "sp_book_std": 0.0,
                    "sp_books_detail": f"DK:{ef['fair_sp_now']:+.1f}" if ef.get("fair_sp_now") is not None else "",
                    "open_tot": ef.get("open_tot"),
                    "fair_tot_now": ef.get("fair_tot_now"),
                    "tot_move": ef.get("tot_move"),
                    "n_tot_books": 1 if ef.get("fair_tot_now") is not None else 0,
                    "tot_book_std": 0.0,
                    "tot_books_detail": f"DK:{ef['fair_tot_now']:.1f}" if ef.get("fair_tot_now") is not None else "",
                    "ext_h_wp": ef.get("ext_h_wp"),
                    "num_bets": 0,
                    "sp_home_ticket_pct": None,
                    "sp_home_money_pct": None,
                    "tot_over_ticket_pct": None,
                    "tot_over_money_pct": None,
                }
            else:
                # 若 AN 缺 open，借用 ESPN open
                if out[key]["open_sp"] is None and ef.get("open_sp") is not None:
                    out[key]["open_sp"] = ef["open_sp"]
                    if out[key]["fair_sp_now"] is not None:
                        out[key]["sp_move"] = round(out[key]["fair_sp_now"] - ef["open_sp"], 2)
                if out[key]["open_tot"] is None and ef.get("open_tot") is not None:
                    out[key]["open_tot"] = ef["open_tot"]
                    if out[key]["fair_tot_now"] is not None:
                        out[key]["tot_move"] = round(out[key]["fair_tot_now"] - ef["open_tot"], 2)
    return out


def record_and_compute_intraday_steam(
    code: str,
    jclq_spread: Optional[float],
    jclq_total: Optional[float],
    ext_fair_spread: Optional[float],
    ext_fair_total: Optional[float],
    now_utc: Optional[datetime] = None,
    *,
    ext_sp_source: Optional[str] = None,
    ext_tot_source: Optional[str] = None,
    ext_wp_source: Optional[str] = None,
) -> Dict[str, Optional[float]]:
    """追加分时快照并计算过去 15–180 分钟内的临停售加速移盘斜率（捕捉晚间突破）。"""
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    now_dt = now_utc or datetime.now(timezone.utc)
    now_ts = now_dt.timestamp()

    prev_sp_ref: Optional[float] = None
    prev_tot_ref: Optional[float] = None
    prev_jclq_sp_ref: Optional[float] = None
    prev_jclq_tot_ref: Optional[float] = None
    short_sp_ref: Optional[float] = None
    short_tot_ref: Optional[float] = None
    day_ext_sps: List[float] = []
    day_ext_tots: List[float] = []
    if ext_fair_spread is not None and math.isfinite(ext_fair_spread):
        day_ext_sps.append(float(ext_fair_spread))
    if ext_fair_total is not None and math.isfinite(ext_fair_total):
        day_ext_tots.append(float(ext_fair_total))
    if INTRADAY_JSONL.exists():
        try:
            with INTRADAY_JSONL.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    if rec.get("code") != code:
                        continue
                    age_min = (now_ts - float(rec.get("ts", 0.0))) / 60.0
                    if 0.0 <= age_min <= 960.0:
                        if rec.get("ext_sp") is not None and rec.get("ext_sp_source") == ext_sp_source:
                            day_ext_sps.append(float(rec["ext_sp"]))
                        if rec.get("ext_tot") is not None and rec.get("ext_tot_source") == ext_tot_source:
                            day_ext_tots.append(float(rec["ext_tot"]))
                    # 短周期 10-55 分钟临盘加速斜率锚点
                    if 10.0 <= age_min <= 55.0:
                        if (short_sp_ref is None and rec.get("ext_sp") is not None
                                and rec.get("ext_sp_source") == ext_sp_source):
                            short_sp_ref = float(rec["ext_sp"])
                        if (short_tot_ref is None and rec.get("ext_tot") is not None
                                and rec.get("ext_tot_source") == ext_tot_source):
                            short_tot_ref = float(rec["ext_tot"])
                    # 选取距今 10 到 240 分钟之间最早的一次有效快照作晚间变盘锚点
                    if 10.0 <= age_min <= 240.0:
                        # 只用同一市场、同一来源的历史值。旧记录不推测来源。
                        if (prev_sp_ref is None and rec.get("ext_sp") is not None
                                and rec.get("ext_sp_source") == ext_sp_source):
                            prev_sp_ref = float(rec["ext_sp"])
                        if (prev_tot_ref is None and rec.get("ext_tot") is not None
                                and rec.get("ext_tot_source") == ext_tot_source):
                            prev_tot_ref = float(rec["ext_tot"])
                        if prev_jclq_sp_ref is None and rec.get("jclq_sp") is not None:
                            prev_jclq_sp_ref = float(rec["jclq_sp"])
                        if prev_jclq_tot_ref is None and rec.get("jclq_tot") is not None:
                            prev_jclq_tot_ref = float(rec["jclq_tot"])
        except Exception:
            pass

    snap = {
        "ts": round(now_ts, 1),
        "time_cst": now_dt.astimezone(CST).strftime("%Y-%m-%d %H:%M:%S"),
        "code": code,
        "jclq_sp": jclq_spread,
        "jclq_tot": jclq_total,
        "ext_sp": ext_fair_spread,
        "ext_tot": ext_fair_total,
        "ext_sp_source": ext_sp_source,
        "ext_tot_source": ext_tot_source,
        "ext_wp_source": ext_wp_source,
    }
    with INTRADAY_JSONL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(snap, ensure_ascii=False) + "\n")

    late_sp_steam = round(ext_fair_spread - prev_sp_ref, 2) if (ext_fair_spread is not None and prev_sp_ref is not None) else None
    short_sp_vel = round(ext_fair_spread - short_sp_ref, 2) if (ext_fair_spread is not None and short_sp_ref is not None) else None
    late_tot_steam = round(ext_fair_total - prev_tot_ref, 2) if (ext_fair_total is not None and prev_tot_ref is not None) else None
    short_tot_vel = round(ext_fair_total - short_tot_ref, 2) if (ext_fair_total is not None and short_tot_ref is not None) else None
    late_jclq_sp_move = round(jclq_spread - prev_jclq_sp_ref, 2) if (jclq_spread is not None and prev_jclq_sp_ref is not None) else None
    late_jclq_tot_move = round(jclq_total - prev_jclq_tot_ref, 2) if (jclq_total is not None and prev_jclq_tot_ref is not None) else None
    intraday_min_sp = round(min(day_ext_sps), 2) if day_ext_sps else None
    intraday_max_sp = round(max(day_ext_sps), 2) if day_ext_sps else None
    intraday_min_tot = round(min(day_ext_tots), 2) if day_ext_tots else None
    intraday_max_tot = round(max(day_ext_tots), 2) if day_ext_tots else None
    return {
        "late_sp_steam": late_sp_steam,
        "short_sp_vel": short_sp_vel,
        "intraday_min_sp": intraday_min_sp,
        "intraday_max_sp": intraday_max_sp,
        "late_tot_steam": late_tot_steam,
        "short_tot_vel": short_tot_vel,
        "intraday_min_tot": intraday_min_tot,
        "intraday_max_tot": intraday_max_tot,
        "late_jclq_sp_move": late_jclq_sp_move,
        "late_jclq_tot_move": late_jclq_tot_move,
    }


def prune_intraday_snapshots(keep_days: int = 14, now_utc: Optional[datetime] = None) -> int:
    """自动滚动修剪超过 `keep_days` 天的分时流水快照，防止 Git 仓库历史与文件体积无限膨胀。"""
    if not INTRADAY_JSONL.exists():
        return 0
    cutoff_ts = (now_utc or datetime.now(timezone.utc)).timestamp() - keep_days * 86400.0
    kept: List[str] = []
    removed = 0
    try:
        with INTRADAY_JSONL.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                    if float(rec.get("ts", 0.0)) >= cutoff_ts:
                        kept.append(s)
                    else:
                        removed += 1
                except Exception:
                    removed += 1
        if removed > 0:
            INTRADAY_JSONL.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")
    except Exception:
        return 0
    return removed


def parse_cpbao_single_whitelist(
    single_html_paths: Optional[Dict[str, str]] = None,
) -> Optional[Dict[str, Set[str]]]:
    """解析竞彩各玩法单关白名单（SF / RFSF / DXF / SFC）。

    注：
    - 若未提供 `single_html_paths`（例如离线单元测试），返回 `None`（由调用方决定回退策略）；
    - 若提供了 `single_html_paths`（由 `run_live_jclq.ps1` 实时抓取 `passMode=SINGLE` 页面）：
      仅纳入本轮单关页面明确出现的场次及对应玩法。
    """
    if not single_html_paths:
        return None

    mk_to_markets: Dict[str, Set[str]] = {}
    for market_key, html_p in single_html_paths.items():
        mkt = market_key.upper()
        p = Path(html_p)
        if not p.exists():
            continue
        raw = p.read_bytes()
        txt = raw.decode("utf-8", errors="replace")
        if "周" not in txt and "美职篮" not in txt:
            txt = raw.decode("gb18030", errors="replace")
        for m in re.finditer(r'mk="([^"]+)"', txt):
            mk = m.group(1).strip()
            mk_to_markets.setdefault(mk, set()).add(mkt)
    return mk_to_markets


def archive_jclq_rows_to_history(jclq_rows: List[dict], snapshot_tag: str = "live") -> Path:
    """将解析出的真实竞彩盘口（含让分、大小分、胜负与 12 档胜分差 SP）持久化归档到本地历史库。"""
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    if not jclq_rows:
        return JCLQ_HIST_CSV

    now_cst = datetime.now(CST).strftime("%Y-%m-%d %H:%M:%S")
    records: List[dict] = []
    for r in jclq_rows:
        mk = str(r.get("mk") or r.get("code") or "")
        if not mk:
            continue
        records.append(
            {
                "mk": mk,
                "code": r.get("code", ""),
                "match_date": mk.split("-")[0] if "-" in mk else "",
                "league": r.get("league", ""),
                "away_cn": r.get("away_cn", ""),
                "home_cn": r.get("home_cn", ""),
                "away_abbr": r.get("away_abbr") or "",
                "home_abbr": r.get("home_abbr") or "",
                "tip_cst": r.get("tip_cst", ""),
                "cutoff_cst": r.get("cutoff_cst", ""),
                "is_ended": bool(r.get("ended", r.get("is_ended", False))),
                "sf_away_sp": r.get("sf_away_sp"),
                "sf_home_sp": r.get("sf_home_sp"),
                "spread_home": r.get("spread_home"),
                "rfsf_away_sp": r.get("rfsf_away_sp"),
                "rfsf_home_sp": r.get("rfsf_home_sp"),
                "total_line": r.get("total_line"),
                "dxf_over_sp": r.get("dxf_over_sp"),
                "dxf_under_sp": r.get("dxf_under_sp"),
                "single_markets": ",".join(sorted(r.get("single_allowed_markets", ["SFC"]))),
                "sfc_json": json.dumps(r.get("sfc_sp_map", {}), ensure_ascii=False),
                "snapshot_tag": snapshot_tag,
                "updated_cst": now_cst,
            }
        )

    new_df = pd.DataFrame(records)
    if JCLQ_HIST_CSV.exists():
        old_df = pd.read_csv(JCLQ_HIST_CSV, dtype={"mk": str, "match_date": str})
        merged = pd.concat([old_df, new_df], ignore_index=True)
        merged = merged.drop_duplicates(subset=["mk"], keep="last")
    else:
        merged = new_df

    merged = merged.sort_values(["mk"]).reset_index(drop=True)
    merged.to_csv(JCLQ_HIST_CSV, index=False, encoding="utf-8")
    return JCLQ_HIST_CSV


_RE_500_ASIAN_ROW = re.compile(
    r"^(\S+)\s+"
    r"([01]\.\d{2})\s+([+-]?\d+(?:\.\d+)?)\s+([01]\.\d{2})\s+"
    r"\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\s+"
    r"([01]\.\d{2})\s+([+-]?\d+(?:\.\d+)?)\s+([01]\.\d{2})\s+"
    r"\d{4}-\d{2}-\d{2}"
)
_RE_500_OUZHI_ROW = re.compile(
    r"^\d+\s+(\S+)\s+(\d+\.\d{2})\s+(\d+\.\d{2})\s+\d+\.\d+%\s+\d+\.\d+%"
)
_RE_500_HISTORY_ROW = re.compile(
    r"^(\S+)\s+(\d{4}-\d{2}-\d{2})\s+.+?\s+(\d+)-(\d+)\s+.+?\s+([胜负])(?:\s|$)"
)


def parse_500_rangfen_or_zongfen_html(html_text: str, is_total: bool = False) -> dict:
    """解析 500.com 篮球让分(rangfen.php)或总分(zongfen.php)页面，提取欧亚主流庄家去水共识线与初终盘移盘量。

    - 让分表列序：`公司 | 客队香港盘水 | 即时主让盘口 | 主队香港盘水 | 变化时间 | 客初水 | 初盘主让 | 主初水`
    - 总分表列序：`公司 | 大球香港盘水 | 即时总分盘口 | 小球香港盘水 | 变化时间 | 大初水 | 初盘总分 | 小初水`
    """
    soup = BeautifulSoup(html_text, "html.parser")
    fairs_now: List[float] = []
    fairs_open: List[float] = []
    tags: List[str] = []

    seen = set()
    for tr in (soup.find(id="loop_f") or soup).find_all("tr"):
        cells = [c.get_text("", strip=True).replace("\xa0", "") for c in tr.find_all("td")]
        # 正式页面有复选框、公司编号和末列详情。不能使用隐藏的 JS 盘口值。
        if len(cells) == 11:
            key = re.search(r"pop\(event,\s*(\d+),\s*'\d+',\s*\d+,\s*([12])\)", str(tr))
            if not key or key[2] != ("1" if is_total else "2") or key[1] == "1":
                continue
            _, raw_bk, hk_left_s, line_now_s, hk_right_s, stamp, op_left_s, line_op_s, op_right_s, *_ = cells
            if not raw_bk or re.search("官|竞彩|体彩", raw_bk):
                continue
            try:
                if datetime.fromisoformat(stamp).replace(tzinfo=CST) > datetime.now(CST) + timedelta(minutes=1):
                    continue
            except ValueError:
                continue
            book_id = key[1]
            bname = EURO_ASIA_BOOK_MAP.get(raw_bk, f"500#{book_id}")
        else:
            txt = " ".join(tr.get_text(" ", strip=True).split())
            m = _RE_500_ASIAN_ROW.match(txt)
            if not m:
                continue
            raw_bk, hk_left_s, line_now_s, hk_right_s, op_left_s, line_op_s, op_right_s = m.groups()
            book_id = bname = EURO_ASIA_BOOK_MAP.get(raw_bk)
        if not bname or book_id in seen:
            continue
        try:
            hk_l, ln_now, hk_r = float(hk_left_s), float(line_now_s), float(hk_right_s)
        except ValueError:
            continue
        if not (0.55 <= hk_l <= 1.35 and 0.55 <= hk_r <= 1.35 and math.isfinite(ln_now)):
            continue
        if is_total and ln_now <= 0:
            continue
        seen.add(book_id)
        if is_total:
            fair_n = odds_to_fair_total(ln_now, 1.0 + hk_l, 1.0 + hk_r)
            tags.append(f"{bname}:{ln_now:.1f}")
        else:
            # rangfen: 左列为客队水位，右列为主队水位；盘口 ln_now 为主队视角（负=主让，正=主受让）
            fair_n = odds_to_fair_spread_home(ln_now, 1.0 + hk_r, 1.0 + hk_l)
            tags.append(f"{bname}:{ln_now:+.1f}")

        fairs_now.append(float(fair_n))
        try:
            op_l, ln_op, op_r = float(op_left_s), float(line_op_s), float(op_right_s)
        except ValueError:
            continue
        if not (0.55 <= op_l <= 1.35 and 0.55 <= op_r <= 1.35 and math.isfinite(ln_op)):
            continue
        if is_total and ln_op <= 0:
            continue
        fair_o = (odds_to_fair_total(ln_op, 1.0 + op_l, 1.0 + op_r) if is_total
                  else odds_to_fair_spread_home(ln_op, 1.0 + op_r, 1.0 + op_l))
        fairs_open.append(float(fair_o))

    if not fairs_now:
        return {}
    cons_now = round(float(np.median(fairs_now)), 2)
    cons_open = round(float(np.median(fairs_open)), 2) if len(fairs_open) == len(fairs_now) else None
    std_now = round(float(np.std(fairs_now)), 2) if len(fairs_now) >= 2 else 0.0
    return {
        "open": cons_open,
        "fair_now": cons_now,
        "move": round(cons_now - cons_open, 2) if cons_open is not None else None,
        "n_books": len(fairs_now),
        "std": std_now,
        "detail": "/".join(tags),
    }


def parse_500_ouzhi_html(html_text: str) -> Optional[float]:
    """解析 500.com 篮球欧指(ouzhi.php)，剔除竞彩官方(官*)后对各国际庄家做 Power 去水，输出主队公允胜率。"""
    return _parse_500_moneylines(html_text)[0]


def _parse_500_moneylines(html_text: str) -> Tuple[Optional[float], int]:
    """只计入独赢去水成功的独立庄家。"""
    soup = BeautifulSoup(html_text, "html.parser")
    home_wps: List[float] = []
    seen = set()
    rows = (soup.find(id="datatable") or soup).find_all("tr")
    for i, tr in enumerate(rows):
        cells = tr.find_all("td")
        if len(cells) == 9:
            # 第一行是初赔，第二行才是即时客胜、主胜。
            checkbox = tr.select_one('input[type="checkbox"]')
            book_id = str(checkbox.get("value", "")) if checkbox else ""
            if not book_id.isdigit() or book_id == "1" or i + 1 >= len(rows):
                continue
            prices = rows[i + 1].find_all("td")
            if len(prices) != 5:
                continue
            raw_bk = cells[1].get_text(strip=True)
            away_dec_s, home_dec_s = [p.get_text(strip=True) for p in prices[:2]]
        else:
            txt = " ".join(tr.get_text(" ", strip=True).split())
            m = _RE_500_OUZHI_ROW.match(txt)
            if not m:
                continue
            raw_bk, away_dec_s, home_dec_s = m.groups()
            book_id = EURO_ASIA_BOOK_MAP.get(raw_bk, raw_bk)
        if not raw_bk or re.search("官|竞彩|体彩", raw_bk) or book_id in seen:
            continue
        try:
            a_dec, h_dec = float(away_dec_s), float(home_dec_s)
            if math.isfinite(a_dec) and math.isfinite(h_dec) and a_dec > 1.02 and h_dec > 1.02:
                wp_h = float(devig_two_way(h_dec, a_dec, method="power").prob_a)
                home_wps.append(wp_h)
                seen.add(book_id)
        except Exception:
            continue
    if not home_wps:
        return None, 0
    return round(float(np.median(home_wps)), 4), len(home_wps)


def _parse_single_team_shuju_table(tb, match_local_date: date, current_league_cn: str = "") -> Optional[dict]:
    """解析 shuju.php 单队最近 10 场各项赛事真实完赛表（自动计算胜率、连胜/连败、得失分与跨联赛 48h 背靠背）。"""
    games: List[dict] = []
    for tr in tb.find_all("tr")[1:]:
        txt = " ".join(tr.get_text(" ", strip=True).split())
        m = _RE_500_HISTORY_ROW.match(txt)
        if not m:
            continue
        comp, dt_s, p1_s, p2_s, wl_ch = m.groups()
        try:
            g_date = datetime.strptime(dt_s, "%Y-%m-%d").date()
            p1, p2 = int(p1_s), int(p2_s)
        except ValueError:
            continue
        won = (wl_ch == "胜")
        team_pts = max(p1, p2) if won else min(p1, p2)
        opp_pts = min(p1, p2) if won else max(p1, p2)
        games.append({
            "comp": comp,
            "date": g_date,
            "won": won,
            "team_pts": team_pts,
            "opp_pts": opp_pts,
            "total": team_pts + opp_pts,
            "margin": team_pts - opp_pts,
        })
    return _summarize_team_history(games, match_local_date, current_league_cn)


def _summarize_team_history(games: List[dict], match_local_date: date,
                            current_league_cn: str = "") -> Optional[dict]:
    """不同来源的已完赛记录使用相同的近期状态算法。"""
    if len(games) < 3:
        return None

    # 确保按日期倒序（最近一场排第 0 位）
    games.sort(key=lambda x: x["date"], reverse=True)
    wins = sum(1 for g in games if g["won"])
    n_g = len(games)

    streak = 0
    first_won = games[0]["won"]
    for g in games:
        if g["won"] == first_won:
            streak += (1 if first_won else -1)
        else:
            break

    days_rest = (match_local_date - games[0]["date"]).days
    is_b2b = (0 <= days_rest <= 1)
    is_cross_b2b = bool(is_b2b and current_league_cn and games[0]["comp"] not in current_league_cn)

    def _damped_margin(m: float, knee: float = 22.0) -> float:
        if abs(m) <= knee:
            return float(m)
        return math.copysign(knee + 0.35 * (abs(m) - knee), m)

    l5 = games[:5]
    l5_ppg = round(float(np.mean([g["team_pts"] for g in l5])), 1)
    l5_opp_ppg = round(float(np.mean([g["opp_pts"] for g in l5])), 1)
    l10_opp_ppg = round(float(np.mean([g["opp_pts"] for g in games])), 1)
    l5_tot_med = round(float(np.median([g["total"] for g in l5])), 1)
    net_l10 = round(float(np.mean([_damped_margin(g["margin"]) for g in games])), 1)
    net_l5 = round(float(np.mean([_damped_margin(g["margin"]) for g in l5])), 1)

    st_lbl = f"{streak}连胜" if streak >= 2 else (f"{abs(streak)}连败" if streak <= -2 else ("上场胜" if streak == 1 else "上场负"))
    b2b_lbl = f",跨赛B2B({games[0]['comp']})" if is_cross_b2b else (",B2B" if is_b2b else (f",休{days_rest}天" if 2 <= days_rest <= 9 else ""))
    summary = f"近{n_g}场{wins}-{n_g - wins}({st_lbl},Net{net_l10:+.1f}{b2b_lbl})"

    return {
        "n_games": n_g,
        "wins": wins,
        "win_rate": round(wins / max(n_g, 1), 3),
        "streak": streak,
        "days_rest": days_rest,
        "is_b2b": is_b2b,
        "is_cross_b2b": is_cross_b2b,
        "last_comp": games[0]["comp"],
        "last_date": games[0]["date"].strftime("%Y-%m-%d"),
        "l5_ppg": l5_ppg,
        "l5_opp_ppg": l5_opp_ppg,
        "l10_opp_ppg": l10_opp_ppg,
        "l5_total_med": l5_tot_med,
        "net_l10": net_l10,
        "net_l5": net_l5,
        "summary": summary,
    }


def parse_500_shuju_fundamentals_html(
    html_text: str,
    tip_cst_str: str = "",
    league: str = "",
    league_cn: str = "",
) -> Optional[dict]:
    """解析 500.com shuju.php 两队近期真实战绩、攻防得失分、跨国背靠背与独立盲测均值。"""
    soup = BeautifulSoup(html_text, "html.parser")
    cand_tables = []
    for tb in soup.find_all("table"):
        rows = tb.find_all("tr")
        if len(rows) < 4:
            continue
        hdr = " ".join(rows[0].get_text(" ", strip=True).split())
        if "赛事" in hdr and "时间" in hdr and "比分" in hdr and "胜负" in hdr:
            cand_tables.append(tb)
            if len(cand_tables) >= 2:
                break
    if len(cand_tables) < 2:
        return None

    # 欧洲赛事通常在北京时间次日凌晨 00:00–04:30 开球，对应欧洲当地时间前一日晚间
    now_cst = datetime.now(CST)
    match_local_date = now_cst.date()
    m_tip = re.search(r"(?:(\d{4})-)?(\d{2})-(\d{2})\s+(\d{2}):(\d{2})", tip_cst_str or "")
    if m_tip:
        yr_s, mm_s, dd_s, hh_s, mi_s = m_tip.groups()
        mm, dd, hh, mi = int(mm_s), int(dd_s), int(hh_s), int(mi_s)
        if yr_s:
            yr = int(yr_s)
        elif now_cst.month == 12 and mm == 1:
            yr = now_cst.year + 1
        elif now_cst.month == 1 and mm == 12:
            yr = now_cst.year - 1
        else:
            yr = now_cst.year
        try:
            tip_dt = datetime(yr, mm, dd, hh, mi, tzinfo=CST)
            if league in ("EuroLeague", "ACB", "BBL", "EuroCup", "FIBA") and hh <= 6:
                match_local_date = (tip_dt - timedelta(hours=7)).date()
            else:
                match_local_date = tip_dt.date()
        except ValueError:
            pass

    away_f = _parse_single_team_shuju_table(cand_tables[0], match_local_date, league_cn)
    home_f = _parse_single_team_shuju_table(cand_tables[1], match_local_date, league_cn)
    return _combine_team_form(away_f, home_f)


def _combine_team_form(away_f: Optional[dict], home_f: Optional[dict]) -> Optional[dict]:
    """保持各数据源的主客方向和基本面估值一致。"""
    if not away_f or not home_f:
        return None

    # 独立基本面盲测定价（经验收缩 0.50 系数 + 主场优势 +2.6 分 + 跨赛背靠背体能惩罚 2.2 分）
    raw_diff_l10 = home_f["net_l10"] - away_f["net_l10"]
    raw_diff_l5 = home_f["net_l5"] - away_f["net_l5"]
    b2b_adj = (-2.2 if home_f["is_b2b"] else 0.0) + (2.2 if away_f["is_b2b"] else 0.0)
    mu_margin_blind = round(0.30 * raw_diff_l10 + 0.22 * raw_diff_l5 + 2.6 + b2b_adj, 2)
    mu_total_blind = round(0.5 * (home_f["l5_ppg"] + home_f["l5_opp_ppg"] + away_f["l5_ppg"] + away_f["l5_opp_ppg"]), 1)

    if away_f["is_b2b"] and home_f["is_b2b"]:
        b2b_tag = "双B2B"
    elif away_f["is_b2b"]:
        b2b_tag = "客跨赛B2B" if away_f["is_cross_b2b"] else "客B2B"
    elif home_f["is_b2b"]:
        b2b_tag = "主跨赛B2B" if home_f["is_cross_b2b"] else "主B2B"
    else:
        b2b_tag = ""

    return {
        "away": away_f,
        "home": home_f,
        "b2b_tag": b2b_tag,
        "fund_summary": f"{away_f['summary']} @ {home_f['summary']}",
        "mu_margin_blind": mu_margin_blind,
        "mu_total_blind": mu_total_blind,
    }


def merge_non_nba_fundamentals_conservative(
    fnd_a: Optional[dict],
    fnd_b: Optional[dict],
) -> Optional[dict]:
    """双源（500.com vs 大象比分）非 NBA 战绩交叉防漏场取严合并器（V4.6.4）。

    核心防线：
    1. 单源可能漏收录欧战/杯赛或最近一场完赛（如 500 漏记穆尔西亚跨周失利误报 3 连胜，而大象完整收录为 5-5 上场负）；
    2. 基线分差（net_l10/net_l5/last_date）优先采信最近完赛日期更新（last_date 较晚）或场次更全的一侧；
    3. 连胜与胜率输出严格上下界：当该队作为【我方推荐方向】时一律取 `streak_min` / `win_rate_min`（从严下界），
       当该队作为【对手】时一律取 `streak_max` / `win_rate_max`（从严上界）；
    4. 背靠背排雷取并集：任一源检测到 0-1 天内刚打过比赛（含跨赛 B2B），立即标记 `is_b2b = True`。
    """
    valid_a = isinstance(fnd_a, dict) and isinstance(fnd_a.get("away"), dict) and isinstance(fnd_a.get("home"), dict)
    valid_b = isinstance(fnd_b, dict) and isinstance(fnd_b.get("away"), dict) and isinstance(fnd_b.get("home"), dict)
    if not valid_a and not valid_b:
        return fnd_b if isinstance(fnd_b, dict) else fnd_a
    if valid_a and not valid_b:
        return dict(fnd_a)  # type: ignore[arg-type]
    if valid_b and not valid_a:
        return dict(fnd_b)  # type: ignore[arg-type]

    assert fnd_a is not None and fnd_b is not None
    merged_teams: Dict[str, dict] = {}
    conflicts: List[str] = []

    for side, side_cn in (("away", "客"), ("home", "主")):
        ta = dict(fnd_a[side])
        tb = dict(fnd_b[side])
        key_a = (str(ta.get("last_date") or ""), int(ta.get("n_games") or 0))
        key_b = (str(tb.get("last_date") or ""), int(tb.get("n_games") or 0))
        if key_b > key_a:
            base_t = dict(tb)
        elif key_a > key_b:
            base_t = dict(ta)
        else:
            base_t = dict(tb)
            for num_k in ("l5_ppg", "l5_opp_ppg", "l10_opp_ppg", "l5_total_med", "net_l10", "net_l5"):
                if isinstance(ta.get(num_k), (int, float)) and isinstance(tb.get(num_k), (int, float)):
                    base_t[num_k] = round(0.5 * (float(ta[num_k]) + float(tb[num_k])), 1)

        st_a, st_b = int(ta.get("streak", 0)), int(tb.get("streak", 0))
        wr_a, wr_b = float(ta.get("win_rate", 0.5)), float(tb.get("win_rate", 0.5))
        rest_a, rest_b = int(ta.get("days_rest", 99)), int(tb.get("days_rest", 99))
        b2b_a, b2b_b = bool(ta.get("is_b2b", False)), bool(tb.get("is_b2b", False))

        base_t["streak_min"] = min(st_a, st_b)
        base_t["streak_max"] = max(st_a, st_b)
        base_t["win_rate_min"] = round(min(wr_a, wr_b), 3)
        base_t["win_rate_max"] = round(max(wr_a, wr_b), 3)
        base_t["days_rest"] = min(rest_a, rest_b)
        base_t["is_b2b"] = bool(b2b_a or b2b_b)
        base_t["is_cross_b2b"] = bool(ta.get("is_cross_b2b", False) or tb.get("is_cross_b2b", False))
        if b2b_b and not b2b_a and tb.get("last_comp"):
            base_t["last_comp"] = tb["last_comp"]
        elif b2b_a and not b2b_b and ta.get("last_comp"):
            base_t["last_comp"] = ta["last_comp"]

        if st_a != st_b or abs(wr_a - wr_b) >= 0.10 or b2b_a != b2b_b:
            conflicts.append(
                f"{side_cn}近况双源差异(500:{st_a:+d}/{wr_a:.0%} vs 大象:{st_b:+d}/{wr_b:.0%}→取严[{min(st_a, st_b):+d}..{max(st_a, st_b):+d}])"
            )
        merged_teams[side] = base_t

    combined = _combine_team_form(merged_teams["away"], merged_teams["home"])
    if not combined:
        return dict(fnd_b)
    combined["dual_source_verified"] = True
    combined["form_conflicts"] = conflicts
    if conflicts:
        combined["fund_summary"] = f"{combined['fund_summary']} 【{'；'.join(conflicts)}】"
    else:
        combined["fund_summary"] = f"{combined['fund_summary']}（500+大象双源一致）"
    return combined


def _html_500(response):
    """避免把过期缓存、拦截页或不可读内容当成新报价。"""
    if response.status_code != 200:
        raise ValueError(f"HTTP_{response.status_code}")
    stamp = response.headers.get("Date")
    if int(response.headers.get("Age", 0)) > 180 or (
        stamp and abs(time.time() - parsedate_to_datetime(stamp).timestamp()) > 180
    ):
        raise ValueError("stale")
    try:
        return response.content.decode("utf-8-sig")
    except UnicodeDecodeError:
        return response.content.decode("gb18030", errors="replace")


def _index_500(html, targets, meta):
    # 每场的赔率链接有时位于相邻的隐藏行，不可跨过下一场。
    rows = list(re.finditer(r"<tr\b[^>]*\bdata-matchnum\s*=[^>]*>", html, flags=re.I))
    candidates = {}
    for i, row in enumerate(rows):
        tr = BeautifulSoup(row.group(0) + "</tr>", "html.parser").tr
        code = str(tr.get("data-matchnum", "")).strip()
        if code not in targets or tr.get("data-isend") == "1":
            continue
        dt = f"{tr.get('data-matchdate', '')} {tr.get('data-matchtime', '')}"
        tip = (meta or {}).get(code, {}).get("tip_cst", "")
        if tip and tip[-11:] != dt[5:16]:
            continue
        chunk = html[row.end():rows[i+1].start() if i+1 < len(rows) else len(html)]
        ids = set(re.findall(r"odds\.500\.com/lq/(?:rangfen|zongfen|ouzhi|shuju)\.php\?id=(\d+)", chunk))
        if ids:
            candidates.setdefault(code, set()).update(ids)
    return {code: next(iter(ids)) for code, ids in candidates.items() if len(ids) == 1}


def _odds_transport(url):
    """仅在连接未建立时使用看板同款 fetch。限制目标主机和字段，不传入发信环境。"""
    if not re.fullmatch(r"https://odds\.500\.com/lq/(rangfen|zongfen|ouzhi|shuju)\.php\?id=\d+&r=1", url):
        raise ValueError("invalid odds URL")
    client = Path(__file__).with_name("odds_fetch.mjs")
    env = {k: os.environ[k] for k in ("PATH", "SystemRoot") if k in os.environ}
    try:
        result = subprocess.run(["node", str(client), url], capture_output=True, timeout=9, env=env)
    except subprocess.TimeoutExpired as exc:
        raise OSError("timeout") from exc
    header, _, body = result.stdout.partition(b"\n")
    if result.returncode:
        raise ConnectionError("fetch failed")
    meta = json.loads(header)
    return SimpleNamespace(status_code=meta["status"], content=body, headers=meta["headers"])


def fetch_500_euro_asian_consensus(
    target_codes: Set[str],
    fetch_fundamentals_meta: Optional[Dict[str, dict]] = None,
    polite_delay_sec: float = 0.35,
) -> Dict[str, dict]:
    """V4.0 抓取 500.com 欧亚主流庄家（皇冠 / Bet365 / 澳门 / 威廉 / 立博 / 伟德 / 易胜博）实时去水共识盘与非 NBA 真实战绩排雷数据。

    - `target_codes`: 需要拉取外围盘口 (`rangfen` / `zongfen` / `ouzhi`) 的场次编号集合（如 `{"周二301", "周二302"}`）；
    - `fetch_fundamentals_meta`: 需要拉取非 NBA 战绩与背靠背排雷 (`shuju.php`) 的 `{code: {"tip_cst": ..., "league": ..., "league_cn": ...}}`，自动带 30 分钟本地缓存防限流。
    """
    if not target_codes:
        return {}

    sess = requests.Session()
    sess.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Referer": "https://trade.500.com/jclq/",
    })

    issues = Counter()
    denied = set()
    use_fetch = False
    retry_429_budget = 2

    def read(url, role):
        nonlocal use_fetch, retry_429_budget
        domain = "odds" if url.startswith(WUBAI_LQ_ODDS_BASE) else "index"
        if domain in denied:
            return ""
        try:
            if use_fetch and domain == "odds":
                resp = _odds_transport(url)
            else:
                try:
                    resp = sess.get(url, timeout=(3, 5), allow_redirects=False)
                except requests.ConnectionError as err:
                    if domain != "odds" or isinstance(err, (requests.exceptions.SSLError, requests.exceptions.ProxyError)):
                        raise
                    use_fetch = True
                    issues["connection/fetch"] += 1
                    resp = _odds_transport(url)
            if resp.status_code == 429 and retry_429_budget > 0 and not use_fetch:
                retry_429_budget -= 1
                time.sleep(1.8)
                resp = sess.get(url, timeout=(3, 5), allow_redirects=False)
            if resp.status_code in (401, 403, 429, 567):
                denied.add(domain)
            return _html_500(resp)
        except (ValueError, OSError, TypeError, OverflowError) as exc:
            if use_fetch and isinstance(exc, OSError):
                denied.add(domain)
            reason = str(exc) if re.fullmatch(r"HTTP_\d+|stale", str(exc)) else type(exc).__name__
            issues[f"{role}/{reason}"] += 1
            return ""

    code_to_fid = {}
    for idx in (WUBAI_TRADE_INDEX_URL, WUBAI_TRADE_INDEX_URL.replace("/?", "/index.php?")):
        code_to_fid.update(_index_500(read(idx, "index"), target_codes - code_to_fid.keys(), fetch_fundamentals_meta))
        if len(code_to_fid) == len(target_codes):
            break
    if not code_to_fid:
        print(f"::notice title=JCLQ 500::index=0/{len(target_codes)} issues={dict(issues)}")
        sess.close()
        return {}

    # 读取非 NBA shuju 30 分钟缓存，减少重复 HTTP 请求防限流
    shuju_cache: Dict[str, dict] = {}
    now_ts = time.time()
    if fetch_fundamentals_meta and NON_NBA_CACHE_JSON.exists():
        try:
            shuju_cache = json.loads(NON_NBA_CACHE_JSON.read_text(encoding="utf-8"))
        except Exception:
            shuju_cache = {}
    cache_dirty = False

    out: Dict[str, dict] = {}
    for code, fid in code_to_fid.items():
        sp_info: dict = {}
        tot_info: dict = {}
        ext_wp: Optional[float] = None
        n_wp_books = 0

        for page_type in ("rangfen", "ouzhi", "zongfen"):
            if "odds" in denied:
                break
            if polite_delay_sec > 0:
                time.sleep(polite_delay_sec)
            try:
                ht = read(f"{WUBAI_LQ_ODDS_BASE}/{page_type}.php?id={fid}&r=1", page_type)
                if not ht:
                    continue
                if not re.search(rf'{page_type}\.php\?id={fid}(?!\d)', ht):
                    issues[f"{page_type}/identity"] += 1
                    continue
                if page_type == "rangfen":
                    sp_info = parse_500_rangfen_or_zongfen_html(ht, is_total=False)
                elif page_type == "zongfen":
                    tot_info = parse_500_rangfen_or_zongfen_html(ht, is_total=True)
                else:
                    ext_wp, n_wp_books = _parse_500_moneylines(ht)
                if not {"rangfen": sp_info, "zongfen": tot_info, "ouzhi": ext_wp}[page_type]:
                    issues[f"{page_type}/empty"] += 1
            except Exception as exc:
                issues[f"{page_type}/{type(exc).__name__}"] += 1
                continue

        fund_info: Optional[dict] = None
        if fetch_fundamentals_meta and code in fetch_fundamentals_meta:
            c_entry = shuju_cache.get(fid)
            if isinstance(c_entry, dict) and (now_ts - float(c_entry.get("ts", 0.0)) <= 1800.0) and c_entry.get("data"):
                fund_info = c_entry["data"]
            else:
                if polite_delay_sec > 0:
                    time.sleep(polite_delay_sec)
                try:
                    stats = read(f"{WUBAI_LQ_ODDS_BASE}/shuju.php?id={fid}&r=1", "shuju")
                    if stats and re.search(rf'shuju\.php\?id={fid}(?!\d)', stats):
                        meta = fetch_fundamentals_meta[code]
                        fund_info = parse_500_shuju_fundamentals_html(
                            stats,
                            tip_cst_str=str(meta.get("tip_cst") or ""),
                            league=str(meta.get("league") or ""),
                            league_cn=str(meta.get("league_cn") or ""),
                        )
                        if fund_info:
                            shuju_cache[fid] = {"ts": round(now_ts, 1), "data": fund_info}
                            cache_dirty = True
                except Exception as exc:
                    issues[f"shuju/{type(exc).__name__}"] += 1

        n_bk = max(int(sp_info.get("n_books") or 0), int(tot_info.get("n_books") or 0))
        if n_bk == 0 and ext_wp is None and fund_info is None:
            continue

        out[code] = {
            "fid": fid,
            "provider": f"EuroAsia({n_bk}庄共识)" if n_bk > 0 else "EuroAsia",
            "open_sp": sp_info.get("open"),
            "fair_sp_now": sp_info.get("fair_now"),
            "sp_move": sp_info.get("move"),
            "n_sp_books": int(sp_info.get("n_books") or 0),
            "sp_book_std": float(sp_info.get("std") or 0.0),
            "sp_books_detail": str(sp_info.get("detail") or ""),
            "open_tot": tot_info.get("open"),
            "fair_tot_now": tot_info.get("fair_now"),
            "tot_move": tot_info.get("move"),
            "n_tot_books": int(tot_info.get("n_books") or 0),
            "tot_book_std": float(tot_info.get("std") or 0.0),
            "tot_books_detail": str(tot_info.get("detail") or ""),
            "ext_h_wp": ext_wp,
            "n_wp_books": n_wp_books,
            "sp_source": "500" if sp_info else None,
            "tot_source": "500" if tot_info else None,
            "wp_source": "500" if ext_wp is not None else None,
            "fundamentals": fund_info,
            "form_source": "500" if fund_info else None,
        }

    if cache_dirty:
        try:
            NON_NBA_CACHE_JSON.parent.mkdir(parents=True, exist_ok=True)
            # 清理超过 2 天的旧缓存键
            pruned = {k: v for k, v in shuju_cache.items() if isinstance(v, dict) and (now_ts - float(v.get("ts", 0.0)) <= 172800.0)}
            NON_NBA_CACHE_JSON.write_text(json.dumps(pruned, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    sess.close()
    counts = {key: sum(bool(item.get(key)) for item in out.values()) for key in
              ("n_sp_books", "n_tot_books", "ext_h_wp", "fundamentals")}
    print(f"::notice title=JCLQ 500::index={len(code_to_fid)}/{len(target_codes)} coverage={counts} issues={dict(issues)}")
    return out


def enrich_context_with_euro_asia(
    ctx,
    mk_or_code: str,
    ea_info: Optional[dict],
    lg_base: dict,
) -> Optional[str]:
    """V4.0 将 500.com 欧亚 8 庄共识盘与非 NBA 战绩/跨赛背靠背数据注入 MatchMarketContext。

    - 对 NBA：仅当美盘 6 庄暂未挂牌时作为先行早盘/热备盘口注入；
    - 对非 NBA（欧篮联/澳篮联/西篮/德篮等）：注入欧亚多庄共识盘 + 近 10 场战绩连胜连败 + 48h 跨国背靠背暗雷标记，完成自动核验。
    返回 `fund_summary`（若有）。
    """
    if not ea_info:
        return None

    def valid_price(key, lower=-math.inf, upper=math.inf):
        value = ea_info.get(key)
        return (isinstance(value, (int, float)) and not isinstance(value, bool)
                and lower < value < upper)

    # 分市场补齐，保留现有主盘的身份、初盘、庄家数和移动量。
    add_sp = ctx.ext_fair_spread_home is None and valid_price("fair_sp_now")
    add_tot = ctx.ext_fair_total is None and valid_price("fair_tot_now", 0)
    add_wp = ctx.ext_home_win_prob is None and valid_price("ext_h_wp", 0, 1)
    if (add_sp or add_tot or add_wp) and not ctx.ext_source:
        ctx.ext_source = str(ea_info.get("provider") or "EuroAsia")
    if add_sp:
        ctx.ext_sp_source = ea_info.get("sp_source") or "500"
        ctx.ext_open_spread_home = ea_info.get("open_sp")
        ctx.ext_fair_spread_home = ea_info["fair_sp_now"]
        ctx.ext_spread_move = ea_info.get("sp_move") if ctx.ext_open_spread_home is not None else None
        ctx.ext_n_books = int(ea_info.get("n_sp_books") or 0)
        ctx.ext_book_std = float(ea_info.get("sp_book_std") or 0.0)
        ctx.ext_books_detail = str(ea_info.get("sp_books_detail") or "")
    elif ctx.ext_fair_spread_home is None:
        ctx.ext_n_books = 0
    if add_tot:
        ctx.ext_tot_source = ea_info.get("tot_source") or "500"
        ctx.ext_open_total = ea_info.get("open_tot")
        ctx.ext_fair_total = ea_info["fair_tot_now"]
        ctx.ext_total_move = ea_info.get("tot_move") if ctx.ext_open_total is not None else None
        ctx.ext_n_tot_books = int(ea_info.get("n_tot_books") or 0)
        ctx.ext_tot_book_std = float(ea_info.get("tot_book_std") or 0.0)
        ctx.ext_tot_books_detail = str(ea_info.get("tot_books_detail") or "")
    if add_wp:
        ctx.ext_wp_source = ea_info.get("wp_source") or "500"
        ctx.ext_home_win_prob = ea_info["ext_h_wp"]
        ctx.ext_n_wp_books = int(ea_info.get("n_wp_books") or 0)

    if add_sp or add_tot:
        st_info = record_and_compute_intraday_steam(
            code=mk_or_code,
            jclq_spread=ctx.spread_home,
            jclq_total=ctx.total_line,
            ext_fair_spread=ctx.ext_fair_spread_home,
            ext_fair_total=ctx.ext_fair_total,
            ext_sp_source=getattr(ctx, "ext_sp_source", None),
            ext_tot_source=getattr(ctx, "ext_tot_source", None),
            ext_wp_source=getattr(ctx, "ext_wp_source", None),
        )
        if add_sp:
            ctx.late_spread_steam = st_info["late_sp_steam"]
            ctx.short_spread_vel = st_info.get("short_sp_vel")
            ctx.intraday_min_ext_sp = st_info.get("intraday_min_sp")
            ctx.intraday_max_ext_sp = st_info.get("intraday_max_sp")
            ctx.late_jclq_spread_move = st_info.get("late_jclq_sp_move")
        if add_tot:
            ctx.late_total_steam = st_info["late_tot_steam"]
            ctx.late_jclq_total_move = st_info.get("late_jclq_tot_move")

    if ctx.league == "NBA":
        return None

    fnd = ea_info.get("fundamentals")
    if not fnd:
        return None

    af = fnd["away"]
    hf = fnd["home"]
    ctx.b2b_tag = str(fnd.get("b2b_tag") or "")
    ctx.away_b2b = bool(af.get("is_b2b", False))
    ctx.home_b2b = bool(hf.get("is_b2b", False))
    ctx.away_recent_streak = int(af.get("streak", 0))
    ctx.home_recent_streak = int(hf.get("streak", 0))
    ctx.away_l10_win_rate = float(af.get("win_rate", 0.5))
    ctx.home_l10_win_rate = float(hf.get("win_rate", 0.5))
    ctx.away_streak_min = int(af.get("streak_min", ctx.away_recent_streak))
    ctx.away_streak_max = int(af.get("streak_max", ctx.away_recent_streak))
    ctx.home_streak_min = int(hf.get("streak_min", ctx.home_recent_streak))
    ctx.home_streak_max = int(hf.get("streak_max", ctx.home_recent_streak))
    ctx.away_wr_min = float(af.get("win_rate_min", ctx.away_l10_win_rate))
    ctx.away_wr_max = float(af.get("win_rate_max", ctx.away_l10_win_rate))
    ctx.home_wr_min = float(hf.get("win_rate_min", ctx.home_l10_win_rate))
    ctx.home_wr_max = float(hf.get("win_rate_max", ctx.home_l10_win_rate))
    ctx.non_nba_form_conflicts = list(fnd.get("form_conflicts") or [])
    raw_fs = str(ea_info.get("form_source") or "")
    if not raw_fs and "500" in str(ea_info.get("provider") or "") and "大象" in str(ea_info.get("provider") or ""):
        raw_fs = "500+dxvs"
    ctx.non_nba_form_source = raw_fs
    ctx.away_recent_win_rate = float(af.get("win_rate_min", af.get("win_rate", 0.5)))
    ctx.home_recent_win_rate = float(hf.get("win_rate_min", hf.get("win_rate", 0.5)))
    ctx.away_recent_net = float(af.get("net_l10", 0.0))
    ctx.home_recent_net = float(hf.get("net_l10", 0.0))
    ctx.fund_summary = str(fnd.get("fund_summary") or "")

    ctx.a_l5_opp_ppg = float(af["l5_opp_ppg"])
    ctx.h_l5_opp_ppg = float(hf["l5_opp_ppg"])
    ctx.a_season_opp_ppg = float(af["l10_opp_ppg"])
    ctx.h_season_opp_ppg = float(hf["l10_opp_ppg"])
    ctx.a_l5_total_med = float(af["l5_total_med"])
    ctx.h_l5_total_med = float(hf["l5_total_med"])

    ctx.mu_margin_blind = float(fnd["mu_margin_blind"])
    ctx.mu_total_blind = float(fnd["mu_total_blind"])
    # V5.0 按各小联赛与单场总分节奏环境动态缩放分差与总分标准差（欧篮156分低回合肉搏 vs 澳篮188分高节奏对攻）
    ref_tot_env = float(ctx.ext_fair_total or ctx.total_line or ctx.mu_total_blind or 170.0)
    pace_env_scale = math.sqrt(float(np.clip(ref_tot_env / 170.0, 0.82, 1.22)))
    ctx.sigma_margin = round(float(lg_base.get("margin_std_prior", 11.8)) * pace_env_scale, 2)
    ctx.sigma_total = round(float(lg_base.get("total_std_prior", 15.2)) * pace_env_scale, 2)
    ctx.df_margin = 18.0
    ctx.df_total = 20.0

    if ctx.ext_fair_spread_home is not None:
        ctx.mu_margin_cal = round(0.84 * (-ctx.ext_fair_spread_home) + 0.16 * ctx.mu_margin_blind, 2)
    else:
        ctx.mu_margin_cal = round(ctx.mu_margin_blind, 2)

    if ctx.ext_fair_total is not None:
        ctx.mu_total_cal = round(0.82 * ctx.ext_fair_total + 0.18 * ctx.mu_total_blind, 2)
    else:
        ctx.mu_total_cal = round(ctx.mu_total_blind, 2)

    # 构建一目了然的非 NBA 赛程/状态排雷摘要标签
    notes: List[str] = []
    if af.get("is_b2b"):
        tag_a = f"客跨赛B2B({af['last_comp']})" if af.get("is_cross_b2b") else "客B2B"
        notes.append(f"⚠️{tag_a}" + (f"+{abs(ctx.away_recent_streak)}连败" if ctx.away_recent_streak <= -2 else ""))
    if hf.get("is_b2b"):
        tag_h = f"主跨赛B2B({hf['last_comp']})" if hf.get("is_cross_b2b") else "主B2B"
        notes.append(f"⚠️{tag_h}" + (f"+{abs(ctx.home_recent_streak)}连败" if ctx.home_recent_streak <= -2 else ""))
    if ctx.away_recent_streak >= 3 and ctx.home_recent_streak <= -3 and not af.get("is_b2b"):
        notes.append(f"✅客{ctx.away_recent_streak}连胜(休{af['days_rest']}天) vs 主{abs(ctx.home_recent_streak)}连败")
    elif ctx.home_recent_streak >= 3 and ctx.away_recent_streak <= -3 and not hf.get("is_b2b"):
        notes.append(f"✅主{ctx.home_recent_streak}连胜(休{hf['days_rest']}天) vs 客{abs(ctx.away_recent_streak)}连败")
    elif not notes:
        if ctx.home_recent_streak >= 3:
            notes.append(f"主{ctx.home_recent_streak}连胜")
        elif ctx.away_recent_streak >= 3:
            notes.append(f"客{ctx.away_recent_streak}连胜")
    if ctx.non_nba_form_conflicts:
        notes.append("⚠️" + " / ".join(ctx.non_nba_form_conflicts))
    ctx.injury_summary = " / ".join(notes) if notes else "赛程正常"

    if ctx.ext_fair_spread_home is not None or ctx.ext_fair_total is not None:
        ctx.data_verified = True

    return ctx.fund_summary
