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
from datetime import datetime, timedelta, timezone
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
CST = timezone(timedelta(hours=8))

BOOK_NAMES: Dict[str, str] = {
    "68": "DK",
    "69": "FD",
    "71": "BR",
    "75": "MGM",
    "49": "HR",
    "15": "Cons",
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
) -> Dict[str, Optional[float]]:
    """追加分时快照并计算过去 15–180 分钟内的临停售加速移盘斜率（捕捉晚间突破）。"""
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    now_dt = now_utc or datetime.now(timezone.utc)
    now_ts = now_dt.timestamp()

    prev_sp_ref: Optional[float] = None
    prev_tot_ref: Optional[float] = None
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
                    # 选取距今 10 到 240 分钟之间最早的一次有效快照作晚间变盘锚点
                    if 10.0 <= age_min <= 240.0:
                        if prev_sp_ref is None and rec.get("ext_sp") is not None:
                            prev_sp_ref = float(rec["ext_sp"])
                        if prev_tot_ref is None and rec.get("ext_tot") is not None:
                            prev_tot_ref = float(rec["ext_tot"])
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
    }
    with INTRADAY_JSONL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(snap, ensure_ascii=False) + "\n")

    late_sp_steam = round(ext_fair_spread - prev_sp_ref, 2) if (ext_fair_spread is not None and prev_sp_ref is not None) else None
    late_tot_steam = round(ext_fair_total - prev_tot_ref, 2) if (ext_fair_total is not None and prev_tot_ref is not None) else None
    return {"late_sp_steam": late_sp_steam, "late_tot_steam": late_tot_steam}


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
    """解析竞彩官方各玩法单关白名单（SF / RFSF / DXF）。

    注：
    - 若未提供 `single_html_paths`（例如离线单元测试），返回 `None`（由调用方决定回退策略）；
    - 若提供了 `single_html_paths`（由 `run_live_jclq.ps1` 实时抓取 `passMode=SINGLE` 页面）：
      严格按体彩中心真实开售单关列表返回 `{mk: {"SFC", ...}}`（胜分差 SFC 全场次默认支持单关）。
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
            mk_to_markets.setdefault(mk, {"SFC"}).add(mkt)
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
