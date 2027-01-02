"""竞彩篮球（JCLQ）实时在售扫描、全玩法定价与 >=1.70x 推荐决策入口。

遵循 V2.1 三步铁序与六道核对门禁：
1. 实时抓取 cpbao 竞彩篮球全部在售场次的四大玩法（胜负 SF / 让分 RFSF / 大小分 DXF / 胜分差 SFC）；
2. 对 NBA 场次拉取 ESPN 官方赛程与 DraftKings 初/即盘走势，先跑纯基本面盲测（Model B），
   再做市场锚定校准（Model C），并输出全玩法概率与前置红队否决诊断；
3. 对非 NBA 场次：支持传入已核实的 `--non-nba-stats` JSON 执行 V2.1 剥离对手合成；
   未核实基本面与外围主盘的非 NBA 场次一律标记“待核/留白”，严禁编造或混入主力票；
4. 通过 `ticket_optimizer.optimize_tickets_over_min_odds` 强制输出 `effective_odds >= min_odds`（默认 1.70 倍）
   的单关 / 二串一 / 胜分差双档覆盖推荐，并生成 Markdown 与 JSON 报告。
"""

from __future__ import annotations

import argparse
import json
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

from jclq_model.dx_feed import supplement as dx_supplement
from jclq_model.features import build_point_in_time_features, build_single_live_feature_row
from jclq_model.fetch_data import _american_to_decimal, _parse_float, _parse_us_odds, run_fetch
from jclq_model.data_audit import run_audit
from jclq_model.market_monitor import (
    archive_jclq_rows_to_history,
    enrich_context_with_euro_asia,
    fetch_500_euro_asian_consensus,
    fetch_multibook_nba_consensus,
    parse_cpbao_single_whitelist,
    record_and_compute_intraday_steam,
)
from jclq_model.models import BasketballFundamentalSuite, MarketAnchoredCalibrator
from jclq_model.odds_math import (
    SFC_BUCKETS,
    devig_two_way,
    odds_to_fair_spread_home,
    odds_to_fair_total,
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
    format_ticket_punch_guide,
    optimize_tickets_over_min_odds,
    summarize_dxf_buy_pick,
    summarize_top_unique_pick,
)

ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT_DIR / "configs"
MASTER_CSV = ROOT_DIR / "data" / "clean" / "nba_master.csv"
AUDIT_SUMMARY = ROOT_DIR / "data" / "audit" / "audit_summary.json"
OOS_CSV = ROOT_DIR / "reports" / "oos_predictions.csv"
REPORTS_DIR = ROOT_DIR / "reports"

CPBAO_URL = "https://www.cpbao.com/jclq/scheme!editNew.action?playType=HT"
WUBAI_JCLQ_URL = "https://trade.500.com/jclq/index.php?playid=313&g=2"
ESPN_SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
CST = timezone(timedelta(hours=8))


def _load_configs() -> Tuple[dict, dict]:
    leagues = json.loads((CONFIG_DIR / "leagues.json").read_text(encoding="utf-8"))
    aliases = json.loads((CONFIG_DIR / "team_aliases.json").read_text(encoding="utf-8"))
    return leagues, aliases


def _build_cn_to_nba_abbr(aliases: dict) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for abbr, meta in aliases["nba_teams"].items():
        mapping[abbr.upper()] = abbr
        for a in meta.get("aliases", []):
            mapping[a.upper()] = abbr
        for cn in meta.get("cn", []):
            mapping[cn.strip()] = abbr
    return mapping


def _parse_sp_token(tok: str) -> Optional[float]:
    try:
        v = float(tok)
        return v if v > 1.01 else None
    except ValueError:
        return None


def _require_board(soup: BeautifulSoup, rows: list) -> None:
    """拒绝把登录页、访问限制页、页面改版当成正常空盘。"""
    if rows:
        return
    visible = soup.get_text(" ", strip=True)
    if not re.search(r"(?:暂无|没有|尚无|无可售).{0,12}(?:赛事|比赛|场次|对阵)|(?:暂无|没有)可投注", visible):
        raise ValueError("未识别到竞彩场次或空盘提示")


def fetch_cpbao_jclq_live(
    aliases: dict,
    include_ended: bool = False,
    slate_html_path: Optional[str] = None,
) -> List[dict]:
    """实时解析 cpbao 竞彩篮球页面全部在售场次（胜负/让分/大小分/12档胜分差）。"""
    if slate_html_path:
        raw_bytes = Path(slate_html_path).read_bytes()
    else:
        resp = requests.get(
            CPBAO_URL,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
            timeout=20,
        )
        resp.raise_for_status()
        raw_bytes = resp.content
    text_utf8 = raw_bytes.decode("utf-8", errors="replace")
    html = text_utf8 if ("大小分" in text_utf8 or "周" in text_utf8) else raw_bytes.decode("gb18030", errors="replace")

    soup = BeautifulSoup(html, "html.parser")
    league_map = aliases.get("league_cn_map", {})
    cn_to_nba = _build_cn_to_nba_abbr(aliases)
    now_cst = datetime.now(CST)
    rows: List[dict] = []

    match_rows = soup.find_all("tr", id=re.compile(r"^tr_\d+$"))
    _require_board(soup, match_rows)
    for tr in match_rows:
        is_ended = str(tr.get("end", "")).lower() == "true" or "end_tr" in (tr.get("class") or [])
        if is_ended and not include_ended:
            continue

        row_id = str(tr["id"]).replace("tr_", "")
        mk = str(tr.get("mk", ""))
        rq_raw = _parse_float(tr.get("rq"))
        endtime_str = str(tr.get("endtime", "")).strip()

        # 场次编号（如 周二306）
        ds_td = tr.find("td", id=f"ds_{row_id}")
        wd = ds_td.find("span").get_text(strip=True) if (ds_td and ds_td.find("span")) else ""
        num_el = ds_td.find("p").find("span") if (ds_td and ds_td.find("p")) else None
        num = num_el.get_text(strip=True) if num_el else mk.split("-")[-1]
        code = f"{wd}{num}" if wd else mk

        ls_a = tr.find("a", class_="ls")
        league_cn = ls_a.get_text(strip=True) if ls_a else ""
        league = league_map.get(league_cn, league_cn)

        guest_a = tr.find("a", class_="guest")
        home_a = tr.find("a", class_="home")
        away_cn = guest_a.get_text(strip=True) if guest_a else ""
        home_cn = home_a.get_text(strip=True) if home_a else ""

        dxf_span = tr.find("span", class_="dxf")
        dxf_line = _parse_float(dxf_span.get_text(strip=True)) if dxf_span else None

        b_time_el = tr.find("span", class_="b_time")
        tip_title = str(b_time_el.get("title", "")) if b_time_el else ""
        tip_m = re.search(r"(\d{2}-\d{2}\s+\d{2}:\d{2})", tip_title)
        tip_str = tip_m.group(1) if tip_m else (b_time_el.get_text(strip=True) if b_time_el else "")

        # 计算距开赛小时数（跨年安全处理）
        hours_to_tip = 6.0
        tip_dt_utc: Optional[pd.Timestamp] = None
        if tip_m:
            try:
                mm, dd = map(int, tip_str.split()[0].split("-"))
                hh, mi = map(int, tip_str.split()[1].split(":"))
                yr = now_cst.year
                if now_cst.month == 12 and mm == 1:
                    yr += 1
                tip_dt_cst = datetime(yr, mm, dd, hh, mi, tzinfo=CST)
                hours_to_tip = max(0.0, (tip_dt_cst - now_cst).total_seconds() / 3600.0)
                tip_dt_utc = pd.Timestamp(tip_dt_cst.astimezone(timezone.utc))
            except Exception:
                pass

        # 从隐藏域 sps_<id> 一次性解析全部四大玩法 SP
        sps_inp = tr.find("input", id=f"sps_{row_id}")
        sps_val = str(sps_inp.get("value", "")) if sps_inp else ""
        parts = [p.strip().split() for p in sps_val.split("|")] if sps_val else []

        sf_away = _parse_sp_token(parts[0][0]) if len(parts) > 0 and len(parts[0]) >= 2 else None
        sf_home = _parse_sp_token(parts[0][1]) if len(parts) > 0 and len(parts[0]) >= 2 else None
        rfsf_away = _parse_sp_token(parts[1][0]) if len(parts) > 1 and len(parts[1]) >= 2 else None
        rfsf_home = _parse_sp_token(parts[1][1]) if len(parts) > 1 and len(parts[1]) >= 2 else None
        dxf_over = _parse_sp_token(parts[2][0]) if len(parts) > 2 and len(parts[2]) >= 2 else None
        dxf_under = _parse_sp_token(parts[2][1]) if len(parts) > 2 and len(parts[2]) >= 2 else None

        sfc_map: Dict[str, float] = {}
        if len(parts) > 3 and len(parts[3]) == 12:
            for bname, tok in zip(SFC_BUCKETS, parts[3]):
                v = _parse_sp_token(tok)
                if v is not None:
                    sfc_map[bname] = v

        rows.append(
            {
                "row_id": row_id,
                "mk": mk,
                "code": code,
                "league": league,
                "league_cn": league_cn,
                "away_cn": away_cn,
                "home_cn": home_cn,
                "away_abbr": cn_to_nba.get(away_cn) if league == "NBA" else None,
                "home_abbr": cn_to_nba.get(home_cn) if league == "NBA" else None,
                "tip_cst": tip_str,
                "tip_utc": tip_dt_utc,
                "cutoff_cst": endtime_str,
                "hours_to_tip": round(hours_to_tip, 2),
                "ended": is_ended,
                "spread_home": rq_raw,
                "total_line": dxf_line,
                "sf_away_sp": sf_away,
                "sf_home_sp": sf_home,
                "rfsf_away_sp": rfsf_away,
                "rfsf_home_sp": rfsf_home,
                "dxf_over_sp": dxf_over,
                "dxf_under_sp": dxf_under,
                "sfc_sp_map": sfc_map,
            }
        )
    return rows


_SFC_500_CODE_MAP: Dict[str, str] = {
    "11": "客胜1-5",
    "12": "客胜6-10",
    "13": "客胜11-15",
    "14": "客胜16-20",
    "15": "客胜21-25",
    "16": "客胜26+",
    "01": "主胜1-5",
    "02": "主胜6-10",
    "03": "主胜11-15",
    "04": "主胜16-20",
    "05": "主胜21-25",
    "06": "主胜26+",
}


def fetch_500_jclq_live(
    aliases: dict,
    include_ended: bool = False,
    html_text: Optional[str] = None,
) -> List[dict]:
    """备用热备源：解析 500彩票网竞彩篮球混合过关页（同时内置四大玩法与官方单关权限 data-subactive）。"""
    if html_text is None:
        resp = requests.get(
            WUBAI_JCLQ_URL,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
            timeout=(3, 6),
        )
        resp.raise_for_status()
        utf8 = resp.content.decode("utf-8", errors="replace")
        html_text = utf8 if "周" in utf8 or "竞彩" in utf8 else resp.content.decode("gb18030", errors="replace")

    soup = BeautifulSoup(html_text, "html.parser")
    league_map = aliases.get("league_cn_map", {})
    cn_to_nba = _build_cn_to_nba_abbr(aliases)
    now_cst = datetime.now(CST)
    rows: List[dict] = []

    match_rows = soup.find_all("tr", class_="bet-tb-tr")
    _require_board(soup, match_rows)
    for tr in match_rows:
        is_ended = str(tr.get("data-isend", "0")).strip() == "1"
        if is_ended and not include_ended:
            continue

        row_id = str(tr.get("data-id", "")).strip()
        code = str(tr.get("data-matchnum", "")).strip()
        proc_date = str(tr.get("data-processdate", "")).replace("-", "").strip()
        num_m = re.search(r"(\d+)$", code)
        mk = f"{proc_date}-{num_m.group(1)}" if (proc_date and num_m) else code

        league_cn = str(tr.get("data-simpleleague", "")).strip()
        league = league_map.get(league_cn, league_cn)
        away_cn = str(tr.get("data-awaysxname", "")).strip()
        home_cn = str(tr.get("data-homesxname", "")).strip()

        rq_raw = _parse_float(tr.get("data-rangfen"))
        dxf_line = _parse_float(tr.get("data-yszf"))

        buy_end = str(tr.get("data-buyendtime", "")).strip()
        # 转换为与 cpbao 一致的 MM-DD HH:MM 格式（实体店停售比互联网展示时间早约 24 分钟：22:00->21:36, 23:00->22:36）
        cutoff_str = buy_end[5:16] if len(buy_end) >= 16 else buy_end
        if cutoff_str.endswith("22:00"):
            cutoff_str = cutoff_str[:-5] + "21:36"
        elif cutoff_str.endswith("23:00"):
            cutoff_str = cutoff_str[:-5] + "22:36"

        tip_el = tr.select_one("td.td-endtime span")
        tip_raw = tip_el.get_text(strip=True) if tip_el else ""
        tip_m = re.search(r"(\d{2}-\d{2}\s+\d{2}:\d{2})", tip_raw)
        tip_str = tip_m.group(1) if tip_m else tip_raw

        hours_to_tip = 6.0
        tip_dt_utc: Optional[pd.Timestamp] = None
        if tip_m:
            try:
                mm, dd = map(int, tip_str.split()[0].split("-"))
                hh, mi = map(int, tip_str.split()[1].split(":"))
                yr = now_cst.year
                if now_cst.month == 12 and mm == 1:
                    yr += 1
                tip_dt_cst = datetime(yr, mm, dd, hh, mi, tzinfo=CST)
                hours_to_tip = max(0.0, (tip_dt_cst - now_cst).total_seconds() / 3600.0)
                tip_dt_utc = pd.Timestamp(tip_dt_cst.astimezone(timezone.utc))
            except Exception:
                pass

        sf_away = sf_home = rfsf_away = rfsf_home = dxf_over = dxf_under = None
        for p in tr.find_all("p", class_="betbtn"):
            dtype = str(p.get("data-type", "")).strip().lower()
            dval = str(p.get("data-value", "")).strip()
            sp_v = _parse_sp_token(str(p.get("data-sp", "")).strip())
            if dtype == "sf":
                if dval == "2":
                    sf_away = sp_v
                elif dval == "1":
                    sf_home = sp_v
            elif dtype == "rfsf":
                if dval == "2":
                    rfsf_away = sp_v
                elif dval == "1":
                    rfsf_home = sp_v
            elif dtype == "dxf":
                if dval == "1":
                    dxf_over = sp_v
                elif dval == "2":
                    dxf_under = sp_v

        sfc_map: Dict[str, float] = {}
        nxt_tr = tr.find_next_sibling("tr")
        if nxt_tr and "bet-more-wrap" in (nxt_tr.get("class") or []):
            for sp_el in nxt_tr.find_all("p", attrs={"data-type": "sfc"}):
                b_code = str(sp_el.get("data-value", "")).strip()
                b_name = _SFC_500_CODE_MAP.get(b_code)
                sp_v = _parse_sp_token(str(sp_el.get("data-sp", "")).strip())
                if b_name and sp_v is not None:
                    sfc_map[b_name] = sp_v

        subactive = str(tr.get("data-subactive", "")).lower()
        # rfsfdg:1 不代表 sfdg:1。逐项解析，未明示开售的玩法不列入单关。
        enabled = {token.strip().replace(" ", "") for token in subactive.split(",")}
        single_mkts = {m for m in ("SF", "RFSF", "DXF", "SFC") if f"{m.lower()}dg:1" in enabled}

        rows.append(
            {
                "row_id": row_id,
                "mk": mk,
                "code": code,
                "league": league,
                "league_cn": league_cn,
                "away_cn": away_cn,
                "home_cn": home_cn,
                "away_abbr": cn_to_nba.get(away_cn) if league == "NBA" else None,
                "home_abbr": cn_to_nba.get(home_cn) if league == "NBA" else None,
                "tip_cst": tip_str,
                "tip_utc": tip_dt_utc,
                "cutoff_cst": cutoff_str,
                "hours_to_tip": round(hours_to_tip, 2),
                "ended": is_ended,
                "spread_home": rq_raw,
                "total_line": dxf_line,
                "sf_away_sp": sf_away,
                "sf_home_sp": sf_home,
                "rfsf_away_sp": rfsf_away,
                "rfsf_home_sp": rfsf_home,
                "dxf_over_sp": dxf_over,
                "dxf_under_sp": dxf_under,
                "sfc_sp_map": sfc_map,
                "single_allowed_markets": sorted(single_mkts),
                "source_site": "500.com",
            }
        )
    return rows


def _valid_slate(rows: List[dict]) -> List[dict]:
    valid = [r for r in rows if r.get("code") and r.get("home_cn") and r.get("away_cn")
             and (r.get("ended") or (r.get("tip_utc") is not None and r.get("cutoff_cst")))]
    if rows and not valid:
        raise ValueError("未能核对场次身份和时间")
    return valid


def _merge_slate(primary: List[dict], backup: List[dict], health: dict) -> List[dict]:
    """同一场次保留一整行。两源不拼赔率或单关权限，停售行也不能经另一源重新开放。"""
    merged = []
    by_code, by_mk = {}, {}
    prices = ("sf_away_sp", "sf_home_sp", "spread_home", "rfsf_away_sp", "rfsf_home_sp",
              "total_line", "dxf_over_sp", "dxf_under_sp", "sfc_sp_map")
    for rows, secondary in ((primary, False), (backup, True)):
        for row in rows:
            code = "".join(row["code"].split())
            mk = row.get("mk") or code
            prior = by_code.get(code) or by_mk.get(mk)
            if prior:
                if any(prior.get(k) != row.get(k) for k in ("code", "tip_utc", "ended", *prices)) or any(
                    (prior.get(side + "_abbr") or prior.get(side + "_cn"))
                    != (row.get(side + "_abbr") or row.get(side + "_cn")) for side in ("home", "away")
                ):
                    health["conflicts"] += 1
                continue
            by_code[code] = by_mk[mk] = row
            merged.append(row)
            if secondary and not row.get("ended"):
                health["backup_added"] += 1
    return merged


def fetch_jclq_live_dual_source(
    aliases: dict,
    include_ended: bool = True,
    slate_html_path: Optional[str] = None,
    single_html_dir: Optional[str] = None,
    *,
    cross_check: Optional[bool] = None,
    source_health: Optional[dict] = None,
) -> Tuple[List[dict], Optional[Dict[str, set]], str]:
    """实盘始终交叉检查缺场。显式离线回放不混入今天的网络行情。"""
    health = source_health if source_health is not None else {}
    health.update(cpbao="unavailable", wubai="disabled", conflicts=0, backup_added=0)
    if cross_check is None:
        cross_check = not slate_html_path

    def obtain(name, fetch):
        try:
            rows = fetch()
            valid = _valid_slate(rows)
        except Exception as exc:
            health[name] = "unrecognized" if isinstance(exc, ValueError) else "unavailable"
            print(f"::notice title=JCLQ board::{name} 不可用 {type(exc).__name__}")
            return []
        health[name] = "partial" if len(valid) < len(rows) else ("ok" if valid else "empty")
        return valid

    # 先取含停售行的完整盘面，避免过滤后把停售场次误当作主源缺场。
    primary = obtain("cpbao", lambda: fetch_cpbao_jclq_live(
        aliases, include_ended=True, slate_html_path=slate_html_path))
    backup = obtain("wubai", lambda: fetch_500_jclq_live(aliases, include_ended=True)) if cross_check else []
    if not primary and not backup and "empty" not in (health["cpbao"], health["wubai"]):
        raise RuntimeError("无有效竞彩盘口或明确空盘标志")

    single_wl = None
    if primary and single_html_dir:
        sdir = Path(single_html_dir)
        paths = {m: str(sdir / f"cpbao_single_{m}.html") for m in ("SF", "RFSF", "DXF", "SFC")}
        try:
            single_wl = parse_cpbao_single_whitelist(paths) or {}
        except OSError:
            single_wl = {}
            health["cpbao"] = "partial"
        for row in primary:
            row["single_allowed_markets"] = sorted(single_wl.get(row["mk"], set()))

    rows = _merge_slate(primary, backup, health)
    if not include_ended:
        rows = [r for r in rows if not r.get("ended")]
    if single_wl is not None or backup:
        single_wl = {r["mk"]: set(r.get("single_allowed_markets", ())) for r in rows}
    source = "cpbao.com" if primary else ("500.com(热备接管)" if backup else "空盘期")
    if primary and health["backup_added"]:
        source += f" + 500.com(补入{health['backup_added']}场)"
    return rows, single_wl, source


def fetch_espn_live_nba(
    aliases: dict,
    days_ahead: int = 2,
    recent_schedule_out: Optional[List[dict]] = None,
) -> Dict[Tuple[str, str], dict]:
    """拉取未来数日 ESPN NBA 官方赛程与 DraftKings 实时开/即盘主盘（同步提取近1日未入库/进行中赛程防背靠背漏标）。"""
    cn_map = _build_cn_to_nba_abbr(aliases)
    now_et = datetime.now(timezone.utc) - timedelta(hours=5)
    out: Dict[Tuple[str, str], dict] = {}
    seen_sched_eids = set()

    for delta in range(-1, days_ahead + 1):
        d_str = (now_et + timedelta(days=delta)).strftime("%Y%m%d")
        try:
            resp = requests.get(f"{ESPN_SCOREBOARD}?dates={d_str}", timeout=15)
            if resp.status_code != 200:
                continue
            sb = resp.json()
        except Exception:
            continue

        for ev in sb.get("events", []):
            comps = ev.get("competitions") or []
            if not comps:
                continue
            comp = comps[0]
            c_list = comp.get("competitors") or []
            home_c = next((c for c in c_list if c.get("homeAway") == "home"), None)
            away_c = next((c for c in c_list if c.get("homeAway") == "away"), None)
            if not home_c or not away_c:
                continue
            h_abbr = cn_map.get(str(home_c.get("team", {}).get("abbreviation", "")).upper())
            a_abbr = cn_map.get(str(away_c.get("team", {}).get("abbreviation", "")).upper())
            if not h_abbr or not a_abbr:
                continue

            eid = str(ev.get("id", ""))
            if recent_schedule_out is not None and (not eid or eid not in seen_sched_eids):
                try:
                    if eid:
                        seen_sched_eids.add(eid)
                    recent_schedule_out.append(
                        {
                            "event_id": eid,
                            "tipoff_utc": pd.Timestamp(ev.get("date")),
                            "home_team": h_abbr,
                            "away_team": a_abbr,
                            "neutral_site": bool(comp.get("neutralSite", False)),
                        }
                    )
                except Exception:
                    pass

            st_type = (comp.get("status") or {}).get("type", {})
            if st_type.get("completed", False):
                continue
            if delta < 0 and (a_abbr, h_abbr) in out:
                continue

            odds_list = comp.get("odds") or []
            o = odds_list[0] if odds_list else {}
            prov = str((o.get("provider") or {}).get("name", "")) if o else ""
            ps = o.get("pointSpread") or {}
            ps_h = ps.get("home") or {}
            ps_a = ps.get("away") or {}
            tot = o.get("total") or {}
            tot_o = tot.get("over") or {}
            tot_u = tot.get("under") or {}
            ml = o.get("moneyline") or {}
            ml_h = ml.get("home") or {}
            ml_a = ml.get("away") or {}

            open_sp = _parse_float((ps_h.get("open") or {}).get("line"))
            now_sp = _parse_float((ps_h.get("close") or {}).get("line"))
            if now_sp is None:
                now_sp = _parse_float(o.get("spread"))
            open_sp_h_dec = _american_to_decimal(_parse_us_odds((ps_h.get("open") or {}).get("odds")))
            open_sp_a_dec = _american_to_decimal(_parse_us_odds((ps_a.get("open") or {}).get("odds")))
            now_sp_h_dec = _american_to_decimal(_parse_us_odds((ps_h.get("close") or {}).get("odds")))
            now_sp_a_dec = _american_to_decimal(_parse_us_odds((ps_a.get("close") or {}).get("odds")))

            open_tot = _parse_float((tot_o.get("open") or {}).get("line"))
            now_tot = _parse_float((tot_o.get("close") or {}).get("line"))
            if now_tot is None:
                now_tot = _parse_float(o.get("overUnder"))
            open_o_dec = _american_to_decimal(_parse_us_odds((tot_o.get("open") or {}).get("odds")))
            open_u_dec = _american_to_decimal(_parse_us_odds((tot_u.get("open") or {}).get("odds")))
            now_o_dec = _american_to_decimal(_parse_us_odds((tot_o.get("close") or {}).get("odds")))
            now_u_dec = _american_to_decimal(_parse_us_odds((tot_u.get("close") or {}).get("odds")))

            open_h_ml = _american_to_decimal(_parse_us_odds((ml_h.get("open") or {}).get("odds")))
            open_a_ml = _american_to_decimal(_parse_us_odds((ml_a.get("open") or {}).get("odds")))
            now_h_ml = _american_to_decimal(_parse_us_odds((ml_h.get("close") or {}).get("odds")))
            now_a_ml = _american_to_decimal(_parse_us_odds((ml_a.get("close") or {}).get("odds")))

            fair_sp_now = odds_to_fair_spread_home(now_sp, now_sp_h_dec, now_sp_a_dec) if now_sp is not None else None
            fair_sp_open = odds_to_fair_spread_home(open_sp, open_sp_h_dec, open_sp_a_dec) if open_sp is not None else fair_sp_now
            sp_move = round(fair_sp_now - fair_sp_open, 2) if (fair_sp_now is not None and fair_sp_open is not None) else 0.0

            fair_tot_now = odds_to_fair_total(now_tot, now_o_dec, now_u_dec) if now_tot is not None else None
            fair_tot_open = odds_to_fair_total(open_tot, open_o_dec, open_u_dec) if open_tot is not None else fair_tot_now
            tot_move = round(fair_tot_now - fair_tot_open, 2) if (fair_tot_now is not None and fair_tot_open is not None) else 0.0

            ext_h_wp = None
            if now_h_ml and now_a_ml:
                try:
                    ext_h_wp = devig_two_way(now_h_ml, now_a_ml, method="power").prob_a
                except ValueError:
                    pass

            out[(a_abbr, h_abbr)] = {
                "event_id": str(ev.get("id", "")),
                "tipoff_utc": pd.Timestamp(ev.get("date")),
                "neutral_site": bool(comp.get("neutralSite", False)),
                "season_type": int((ev.get("season") or {}).get("type", 2)),
                "season_end_year": int((ev.get("season") or {}).get("year", 2027)),
                "provider": prov,
                "open_sp": open_sp,
                "open_sp_h_dec": open_sp_h_dec,
                "open_sp_a_dec": open_sp_a_dec,
                "fair_sp_now": round(fair_sp_now, 2) if fair_sp_now is not None else None,
                "sp_move": sp_move,
                "open_tot": open_tot,
                "open_o_dec": open_o_dec,
                "open_u_dec": open_u_dec,
                "fair_tot_now": round(fair_tot_now, 2) if fair_tot_now is not None else None,
                "tot_move": tot_move,
                "open_h_ml": open_h_ml,
                "open_a_ml": open_a_ml,
                "ext_h_wp": ext_h_wp,
            }
    return out


def _fit_production_models() -> Tuple[BasketballFundamentalSuite, MarketAnchoredCalibrator, dict, dict]:
    if not MASTER_CSV.exists() or not AUDIT_SUMMARY.exists():
        raise RuntimeError("缺少历史底库或审计摘要，请先运行 fetch_data 与 data_audit。")
    audit = json.loads(AUDIT_SUMMARY.read_text(encoding="utf-8"))
    if audit.get("pass_rate_pct", 0.0) < 95.0:
        raise RuntimeError(f"底层数据核验通过率偏低: {audit.get('pass_rate_pct')}%")

    raw_df = pd.read_csv(MASTER_CSV, dtype={"event_id": str})
    feat_df, final_states, final_lg_state = build_point_in_time_features(raw_df, return_final_state=True)
    suite = BasketballFundamentalSuite.fit(feat_df, seed=42)

    if OOS_CSV.exists():
        oos_df = pd.read_csv(OOS_CSV)
        # 复用全量严格 OOS 预测拟合最终生产版市场锚定校准器
        cal_in = oos_df.copy()
        cal_in["mkt_open_fair_spread_home"] = cal_in["dk_open_spread_home"]
        cal_in["mkt_open_fair_total"] = cal_in["dk_open_total"]
        # 补充 df 列以防缺省
        cal_in["df_margin_b"] = suite.disp_margin.df_t
        cal_in["df_total_b"] = suite.disp_total.df_t
        calibrator = MarketAnchoredCalibrator.fit(cal_in, min_samples=80)
    else:
        calibrator = MarketAnchoredCalibrator()

    return suite, calibrator, final_states, final_lg_state


def _build_nba_team_fundamentals(master_csv: Path) -> Dict[str, dict]:
    """从官方完赛底库提取当季各 NBA 球队真实战绩、净效率与近 8 场走势（彻底杜绝第三方脏排名误导）。"""
    if not master_csv.exists():
        return {}
    df = pd.read_csv(master_csv, dtype={"event_id": str})
    if df.empty or "season_end_year" not in df.columns:
        return {}
    cur_season = int(df["season_end_year"].max())
    sub_all = df[df["season_end_year"] == cur_season].sort_values("tipoff_utc")
    teams = sorted(set(sub_all["home_team"].dropna().unique()) | set(sub_all["away_team"].dropna().unique()))
    out: Dict[str, dict] = {}
    for t in teams:
        tsub = sub_all[(sub_all["home_team"] == t) | (sub_all["away_team"] == t)]
        if tsub.empty:
            continue
        outcomes = [
            (r.home_pts > r.away_pts) if r.home_team == t else (r.away_pts > r.home_pts)
            for r in tsub.itertuples()
        ]
        wins = sum(outcomes)
        streak = 0
        for won in reversed(outcomes):
            if won != outcomes[-1]:
                break
            streak += 1 if won else -1
        losses = len(tsub) - wins
        net_season = float(
            np.mean(
                [
                    (r.h_ortg - r.a_ortg) if r.home_team == t else (r.a_ortg - r.h_ortg)
                    for r in tsub.itertuples()
                ]
            )
        )
        l8 = tsub.tail(8)
        l8_n = len(l8)
        l8_w = sum(
            (r.home_pts > r.away_pts) if r.home_team == t else (r.away_pts > r.home_pts)
            for r in l8.itertuples()
        )
        net_l8 = float(
            np.mean(
                [
                    (r.h_ortg - r.a_ortg) if r.home_team == t else (r.a_ortg - r.h_ortg)
                    for r in l8.itertuples()
                ]
            )
        )
        last_r = tsub.iloc[-1]
        last_margin = int(
            (last_r["home_pts"] - last_r["away_pts"])
            if last_r["home_team"] == t
            else (last_r["away_pts"] - last_r["home_pts"])
        )
        out[str(t)] = {
            "record": f"{wins}-{losses}",
            "season_wins": int(wins),
            "season_losses": int(losses),
            "season_win_rate": round(wins / float(len(tsub)), 4) if len(tsub) >= 10 else None,
            "streak": streak,
            "l10_win_rate": sum(outcomes[-10:]) / min(10, len(outcomes)),
            "l8_win_rate": round(l8_w / float(max(l8_n, 1)), 4),
            "l8_net": round(net_l8, 1),
            "last_game_margin": last_margin,
            "net": round(net_season, 1),
            "l8": f"{l8_w}-{l8_n - l8_w}/{net_l8:+.1f}",
        }
    return out


def _apply_nba_recent_form(ctx: MatchMarketContext, away: Optional[dict], home: Optional[dict]) -> None:
    """将同一完赛底库的强类型近期战绩直连优化器（零字符串反拆失真）。"""
    for side, team in (("away", away), ("home", home)):
        if team:
            setattr(ctx, side + "_recent_streak", team["streak"])
            setattr(ctx, side + "_l10_win_rate", team["l10_win_rate"])
            if team.get("season_win_rate") is not None:
                setattr(ctx, side + "_season_win_rate", team["season_win_rate"])
            if team.get("l8_win_rate") is not None:
                setattr(ctx, side + "_recent_win_rate", team["l8_win_rate"])
            if team.get("l8_net") is not None:
                setattr(ctx, side + "_recent_net", team["l8_net"])
            if team.get("last_game_margin") is not None:
                setattr(ctx, side + "_last_game_margin", team["last_game_margin"])


def _apply_non_nba_verified_stats(
    ctx: MatchMarketContext,
    st: dict,
    league_cfg: dict,
) -> None:
    """对已人工/多源核实基本面的非 NBA 场次运行 V2.1 剥离对手合成模型。"""
    base = float(league_cfg.get("team_ppg_baseline", 85.0))
    hca = float(league_cfg.get("home_court_pts", 2.5))
    sig_m = float(league_cfg.get("margin_std_prior", 12.0))
    sig_t = float(league_cfg.get("total_std_prior", 15.5))

    a_l5_pts = float(np.mean(st["away_l5_scored"]))
    a_l5_opp = float(np.mean(st["away_l5_allowed"]))
    h_l5_pts = float(np.mean(st["home_l5_scored"]))
    h_l5_opp = float(np.mean(st["home_l5_allowed"]))

    a_off = 0.55 * float(st["away_season_ppg"]) + 0.45 * a_l5_pts
    a_def = 0.55 * float(st["away_season_papg"]) + 0.45 * a_l5_opp
    h_off = 0.55 * float(st["home_season_ppg"]) + 0.45 * h_l5_pts
    h_def = 0.55 * float(st["home_season_papg"]) + 0.45 * h_l5_opp

    proj_a = (a_off + h_def - base) - 0.5 * hca
    proj_h = (h_off + a_def - base) + 0.5 * hca
    t_blind = proj_a + proj_h
    m_blind = proj_h - proj_a

    ctx.mu_margin_blind = round(m_blind, 2)
    ctx.mu_total_blind = round(t_blind, 2)
    ctx.sigma_margin = sig_m
    ctx.sigma_total = sig_t
    ctx.lg_team_ppg = base
    ctx.h_l5_opp_ppg = round(h_l5_opp, 1)
    ctx.a_l5_opp_ppg = round(a_l5_opp, 1)
    ctx.h_season_opp_ppg = float(st["home_season_papg"])
    ctx.a_season_opp_ppg = float(st["away_season_papg"])
    ctx.h_l5_total_med = float(np.median([x + y for x, y in zip(st["home_l5_scored"], st["home_l5_allowed"])]))
    ctx.a_l5_total_med = float(np.median([x + y for x, y in zip(st["away_l5_scored"], st["away_l5_allowed"])]))

    if "ext_fair_total" in st and st["ext_fair_total"] is not None:
        ctx.ext_source = str(st.get("ext_source", "VerifiedBook"))
        ctx.ext_fair_total = float(st["ext_fair_total"])
        ctx.ext_total_move = float(st.get("ext_total_move", 0.0))
        ctx.mu_total_cal = round(0.25 * t_blind + 0.75 * ctx.ext_fair_total, 2)
    else:
        ctx.mu_total_cal = ctx.mu_total_blind

    if "ext_fair_spread_home" in st and st["ext_fair_spread_home"] is not None:
        ctx.ext_fair_spread_home = float(st["ext_fair_spread_home"])
        ctx.ext_spread_move = float(st.get("ext_spread_move", 0.0))
        ctx.mu_margin_cal = round(0.25 * m_blind + 0.75 * (-ctx.ext_fair_spread_home), 2)
    else:
        ctx.mu_margin_cal = ctx.mu_margin_blind

    ctx.creator_wipeout_flag = bool(st.get("creator_wipeout", False))
    ctx.data_verified = True


def _format_ticket_md(tkt: RecommendedTicket, title: str) -> List[str]:
    lines = [
        f"### {title}（评级：**{tkt.tier} 级** | 建议仓位：**`{tkt.stake_units:.2f}U`** | 有效赔率：**`{tkt.effective_odds:.2f}x`**）",
        f"- **组合说明**：{tkt.rationale}",
        f"- **1/4 凯利参考**：`{tkt.kelly_quarter:.2f}U`（上限受 V2.1 四级梯度约束）",
    ]
    if tkt.mode == "SFC_DUTCHING" and tkt.sfc_dutch is not None:
        d = tkt.sfc_dutch
        lines.append(
            f"- **投注拆单（{tkt.sfc_match_code} {tkt.sfc_matchup} 胜分差单关）**："
            + " + ".join(
                f"`{sel}` @ `{od:.2f}`（分配 **{w*100:.1f}%** 资金，概率 `{pr*100:.1f}%`）"
                for sel, od, w, pr in zip(d.selections, d.odds_list, d.stake_weights, d.probs_list)
            )
        )
    else:
        for i, lg in enumerate(tkt.legs, 1):
            ext_s = f"{lg.ext_edge_pts:+.1f}" if lg.ext_edge_pts is not None else "N/A"
            bl_s = f"{lg.blind_edge_pts:+.1f}" if lg.blind_edge_pts is not None else "N/A"
            lines.append(
                f"- **腿 {i}**：`{lg.code}` [{lg.league}] {lg.matchup} → **{lg.market} {lg.pick_label}** @ **`{lg.sp:.2f}`** "
                f"| 模型胜率 `{lg.model_prob*100:.1f}%` (公允 `{lg.fair_odds:.2f}`) | EV `{lg.ev*100:+.2f}%` "
                f"| 盲测差 `{bl_s}` / 外围差 `{ext_s}` | 标签 `{lg.edge_tag}` | 停售 `{lg.cutoff_cst}`"
            )
    lines.append(f"- {format_ticket_punch_guide(tkt)}")
    lines.append(f"- **停售前双向 CLV 红线**：{tkt.clv_redline}")
    if tkt.warnings:
        lines.append("- **风险提示**：" + "；".join(tkt.warnings))
    lines.append("")
    return lines


def run_live_scan(
    min_odds: float = 1.50,
    refresh_nba_data: bool = False,
    non_nba_stats_path: Optional[str] = None,
    slate_html_path: Optional[str] = None,
    single_html_dir: Optional[str] = None,
    include_non_nba: bool = False,
    must_bet: bool = False,
) -> dict:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    leagues_cfg, aliases_cfg = _load_configs()

    if refresh_nba_data:
        print("[live_predict] 增量更新当前赛季 NBA 最新完赛 Box Score 与盘口...")
        run_fetch(seasons=[2024, 2025, 2026, 2027], max_workers=16)
        run_audit()

    print("[live_predict] 拟合生产版三层预测引擎（Layer 1+2 盲测 + Layer 3 市场锚定）...")
    suite, calibrator, final_states, final_lg_state = _fit_production_models()
    print(
        f"[live_predict] 校准器权重：让分 w_model={calibrator.w_model_margin:.3f} (bias={calibrator.bias_margin:+.2f}) | "
        f"总分 w_model={calibrator.w_model_total:.3f} (bias={calibrator.bias_total:+.2f})"
    )

    print("[live_predict] 正在解析竞彩篮球实时在售全玩法盘口与官方单关白名单（cpbao + 500.com 双源热备）...")
    all_cpbao_rows, single_whitelist, src_label = fetch_jclq_live_dual_source(
        aliases_cfg,
        include_ended=True,
        slate_html_path=slate_html_path,
        single_html_dir=single_html_dir,
    )
    jclq_rows = [r for r in all_cpbao_rows if not r["ended"]]
    print(f"[live_predict] 数据源：{src_label} | 当日在售场次：{len(jclq_rows)} 场（页面总计 {len(all_cpbao_rows)} 场，已同步归档至真竞彩历史库）")

    if single_whitelist is not None:
        for r in all_cpbao_rows:
            if "single_allowed_markets" not in r:
                r["single_allowed_markets"] = sorted(single_whitelist.get(r["mk"], set()))

    archive_jclq_rows_to_history(all_cpbao_rows, snapshot_tag="live_scan")

    pending_nba_sched: List[dict] = []
    espn_live = fetch_espn_live_nba(aliases_cfg, days_ahead=2, recent_schedule_out=pending_nba_sched)
    multibook_live = fetch_multibook_nba_consensus(espn_fallback=espn_live, days_ahead=2)
    print(f"[live_predict] 多源外围美盘共识覆盖：{len(multibook_live)} 场（ESPN 官方赛程：{len(espn_live)} 场）")

    # V4.0 新增：对非 NBA 场次及美盘暂未挂牌的 NBA 早盘场次，自动拉取 500.com 欧亚 8 庄共识盘与非 NBA 近期战绩/跨国背靠背排雷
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
    if ea_targets and any(r["league"] != "NBA" for r in jclq_rows):
        try:
            dx_health: Dict[str, dict] = {}
            euro_asia_live, _ = dx_supplement(
                jclq_rows, euro_asia_live, ea_targets, dx_health, budget=90, cross_check_form=True
            )
        except Exception as exc:
            print(f"[live_predict] 大象比分双源交叉补全跳过: {type(exc).__name__}")
    if euro_asia_live:
        print(f"[live_predict] 欧亚多庄实盘与非NBA双源交叉排雷覆盖：{len(euro_asia_live)} 场")

    print("[live_predict] 同步当季球员级 Box Score 缓存与 ESPN 官方实时伤停名单...")
    box_cache_p = sync_season_player_boxscores(MASTER_CSV, max_workers=16)
    player_profiles = build_player_profiles(MASTER_CSV, box_cache_path=box_cache_p)
    injury_health = {}
    live_injuries = fetch_live_nba_injuries(source_health=injury_health)

    non_nba_map: Dict[str, dict] = {}
    if non_nba_stats_path:
        p = Path(non_nba_stats_path)
        if p.exists():
            non_nba_map = json.loads(p.read_text(encoding="utf-8"))

    nba_fund_map = _build_nba_team_fundamentals(MASTER_CSV)
    fund_summary_by_code: Dict[str, str] = {}
    contexts: List[MatchMarketContext] = []
    for r in jclq_rows:
        lg = r["league"]
        lg_base = leagues_cfg["league_baselines"].get(lg, {"team_ppg_baseline": 85.0, "margin_std_prior": 12.0, "total_std_prior": 15.5})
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
            sfc_sp_map=r["sfc_sp_map"],
            lg_team_ppg=float(lg_base.get("team_ppg_baseline", 85.0)),
            data_verified=False,
        )

        ctx.single_allowed_markets = set(r.get("single_allowed_markets") or ())

        if lg == "NBA" and r["away_abbr"] and r["home_abbr"]:
            a_abbr, h_abbr = r["away_abbr"], r["home_abbr"]
            espn_info = espn_live.get((a_abbr, h_abbr))
            mb_info = multibook_live.get((a_abbr, h_abbr))
            tip_utc = espn_info["tipoff_utc"] if espn_info else (r["tip_utc"] or pd.Timestamp.now(tz="UTC"))
            season_yr = espn_info["season_end_year"] if espn_info else 2027

            feat_row = build_single_live_feature_row(
                home_team=h_abbr,
                away_team=a_abbr,
                tipoff_utc=tip_utc,
                season_end_year=season_yr,
                states=final_states,
                lg_state=final_lg_state,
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
            pred_b = suite.predict(feat_row).iloc[0]

            # V3.2/V5.0 球员级伤停老伤去重 / 新伤净值折算 / 移出伤病榜核心满血复出回补 / GTD 隔夜盲窗方差注入
            inj_health_pre: Dict[str, object] = {}
            a_b2b_pre = float(feat_row["away_b2b"].iloc[0]) >= 0.5
            h_b2b_pre = float(feat_row["home_b2b"].iloc[0]) >= 0.5
            a_cov = a_abbr in (injury_health.get("injury_teams") or ())
            h_cov = h_abbr in (injury_health.get("injury_teams") or ())
            a_inj = audit_team_injuries(a_abbr, player_profiles.get(a_abbr, {}), live_injuries.get(a_abbr, []), espn_team_covered=a_cov, is_team_b2b=a_b2b_pre)
            h_inj = audit_team_injuries(h_abbr, player_profiles.get(h_abbr, {}), live_injuries.get(h_abbr, []), espn_team_covered=h_cov, is_team_b2b=h_b2b_pre)
            inj_margin_delta = h_inj.delta_team_margin_pts - a_inj.delta_team_margin_pts
            inj_total_delta = h_inj.delta_total_pts + a_inj.delta_total_pts
            adj_blind_m = float(pred_b["mu_margin_b"]) + inj_margin_delta
            adj_blind_t = float(pred_b["mu_total_b"]) + inj_total_delta
            adj_sig_m_b = math.sqrt(
                float(pred_b["sigma_margin_b"]) ** 2 + h_inj.gtd_sigma_add_pts ** 2 + a_inj.gtd_sigma_add_pts ** 2
            )

            ctx.mu_margin_blind = round(adj_blind_m, 2)
            ctx.mu_total_blind = round(adj_blind_t, 2)
            ctx.creator_wipeout_flag = bool(h_inj.creator_wipeout or a_inj.creator_wipeout)
            ctx.home_gtd_exposure_pts = h_inj.gtd_exposure_pts
            ctx.away_gtd_exposure_pts = a_inj.gtd_exposure_pts
            ctx.home_gtd_total_upside_pts = h_inj.gtd_total_upside_pts
            ctx.away_gtd_total_upside_pts = a_inj.gtd_total_upside_pts
            ctx.away_fresh_injury_loss_pts = round(max(0.0, -float(a_inj.delta_team_margin_pts)), 2)
            ctx.home_fresh_injury_loss_pts = round(max(0.0, -float(h_inj.delta_team_margin_pts)), 2)

            _, ctx.injury_summary = summarize_injury_coverage(
                injury_health, player_profiles, live_injuries, a_abbr, h_abbr, (a_inj, h_inj))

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

            a_b2b = float(feat_row["away_b2b"].iloc[0]) >= 0.5
            h_b2b = float(feat_row["home_b2b"].iloc[0]) >= 0.5
            ctx.away_b2b = a_b2b
            ctx.home_b2b = h_b2b
            if a_b2b and h_b2b:
                ctx.b2b_tag = "双B2B"
            elif a_b2b:
                ctx.b2b_tag = "客B2B"
            elif h_b2b:
                ctx.b2b_tag = "主B2B"
            ctx.flash_news_notes = a_inj.flash_alerts + h_inj.flash_alerts
            if ctx.flash_news_notes:
                ctx.injury_summary = f"{ctx.injury_summary} ｜ 快讯:{ctx.flash_news_notes[0]}"
            af = nba_fund_map.get(a_abbr)
            hf = nba_fund_map.get(h_abbr)
            _apply_nba_recent_form(ctx, af, hf)
            if af and hf:
                a_tag = f"{af['record']}(Net{af['net']:+.1f},L8:{af['l8']}{',B2B' if a_b2b else ''})"
                h_tag = f"{hf['record']}(Net{hf['net']:+.1f},L8:{hf['l8']}{',B2B' if h_b2b else ''})"
                fund_summary_by_code[ctx.code] = f"{a_tag} @ {h_tag}"
                ctx.fund_summary = fund_summary_by_code[ctx.code]
                for rec_s, attr_n in ((af["record"], "away_season_win_rate"), (hf["record"], "home_season_win_rate")):
                    if "-" in str(rec_s):
                        ws, ls = str(rec_s).split("-", 1)
                        if ws.isdigit() and ls.isdigit() and (int(ws) + int(ls)) >= 10:
                            setattr(ctx, attr_n, round(int(ws) / float(int(ws) + int(ls)), 4))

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
                ctx.ext_n_books = int(mb_info.get("n_sp_books") or 1)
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

                steam_info = record_and_compute_intraday_steam(
                    code=r["mk"] or ctx.code,
                    jclq_spread=ctx.spread_home,
                    jclq_total=ctx.total_line,
                    ext_fair_spread=ctx.ext_fair_spread_home,
                    ext_fair_total=ctx.ext_fair_total,
                    ext_sp_source=ctx.ext_sp_source,
                    ext_tot_source=ctx.ext_tot_source,
                    ext_wp_source=ctx.ext_wp_source,
                )
                ctx.late_spread_steam = steam_info["late_sp_steam"]
                ctx.short_spread_vel = steam_info.get("short_sp_vel")
                ctx.intraday_min_ext_sp = steam_info.get("intraday_min_sp")
                ctx.intraday_max_ext_sp = steam_info.get("intraday_max_sp")
                ctx.late_total_steam = steam_info["late_tot_steam"]
                ctx.short_total_vel = steam_info.get("short_tot_vel")
                ctx.intraday_min_ext_tot = steam_info.get("intraday_min_tot")
                ctx.intraday_max_ext_tot = steam_info.get("intraday_max_tot")
                ctx.late_jclq_spread_move = steam_info.get("late_jclq_sp_move")
                ctx.late_jclq_total_move = steam_info.get("late_jclq_tot_move")
            elif r["code"] in euro_asia_live:
                enrich_context_with_euro_asia(ctx, r["mk"] or ctx.code, euro_asia_live[r["code"]], lg_base)

            # Layer 3 市场锚定校准（融合伤停修正后的盲测均值、多源外围公允共识线与庄家一致度置信权重）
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

        elif r["code"] in non_nba_map:
            _apply_non_nba_verified_stats(ctx, non_nba_map[r["code"]], lg_base)
        elif r["code"] in euro_asia_live:
            ea_fnd = enrich_context_with_euro_asia(ctx, r["mk"] or ctx.code, euro_asia_live[r["code"]], lg_base)
            if ea_fnd:
                fund_summary_by_code[ctx.code] = ea_fnd

        contexts.append(ctx)

    n_nba_on_sale = sum(1 for c in contexts if c.league == "NBA")
    use_nba_only = (not include_non_nba) and (n_nba_on_sale >= 4)

    # V4.5 双轨制：实战主力版 100% 剔除大小分（仅选胜负+让分）；同步运行含大小分全玩法版仅作观察参考！
    opt = optimize_tickets_over_min_odds(
        contexts,
        min_odds=min_odds,
        top_k_each=3,
        allow_d_tier_fallback=False,
        single_first=True,
        nba_only=use_nba_only,
        must_bet=must_bet,
        exclude_dxf=True,
    )
    opt_with_dxf = optimize_tickets_over_min_odds(
        contexts,
        min_odds=min_odds,
        top_k_each=3,
        allow_d_tier_fallback=False,
        single_first=True,
        nba_only=use_nba_only,
        must_bet=must_bet,
        exclude_dxf=False,
    )
    main_pick_summary = summarize_top_unique_pick(opt)
    dxf_ref_summary = summarize_dxf_buy_pick(opt_with_dxf)

    # 生成实时中文分析报告
    now_cst_str = datetime.now(CST).strftime("%Y-%m-%d %H:%M:%S CST")
    date_tag = datetime.now(CST).strftime("%Y%m%d")
    md: List[str] = [
        f"# 竞彩篮球（JCLQ V3.2）实时全玩法量化扫描与 >={min_odds:.2f}x 推荐报告",
        "",
        f"- 扫描时间：`{now_cst_str}` | 在售场次：**`{len(contexts)}` 场**（NBA `{n_nba_on_sale}` 场 | 小联赛物理隔离：`{'开启' if use_nba_only else '关闭'}`） | 赔率硬底线：**`>={min_odds:.2f}x`**",
        f"- 生产模型参数：V3.2 三层架构（88维球风相克+二番战特征 + 球员老伤去重/新伤净值/GTD盲窗 + 多源美盘共识 `w_M={calibrator.w_model_margin:.3f}`, `w_T={calibrator.w_model_total:.3f}`）",
        "",
        "## 一、全盘在售盘口、官方基本面、伤停净值与多源外围共识总表",
        "",
        "| 编号 | 联赛 | 对阵(客@主) | 官方基本面(客 @ 主) | 伤停净值(老伤已消化/新伤/GTD) | 单关权限 | 停售 | 胜负 | 让分 | 大小分 | 盲测(净/总) | 多源外围共识(让/总/动) |",
        "| :---: | :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for c in contexts:
        sf_s = f"{c.sf_away_sp:.2f}/{c.sf_home_sp:.2f}" if (c.sf_away_sp and c.sf_home_sp) else "未开"
        rf_s = f"{c.spread_home:+.1f} ({c.rfsf_away_sp:.2f}/{c.rfsf_home_sp:.2f})" if (c.spread_home is not None and c.rfsf_away_sp and c.rfsf_home_sp) else "-"
        dx_s = f"{c.total_line:.1f} ({c.dxf_over_sp:.2f}/{c.dxf_under_sp:.2f})" if (c.total_line is not None and c.dxf_over_sp and c.dxf_under_sp) else "-"
        bl_s = f"{c.mu_margin_blind:+.1f} / {c.mu_total_blind:.1f}" if (c.mu_margin_blind is not None and c.mu_total_blind is not None) else "待核"
        if c.ext_fair_spread_home is not None or c.ext_fair_total is not None:
            ex_sp = f"{c.ext_fair_spread_home:+.1f}" if c.ext_fair_spread_home is not None else "-"
            ex_t = f"{c.ext_fair_total:.1f}" if c.ext_fair_total is not None else "-"
            mv_parts = []
            if c.ext_spread_move is not None:
                mv_parts.append(f"Δ让{c.ext_spread_move:+.1f}")
            if c.late_spread_steam is not None and abs(c.late_spread_steam) >= 0.4:
                mv_parts.append(f"临让{c.late_spread_steam:+.1f}")
            if c.ext_total_move is not None:
                mv_parts.append(f"Δ总{c.ext_total_move:+.1f}")
            mv_parts.append(f"{c.ext_n_books}庄")
            ex_mv = ",".join(mv_parts)
            ext_s = f"{ex_sp} / {ex_t} ({ex_mv})"
        else:
            ext_s = "暂缺"
        fund_s = fund_summary_by_code.get(c.code, "非NBA隔离" if use_nba_only else "非NBA待核")
        inj_s = c.injury_summary or ("-" if c.league != "NBA" else "伤停待核")
        dg_s = "/".join(sorted(c.single_allowed_markets)) if c.single_allowed_markets != {"SFC"} else "仅SFC"
        md.append(f"| {c.code} | {c.league} | {c.away_team}@{c.home_team} | {fund_s} | {inj_s} | {dg_s} | {c.cutoff_cst} | {sf_s} | {rf_s} | {dx_s} | {bl_s} | {ext_s} |")

    md.extend(["", f"## 二、⭐ 实战唯一主推交付（纯【胜负 + 让分胜负】主力版 · 已剔除大小分 · >={min_odds:.2f}x）", ""])
    primary: Optional[RecommendedTicket] = opt["primary_recommendation"]
    if primary is not None:
        md.extend(_format_ticket_md(primary, "⭐【实战唯一主推票 · 纯胜负+让分版】"))
    else:
        md.append(f"> **🛑 纯【胜负+让分】严格模式决策：空仓观望（PASS · `0.00U`）**\n> {opt['pass_reason']}\n")
        wl_rep = opt.get("buy_watchlist") or {}
        if wl_rep.get("plan_b_anchor_pairs"):
            pb = wl_rep["plan_b_anchor_pairs"][0]
            cap_note = pb.get("stake_cap_note", "")
            md.append(
                f"> **⭐ 【当前唯一主推方案 · B预案（纯胜负+让分版）】（一缺一核心让分主腿 × 硬基本面不让分独赢稳胆 · `{pb['combined_odds']:.2f}x` · 评级 `{pb.get('recommended_tier', 'B')}` 级 `{pb.get('recommended_stake_units', 0.5):.2f}U`）**：\n"
                f"> - **仓位纪律**：{cap_note}\n"
                f"> - 主腿：{pb['leg1_button']}（外围优 `{pb['leg1_edge_pts']:+.1f}` 分）\n"
                f"> - 稳胆搭子：{pb['leg2_button']}（真实胜率 `{pb['leg2_win_prob']*100:.1f}%` ｜ {pb['leg2_reason']}）\n"
                f"> - 防呆校验码：投 `50元` = `{pb['payout_50']:.2f}元` ｜ 投 `100元` = `{pb['payout_100']:.2f}元`\n"
            )
        elif wl_rep.get("safe_ml_anchors"):
            anc0 = wl_rep["safe_ml_anchors"][0]
            md.append(
                f"> **🛡️ 今日已核硬基本面独赢稳胆搭子储备（待NBA让分主腿冲线后可组 B预案 >={min_odds:.2f}x）**："
                f"`{anc0['code']}` {anc0['matchup']} **{anc0['pick_label']} @{anc0['sp']:.2f}**"
                f"（去水胜率 `{anc0['true_win_prob']*100:.1f}%` ｜ {anc0['reason']}）\n"
            )

    md.extend(["", "### 📋 附：含大小分全玩法参考版（仅供观察对照 · 不作为实战主推）", ""])
    if not dxf_ref_summary["has_pick"]:
        md.append("> - **含大小分参考版结论**：同样为 **`PASS 空仓观望`**（全盘包括大小分在内亦无达标买点）。\n")
    elif dxf_ref_summary["signature"] == main_pick_summary["signature"]:
        md.append(
            f"> - **含大小分参考版结论**：与上方【纯胜负+让分】实战唯一主推 **完全一致**（`{dxf_ref_summary['title']}` · `{dxf_ref_summary['odds']:.2f}x`，当前无大小分腿胜出）。\n"
        )
    else:
        prob_note = f" ｜ 预计胜率 `{dxf_ref_summary['prob']*100:.1f}%`" if dxf_ref_summary["prob"] > 0 else ""
        md.append(
            f"> - **含大小分参考方案（{dxf_ref_summary['channel']} · `{dxf_ref_summary['odds']:.2f}x`{prob_note} · ⚠️仅供参考不建议实买）**：**{dxf_ref_summary['title']}**\n"
            f"> - 参考核对按键：{dxf_ref_summary['punch_guide']}\n"
        )

    if opt["best_parlays"]:
        md.append(f"## 三、备选核心二串一榜单（严格 >= {min_odds:.2f}x）\n")
        for idx, tkt in enumerate(opt["best_parlays"], 1):
            md.extend(_format_ticket_md(tkt, f"二串一 #{idx}"))

    if opt["best_singles"]:
        md.append(f"## 四、单关精选榜单（严格 SP >= {min_odds:.2f}x，已剔除平盘高水诱盘）\n")
        for idx, tkt in enumerate(opt["best_singles"], 1):
            md.extend(_format_ticket_md(tkt, f"单关 #{idx}"))

    if opt["best_sfc_dutching"]:
        md.append(f"## 五、胜分差单关双档荷兰式覆盖榜单（有效赔率 >= {min_odds:.2f}x）\n")
        for idx, tkt in enumerate(opt["best_sfc_dutching"], 1):
            md.extend(_format_ticket_md(tkt, f"胜分差双档覆盖 #{idx}"))

    # 透明展示被 V2.1 前置红队拦截的高危腿（聚焦已核实场次）
    verified_vetoes = [lg for lg in opt["vetoed_legs"] if lg.edge_tag != "UNVERIFIED"]
    if verified_vetoes:
        md.extend(["## 六、前置红队一票否决拦截审计（已拦高危方向）", ""])
        for lg in verified_vetoes:
            md.append(f"- ❌ `{lg.code}` {lg.matchup} **{lg.market} {lg.pick_label}** (`@{lg.sp:.2f}`)：{'；'.join(lg.veto_reasons)}")
        md.append("")

    report_path = REPORTS_DIR / f"live_recommendations_{date_tag}.md"
    report_path.write_text("\n".join(md), encoding="utf-8")
    print(f"[live_predict] 实时扫描报告已写入: {report_path}")

    # 控制台核心摘要打印（双版本清晰分层：实战主推版 + 含大小分参考版）
    print("\n" + "=" * 72)
    if main_pick_summary["has_pick"]:
        p_txt = f" | 胜率={main_pick_summary['prob']*100:.1f}%" if main_pick_summary["prob"] > 0 else ""
        print(
            f"⭐【实战唯一主推 · 纯胜负+让分版 ({main_pick_summary['channel']})】"
            f"赔率={main_pick_summary['odds']:.2f}x{p_txt} | {main_pick_summary['title']}"
        )
        print(f"  {main_pick_summary['punch_guide']}")
    else:
        print(f"🛑【实战主推 · 纯胜负+让分版：空仓观望 PASS (0.00U)】{opt['pass_reason']}")

    if not dxf_ref_summary["has_pick"]:
        print("📋【含大小分参考版（仅供参考）】：同样 PASS 空仓观望")
    elif dxf_ref_summary["signature"] == main_pick_summary["signature"]:
        print("📋【含大小分参考版（仅供参考）】：与上方纯胜负+让分实战版完全一致（无大小分入选）")
    else:
        print(
            f"📋【含大小分参考版（仅供参考·不建议实买）】({dxf_ref_summary['channel']} · {dxf_ref_summary['odds']:.2f}x)："
            f"{dxf_ref_summary['title']}"
        )
    print("=" * 72)

    return {
        "report_path": str(report_path),
        "n_on_sale": len(contexts),
        "primary": primary,
        "opt": opt,
        "opt_with_dxf": opt_with_dxf,
        "main_unique_pick": main_pick_summary,
        "dxf_reference": dxf_ref_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="竞彩篮球 V3.2 实时扫描与 >=1.50x 推荐引擎")
    parser.add_argument("--min-odds", type=float, default=1.50, help="推荐最低有效赔率底线（默认 1.50）")
    parser.add_argument("--refresh-data", action="store_true", help="推理前先增量拉取最新 NBA 完赛数据")
    parser.add_argument("--non-nba-stats", type=str, default=None, help="可选：已核实的非 NBA 攻防统计 JSON 路径")
    parser.add_argument("--slate-html", type=str, default=None, help="可选：本地已冻价的 cpbao 竞彩页面 HTML 快照路径")
    parser.add_argument("--single-dir", type=str, default=None, help="可选：存放 cpbao_single_{SF,RFSF,DXF}.html 的目录")
    parser.add_argument("--include-non-nba", action="store_true", help="当 NBA>=4 场时仍强制纳入已核实非 NBA 场次")
    parser.add_argument("--must-bet", action="store_true", help="当严格正EV模式PASS时，在零红队禁区+未砍水池中输出C级0.25U应急最优单")
    args = parser.parse_args()
    run_live_scan(
        min_odds=args.min_odds,
        refresh_nba_data=args.refresh_data,
        non_nba_stats_path=args.non_nba_stats,
        slate_html_path=args.slate_html,
        single_html_dir=args.single_dir,
        include_non_nba=args.include_non_nba,
        must_bet=args.must_bet,
    )


if __name__ == "__main__":
    main()
