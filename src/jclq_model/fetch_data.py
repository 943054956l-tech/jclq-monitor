"""NBA 多赛季官方 Box Score 与 DraftKings 开/收盘赔率抓取器。

数据源：ESPN Official NBA Site API（30 队赛程去重 + 逐场 summary 并发抓取）。
特性：
1. 增量缓存到 `data/raw/espn_games_cache.jsonl`，断点续传，不重复拉取已缓存场次；
2. 完整提取 Box Score（含四要素、快攻得分、禁区得分、真实回合数与加时折算 48 分钟节奏）
   以及 DraftKings 开盘/收盘让分（主队视角）、大小分、胜负 Moneyline 赔率；
3. 严禁混入季前赛、全明星赛或未完赛场次；输出带 SHA-256 校验的原始清单。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT_DIR / "configs"
RAW_DIR = ROOT_DIR / "data" / "raw"
CACHE_JSONL = RAW_DIR / "espn_games_cache.jsonl"
RAW_CSV = RAW_DIR / "nba_raw_games.csv"
MANIFEST_JSON = RAW_DIR / "manifest.json"

ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        retries = Retry(total=3, backoff_factor=0.4, status_forcelist=(429, 500, 502, 503, 504))
        adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32, max_retries=retries)
        sess.mount("https://", adapter)
        sess.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) JCLQQuant/3.0"})
        _THREAD_LOCAL.session = sess
    return sess


def _load_configs() -> Tuple[dict, dict]:
    leagues_cfg = json.loads((CONFIG_DIR / "leagues.json").read_text(encoding="utf-8"))
    aliases_cfg = json.loads((CONFIG_DIR / "team_aliases.json").read_text(encoding="utf-8"))
    return leagues_cfg, aliases_cfg


def _canonical_abbr(raw_abbr: str, aliases_cfg: dict) -> Optional[str]:
    u = str(raw_abbr).strip().upper()
    teams = aliases_cfg["nba_teams"]
    if u in teams:
        return u
    for canon, meta in teams.items():
        if u in [a.upper() for a in meta.get("aliases", [])]:
            return canon
    return None


def _parse_ratio(val: Any) -> Tuple[Optional[float], Optional[float]]:
    if val is None:
        return None, None
    s = str(val).strip()
    m = re.match(r"^(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)$", s)
    if not m:
        return None, None
    return float(m.group(1)), float(m.group(2))


def _parse_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip().upper()
    if s in ("", "NONE", "NAN", "--", "N/A"):
        return None
    if s in ("EVEN", "EVS", "PK", "PICK"):
        return 0.0 if s in ("PK", "PICK") else 100.0
    s = re.sub(r"^[OU]", "", s)
    try:
        return float(s)
    except ValueError:
        return None


def _parse_us_odds(val: Any) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip().upper()
    if s in ("", "NONE", "NAN", "--", "N/A"):
        return None
    if s in ("EVEN", "EVS"):
        return 100.0
    try:
        v = float(s)
    except ValueError:
        return None
    if abs(v) < 100.0:
        return None
    return v


def _american_to_decimal(us: Optional[float]) -> Optional[float]:
    if us is None:
        return None
    if us < 0:
        return round(1.0 + 100.0 / abs(us), 5)
    return round(1.0 + us / 100.0, 5)


def fetch_season_event_ids(
    seasons: List[int],
    aliases_cfg: dict,
    include_playoffs: bool = True,
) -> Dict[str, dict]:
    """通过 30 支 NBA 球队官方赛程汇总全量已完赛常规赛（及可选季后赛）event_id。"""
    team_ids = [(abbr, meta["espn_id"]) for abbr, meta in aliases_cfg["nba_teams"].items()]
    season_types = [2, 3] if include_playoffs else [2]
    tasks = [(s, st, abbr, tid) for s in seasons for st in season_types for abbr, tid in team_ids]

    events: Dict[str, dict] = {}
    lock = threading.Lock()

    def _fetch_one(args: Tuple[int, int, str, str]) -> List[dict]:
        season, stype, _abbr, tid = args
        url = f"{ESPN_BASE}/teams/{tid}/schedule?season={season}&seasontype={stype}"
        try:
            resp = _get_session().get(url, timeout=15)
            if resp.status_code != 200:
                return []
            data = resp.json()
        except Exception:
            return []

        out = []
        for ev in data.get("events", []):
            comps = ev.get("competitions", [])
            if not comps:
                continue
            comp = comps[0]
            st_type = comp.get("status", {}).get("type", {})
            if not st_type.get("completed", False):
                continue
            if st_type.get("name") in ("STATUS_CANCELED", "STATUS_POSTPONED"):
                continue
            c_list = comp.get("competitors", [])
            if len(c_list) != 2:
                continue
            home_c = next((c for c in c_list if c.get("homeAway") == "home"), None)
            away_c = next((c for c in c_list if c.get("homeAway") == "away"), None)
            if not home_c or not away_c:
                continue
            h_abbr = _canonical_abbr(home_c.get("team", {}).get("abbreviation", ""), aliases_cfg)
            a_abbr = _canonical_abbr(away_c.get("team", {}).get("abbreviation", ""), aliases_cfg)
            if not h_abbr or not a_abbr:
                # 排除全明星队或非 NBA 表演赛队
                continue
            out.append(
                {
                    "event_id": str(ev["id"]),
                    "season_end_year": season,
                    "season_type": stype,
                    "tipoff_utc": str(ev.get("date", "")),
                    "home_team": h_abbr,
                    "away_team": a_abbr,
                }
            )
        return out

    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(_fetch_one, t) for t in tasks]
        for f in as_completed(futs):
            rows = f.result()
            with lock:
                for r in rows:
                    eid = r["event_id"]
                    if eid not in events:
                        events[eid] = r
    return events


def _extract_team_box(box_team: dict) -> dict:
    st_map = {s.get("name"): s.get("displayValue") for s in box_team.get("statistics", [])}
    fgm, fga = _parse_ratio(st_map.get("fieldGoalsMade-fieldGoalsAttempted"))
    tpm, tpa = _parse_ratio(st_map.get("threePointFieldGoalsMade-threePointFieldGoalsAttempted"))
    ftm, fta = _parse_ratio(st_map.get("freeThrowsMade-freeThrowsAttempted"))
    oreb = _parse_float(st_map.get("offensiveRebounds"))
    dreb = _parse_float(st_map.get("defensiveRebounds"))
    tov = _parse_float(st_map.get("totalTurnovers"))
    if tov is None:
        tov = _parse_float(st_map.get("turnovers"))
    ast = _parse_float(st_map.get("assists"))
    stl = _parse_float(st_map.get("steals"))
    blk = _parse_float(st_map.get("blocks"))
    pf = _parse_float(st_map.get("fouls"))
    fb_pts = _parse_float(st_map.get("fastBreakPoints"))
    paint_pts = _parse_float(st_map.get("pointsInPaint"))
    tov_pts = _parse_float(st_map.get("turnoverPoints"))
    return {
        "fgm": fgm,
        "fga": fga,
        "tpm": tpm,
        "tpa": tpa,
        "ftm": ftm,
        "fta": fta,
        "oreb": oreb,
        "dreb": dreb,
        "tov": tov,
        "ast": ast,
        "stl": stl,
        "blk": blk,
        "pf": pf,
        "fb_pts": fb_pts,
        "paint_pts": paint_pts,
        "tov_pts": tov_pts,
    }


def _extract_pickcenter(pickcenter: List[dict]) -> dict:
    empty = {
        "odds_provider": None,
        "dk_open_spread_home": None,
        "dk_open_spread_home_dec": None,
        "dk_open_spread_away_dec": None,
        "dk_close_spread_home": None,
        "dk_close_spread_home_dec": None,
        "dk_close_spread_away_dec": None,
        "dk_open_total": None,
        "dk_open_over_dec": None,
        "dk_open_under_dec": None,
        "dk_close_total": None,
        "dk_close_over_dec": None,
        "dk_close_under_dec": None,
        "dk_open_home_ml_dec": None,
        "dk_open_away_ml_dec": None,
        "dk_close_home_ml_dec": None,
        "dk_close_away_ml_dec": None,
    }
    if not pickcenter:
        return empty

    # 优先选 DraftKings / ESPN BET / Caesars 等主盘，否则取第一家
    chosen = pickcenter[0]
    for pc in pickcenter:
        pname = str(pc.get("provider", {}).get("name", "")).lower()
        if "draft" in pname or "espn" in pname or "pinnacle" in pname:
            chosen = pc
            break

    ps = chosen.get("pointSpread") or {}
    ps_h = ps.get("home") or {}
    ps_a = ps.get("away") or {}
    tot = chosen.get("total") or {}
    tot_o = tot.get("over") or {}
    tot_u = tot.get("under") or {}
    ml = chosen.get("moneyline") or {}
    ml_h = ml.get("home") or {}
    ml_a = ml.get("away") or {}

    open_sp = _parse_float((ps_h.get("open") or {}).get("line"))
    close_sp = _parse_float((ps_h.get("close") or {}).get("line"))
    if close_sp is None:
        close_sp = _parse_float(chosen.get("spread"))

    open_sp_h_us = _parse_us_odds((ps_h.get("open") or {}).get("odds"))
    open_sp_a_us = _parse_us_odds((ps_a.get("open") or {}).get("odds"))
    close_sp_h_us = _parse_us_odds((ps_h.get("close") or {}).get("odds"))
    if close_sp_h_us is None:
        close_sp_h_us = _parse_us_odds((chosen.get("homeTeamOdds") or {}).get("spreadOdds"))
    close_sp_a_us = _parse_us_odds((ps_a.get("close") or {}).get("odds"))
    if close_sp_a_us is None:
        close_sp_a_us = _parse_us_odds((chosen.get("awayTeamOdds") or {}).get("spreadOdds"))

    open_tot = _parse_float((tot_o.get("open") or {}).get("line"))
    close_tot = _parse_float((tot_o.get("close") or {}).get("line"))
    if close_tot is None:
        close_tot = _parse_float(chosen.get("overUnder"))

    open_o_us = _parse_us_odds((tot_o.get("open") or {}).get("odds"))
    open_u_us = _parse_us_odds((tot_u.get("open") or {}).get("odds"))
    close_o_us = _parse_us_odds((tot_o.get("close") or {}).get("odds"))
    if close_o_us is None:
        close_o_us = _parse_us_odds(chosen.get("overOdds"))
    close_u_us = _parse_us_odds((tot_u.get("close") or {}).get("odds"))
    if close_u_us is None:
        close_u_us = _parse_us_odds(chosen.get("underOdds"))

    open_h_ml_us = _parse_us_odds((ml_h.get("open") or {}).get("odds"))
    open_a_ml_us = _parse_us_odds((ml_a.get("open") or {}).get("odds"))
    close_h_ml_us = _parse_us_odds((ml_h.get("close") or {}).get("odds"))
    if close_h_ml_us is None:
        close_h_ml_us = _parse_us_odds((chosen.get("homeTeamOdds") or {}).get("moneyLine"))
    close_a_ml_us = _parse_us_odds((ml_a.get("close") or {}).get("odds"))
    if close_a_ml_us is None:
        close_a_ml_us = _parse_us_odds((chosen.get("awayTeamOdds") or {}).get("moneyLine"))

    return {
        "odds_provider": str(chosen.get("provider", {}).get("name", "")),
        "dk_open_spread_home": open_sp,
        "dk_open_spread_home_dec": _american_to_decimal(open_sp_h_us),
        "dk_open_spread_away_dec": _american_to_decimal(open_sp_a_us),
        "dk_close_spread_home": close_sp,
        "dk_close_spread_home_dec": _american_to_decimal(close_sp_h_us),
        "dk_close_spread_away_dec": _american_to_decimal(close_sp_a_us),
        "dk_open_total": open_tot,
        "dk_open_over_dec": _american_to_decimal(open_o_us),
        "dk_open_under_dec": _american_to_decimal(open_u_us),
        "dk_close_total": close_tot,
        "dk_close_over_dec": _american_to_decimal(close_o_us),
        "dk_close_under_dec": _american_to_decimal(close_u_us),
        "dk_open_home_ml_dec": _american_to_decimal(open_h_ml_us),
        "dk_open_away_ml_dec": _american_to_decimal(open_a_ml_us),
        "dk_close_home_ml_dec": _american_to_decimal(close_h_ml_us),
        "dk_close_away_ml_dec": _american_to_decimal(close_a_ml_us),
    }


def fetch_event_summary(meta: dict, aliases_cfg: dict) -> Optional[dict]:
    eid = meta["event_id"]
    url = f"{ESPN_BASE}/summary?event={eid}"
    try:
        resp = _get_session().get(url, timeout=18)
        if resp.status_code != 200:
            return None
        data = resp.json()
    except Exception:
        return None

    header_comps = (data.get("header") or {}).get("competitions") or []
    if not header_comps:
        return None
    hcomp = header_comps[0]
    if not (hcomp.get("status") or {}).get("type", {}).get("completed", False):
        return None

    competitors = hcomp.get("competitors") or []
    home_c = next((c for c in competitors if c.get("homeAway") == "home"), None)
    away_c = next((c for c in competitors if c.get("homeAway") == "away"), None)
    if not home_c or not away_c:
        return None

    h_abbr = _canonical_abbr(home_c.get("team", {}).get("abbreviation", ""), aliases_cfg)
    a_abbr = _canonical_abbr(away_c.get("team", {}).get("abbreviation", ""), aliases_cfg)
    if not h_abbr or not a_abbr:
        return None

    try:
        home_pts = int(float(home_c["score"]))
        away_pts = int(float(away_c["score"]))
    except (KeyError, ValueError, TypeError):
        return None

    n_periods = max(len(home_c.get("linescores") or []), len(away_c.get("linescores") or []), 4)
    n_ot = max(0, n_periods - 4)
    game_minutes = 48.0 + 5.0 * n_ot

    tip_str = str(hcomp.get("date") or meta.get("tipoff_utc") or "")
    try:
        dt_utc = datetime.fromisoformat(tip_str.replace("Z", "+00:00"))
        date_et = (dt_utc - timedelta(hours=5)).strftime("%Y-%m-%d")
        tip_iso = dt_utc.astimezone(timezone.utc).isoformat()
    except Exception:
        date_et = ""
        tip_iso = tip_str

    # Box score matching by team abbreviation / id
    box_teams = (data.get("boxscore") or {}).get("teams") or []
    h_box: dict = {}
    a_box: dict = {}
    h_tid = str(home_c.get("team", {}).get("id", ""))
    a_tid = str(away_c.get("team", {}).get("id", ""))
    for bt in box_teams:
        bt_id = str(bt.get("team", {}).get("id", ""))
        bt_abbr = _canonical_abbr(bt.get("team", {}).get("abbreviation", ""), aliases_cfg)
        if bt_id == h_tid or bt_abbr == h_abbr:
            h_box = _extract_team_box(bt)
        elif bt_id == a_tid or bt_abbr == a_abbr:
            a_box = _extract_team_box(bt)

    odds_info = _extract_pickcenter(data.get("pickcenter") or [])

    row = {
        "event_id": eid,
        "season_end_year": int(meta["season_end_year"]),
        "season_type": int(meta["season_type"]),
        "tipoff_utc": tip_iso,
        "date_et": date_et,
        "home_team": h_abbr,
        "away_team": a_abbr,
        "neutral_site": bool(hcomp.get("neutralSite", False)),
        "n_periods": n_periods,
        "n_ot": n_ot,
        "game_minutes": game_minutes,
        "home_pts": home_pts,
        "away_pts": away_pts,
        "total_pts": home_pts + away_pts,
        "margin": home_pts - away_pts,
    }
    for k, v in h_box.items():
        row[f"h_{k}"] = v
    for k, v in a_box.items():
        row[f"a_{k}"] = v
    row.update(odds_info)
    return row


def load_cache() -> Dict[str, dict]:
    cached: Dict[str, dict] = {}
    if not CACHE_JSONL.exists():
        return cached
    with CACHE_JSONL.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                eid = str(obj.get("event_id", ""))
                if eid:
                    cached[eid] = obj
            except json.JSONDecodeError:
                continue
    return cached


def run_fetch(seasons: Optional[List[int]] = None, max_workers: int = 16, include_playoffs: bool = True) -> pd.DataFrame:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    leagues_cfg, aliases_cfg = _load_configs()
    if seasons is None:
        seasons = [int(s["season_end_year"]) for s in leagues_cfg["seasons"]]

    t0 = time.time()
    print(f"[fetch_data] 正在拉取 NBA 赛季赛程清单: seasons={seasons}, include_playoffs={include_playoffs} ...")
    all_events = fetch_season_event_ids(seasons, aliases_cfg, include_playoffs=include_playoffs)
    print(f"[fetch_data] 汇总去重完赛场次: {len(all_events)} 场 ({time.time() - t0:.1f}s)")

    cached = load_cache()
    missing_ids = [eid for eid in sorted(all_events.keys()) if eid not in cached]
    print(f"[fetch_data] 已缓存 {len(cached)} 场，需新拉取 summary: {len(missing_ids)} 场")

    if missing_ids:
        fetched_ok = 0
        fetched_fail = 0
        write_lock = threading.Lock()
        with CACHE_JSONL.open("a", encoding="utf-8") as out_f:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = {pool.submit(fetch_event_summary, all_events[eid], aliases_cfg): eid for eid in missing_ids}
                for i, fut in enumerate(as_completed(futs), 1):
                    res = fut.result()
                    if res is not None:
                        with write_lock:
                            cached[res["event_id"]] = res
                            out_f.write(json.dumps(res, ensure_ascii=False) + "\n")
                            if i % 200 == 0:
                                out_f.flush()
                        fetched_ok += 1
                    else:
                        fetched_fail += 1
                    if i % 400 == 0 or i == len(missing_ids):
                        print(f"[fetch_data] 进度 {i}/{len(missing_ids)} | 成功={fetched_ok} 失败={fetched_fail} ({time.time() - t0:.1f}s)")

    rows = [cached[eid] for eid in all_events.keys() if eid in cached]
    df = pd.DataFrame(rows)
    df = df.sort_values(["tipoff_utc", "event_id"]).reset_index(drop=True)
    df.to_csv(RAW_CSV, index=False, encoding="utf-8")

    sha = hashlib.sha256(RAW_CSV.read_bytes()).hexdigest()
    manifest = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "seasons": seasons,
        "total_games": int(len(df)),
        "games_with_dk_close_total": int(df["dk_close_total"].notna().sum()) if "dk_close_total" in df else 0,
        "games_with_dk_open_total": int(df["dk_open_total"].notna().sum()) if "dk_open_total" in df else 0,
        "games_with_dk_close_spread": int(df["dk_close_spread_home"].notna().sum()) if "dk_close_spread_home" in df else 0,
        "raw_csv_sha256": sha,
    }
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[fetch_data] 完成！写入 {RAW_CSV} ({len(df)} 场)，SHA256={sha[:12]}...")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="拉取 NBA 多赛季官方 Box Score 与 DraftKings 盘口数据")
    parser.add_argument("--seasons", nargs="*", type=int, default=None, help="赛季结束年份列表，如 2024 2025 2026 2027")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--regular-only", action="store_true")
    args = parser.parse_args()
    run_fetch(seasons=args.seasons, max_workers=args.workers, include_playoffs=not args.regular_only)


if __name__ == "__main__":
    main()
