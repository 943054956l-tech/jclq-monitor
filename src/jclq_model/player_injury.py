"""NBA 球员级在场影响力（Player Impact）与伤停“老伤去重 / 新伤净值 / GTD 隔夜盲窗”量化引擎（V3.2）。

解决竞彩篮球（前一夜 21:36 锁盘 vs 次日早 08:00-11:00 开球）三大核心痛点：
1. 自动区分【存量老伤（OLD_INJURY_PRICED_IN）】与【临场新伤（FRESH_OUT）】：
   - 通过比对每支球队近 8 场真实球员出场记录（`espn_player_boxscores_<season>.jsonl`），
     凡近 8 场出战 <= 2 场（或连续缺阵 >= 4 场）的伤员，其缺阵影响已 100% 反映在球队近期 EWMA 与 L8 效率中，
     自动标记 `OLD_INJURY_PRICED_IN`（0 额外扣分，彻底杜绝看到老伤名单误弃强势残阵）；
2. 定量折算【新增缺阵（FRESH_OUT / DOUBTFUL）】与【核心复出（RETURNING_CORE）】的攻防净分值：
   - 基于经验贝叶斯收缩的球员每 36 分钟综合比赛影响力（GameScore-Plus + 在场正负值收缩）与近期球权/出场时间权重，
     计算新增伤停对净胜分（`delta_margin_pts`）与总分（`delta_total_pts`）的净冲击；
   - 自动检测核心组织者全灭（`creator_wipeout_flag`：当缺阵新增后卫/主创占全队近期助攻份额 >= 42%）；
3. 量化【21:36 停售至开球 10-13 小时盲窗的 GTD 期权风险（GTD_BLIND_WINDOW）】：
   - 对停售时挂 `Questionable / Day-To-Day` 的主力轮换，计算单场潜在分差波动方差增量 `sigma_margin_add`
     及方向性风险敞口，直接送入异方差 Student-t 定价与红队预警。
"""

from __future__ import annotations

import json
import math
import re
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from jclq_model.fetch_data import _canonical_abbr, _load_configs

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / "data" / "raw"
MASTER_CSV = ROOT_DIR / "data" / "clean" / "nba_master.csv"
ESPN_SUMMARY_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary"
ESPN_INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
ROTOWIRE_INJURY_NEWS_URL = "https://www.rotowire.com/basketball/news.php?view=injuries"

_TL = threading.local()


def _get_http_session() -> requests.Session:
    sess = getattr(_TL, "sess", None)
    if sess is None:
        sess = requests.Session()
        retries = Retry(total=3, backoff_factor=0.3, status_forcelist=(429, 500, 502, 503, 504))
        sess.mount("https://", HTTPAdapter(pool_connections=24, pool_maxsize=24, max_retries=retries))
        sess.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) JCLQQuant/3.2"})
        _TL.sess = sess
    return sess


def _parse_min(val: str) -> float:
    if not val or val in ("--", "DNP", "0"):
        return 0.0
    s = str(val).strip()
    if ":" in s:
        parts = s.split(":")
        try:
            return float(parts[0]) + float(parts[1]) / 60.0
        except ValueError:
            return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def _parse_made_att(val: str) -> Tuple[float, float]:
    if not val or "-" not in str(val):
        return 0.0, 0.0
    a, b = str(val).strip().split("-", 1)
    try:
        return float(a), float(b)
    except ValueError:
        return 0.0, 0.0


def _parse_num(val: str) -> float:
    if val is None:
        return 0.0
    s = str(val).strip().replace("+", "")
    if s in ("", "--", "N/A"):
        return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def _fetch_one_player_box(event_id: str, aliases_cfg: dict) -> Optional[dict]:
    sess = _get_http_session()
    try:
        r = sess.get(ESPN_SUMMARY_URL, params={"event": event_id}, timeout=15)
        if r.status_code != 200:
            return None
        data = r.json()
    except Exception:
        return None

    players_blocks = data.get("boxscore", {}).get("players", [])
    if not players_blocks:
        return None

    teams_out: Dict[str, List[dict]] = {}
    for blk in players_blocks:
        raw_abbr = blk.get("team", {}).get("abbreviation", "")
        team_abbr = _canonical_abbr(raw_abbr, aliases_cfg)
        if not team_abbr:
            continue
        stat_groups = blk.get("statistics", [])
        if not stat_groups:
            continue
        st0 = stat_groups[0]
        labels = [str(x).upper() for x in st0.get("labels", [])]
        idx_map = {lb: idx for idx, lb in enumerate(labels)}

        roster_rows: List[dict] = []
        for ath in st0.get("athletes", []):
            if ath.get("didNotPlay"):
                continue
            stats = ath.get("stats", [])
            if not stats or len(stats) < len(labels):
                continue
            mins = _parse_min(stats[idx_map["MIN"]]) if "MIN" in idx_map else 0.0
            if mins <= 0.5:
                continue
            fgm, fga = _parse_made_att(stats[idx_map["FG"]]) if "FG" in idx_map else (0.0, 0.0)
            tpm, tpa = _parse_made_att(stats[idx_map["3PT"]]) if "3PT" in idx_map else (0.0, 0.0)
            ftm, fta = _parse_made_att(stats[idx_map["FT"]]) if "FT" in idx_map else (0.0, 0.0)
            pts = _parse_num(stats[idx_map["PTS"]]) if "PTS" in idx_map else 0.0
            reb = _parse_num(stats[idx_map["REB"]]) if "REB" in idx_map else 0.0
            ast = _parse_num(stats[idx_map["AST"]]) if "AST" in idx_map else 0.0
            tov = _parse_num(stats[idx_map["TO"]]) if "TO" in idx_map else 0.0
            stl = _parse_num(stats[idx_map["STL"]]) if "STL" in idx_map else 0.0
            blk_v = _parse_num(stats[idx_map["BLK"]]) if "BLK" in idx_map else 0.0
            oreb = _parse_num(stats[idx_map["OREB"]]) if "OREB" in idx_map else 0.0
            pf = _parse_num(stats[idx_map["PF"]]) if "PF" in idx_map else 0.0
            pm = _parse_num(stats[idx_map["+/-"]]) if "+/-" in idx_map else 0.0

            a_info = ath.get("athlete", {})
            roster_rows.append(
                {
                    "athlete_id": str(a_info.get("id", "")),
                    "name": str(a_info.get("displayName", "")).strip(),
                    "pos": str(a_info.get("position", {}).get("abbreviation", "")),
                    "starter": bool(ath.get("starter", False)),
                    "min": round(mins, 2),
                    "pts": pts,
                    "fgm": fgm,
                    "fga": fga,
                    "tpm": tpm,
                    "tpa": tpa,
                    "ftm": ftm,
                    "fta": fta,
                    "reb": reb,
                    "oreb": oreb,
                    "ast": ast,
                    "tov": tov,
                    "stl": stl,
                    "blk": blk_v,
                    "pf": pf,
                    "plus_minus": pm,
                }
            )
        teams_out[team_abbr] = roster_rows

    if not teams_out:
        return None
    return {"event_id": str(event_id), "teams": teams_out}


def sync_season_player_boxscores(
    master_csv: Path = MASTER_CSV,
    season_end_year: Optional[int] = None,
    max_workers: int = 16,
) -> Path:
    """增量同步当季全部已完赛 NBA 球员级 Box Score 到本地 JSONL 缓存（断点续传）。"""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    _, aliases_cfg = _load_configs()
    df = pd.read_csv(master_csv, dtype={"event_id": str})
    target_season = int(season_end_year or df["season_end_year"].max())
    sub = df[df["season_end_year"] == target_season].sort_values("tipoff_utc")

    cache_path = RAW_DIR / f"espn_player_boxscores_{target_season}.jsonl"
    cached_ids: Set[str] = set()
    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    cached_ids.add(str(json.loads(line)["event_id"]))
                except Exception:
                    pass

    todo_ids = [str(eid) for eid in sub["event_id"].tolist() if str(eid) not in cached_ids]
    if todo_ids:
        print(f"[player_injury] 增量拉取 {target_season} 赛季球员级 Box Score：{len(todo_ids)} 场待更新...")
        new_rows: List[dict] = []
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {pool.submit(_fetch_one_player_box, eid, aliases_cfg): eid for eid in todo_ids}
            for fut in as_completed(futs):
                res = fut.result()
                if res is not None:
                    new_rows.append(res)
        if new_rows:
            with cache_path.open("a", encoding="utf-8") as f:
                for row in new_rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[player_injury] 已新增缓存 {len(new_rows)} 场（总计 {len(cached_ids) + len(new_rows)} 场）。")
    return cache_path


@dataclass
class PlayerRollingProfile:
    athlete_id: str
    name: str
    team: str
    pos: str
    games_played: int
    team_games_total: int
    mpg_season: float
    ppg_season: float
    apg_season: float
    l8_games_played: int
    l8_mpg: float
    consecutive_missed: int
    ast_share_l8: float
    # 该球员若突然从近期轮换中缺阵，对球队单场净胜分与总分的冲击（正值代表该球员对球队有正贡献）
    fresh_absence_margin_loss: float
    fresh_absence_total_delta: float
    # V4.4 新增：每 36 分钟球权消耗量（用于识别高球权持球大核体系坍塌效应，置尾保持向后兼容）
    usage_per36: float = 0.0
    # V5.1 新增：本季背靠背第二场纯轮休缺勤率（严格点时统计，用于隔夜B2B老将隐含轮休预警）
    b2b_rest_rate: float = 0.0
    # V5.3 新增：每 36 分钟抢断+盖帽破坏率（识别外线大锁/护筐中锋缺阵带来的防守漏分正增量）
    stocks_per36: float = 0.0


def _canonical_pos_group(pos: str) -> str:
    """将球员位置归一化为后卫(G) / 锋线侧翼(WING) / 内线大个(BIG) 三大轮换槽位，供同位置连伤真空检测。"""
    p = (pos or "").strip().upper()
    if p in ("PG", "SG", "G"):
        return "G"
    if p in ("C", "PF", "F-C", "C-F", "FC", "CF"):
        return "BIG"
    return "WING"


@dataclass
class TeamInjuryAudit:
    team: str
    old_injuries_priced_in: List[str] = field(default_factory=list)
    fresh_outs: List[str] = field(default_factory=list)
    gtd_core_players: List[str] = field(default_factory=list)
    returning_cores: List[str] = field(default_factory=list)
    # 对本队预期净胜分的增量修正（负值=今日新增核心缺阵削弱本队战力；正值=老伤核心今日大概率复出增强本队战力）
    delta_team_margin_pts: float = 0.0
    delta_total_pts: float = 0.0
    # 因核心球员挂 GTD 带来的隔夜盲窗标准差附加项（分）
    gtd_sigma_add_pts: float = 0.0
    gtd_exposure_pts: float = 0.0
    # V5.3 新增：高分攻击手挂 GTD / 临场升级待定带来的总分上行暴雷敞口（防买小分遇球星火线复出爆分）
    gtd_total_upside_pts: float = 0.0
    creator_wipeout: bool = False
    # 全量核心轮换伤停结构化状态映射（按战力重要性倒序，零截断，供云端盯盘做逐人异动比对）
    core_status_map: Dict[str, str] = field(default_factory=dict)
    # V4.0 新增：赛前实时伤病快讯（RotoWire 投篮训练/临场退赛/限时出战突破提醒）
    flash_alerts: List[str] = field(default_factory=list)

    def format_side_summary(self, side_prefix: str, max_items: int = 3) -> str:
        """按战力影响力倒序格式化单队伤停摘要（确保库里/东契奇等巨星绝不被排在角色球员后面截掉）。"""
        key_items = self.fresh_outs + self.gtd_core_players + self.returning_cores
        if key_items:
            shown = ",".join(key_items[:max_items])
            extra = f"等{len(key_items)}人" if len(key_items) > max_items else ""
            return f"{side_prefix}Δ{self.delta_team_margin_pts:+.1f}({shown}{extra})"
        if self.old_injuries_priced_in:
            return f"{side_prefix}老伤已消化({len(self.old_injuries_priced_in)}人)"
        return ""


def build_player_profiles(
    master_csv: Path = MASTER_CSV,
    box_cache_path: Optional[Path] = None,
) -> Dict[str, Dict[str, PlayerRollingProfile]]:
    """基于当季已完赛场次构建 30 支球队每位球员的影响力与近期出勤画像（按姓名小写与 athlete_id 双索引）。"""
    df = pd.read_csv(master_csv, dtype={"event_id": str})
    cur_season = int(df["season_end_year"].max())
    sub = df[df["season_end_year"] == cur_season].sort_values("tipoff_utc")

    if box_cache_path is None:
        box_cache_path = RAW_DIR / f"espn_player_boxscores_{cur_season}.jsonl"
    if not box_cache_path.exists():
        return {}

    box_by_eid: Dict[str, Dict[str, List[dict]]] = {}
    with box_cache_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            box_by_eid[str(obj["event_id"])] = obj["teams"]

    # 按球队时间序列整理每场名单，并记录每位球员全联盟最新归属球队（自动剔除季中被交易离队的旧将！）
    team_chron_games: Dict[str, List[List[dict]]] = defaultdict(list)
    team_chron_ts: Dict[str, List[pd.Timestamp]] = defaultdict(list)
    latest_team_by_aid: Dict[str, str] = {}
    latest_team_by_name: Dict[str, str] = {}
    for r in sub.itertuples():
        eid = str(r.event_id)
        tmap = box_by_eid.get(eid, {})
        ts_cur = pd.Timestamp(r.tipoff_utc)
        for tm in (str(r.home_team), str(r.away_team)):
            if tm in tmap:
                roster = tmap[tm]
                team_chron_games[tm].append(roster)
                team_chron_ts[tm].append(ts_cur)
                for p in roster:
                    if p.get("athlete_id"):
                        latest_team_by_aid[str(p["athlete_id"])] = tm
                    latest_team_by_name[p["name"].lower()] = tm

    profiles_by_team: Dict[str, Dict[str, PlayerRollingProfile]] = {}
    # 联盟替补边缘基准每 36 分钟 Hollinger GameScore 约 9.5
    replacement_gmsc_per36 = 9.2

    for tm, games_list in team_chron_games.items():
        n_team_g = len(games_list)
        if n_team_g == 0:
            continue
        l8_games = games_list[-8:]
        n_l8 = len(l8_games)
        team_l8_total_ast = max(1.0, sum(p["ast"] for g in l8_games for p in g))

        # 汇总该队出现过的所有球员
        p_stats: Dict[str, dict] = {}
        for g_idx, roster in enumerate(games_list):
            for p in roster:
                key = p["name"].lower()
                rec = p_stats.setdefault(
                    key,
                    {
                        "athlete_id": p["athlete_id"],
                        "name": p["name"],
                        "pos": p["pos"],
                        "gp": 0,
                        "min_sum": 0.0,
                        "pts_sum": 0.0,
                        "ast_sum": 0.0,
                        "gmsc_sum": 0.0,
                        "pm_sum": 0.0,
                        "fga_sum": 0.0,
                        "tpa_sum": 0.0,
                        "fta_sum": 0.0,
                        "tov_sum": 0.0,
                        "stl_sum": 0.0,
                        "blk_sum": 0.0,
                        "game_indices": set(),
                        "l8_min_sum": 0.0,
                        "l8_gp": 0,
                        "l8_ast_sum": 0.0,
                    },
                )
                gmsc = (
                    p["pts"]
                    + 0.4 * p["fgm"]
                    - 0.7 * p["fga"]
                    - 0.4 * (p["fta"] - p["ftm"])
                    + 0.7 * p["oreb"]
                    + 0.3 * (p["reb"] - p["oreb"])
                    + p["stl"]
                    + 0.7 * p["ast"]
                    + 0.7 * p["blk"]
                    - 0.4 * p["pf"]
                    - p["tov"]
                )
                rec["gp"] += 1
                rec["min_sum"] += p["min"]
                rec["pts_sum"] += p["pts"]
                rec["ast_sum"] += p["ast"]
                rec["gmsc_sum"] += gmsc
                rec["pm_sum"] += p["plus_minus"]
                rec["fga_sum"] += p["fga"]
                rec["tpa_sum"] += p["tpa"]
                rec["fta_sum"] += p["fta"]
                rec["tov_sum"] += p["tov"]
                rec["stl_sum"] += p.get("stl", 0.0)
                rec["blk_sum"] += p.get("blk", 0.0)
                rec["game_indices"].add(g_idx)

                if g_idx >= n_team_g - n_l8:
                    rec["l8_gp"] += 1
                    rec["l8_min_sum"] += p["min"]
                    rec["l8_ast_sum"] += p["ast"]

        t_profiles: Dict[str, PlayerRollingProfile] = {}
        for key, rec in p_stats.items():
            # 若该球员最后一次登场已在其他球队，说明季中已交易离队，直接跳过！
            aid = str(rec["athlete_id"])
            if aid and latest_team_by_aid.get(aid, tm) != tm:
                continue
            if latest_team_by_name.get(key, tm) != tm:
                continue
            gp = rec["gp"]
            min_sum = rec["min_sum"]
            mpg_s = min_sum / max(gp, 1)
            ppg_s = rec["pts_sum"] / max(gp, 1)
            apg_s = rec["ast_sum"] / max(gp, 1)

            # 计算连续缺阵场数（从最近一场往前数）
            consec_miss = 0
            for idx in range(n_team_g - 1, -1, -1):
                if idx in rec["game_indices"]:
                    break
                consec_miss += 1

            l8_mpg = rec["l8_min_sum"] / max(n_l8, 1)  # 按球队近 8 场分母折算真实在场比重
            ast_share_l8 = rec["l8_ast_sum"] / team_l8_total_ast

            # 经验贝叶斯收缩（180 分钟先验向替补基准收缩，避免垃圾时间小样本球员虚高）
            prior_min = 180.0
            shrunk_gmsc36 = (
                (rec["gmsc_sum"] + (prior_min / 36.0) * replacement_gmsc_per36)
                / ((min_sum + prior_min) / 36.0)
            )
            shrunk_pm36 = (rec["pm_sum"]) / ((min_sum + 320.0) / 36.0)

            # 每 36 分钟超越替补的净胜分价值（约 0.32 * 超额 GameScore + 0.22 * 收缩正负值，V4.4 放宽超巨上限至 9.2 分/36min）
            val_per36 = 0.32 * (shrunk_gmsc36 - replacement_gmsc_per36) + 0.22 * shrunk_pm36
            val_per36 = float(np.clip(val_per36, -1.0, 9.2))

            # 若该球员近期在轮换中（以近 8 场真实队均分钟 l8_mpg 衡量），突然缺阵造成的战力损失：
            # V4.4 修复：若当家超巨（全季>=28分钟且场均>=20分）因上一场中途受伤退赛导致 l8_mpg 被人为拉低（如东契奇 L8 跌至 21 分钟），
            # 按 max(l8_mpg, 0.85 * mpg_s) 锚定其正常主力轮换时长，避免受伤退赛反而低估次战缺阵冲击！
            if rec["l8_gp"] >= 3:
                if mpg_s >= 28.0 and ppg_s >= 20.0:
                    active_mpg_ref = max(l8_mpg, 0.85 * mpg_s)
                else:
                    active_mpg_ref = l8_mpg
            else:
                active_mpg_ref = mpg_s

            # 对总分的影响 & V4.4 持球大核体系坍塌放大系数（高球权+高组织发动机缺阵时全队进攻体系断档）
            usage_per36 = ((rec["fga_sum"] + 0.44 * rec["fta_sum"] + rec["tov_sum"]) / max(min_sum, 18.0)) * 36.0
            helio_usage_bonus = min(0.32, max(0.0, (usage_per36 - 25.0) * 0.032))
            helio_playmaker_bonus = 0.13 if (ppg_s >= 23.0 and (apg_s >= 5.8 or ast_share_l8 >= 0.23)) else 0.0
            heliocentric_mult = 1.0 + helio_usage_bonus + helio_playmaker_bonus
            raw_margin_worth = max(0.0, val_per36 * (active_mpg_ref / 36.0) * heliocentric_mult)

            off_tilt = (usage_per36 - 16.5) * 0.14 * (active_mpg_ref / 36.0)
            if heliocentric_mult >= 1.20 and off_tilt > 0:
                off_tilt *= min(1.35, heliocentric_mult)
            stocks_per36 = ((rec["stl_sum"] + rec["blk_sum"]) / max(min_sum, 18.0)) * 36.0
            def_leak = (
                max(0.0, (stocks_per36 - 2.25) * 0.65) * (active_mpg_ref / 36.0)
                if active_mpg_ref >= 20.0
                else 0.0
            )
            total_delta_when_absent = float(np.clip(-off_tilt + def_leak, -3.4, 2.2))

            # V5.1 严格点时统计该球员在背靠背次战（<=32h）的纯轮休缺勤率（前一场出战 + 次战轮休 + 下一场恢复出战）
            ts_list = team_chron_ts[tm]
            b2b_elig = 0
            b2b_rest = 0
            for g_i in range(1, n_team_g):
                if (ts_list[g_i] - ts_list[g_i - 1]).total_seconds() <= 32.0 * 3600.0:
                    if (g_i - 1) in rec["game_indices"]:
                        if (g_i in rec["game_indices"]) or (g_i + 1 >= n_team_g) or ((g_i + 1) in rec["game_indices"]):
                            b2b_elig += 1
                            if g_i not in rec["game_indices"]:
                                b2b_rest += 1
            b2b_rr = round((b2b_rest / float(b2b_elig)), 3) if (b2b_elig >= 2 and b2b_rest >= 2) else 0.0

            prof = PlayerRollingProfile(
                athlete_id=rec["athlete_id"],
                name=rec["name"],
                team=tm,
                pos=rec["pos"],
                games_played=gp,
                team_games_total=n_team_g,
                mpg_season=round(mpg_s, 1),
                ppg_season=round(ppg_s, 1),
                apg_season=round(apg_s, 1),
                l8_games_played=rec["l8_gp"],
                l8_mpg=round(l8_mpg, 1),
                consecutive_missed=consec_miss,
                ast_share_l8=round(ast_share_l8, 3),
                fresh_absence_margin_loss=round(raw_margin_worth, 2),
                fresh_absence_total_delta=round(total_delta_when_absent, 2),
                usage_per36=round(usage_per36, 1),
                b2b_rest_rate=b2b_rr,
                stocks_per36=round(stocks_per36, 2),
            )
            t_profiles[key] = prof
        profiles_by_team[tm] = t_profiles

    return profiles_by_team


_RE_PREGAME_FLASH_ACTION = re.compile(
    r"\b("
    r"won't play|will not play|ruled out|out for|downgraded to|upgraded to|"
    r"questionable for|probable for|doubtful for|available to play|available for|"
    r"will play|expected to play|cleared to play|game-time decision|"
    r"minutes limit|minute restriction|minutes restriction|limited to \d+ minutes|sidelined for"
    r")\b",
    re.IGNORECASE,
)
_RE_INGAME_ONLY = re.compile(
    r"\b(won't return|will not return|doesn't return|did not return|helped to locker room|headed to locker room)\b",
    re.IGNORECASE,
)
_RE_MINUTES_RESTRICTION = re.compile(
    r"\b(minutes limit|minute restriction|minutes restriction|on a restriction|limited to \d+ minutes)\b",
    re.IGNORECASE,
)


def fetch_rotowire_nba_injury_flash(
    aliases_cfg: Optional[dict] = None, *, source_health: Optional[dict] = None
) -> Dict[str, dict]:
    """V4.0 实时拉取 RotoWire NBA 赛前伤病快讯流（比 ESPN 官方伤病表平均快 15–30 分钟捕捉投篮训练退赛/火线复出/限时令）。

    返回 `{player_name_lower: {"name": ..., "team_abbr": ..., "headline": ..., "date": ..., "body": ..., "is_pregame_status": bool}}`。
    """
    from datetime import datetime, timedelta, timezone
    from bs4 import BeautifulSoup

    if aliases_cfg is None:
        _, aliases_cfg = _load_configs()

    en_to_abbr: Dict[str, str] = {}
    for abbr, meta in aliases_cfg.get("nba_teams", {}).items():
        en_to_abbr[abbr.upper()] = abbr
        en_name = str(meta.get("en", "")).strip().upper()
        if en_name:
            en_to_abbr[en_name] = abbr
            # 支持队名后缀匹配（如 "Timberwolves", "Warriors", "76ers", "Trail Blazers"）
            parts = en_name.split()
            if parts:
                en_to_abbr[parts[-1]] = abbr
            if len(parts) >= 2:
                en_to_abbr[" ".join(parts[-2:])] = abbr
        for al in meta.get("aliases", []):
            en_to_abbr[str(al).upper()] = abbr

    now_et = datetime.now(timezone.utc) - timedelta(hours=5)
    valid_date_prefixes = {
        (now_et - timedelta(days=d)).strftime("%B %d, %Y").replace(" 0", " ")
        for d in (0, 1)
    } | {
        (now_et - timedelta(days=d)).strftime("%B %d, %Y")
        for d in (0, 1)
    }

    health = source_health if source_health is not None else {}
    health["rotowire"] = "unavailable"
    sess = _get_http_session()
    try:
        resp = sess.get(ROTOWIRE_INJURY_NEWS_URL, timeout=8)
        if resp.status_code != 200 or len(resp.text) < 1000:
            return {}
    except Exception:
        return {}

    soup = BeautifulSoup(resp.text, "html.parser")
    flash_by_player: Dict[str, dict] = {}
    health["rotowire"] = "unrecognized"
    for blk in soup.select(".news-update"):
        p_el = blk.select_one(".news-update__player-link")
        if not p_el:
            continue
        pname = p_el.get_text(" ", strip=True)
        pkey = pname.lower()
        if not pkey or pkey in flash_by_player:
            continue

        ts_el = blk.select_one(".news-update__timestamp")
        ts_txt = ts_el.get_text(" ", strip=True) if ts_el else ""
        if ts_txt and health["rotowire"] == "unrecognized":
            health["rotowire"] = "stale"
        if ts_txt and not any(ts_txt.startswith(dp) for dp in valid_date_prefixes):
            continue

        hl_el = blk.select_one(".news-update__headline")
        hl_txt = hl_el.get_text(" ", strip=True) if hl_el else ""
        nw_el = blk.select_one(".news-update__news")
        nw_txt = nw_el.get_text(" ", strip=True) if nw_el else ""
        if ts_txt and (hl_txt or nw_txt):
            health["rotowire"] = "ok"
        combined = f"{hl_txt}. {nw_txt}".strip()

        # 提取球队缩写（优先从 logo alt 或 meta 文本识别）
        team_abbr: Optional[str] = None
        logo_el = blk.select_one("img.news-update__logo")
        if logo_el and logo_el.get("alt"):
            team_abbr = en_to_abbr.get(str(logo_el.get("alt")).strip().upper())
        if not team_abbr:
            meta_el = blk.select_one(".news-update__meta")
            meta_txt = (meta_el.get_text(" ", strip=True) if meta_el else "").upper()
            for k_en, ab in sorted(en_to_abbr.items(), key=lambda x: len(x[0]), reverse=True):
                if len(k_en) >= 4 and k_en in meta_txt:
                    team_abbr = ab
                    break

        is_ingame_only = bool(_RE_INGAME_ONLY.search(combined)) and not bool(_RE_PREGAME_FLASH_ACTION.search(combined))
        is_pregame = bool(_RE_PREGAME_FLASH_ACTION.search(combined)) and not is_ingame_only
        has_min_limit = bool(_RE_MINUTES_RESTRICTION.search(combined))

        flash_by_player[pkey] = {
            "name": pname,
            "team_abbr": team_abbr,
            "headline": hl_txt,
            "date": ts_txt,
            "body": nw_txt[:240],
            "is_pregame_status": is_pregame,
            "has_minutes_limit": has_min_limit,
        }
    return flash_by_player


def fetch_live_nba_injuries(
    include_flash: bool = True, *, source_health: Optional[dict] = None
) -> Dict[str, List[dict]]:
    """实时拉取 ESPN NBA 官方 30 队伤停名单，并融合 RotoWire 赛前实时伤病快讯流（消除 15–30 分钟滞后盲窗）。"""
    _, aliases_cfg = _load_configs()
    cn_or_name_to_abbr: Dict[str, str] = {}
    for abbr, meta in aliases_cfg["nba_teams"].items():
        cn_or_name_to_abbr[abbr.upper()] = abbr
        cn_or_name_to_abbr[str(meta.get("en", "")).upper()] = abbr
        for a in meta.get("aliases", []):
            cn_or_name_to_abbr[a.upper()] = abbr

    health = source_health if source_health is not None else {}
    health.update(espn_injuries="unavailable", rotowire="disabled", injury_teams=[])
    sess = _get_http_session()
    try:
        r = sess.get(ESPN_INJURIES_URL, timeout=12)
        r.raise_for_status()
        data = r.json()
        health["espn_injuries"] = "unrecognized"
    except Exception as exc:
        print(f"[player_injury] 警告：拉取 ESPN 实时伤停失败 ({exc})，退回快讯/空伤停表。")
        data = {}

    flash_map = fetch_rotowire_nba_injury_flash(aliases_cfg, source_health=health) if include_flash else {}
    seen_players: Set[str] = set()

    out: Dict[str, List[dict]] = defaultdict(list)
    covered, incomplete = set(), set()
    blocks = data.get("injuries") if isinstance(data, dict) else None
    if isinstance(blocks, list) and not blocks:
        health["espn_injuries"] = "empty"
    for t_blk in blocks if isinstance(blocks, list) else ():
        if not isinstance(t_blk, dict) or not isinstance(t_blk.get("injuries"), list):
            continue
        dname = str(t_blk.get("displayName", "")).strip().upper()
        team_abbr = cn_or_name_to_abbr.get(dname)
        if team_abbr:
            covered.add(team_abbr)
        for item in t_blk["injuries"]:
            if not isinstance(item, dict) or not isinstance(item.get("athlete"), dict):
                incomplete.add(team_abbr)
                continue
            ath = item["athlete"]
            t_abbr = team_abbr
            if not t_abbr:
                raw_ab = (ath.get("team") or {}).get("abbreviation", "")
                t_abbr = _canonical_abbr(raw_ab, aliases_cfg)
            if not t_abbr:
                continue
            covered.add(t_abbr)
            pname = str(ath.get("displayName") or "").strip()
            if not pname:
                incomplete.add(t_abbr)
                continue
            pkey = pname.lower()
            seen_players.add(pkey)
            status_raw = str(item.get("status", "")).strip()
            type_abbr = str((item.get("type") or {}).get("abbreviation", "")).strip().upper()
            if not (status_raw or type_abbr):
                incomplete.add(t_abbr)
            short_c = str(item.get("shortComment", "")).strip()

            fl = flash_map.get(pkey)
            flash_note = ""
            if fl:
                flash_note = f"{fl['headline']} ({fl['date']})"
                # 若快讯包含明确赛前出战/退赛状态更新，优先置于正文前部供 resolve_effective_injury_status 第一时间解析
                if fl.get("is_pregame_status"):
                    short_c = f"{fl['headline']}. {fl['body']} | {short_c}".strip()

            out[t_abbr].append(
                {
                    "athlete_id": str(ath.get("id", "")),
                    "name": pname,
                    "status": status_raw,
                    "type_abbr": type_abbr,
                    "short_comment": short_c,
                    "flash_note": flash_note,
                    "has_minutes_limit": bool(fl and fl.get("has_minutes_limit")),
                }
            )

    if covered:
        health["espn_injuries"] = "partial" if incomplete else "ok"
    health["injury_teams"] = sorted(covered - incomplete)

    # 补入 ESPN 官方表尚未同步上榜、但 RotoWire 已爆出赛前突发伤停/待定的球员
    for pkey, fl in flash_map.items():
        if pkey in seen_players:
            continue
        t_abbr = fl.get("team_abbr")
        if not t_abbr or not fl.get("is_pregame_status"):
            continue
        out[t_abbr].append(
            {
                "athlete_id": "",
                "name": fl["name"],
                "status": "Questionable",
                "type_abbr": "GTD",
                "short_comment": f"{fl['headline']}. {fl['body']}",
                "flash_note": f"{fl['headline']} ({fl['date']})",
                "has_minutes_limit": bool(fl.get("has_minutes_limit")),
            }
        )
    return dict(out)


def _has_synced_team_archive(team_profiles: dict) -> bool:
    """判断球队是否已具备真实完赛 Box Score 轮换档案。

    本季至今 0 出场（未在任何一场完赛 Box Score 登场 >0.5 分钟）的全程报销老伤或双向饮水机新秀，
    天然不会出现在当季登场统计中；只要该队已有正常轮换档案且该 0 出场球员仍为确定缺阵(HARD_OUT)，
    其持续缺阵属于已100%消化的存量常态，不应误标为『球员档案缺失』。
    """
    return len(team_profiles) >= 8 and any(getattr(p, "team_games_total", 0) >= 1 for p in team_profiles.values())


def summarize_injury_coverage(health, profiles, injuries, away, home, audits) -> Tuple[str, str]:
    """缺少整队名单、球员档案或可核验的快讯时，保留已知伤情并明确标记缺口。"""
    gaps = []
    summaries = []
    for side, team, audit in zip(("客", "主"), (away, home), audits):
        summary = audit.format_side_summary(side, 3)
        if summary:
            summaries.append(summary)
        if team not in health.get("injury_teams", ()):
            gaps.append(side + "队名单")
        team_profiles = profiles.get(team, {})
        has_archive = _has_synced_team_archive(team_profiles)
        missing_active = False
        for item in injuries.get(team, ()):
            if item["name"].lower() in team_profiles:
                continue
            if not has_archive:
                missing_active = True
                break
            bucket, _ = resolve_effective_injury_status(
                str(item.get("status", "")),
                str(item.get("type_abbr", "")),
                str(item.get("short_comment", "")),
            )
            if bucket in ("GTD", "PROBABLE_RETURN"):
                missing_active = True
                break
        if not team_profiles or missing_active:
            gaps.append(side + "队球员档案")
    if health.get("rotowire") != "ok":
        gaps.append("赛前快讯")
    if gaps:
        summaries.append("伤停待核（" + "、".join(gaps) + "未完整覆盖）")
    return ("unknown" if gaps else "verified"), " / ".join(summaries) or "无核心新伤"


_RE_COMMENT_HARD_OUT = re.compile(
    r"\b("
    r"ruled out|downgraded to out|won't play|will not play|"
    r"is listed as out|listed as out|is out for|out for [a-z]+day's game|"
    r"sidelined|will miss at least|remains without a timetable|re-evaluated in|"
    r"underwent [^.]*?(?:surgery|procedure)|stepping away"
    r")\b",
    re.IGNORECASE,
)
_RE_COMMENT_DOUBTFUL = re.compile(
    r"\b(is listed as doubtful|listed as doubtful|is doubtful|upgraded to doubtful|downgraded to doubtful)\b",
    re.IGNORECASE,
)
_RE_COMMENT_GTD = re.compile(
    r"\b(is listed as questionable|listed as questionable|is questionable|upgraded to questionable|downgraded to questionable|game-time decision)\b",
    re.IGNORECASE,
)
_RE_COMMENT_PROBABLE = re.compile(
    r"\b("
    r"is listed as probable|listed as probable|is probable|probable to play|upgraded to probable|"
    r"is listed as available|listed as available|is available to play|is available for|"
    r"cleared to play|expected to play|will play in|is active for"
    r")\b",
    re.IGNORECASE,
)


def resolve_effective_injury_status(status_raw: str, type_abbr: str, short_comment: str = "") -> Tuple[str, str]:
    """结合 ESPN 外层 status 与正文 shortComment 解析真实最新官方伤情等级。

    解决 ESPN 外层 status 滞后挂 'Out' 而正文已更新为 'listed as probable / questionable' 的错扣分 Bug。
    返回 `(bucket, effective_label)`，其中 bucket 为 `HARD_OUT | GTD | PROBABLE_RETURN | OTHER`。
    """
    comment = (short_comment or "").strip()
    if comment:
        if _RE_COMMENT_HARD_OUT.search(comment):
            return "HARD_OUT", "Out"
        if _RE_COMMENT_DOUBTFUL.search(comment):
            return "HARD_OUT", "Doubtful"
        if _RE_COMMENT_GTD.search(comment):
            return "GTD", "Questionable"
        if _RE_COMMENT_PROBABLE.search(comment):
            low_c = comment.lower()
            lbl = "Available" if ("available" in low_c or "active" in low_c or "cleared" in low_c or "will play" in low_c) else "Probable"
            return "PROBABLE_RETURN", lbl

    st_low = (status_raw or "").strip().lower()
    t_up = (type_abbr or "").strip().upper()
    if ("out" in st_low) or ("doubtful" in st_low) or t_up in ("O", "D"):
        return "HARD_OUT", ("Doubtful" if ("doubtful" in st_low or t_up == "D") else (status_raw or "Out"))
    if ("questionable" in st_low) or ("day-to-day" in st_low) or t_up in ("Q", "DTD", "DD", "GTD"):
        return "GTD", (status_raw or "GTD")
    if ("probable" in st_low) or ("available" in st_low) or ("active" in st_low) or t_up in ("P", "A"):
        return "PROBABLE_RETURN", (status_raw or "Probable")
    return "OTHER", (status_raw or "Unknown")


def audit_team_injuries(
    team: str,
    team_profiles: Dict[str, PlayerRollingProfile],
    injury_items: List[dict],
    *,
    espn_team_covered: bool = False,
    is_team_b2b: bool = False,
) -> TeamInjuryAudit:
    """对单支球队执行【正文真实伤情校正 + 老伤去重 + 新伤净值折算 + 移出伤病榜核心满血复出回补 + GTD 盲窗量化】。"""
    audit = TeamInjuryAudit(team=team)
    if not team_profiles:
        return audit

    fresh_out_margin_loss = 0.0
    fresh_out_total_delta = 0.0
    fresh_out_ast_share = 0.0
    gtd_var_sum = 0.0
    gtd_exp_sum = 0.0
    gtd_tot_upside_sum = 0.0

    ranked_fresh_outs: List[Tuple[float, str]] = []
    ranked_gtd_cores: List[Tuple[float, str]] = []
    ranked_returning: List[Tuple[float, str]] = []
    ranked_core_map: List[Tuple[float, str, str]] = []
    pos_out_total_cnt: Dict[str, int] = defaultdict(int)
    pos_fresh_loss_sum: Dict[str, float] = defaultdict(float)
    seen_audit_pkeys: Set[str] = set()
    cleared_probable_pkeys: Set[str] = set()

    for item in injury_items:
        pname = item["name"]
        pkey = pname.strip().lower()
        if not pkey or pkey in seen_audit_pkeys:
            continue
        seen_audit_pkeys.add(pkey)
        prof = team_profiles.get(pkey)
        if prof is None:
            continue
        # 边缘饮水机球员（全季场均 < 12 分钟且近 8 场 < 10 分钟）不计入核心伤停噪音
        if prof.mpg_season < 12.0 and prof.l8_mpg < 10.0:
            continue

        short_c_str = str(item.get("short_comment") or "")
        has_min_limit = bool(item.get("has_minutes_limit") or _RE_MINUTES_RESTRICTION.search(short_c_str))
        bucket, eff_label = resolve_effective_injury_status(
            item.get("status", ""),
            item.get("type_abbr", ""),
            short_c_str,
        )
        is_old_injury = (prof.consecutive_missed >= 4) or (prof.l8_games_played <= 2)
        # 若手工构造的 Profile 未预乘 usage_per36 大核系数，按场均得分+助攻兜底识别持球大核
        synth_helio = (
            1.25
            if (prof.usage_per36 <= 0.0 and prof.ppg_season >= 25.0 and (prof.apg_season >= 6.0 or prof.ast_share_l8 >= 0.24))
            else 1.0
        )
        eff_base_worth = prof.fresh_absence_margin_loss * synth_helio
        star_priority = max(eff_base_worth, prof.ppg_season * 0.08, prof.mpg_season * 0.03)
        flash_note = str(item.get("flash_note") or "").strip()
        if flash_note and (prof.mpg_season >= 18.0 or eff_base_worth >= 0.8):
            lim_tag = " [限时令]" if has_min_limit else ""
            audit.flash_alerts.append(f"{prof.name}: {flash_note}{lim_tag}")

        pos_grp = _canonical_pos_group(prof.pos)
        is_rot_player = (prof.mpg_season >= 15.0) or (prof.l8_mpg >= 14.0)

        if bucket == "HARD_OUT":
            if is_old_injury:
                # V5.1：老伤主力首发（场均>=20分钟且连休<=15场）同步计入该位置缺阵总人数，以便该位置再出新伤时准确识别同位连环真空！
                if prof.mpg_season >= 20.0 and prof.consecutive_missed <= 15:
                    pos_out_total_cnt[pos_grp] += 1
                audit.old_injuries_priced_in.append(
                    f"{prof.name}(连休{prof.consecutive_missed}场/L8出{prof.l8_games_played}场·已消化)"
                )
                ranked_core_map.append((star_priority, prof.name, f"OLD_OUT(连休{prof.consecutive_missed}场)"))
            else:
                if is_rot_player:
                    pos_out_total_cnt[pos_grp] += 1
                if prof.mpg_season >= 28.0 and prof.ppg_season >= 20.0:
                    w_recent = max(0.88, min(1.0, prof.l8_games_played / 5.0))
                else:
                    w_recent = min(1.0, prof.l8_games_played / 6.0)
                loss_pts = min(6.5, eff_base_worth * w_recent)
                fresh_out_margin_loss += loss_pts
                fresh_out_total_delta += prof.fresh_absence_total_delta * w_recent
                fresh_out_ast_share += prof.ast_share_l8
                if is_rot_player and loss_pts >= 0.35:
                    pos_fresh_loss_sum[pos_grp] += loss_pts
                sort_key = max(loss_pts, star_priority)
                ranked_fresh_outs.append(
                    (
                        sort_key,
                        f"{prof.name}({eff_label}, 季均{prof.ppg_season:.1f}分/L8均{prof.l8_mpg:.0f}分钟, 净损-{loss_pts:.1f}分)",
                    )
                )
                ranked_core_map.append((sort_key, prof.name, f"OUT(-{loss_pts:.1f}分)"))
        elif bucket == "GTD":
            if is_old_injury:
                worth = min(3.5, eff_base_worth * 0.30)
                gtd_var_sum += (worth * 0.8) ** 2
                if prof.ppg_season >= 16.5 or prof.fresh_absence_total_delta <= -0.55:
                    gtd_tot_upside_sum += min(2.2, max(0.85, (prof.ppg_season - 11.5) * 0.15))
                sort_key = max(worth, star_priority)
                ranked_gtd_cores.append((sort_key, f"{prof.name}(老伤GTD或复出, ±{worth:.1f}分)"))
                ranked_core_map.append((sort_key, prof.name, f"OLD_GTD(±{worth:.1f}分)"))
            else:
                worth = min(5.8, eff_base_worth)
                exp_loss = 0.38 * worth
                fresh_out_margin_loss += exp_loss
                noise_floor = 0.65 * min(1.0, max(0.15, worth / 1.0)) if (worth >= 0.25 or prof.mpg_season >= 24.0) else 0.05
                gtd_var_sum += 0.25 * (worth ** 2) + noise_floor
                gtd_exp_sum += worth
                if prof.ppg_season >= 16.5 or prof.fresh_absence_total_delta <= -0.55:
                    gtd_tot_upside_sum += min(2.2, max(0.65, -prof.fresh_absence_total_delta * 0.85, (prof.ppg_season - 13.0) * 0.12))
                sort_key = max(worth, star_priority)
                ranked_gtd_cores.append(
                    (sort_key, f"{prof.name}(主力GTD盲窗, 若休-{worth:.1f}分)")
                )
                ranked_core_map.append((sort_key, prof.name, f"GTD(若休-{worth:.1f}分)"))
        elif bucket == "PROBABLE_RETURN":
            cleared_probable_pkeys.add(pkey)
            if is_old_injury and prof.mpg_season >= 22.0:
                raw_boost = min(3.5, eff_base_worth * 0.65)
                if has_min_limit:
                    boost = raw_boost * 0.55
                    ret_tag = f"老伤限时复出{eff_label}"
                elif prof.consecutive_missed >= 7:
                    boost = raw_boost * 0.80
                    ret_tag = f"久休初复出{eff_label}"
                else:
                    boost = raw_boost
                    ret_tag = f"老伤升级{eff_label}复出"
                if boost >= 0.4:
                    sort_key = max(boost, star_priority)
                    ranked_returning.append((sort_key, f"{prof.name}({ret_tag}, +{boost:.1f}分)"))
                    ranked_core_map.append((sort_key, prof.name, f"RETURN_{eff_label.upper()}(+{boost:.1f}分)"))
                    fresh_out_margin_loss -= boost
                    if prof.fresh_absence_total_delta < -0.20:
                        fresh_out_total_delta += min(2.0, -prof.fresh_absence_total_delta * (0.45 if has_min_limit else 0.65))
            elif has_min_limit and eff_base_worth >= 0.8:
                # V4.4 新增：常规主力虽大概率带伤出战但受明确出场时间限制（如限制 20-24 分钟），按 35% 折算战力损耗
                lim_loss = round(min(2.4, 0.35 * eff_base_worth), 2)
                fresh_out_margin_loss += lim_loss
                sort_key = max(lim_loss, star_priority)
                ranked_fresh_outs.append((sort_key, f"{prof.name}({eff_label}限时令, -{lim_loss:.1f}分)"))
                ranked_core_map.append((sort_key, prof.name, f"LIMITED(-{lim_loss:.1f}分)"))
            else:
                # 常规主力升级为 Probable / Available：0 扣分，但记录进状态字典以便从 GTD 升级时触发好消息提醒！
                ranked_core_map.append((star_priority, prof.name, eff_label.upper()))

    # V5.0 新增：彻底痊愈移出伤病榜的核心首发复出战力回补（双重安全锁：1. ESPN本轮完整覆盖该队伤病表；2. 仅限场均>=25分钟且得分>=14的核心首发且连休3-12场，彻底杜绝API断线误报与DNP边缘替补伪复出！）
    if espn_team_covered and _has_synced_team_archive(team_profiles):
        reported_pkeys = {str(it.get("name", "")).strip().lower() for it in injury_items if it.get("name")}
        for pkey_c, prof_c in team_profiles.items():
            if pkey_c in reported_pkeys:
                continue
            if not (3 <= prof_c.consecutive_missed <= 12):
                continue
            synth_h = (
                1.25
                if (prof_c.usage_per36 <= 0.0 and prof_c.ppg_season >= 25.0 and (prof_c.apg_season >= 6.0 or prof_c.ast_share_l8 >= 0.24))
                else 1.0
            )
            eff_w = prof_c.fresh_absence_margin_loss * synth_h
            if prof_c.mpg_season < 25.0 or (prof_c.ppg_season < 14.0 and eff_w < 1.5):
                continue
            rust_k = 0.48 if prof_c.consecutive_missed >= 8 else 0.58
            clr_boost = round(min(2.6, eff_w * rust_k), 2)
            if clr_boost >= 0.5:
                s_key = max(clr_boost, prof_c.ppg_season * 0.08)
                ranked_returning.append(
                    (
                        s_key,
                        f"{prof_c.name}(移出伤病榜复出·此前连休{prof_c.consecutive_missed}场, 季均{prof_c.ppg_season:.1f}分, +{clr_boost:.1f}分)",
                    )
                )
                ranked_core_map.append((s_key, prof_c.name, f"CLEARED_RETURN(+{clr_boost:.1f}分)"))
                fresh_out_margin_loss -= clr_boost
                if prof_c.fresh_absence_total_delta < -0.20:
                    fresh_out_total_delta += min(2.0, -prof_c.fresh_absence_total_delta * rust_k)

    # V4.4/V4.4.1 同位置轮换连伤真空惩罚：
    # 仅当该位置同时缺阵>=2名轮换且含新伤，且该位置头号绝对核心首发（场均>=28分且得分>=18或净值>=1.8）不在健康出战阵容中（或同位已连伤>=3人）时才叠加位置瘫痪惩罚；
    # 杜绝头号超巨控卫（如亚历山大SGA）完全健康在场时，仅因两名替补后卫缺阵误判成“后卫线瘫痪”。
    unavailable_pkeys: Set[str] = set()
    for it_u in injury_items:
        b_u, _ = resolve_effective_injury_status(
            it_u.get("status", ""),
            it_u.get("type_abbr", ""),
            str(it_u.get("short_comment") or ""),
        )
        if b_u in ("HARD_OUT", "GTD"):
            unavailable_pkeys.add(str(it_u.get("name", "")).strip().lower())

    healthy_alpha_by_pos: Set[str] = set()
    for pkey_all, p_all in team_profiles.items():
        if pkey_all in unavailable_pkeys:
            continue
        if p_all.consecutive_missed >= 2 or p_all.l8_games_played <= 3:
            continue
        if p_all.mpg_season >= 28.0 and (p_all.ppg_season >= 18.0 or p_all.fresh_absence_margin_loss >= 1.8):
            healthy_alpha_by_pos.add(_canonical_pos_group(p_all.pos))

    pos_cn_map = {"G": "后卫", "WING": "锋线", "BIG": "内线"}
    for grp, tot_cnt in pos_out_total_cnt.items():
        fr_loss = pos_fresh_loss_sum.get(grp, 0.0)
        if grp in healthy_alpha_by_pos and tot_cnt < 3:
            continue
        if tot_cnt >= 2 and fr_loss >= 0.60:
            vacuum_pen = round(min(1.6, 0.25 * fr_loss + 0.30 * (tot_cnt - 1)), 2)
            fresh_out_margin_loss += vacuum_pen
            ranked_fresh_outs.append((vacuum_pen, f"同位{pos_cn_map.get(grp, grp)}连伤真空({tot_cnt}人缺,-{vacuum_pen:.1f}分)"))

    # V5.1 背靠背次战老将历史轮休隐含风险预警（21:36停售时尚未挂伤病榜、但本季B2B次战纯轮休率>=55%的核心主力；若官方已明确列为Probable/Available出战则不重复计入）
    if is_team_b2b:
        for pkey_b, prof_b in team_profiles.items():
            if pkey_b in unavailable_pkeys or pkey_b in cleared_probable_pkeys or prof_b.consecutive_missed >= 1:
                continue
            if prof_b.b2b_rest_rate >= 0.55 and prof_b.mpg_season >= 25.0 and prof_b.fresh_absence_margin_loss >= 1.4:
                b2b_exp = round(min(3.6, prof_b.fresh_absence_margin_loss * prof_b.b2b_rest_rate * 0.75), 2)
                gtd_exp_sum += b2b_exp
                gtd_var_sum += (0.45 * b2b_exp) ** 2
                ranked_gtd_cores.append(
                    (b2b_exp, f"{prof_b.name}(B2B历史轮休率{prof_b.b2b_rest_rate*100:.0f}%, 隔夜敞口-{b2b_exp:.1f}分)")
                )

    ranked_fresh_outs.sort(key=lambda x: x[0], reverse=True)
    ranked_gtd_cores.sort(key=lambda x: x[0], reverse=True)
    ranked_returning.sort(key=lambda x: x[0], reverse=True)
    ranked_core_map.sort(key=lambda x: x[0], reverse=True)

    audit.fresh_outs = [s for _, s in ranked_fresh_outs]
    audit.gtd_core_players = [s for _, s in ranked_gtd_cores]
    audit.returning_cores = [s for _, s in ranked_returning]
    audit.core_status_map = {name: st for _, name, st in ranked_core_map}

    # 全队净修正阻尼截断（V4.4 将渐近上限放宽至 -9.5 分，真实反映持球超巨+同位连伤的体系冲击）
    net_delta = -fresh_out_margin_loss
    if net_delta < 0:
        net_delta = -9.5 * (1.0 - math.exp(net_delta / 9.5))
    else:
        net_delta = min(4.5, net_delta)

    audit.delta_team_margin_pts = round(float(net_delta), 2)
    audit.delta_total_pts = round(float(np.clip(fresh_out_total_delta, -4.0, 3.2)), 2)
    audit.gtd_sigma_add_pts = round(math.sqrt(gtd_var_sum), 2)
    audit.gtd_exposure_pts = round(gtd_exp_sum, 2)
    audit.gtd_total_upside_pts = round(min(4.0, gtd_tot_upside_sum), 2)
    audit.creator_wipeout = fresh_out_ast_share >= 0.40
    return audit
