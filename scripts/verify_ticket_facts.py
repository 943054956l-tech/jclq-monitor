"""定单前原始库逐字段真值核验器（Zero-Hallucination Fact Verifier）。

设计目标：
1. 彻底废除临时手写 `python -c` 截断字符串与人工看摘要猜单位；
2. 直接读取原始完赛底库 (`nba_master.csv`)、球员级技术统计 (`espn_player_boxscores_*.jsonl`) 与最新监控快照 (`last_monitor_state.json`)；
3. 对每一场候选/已选比赛执行数学一致性断言（胜负场次和、0<=PPG<=60、0<=MPG<=48、让分主客符号显式中文翻译、双源报价冲突报警），
   生成唯一权威的《定单前原始真值核对表》，规定任何人工/AI 解读严禁引用此表之外的任何未核数字。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from jclq_model.live_predict import MASTER_CSV
from jclq_model.player_injury import build_player_profiles, fetch_live_nba_injuries, resolve_effective_injury_status

STATE_JSON = ROOT / "data" / "monitor_state" / "last_monitor_state.json"


def _format_explicit_spread(team_away: str, team_home: str, spread_home: float | None, label: str) -> str:
    if spread_home is None:
        return f"{label}: 暂缺"
    if spread_home < 0:
        return f"{label}: 主队【{team_home}】让 {abs(spread_home):.2f} 分（即客队【{team_away}】受让 +{abs(spread_home):.2f} 分）"
    if spread_home > 0:
        return f"{label}: 主队【{team_home}】受让 +{spread_home:.2f} 分（即客队【{team_away}】让 {spread_home:.2f} 分）"
    return f"{label}: 平手盘 (0.00)"


def _nba_team_raw_card(df_season: pd.DataFrame, abbr: str) -> dict:
    sub = df_season[(df_season["home_team"] == abbr) | (df_season["away_team"] == abbr)].sort_values("tipoff_utc")
    if sub.empty:
        raise AssertionError(f"原始库未找到 NBA 球队 {abbr} 当季完赛记录")
    margins: List[int] = []
    recent_logs: List[str] = []
    for r in sub.itertuples():
        is_h = r.home_team == abbr
        own_pts = int(r.home_pts if is_h else r.away_pts)
        opp_pts = int(r.away_pts if is_h else r.home_pts)
        opp_ab = str(r.away_team if is_h else r.home_team)
        m = own_pts - opp_pts
        margins.append(m)
        recent_logs.append(f"{str(r.tipoff_utc)[:10]} {'主' if is_h else '客'}vs{opp_ab} {own_pts}-{opp_pts}({m:+d})")
    wins = sum(1 for m in margins if m > 0)
    losses = sum(1 for m in margins if m < 0)
    assert wins + losses == len(margins), f"{abbr} 胜负场次和不一致"
    l8_m = margins[-8:]
    l8_w = sum(1 for m in l8_m if m > 0)
    l8_l = len(l8_m) - l8_w
    streak = 0
    for m in reversed(margins):
        if (m > 0) != (margins[-1] > 0):
            break
        streak += 1 if m > 0 else -1
    return {
        "abbr": abbr,
        "gp": len(margins),
        "record": f"{wins}胜{losses}负 ({wins/len(margins)*100:.1f}%)",
        "avg_margin_season": round(sum(margins) / len(margins), 2),
        "l8_record": f"{l8_w}胜{l8_l}负 (近8场场均净胜 {sum(l8_m)/len(l8_m):+.2f} 分)",
        "streak": f"{streak}连胜" if streak > 0 else f"{abs(streak)}连败",
        "last_3_games": " / ".join(recent_logs[-3:]),
    }


def verify_and_render_facts(target_codes: List[str] | None = None, fetch_live_inj: bool = True) -> str:
    if not STATE_JSON.is_file():
        raise FileNotFoundError(f"未找到最新快照文件: {STATE_JSON}")
    state = json.loads(STATE_JSON.read_text(encoding="utf-8"))
    matches_by_code: Dict[str, dict] = {m["code"]: m for m in (state.get("matches") or {}).values()}

    if not target_codes:
        codes_ordered: List[str] = []
        for tk in state.get("ticket_portfolio") or []:
            for lg in tk.get("legs") or []:
                if lg["code"] not in codes_ordered:
                    codes_ordered.append(lg["code"])
        target_codes = codes_ordered

    df_master = pd.read_csv(MASTER_CSV, dtype={"event_id": str})
    cur_season = int(df_master["season_end_year"].max())
    df_season = df_master[df_master["season_end_year"] == cur_season]
    profiles = build_player_profiles(MASTER_CSV)
    live_inj = fetch_live_nba_injuries() if fetch_live_inj else {}

    out_lines = [
        f"=== 定单前原始库逐字段真值核验报告 (快照时间: {state.get('scan_time_cst')}) ===",
        "[SELF-AUDIT] 严格绑定 nba_master.csv + espn_player_boxscores + 多源盘口快照（得分PPG与分钟MPG物理分列）",
        "",
    ]

    for code in target_codes:
        m = matches_by_code.get(code)
        if not m:
            out_lines.append(f"⚠️ [{code}] 当前不在在售快照中（可能已停售或编号输入有误）\n")
            continue
        away_cn, home_cn = m["matchup"].split("@", 1)
        out_lines.append(f"## 【{code}】[{m['league']}] 客队【{away_cn}】 @ 主队【{home_cn}】 (停售: {m.get('cutoff_cst')})")
        out_lines.append(
            f"- 竞彩胜负(客/主): 客胜={m.get('sf_away_sp')} | 主胜={m.get('sf_home_sp')}"
        )
        out_lines.append(
            f"- {_format_explicit_spread(away_cn, home_cn, m.get('jclq_spread'), '竞彩让分')} "
            f"[让分客胜SP={m.get('rfsf_away_sp')} / 让分主胜SP={m.get('rfsf_home_sp')}]"
        )
        ext_lbl = f"外盘公允让分({m.get('ext_n_books', 0)}家/{m.get('ext_sp_source')})"
        wp_lbl = f"{m['ext_home_win_prob']*100:.1f}%" if m.get("ext_home_win_prob") is not None else "暂缺"
        out_lines.append(
            f"- {_format_explicit_spread(away_cn, home_cn, m.get('ext_fair_spread'), ext_lbl)} "
            f"| 外盘主队去水胜率={wp_lbl}"
        )
        bm = m.get("blind_margin")
        if bm is not None:
            bm_txt = f"主队【{home_cn}】净胜 {bm:.2f} 分" if bm >= 0 else f"客队【{away_cn}】净胜 {abs(bm):.2f} 分"
            out_lines.append(f"- 纯基本面盲测预测: {bm_txt} | 背靠背标记: {m.get('b2b_tag') or '双方均非背靠背'}")

        cmp_obj = m.get("third_party_comparison") or {}
        if cmp_obj.get("conflicts"):
            out_lines.append(f"- 🚨 国内多源报价分歧警告: {cmp_obj['conflicts']}（出票前务必核对终端实票！）")

        if m["league"] == "NBA" and m.get("away_abbr") and m.get("home_abbr"):
            for role_lbl, cn_name, abbr in (("客队", away_cn, m["away_abbr"]), ("主队", home_cn, m["home_abbr"])):
                tc = _nba_team_raw_card(df_season, abbr)
                out_lines.append(
                    f"- {role_lbl}【{cn_name}/{abbr}】原始库战绩: 全季 {tc['record']} (场均净胜 {tc['avg_margin_season']:+.2f} 分) | "
                    f"{tc['l8_record']} | 当前{tc['streak']} | 最近3场: {tc['last_3_games']}"
                )
                t_profs = profiles.get(abbr, {})
                inj_rows = []
                for item in live_inj.get(abbr, []):
                    pf = t_profs.get(item["name"].lower())
                    if pf is None or (pf.mpg_season < 12.0 and pf.l8_mpg < 10.0):
                        continue
                    assert 0.0 <= pf.ppg_season <= 60.0 and 0.0 <= pf.mpg_season <= 48.0 and 0.0 <= pf.l8_mpg <= 48.0
                    bucket, eff_lbl = resolve_effective_injury_status(
                        item.get("status", ""), item.get("type_abbr", ""), str(item.get("short_comment") or "")
                    )
                    old_tag = f"存量老伤(连休{pf.consecutive_missed}场/近8出{pf.l8_games_played}场)" if (pf.consecutive_missed >= 4 or pf.l8_games_played <= 2) else f"近期轮换(近8出{pf.l8_games_played}场)"
                    inj_rows.append(
                        f"    * {pf.name} [{eff_lbl}/{bucket}]：全季场均得分={pf.ppg_season:.1f}分(PPG) | "
                        f"全季场均时间={pf.mpg_season:.1f}分钟(MPG) | 近8场折算时间={pf.l8_mpg:.1f}分钟 | {old_tag}"
                    )
                if inj_rows:
                    out_lines.append(f"  {role_lbl}【{cn_name}】伤停原始档案（得分与分钟严格分列）：")
                    out_lines.extend(inj_rows)
                else:
                    out_lines.append(f"  {role_lbl}【{cn_name}】伤停原始档案：无主要轮换伤停")
        else:
            out_lines.append(f"- 非NBA权威核验近况: {m.get('fund_summary') or '暂缺'} | 赛程提示: {m.get('injury_summary') or '正常'}")
        out_lines.append("")

    return "\n".join(out_lines)


if __name__ == "__main__":
    args = [a.strip() for a in sys.argv[1:] if a.strip()]
    print(verify_and_render_facts(args or None))
