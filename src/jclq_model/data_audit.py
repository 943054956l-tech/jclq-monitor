"""六道零容错数据审计闸门（NBA 历史底库清洗、Box Score 恒等式核验与赔率一致性检查）。

输出：
- `data/clean/nba_master.csv`
- `data/audit/audit_summary.json`
- `data/audit/data_audit_report.md`
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT_DIR / "data" / "raw" / "nba_raw_games.csv"
CLEAN_DIR = ROOT_DIR / "data" / "clean"
AUDIT_DIR = ROOT_DIR / "data" / "audit"
MASTER_CSV = CLEAN_DIR / "nba_master.csv"
AUDIT_SUMMARY_JSON = AUDIT_DIR / "audit_summary.json"
AUDIT_REPORT_MD = AUDIT_DIR / "data_audit_report.md"
ALIASES_PATH = ROOT_DIR / "configs" / "team_aliases.json"


def run_audit() -> dict:
    if not RAW_CSV.exists():
        raise FileNotFoundError(f"原始数据不存在: {RAW_CSV}，请先运行 `python -m jclq_model.fetch_data`")

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    aliases = json.loads(ALIASES_PATH.read_text(encoding="utf-8"))
    valid_teams = set(aliases["nba_teams"].keys())

    df = pd.read_csv(RAW_CSV, dtype={"event_id": str})
    n_raw = len(df)
    drop_reasons: List[str] = []

    # Gate 1: 去重与队名映射核对
    dup_id = int(df["event_id"].duplicated().sum())
    df = df.drop_duplicates(subset=["event_id"], keep="last").copy()
    bad_team_mask = (~df["home_team"].isin(valid_teams)) | (~df["away_team"].isin(valid_teams)) | (df["home_team"] == df["away_team"])
    n_bad_team = int(bad_team_mask.sum())
    if n_bad_team > 0:
        drop_reasons.append(f"非法或重复主客队名剔除: {n_bad_team} 场")
        df = df[~bad_team_mask].copy()

    # Gate 2: 时间戳与比分合法性
    df["tipoff_utc"] = pd.to_datetime(df["tipoff_utc"], utc=True, errors="coerce")
    bad_time_score = (
        df["tipoff_utc"].isna()
        | df["home_pts"].isna()
        | df["away_pts"].isna()
        | (df["home_pts"] < 40)
        | (df["away_pts"] < 40)
        | (df["home_pts"] == df["away_pts"])  # 篮球不允许平局
    )
    n_bad_score = int(bad_time_score.sum())
    if n_bad_score > 0:
        drop_reasons.append(f"异常时间/比分/平局剔除: {n_bad_score} 场")
        df = df[~bad_time_score].copy()

    # Gate 3: Box Score 数学恒等式核验: 2*(FGM-TPM) + 3*TPM + FTM == PTS
    req_box = [
        "h_fgm", "h_fga", "h_tpm", "h_tpa", "h_ftm", "h_fta", "h_oreb", "h_dreb", "h_tov",
        "a_fgm", "a_fga", "a_tpm", "a_tpa", "a_ftm", "a_fta", "a_oreb", "a_dreb", "a_tov",
    ]
    missing_box_mask = df[req_box].isna().any(axis=1)
    n_missing_box = int(missing_box_mask.sum())
    if n_missing_box > 0:
        drop_reasons.append(f"Box Score 核心字段缺失剔除: {n_missing_box} 场")
        df = df[~missing_box_mask].copy()

    h_calc_pts = 2.0 * (df["h_fgm"] - df["h_tpm"]) + 3.0 * df["h_tpm"] + df["h_ftm"]
    a_calc_pts = 2.0 * (df["a_fgm"] - df["a_tpm"]) + 3.0 * df["a_tpm"] + df["a_ftm"]
    box_mismatch = ((h_calc_pts - df["home_pts"]).abs() > 0.5) | ((a_calc_pts - df["away_pts"]).abs() > 0.5)
    n_box_mismatch = int(box_mismatch.sum())
    if n_box_mismatch > 0:
        drop_reasons.append(f"Box Score 得分恒等式不闭合剔除: {n_box_mismatch} 场")
        df = df[~box_mismatch].copy()

    # Gate 3B (V5.0): 投篮子集逻辑与高阶技术统计/加时时长物理边界审查
    shot_subset_bad = (
        (df["h_fgm"] > df["h_fga"]) | (df["a_fgm"] > df["a_fga"])
        | (df["h_tpm"] > df["h_tpa"]) | (df["a_tpm"] > df["a_tpa"])
        | (df["h_tpa"] > df["h_fga"]) | (df["a_tpa"] > df["a_fga"])
        | (df["h_ftm"] > df["h_fta"]) | (df["a_ftm"] > df["a_fta"])
    )
    n_shot_subset_bad = int(shot_subset_bad.sum())
    if n_shot_subset_bad > 0:
        drop_reasons.append(f"投篮命中>出手子集逻辑错误剔除: {n_shot_subset_bad} 场")
        df = df[~shot_subset_bad].copy()

    tech_anomalies_repaired = 0
    if "n_ot" in df.columns and "game_minutes" in df.columns:
        exp_min = 48.0 + 5.0 * df["n_ot"].fillna(0).clip(lower=0)
        bad_min = (df["game_minutes"] - exp_min).abs() > 2.0
        tech_anomalies_repaired += int(bad_min.sum())
        df.loc[bad_min, "game_minutes"] = exp_min.loc[bad_min]

    for pfx, pts_col, fgm_col in (("h_", "home_pts", "h_fgm"), ("a_", "away_pts", "a_fgm")):
        for col_n, hi_b in ((f"{pfx}stl", 32.0), (f"{pfx}blk", 25.0), (f"{pfx}pf", 48.0)):
            if col_n in df.columns:
                bad_c = (df[col_n] < 0) | (df[col_n] > hi_b)
                tech_anomalies_repaired += int(bad_c.sum())
                df.loc[bad_c, col_n] = df[col_n].clip(lower=0.0, upper=hi_b).loc[bad_c]
        ast_col = f"{pfx}ast"
        if ast_col in df.columns:
            bad_ast = (df[ast_col] < 0) | (df[ast_col] > df[fgm_col] + 2)
            tech_anomalies_repaired += int(bad_ast.sum())
            df.loc[bad_ast, ast_col] = np.minimum(np.maximum(df[ast_col], 0.0), df[fgm_col]).loc[bad_ast]
        for sub_pts in (f"{pfx}paint_pts", f"{pfx}fb_pts", f"{pfx}tov_pts"):
            if sub_pts in df.columns:
                bad_sp = (df[sub_pts] < 0) | (df[sub_pts] > df[pts_col])
                tech_anomalies_repaired += int(bad_sp.sum())
                df.loc[bad_sp, sub_pts] = np.minimum(np.maximum(df[sub_pts], 0.0), df[pts_col]).loc[bad_sp]

    # 计算单场精确回合数、48 分钟折算节奏、百回合攻防效率与四要素
    df["h_poss"] = df["h_fga"] - df["h_oreb"] + df["h_tov"] + 0.44 * df["h_fta"]
    df["a_poss"] = df["a_fga"] - df["a_oreb"] + df["a_tov"] + 0.44 * df["a_fta"]
    bad_poss = (df["h_poss"] < 65) | (df["a_poss"] < 65) | (df["h_poss"] > 145) | (df["a_poss"] > 145)
    n_bad_poss = int(bad_poss.sum())
    if n_bad_poss > 0:
        drop_reasons.append(f"异常回合数剔除: {n_bad_poss} 场")
        df = df[~bad_poss].copy()

    df["raw_pace"] = 0.5 * (df["h_poss"] + df["a_poss"])
    df["pace_48"] = df["raw_pace"] * (48.0 / df["game_minutes"].clip(lower=48.0))
    df["h_ortg"] = (df["home_pts"] / df["h_poss"]) * 100.0
    df["a_ortg"] = (df["away_pts"] / df["a_poss"]) * 100.0
    df["h_efg"] = (df["h_fgm"] + 0.5 * df["h_tpm"]) / df["h_fga"].clip(lower=1.0)
    df["a_efg"] = (df["a_fgm"] + 0.5 * df["a_tpm"]) / df["a_fga"].clip(lower=1.0)
    df["h_3pp"] = np.where(df["h_tpa"] > 0, df["h_tpm"] / df["h_tpa"], np.nan)
    df["a_3pp"] = np.where(df["a_tpa"] > 0, df["a_tpm"] / df["a_tpa"], np.nan)
    df["h_tpar"] = df["h_tpa"] / df["h_fga"].clip(lower=1.0)
    df["a_tpar"] = df["a_tpa"] / df["a_fga"].clip(lower=1.0)
    df["h_ftr"] = df["h_fta"] / df["h_fga"].clip(lower=1.0)
    df["a_ftr"] = df["a_fta"] / df["a_fga"].clip(lower=1.0)
    df["h_tov_rate"] = df["h_tov"] / df["h_poss"].clip(lower=1.0)
    df["a_tov_rate"] = df["a_tov"] / df["a_poss"].clip(lower=1.0)
    df["h_orb_rate"] = df["h_oreb"] / (df["h_oreb"] + df["a_dreb"]).clip(lower=1.0)
    df["a_orb_rate"] = df["a_oreb"] / (df["a_oreb"] + df["h_dreb"]).clip(lower=1.0)

    # Gate 4: 盘口与赔率物理合理性及符号一致性审计（仅清零异常赔率，不丢弃正常比赛 Box Score）
    odds_anomalies = 0
    for col_o, col_u in [
        ("dk_open_over_dec", "dk_open_under_dec"),
        ("dk_close_over_dec", "dk_close_under_dec"),
        ("dk_open_spread_home_dec", "dk_open_spread_away_dec"),
        ("dk_close_spread_home_dec", "dk_close_spread_away_dec"),
        ("dk_open_home_ml_dec", "dk_open_away_ml_dec"),
        ("dk_close_home_ml_dec", "dk_close_away_ml_dec"),
    ]:
        both = df[col_o].notna() & df[col_u].notna()
        ovr = (1.0 / df.loc[both, col_o]) + (1.0 / df.loc[both, col_u])
        bad_ovr = (ovr < 0.98) | (ovr > 1.18) | (df.loc[both, col_o] <= 1.01) | (df.loc[both, col_u] <= 1.01)
        bad_idx = ovr.index[bad_ovr]
        if len(bad_idx) > 0:
            odds_anomalies += len(bad_idx)
            df.loc[bad_idx, [col_o, col_u]] = np.nan

    # 检查让分符号与 Moneyline 热门方向一致性（排除极浅盘 |sp| <= 1.5）
    check_sign = (
        df["dk_close_spread_home"].notna()
        & df["dk_close_home_ml_dec"].notna()
        & df["dk_close_away_ml_dec"].notna()
        & (df["dk_close_spread_home"].abs() >= 2.0)
    )
    n_sign_checked = int(check_sign.sum())
    if n_sign_checked > 0:
        # 主队让负分(spread_home < 0) => 主队为热门 => home_ml_dec < away_ml_dec
        expected_home_fav = df.loc[check_sign, "dk_close_spread_home"] < 0
        actual_home_fav = df.loc[check_sign, "dk_close_home_ml_dec"] < df.loc[check_sign, "dk_close_away_ml_dec"]
        sign_match_rate = float((expected_home_fav == actual_home_fav).mean())
    else:
        sign_match_rate = 1.0

    # 极端总分/分差异常值诊断（仅做统计报告，保留真实比赛）
    df["total_pts"] = df["home_pts"] + df["away_pts"]
    df["margin"] = df["home_pts"] - df["away_pts"]
    df["home_win"] = (df["margin"] > 0).astype(int)

    # Gate 5: 严格时间顺序排序
    df = df.sort_values(["tipoff_utc", "event_id"]).reset_index(drop=True)
    df.to_csv(MASTER_CSV, index=False, encoding="utf-8")
    sha = hashlib.sha256(MASTER_CSV.read_bytes()).hexdigest()

    # 分赛季覆盖率汇总
    season_stats = []
    for yr, grp in df.groupby("season_end_year"):
        season_stats.append(
            {
                "season_end_year": int(yr),
                "n_games": int(len(grp)),
                "n_reg": int((grp["season_type"] == 2).sum()),
                "n_po": int((grp["season_type"] == 3).sum()),
                "ot_rate": round(float((grp["n_ot"] > 0).mean()), 4),
                "mean_total": round(float(grp["total_pts"].mean()), 2),
                "std_total": round(float(grp["total_pts"].std()), 2),
                "mean_margin": round(float(grp["margin"].mean()), 2),
                "std_margin": round(float(grp["margin"].std()), 2),
                "home_win_rate": round(float(grp["home_win"].mean()), 4),
                "dk_open_total_n": int(grp["dk_open_total"].notna().sum()),
                "dk_close_total_n": int(grp["dk_close_total"].notna().sum()),
                "dk_open_spread_n": int(grp["dk_open_spread_home"].notna().sum()),
                "dk_close_spread_n": int(grp["dk_close_spread_home"].notna().sum()),
                "dk_close_ml_n": int((grp["dk_close_home_ml_dec"].notna() & grp["dk_close_away_ml_dec"].notna()).sum()),
            }
        )

    pass_rate = round(len(df) / max(n_raw, 1) * 100.0, 2)
    summary = {
        "audited_utc": datetime.now(timezone.utc).isoformat(),
        "raw_rows": int(n_raw),
        "clean_rows": int(len(df)),
        "pass_rate_pct": pass_rate,
        "dup_event_ids": dup_id,
        "box_score_identity_pass_pct": round((1.0 - n_box_mismatch / max(n_raw, 1)) * 100.0, 3),
        "spread_ml_sign_match_pct": round(sign_match_rate * 100.0, 3),
        "sign_checked_n": n_sign_checked,
        "odds_anomalies_nulled": int(odds_anomalies),
        "tech_anomalies_repaired": int(tech_anomalies_repaired),
        "date_min": str(df["date_et"].min()),
        "date_max": str(df["date_et"].max()),
        "drop_reasons": drop_reasons,
        "season_stats": season_stats,
        "master_csv_sha256": sha,
    }
    AUDIT_SUMMARY_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # 渲染中文数据审计报告
    md = [
        "# 竞彩篮球（JCLQ）历史主表六道零容错数据审计报告",
        "",
        f"- 审计时间（UTC）：`{summary['audited_utc']}`",
        f"- 原始样本：`{n_raw}` 场 → 通过全量核验入库：**`{len(df)}` 场**（通过率 `{pass_rate}%`）",
        f"- 覆盖区间：`{summary['date_min']}` 至 `{summary['date_max']}`（NBA 官方完整 Box Score）",
        f"- Box Score 得分恒等式闭合率：`{summary['box_score_identity_pass_pct']}%`",
        f"- 让分盘口符号与 Moneyline 热门方向一致率：**`{summary['spread_ml_sign_match_pct']}%`**（检验样本 `{n_sign_checked}` 场）",
        f"- 异常赔率置空处理：`{odds_anomalies}` 处（保留比赛基础统计，缺失赔率场次仅用于基本面训练，严禁强行填补）",
        "",
        "## 分赛季结构与 DraftKings 盘口覆盖统计",
        "",
        "| 赛季结束年 | 总场次 | 常规/季后 | 加时率 | 均总分 ± 标准差 | 主净胜 ± 标准差 | 主胜率 | DK开盘总分 | DK收盘总分 | DK开盘让分 | DK收盘ML |",
        "| :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in season_stats:
        md.append(
            f"| {s['season_end_year']} | {s['n_games']} | {s['n_reg']}/{s['n_po']} | {s['ot_rate']*100:.1f}% "
            f"| {s['mean_total']:.1f} ± {s['std_total']:.1f} | {s['mean_margin']:+.2f} ± {s['std_margin']:.1f} "
            f"| {s['home_win_rate']*100:.1f}% | {s['dk_open_total_n']} | {s['dk_close_total_n']} "
            f"| {s['dk_open_spread_n']} | {s['dk_close_ml_n']} |"
        )
    if drop_reasons:
        md.extend(["", "## 剔除记录", ""] + [f"- {r}" for r in drop_reasons])

    AUDIT_REPORT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[data_audit] 审计完成！入库 {len(df)}/{n_raw} 场 | 让分-ML符号一致率={summary['spread_ml_sign_match_pct']}%")
    return summary


if __name__ == "__main__":
    run_audit()
