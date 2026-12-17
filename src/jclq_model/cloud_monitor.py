"""竞彩篮球（JCLQ V3.3）云端自动盯盘、盘口/伤停异动比对与 SMTP 邮件告警引擎。

专为 GitHub Actions 定时任务与本地无人值守盯盘设计：
1. 实时抓取竞彩全玩法在售盘口 + 官方单关白名单 + 多源持牌美盘共识 + ESPN 30 队实时伤停；
2. 与上一次持久化状态（`data/monitor_state/last_monitor_state.json`）做逐场精细比对，仅在发生**高价值异动**时发信（零垃圾邮件骚扰）：
   - 🎯 推荐状态变化（新出现达标正 EV 主推票 / 原主推触发撤单红线退回 PASS / 推荐组合变更）；
   - 🚨 竞彩调盘或砍水异动（竞彩让分/总分变动 >= 1.0 分，或 SP 水位跳动 >= 0.05）；
   - 📈 外围多庄共识急动或突破准入线（外围公允让分变动 >= 1.0 分 / 总分 >= 1.5 分，或未砍水滞后突破 >= 1.8 分）；
   - 🏥 在售 NBA 关键主力伤停状态突变（新增 Out / GTD 状态变更）；
   - ⏰ 停售前黄金窗口终审定稿（北京时间 21:05-21:26 且当日有在售场次时，每日自动发送 1 封停售前终审汇总邮件）；
3. 邮件正文中同时附上【严格正 EV 决策】与【MustBet 应急最干净轻仓备选】，并强制印出【打票机左右按键位置 + 100 元理论奖金防呆校验码】。

环境变量配置（存入 GitHub Repository Secrets，严禁硬编码入库）：
- `SMTP_HOST`   : 如 `smtp.qq.com` / `smtp.163.com` / `smtp.gmail.com`
- `SMTP_PORT`   : 默认 `465` (SSL) 或 `587` (STARTTLS)
- `SMTP_USER`   : 发件邮箱账号
- `SMTP_PASS`   : 邮箱客户端 SMTP 授权码 / App Password
- `NOTIFY_EMAIL`: 收件邮箱（若不填则默认发给 `SMTP_USER` 自己）
"""

from __future__ import annotations

import argparse
import html
import json
import os
import smtplib
import ssl
from datetime import datetime, timedelta, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from jclq_model.data_audit import run_audit
from jclq_model.features import build_single_live_feature_row
from jclq_model.fetch_data import run_fetch
from jclq_model.live_predict import (
    CPBAO_URL,
    MASTER_CSV,
    _build_nba_team_fundamentals,
    _fit_production_models,
    _load_configs,
    fetch_cpbao_jclq_live,
    fetch_espn_live_nba,
)
from jclq_model.market_monitor import (
    archive_jclq_rows_to_history,
    fetch_multibook_nba_consensus,
    parse_cpbao_single_whitelist,
    record_and_compute_intraday_steam,
)
from jclq_model.player_injury import (
    audit_team_injuries,
    build_player_profiles,
    fetch_live_nba_injuries,
    sync_season_player_boxscores,
)
from jclq_model.ticket_optimizer import (
    MatchMarketContext,
    RecommendedTicket,
    format_ticket_punch_guide,
    optimize_tickets_over_min_odds,
)

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / "data" / "raw"
STATE_DIR = ROOT_DIR / "data" / "monitor_state"
STATE_JSON = STATE_DIR / "last_monitor_state.json"
CST = timezone(timedelta(hours=8))


def _download_cpbao_snapshots(raw_dir: Path) -> Tuple[Optional[str], Optional[str]]:
    """跨平台抓取 cpbao 混合过关与单关页面快照（兼容 Linux GitHub Actions 与本地）。"""
    raw_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    slate_p = raw_dir / "cpbao_live_latest.html"
    try:
        r = requests.get(CPBAO_URL, headers=headers, timeout=20)
        r.raise_for_status()
        slate_p.write_bytes(r.content)
    except Exception as exc:
        print(f"[cloud_monitor] 实时下载 cpbao 主页面失败 ({exc})，尝试复用已有本地快照...")
        if not slate_p.exists():
            return None, None

    for pt in ("SF", "RFSF", "DXF"):
        try:
            rs = requests.get(
                f"https://www.cpbao.com/jclq/scheme!editNew.action?playType={pt}&passMode=SINGLE",
                headers=headers,
                timeout=15,
            )
            if rs.status_code == 200:
                (raw_dir / f"cpbao_single_{pt}.html").write_bytes(rs.content)
        except Exception:
            pass
    return str(slate_p), str(raw_dir)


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
                "pick_label": lg.pick_label,
                "sp": lg.sp,
                "prob": round(lg.model_prob, 4),
                "ev": round(lg.ev, 4),
                "ext_edge": round(lg.ext_edge_pts, 2) if lg.ext_edge_pts is not None else None,
            }
            for lg in tkt.legs
        ],
    }


def diff_monitor_states(prev: Optional[dict], curr: dict) -> Tuple[List[str], str]:
    """对比前后两次盯盘快照，返回 `(异动描述列表, 邮件标题标签)`。"""
    changes: List[str] = []
    if curr.get("n_on_sale", 0) == 0:
        return [], ""

    # 首次建档或新销售日首批赛事上架
    if not prev or prev.get("n_on_sale", 0) == 0:
        n_nba = sum(1 for m in curr["matches"].values() if m["league"] == "NBA")
        changes.append(f"🆕 新一轮竞彩篮球开盘上架：当前在售 {curr['n_on_sale']} 场（其中 NBA {n_nba} 场）")
        if curr["strict"]["signature"] != "PASS":
            changes.append(f"🎯 首扫即发现 V3.3 严格达标主推票：{curr['strict']['summary']}")
        return changes, "新盘上架初扫"

    # 1. 核心推荐票状态变化（最高优先级）
    prev_sig = prev.get("strict", {}).get("signature", "PASS")
    curr_sig = curr.get("strict", {}).get("signature", "PASS")
    if prev_sig != curr_sig:
        if prev_sig == "PASS" and curr_sig != "PASS":
            changes.append(f"🎯 【重磅】新出现 V3.3 严格达标推荐票：{curr['strict']['summary']}")
        elif prev_sig != "PASS" and curr_sig == "PASS":
            changes.append("🛑 【撤单预警】原严格达标票因盘口收敛/移盘已跌破准入红线，当前退回 PASS 空仓！")
        else:
            changes.append(f"🔄 【主推切换】严格主推组合已更新为：{curr['strict']['summary']}")

    # 2. 逐场检查竞彩调盘/砍水、美盘急拉/急砸、主力伤停突变
    prev_m = prev.get("matches", {})
    curr_m = curr.get("matches", {})
    new_codes = [m["code"] for mk, m in curr_m.items() if mk not in prev_m]
    if new_codes:
        changes.append(f"➕ 新增开售场次：{', '.join(new_codes)}")

    for mk, cm in curr_m.items():
        pm = prev_m.get(mk)
        if not pm:
            continue
        label = f"{cm['code']} {cm['matchup']}"

        # 竞彩让分调盘 >= 1.0 分 或 水位跳动 >= 0.05
        if cm["jclq_spread"] is not None and pm.get("jclq_spread") is not None:
            dsp = cm["jclq_spread"] - pm["jclq_spread"]
            if abs(dsp) >= 0.95:
                changes.append(f"🚨 [竞彩调让分] {label}：主让从 {pm['jclq_spread']:+.1f} 调整为 {cm['jclq_spread']:+.1f} ({dsp:+.1f}分)")
        for k_sp, s_name in [("rfsf_away_sp", "让分客SP"), ("rfsf_home_sp", "让分主SP")]:
            if cm.get(k_sp) and pm.get(k_sp) and abs(cm[k_sp] - pm[k_sp]) >= 0.05:
                changes.append(f"💧 [竞彩调水] {label}：{s_name} 从 {pm[k_sp]:.2f} 变为 {cm[k_sp]:.2f}")

        # 竞彩大小分调盘 >= 1.0 分
        if cm["jclq_total"] is not None and pm.get("jclq_total") is not None:
            dtot = cm["jclq_total"] - pm["jclq_total"]
            if abs(dtot) >= 0.95:
                changes.append(f"🚨 [竞彩调总分] {label}：总分线从 {pm['jclq_total']:.1f} 调整为 {cm['jclq_total']:.1f} ({dtot:+.1f}分)")

        # 外围多庄共识急动 >= 1.0 分（让分）或 >= 1.5 分（总分）
        if cm["ext_fair_spread"] is not None and pm.get("ext_fair_spread") is not None:
            desp = cm["ext_fair_spread"] - pm["ext_fair_spread"]
            if abs(desp) >= 0.95:
                changes.append(
                    f"📈 [美盘让分异动] {label}：外围多庄公允让分从 {pm['ext_fair_spread']:+.1f} 移至 {cm['ext_fair_spread']:+.1f} "
                    f"({desp:+.1f}分，当前竞彩 {cm['jclq_spread']})"
                )
        if cm["ext_fair_total"] is not None and pm.get("ext_fair_total") is not None:
            detot = cm["ext_fair_total"] - pm["ext_fair_total"]
            if abs(detot) >= 1.45:
                changes.append(
                    f"📈 [美盘总分异动] {label}：外围公允总分从 {pm['ext_fair_total']:.1f} 移至 {cm['ext_fair_total']:.1f} "
                    f"({detot:+.1f}分，当前竞彩 {cm['jclq_total']})"
                )

        # 未砍水正向让分错价首次突破 >= 1.8 分预警线
        if (cm.get("best_unslashed_rfsf_edge") or 0.0) >= 1.8 and (pm.get("best_unslashed_rfsf_edge") or 0.0) < 1.8:
            changes.append(
                f"💎 [新错价浮现] {label}：未砍水让分正向滞后突破 {cm['best_unslashed_rfsf_edge']:+.1f} 分！"
            )

        # NBA 关键伤停摘要变化
        if cm["league"] == "NBA" and cm.get("injury_summary") != pm.get("injury_summary"):
            changes.append(
                f"🏥 [伤停状态变更] {label}：由「{pm.get('injury_summary') or '无'}」变为「{cm.get('injury_summary') or '无'}」"
            )

    # 3. 停售前黄金窗口（北京时间 21:05 - 21:28）每日必发一次终审定稿邮件
    now_cst = datetime.now(CST)
    today_tag = now_cst.strftime("%Y-%m-%d")
    is_golden_window = (now_cst.hour == 21 and 5 <= now_cst.minute <= 28)
    already_sent_final = (prev.get("last_final_digest_date") == today_tag)
    if is_golden_window and not already_sent_final:
        changes.insert(0, f"⏰ 【21:{now_cst.minute:02d} 停售前黄金窗口终审定稿】距工作日 21:36 停售仅剩约 {max(1, 36 - now_cst.minute)} 分钟！")
        curr["last_final_digest_date"] = today_tag
        return changes, "停售前终审定稿"
    else:
        curr["last_final_digest_date"] = prev.get("last_final_digest_date", "")

    tag = "重磅推荐异动" if prev_sig != curr_sig else ("盘口与伤停异动" if changes else "")
    return changes, tag


def _build_email_html(curr: dict, changes: List[str], tag: str) -> Tuple[str, str, str]:
    """构建手机端清晰易读的 HTML + 纯文本双格式盯盘邮件。"""
    strict = curr["strict"]
    mb = curr["must_bet"]
    subject_verdict = (
        f"主推 {strict['mode']} ({strict['effective_odds']:.2f}x)"
        if strict["signature"] != "PASS"
        else f"严格PASS | 应急备选 {mb['effective_odds']:.2f}x"
        if mb["signature"] != "PASS"
        else "全盘PASS观望"
    )
    subject = f"【竞彩篮球盯盘·{tag}】{subject_verdict} ({curr['scan_time_cst'][:16]})"

    # 纯文本版
    txt_lines = [
        f"=== 竞彩篮球 V3.3 云端盯盘通知 ({curr['scan_time_cst']}) ===",
        f"当前在售：{curr['n_on_sale']} 场",
        "",
        "【一、本次触发异动明细】",
    ]
    for c in changes:
        txt_lines.append(f"  * {c}")
    txt_lines.extend(["", "【二、V3.3 严格正 EV 决策】"])
    if strict["signature"] != "PASS":
        txt_lines.append(f"  ✅ 正式出单：{strict['tier']}级 ({strict['stake_units']:.2f}U) | 赔率 {strict['effective_odds']:.2f}x | {strict['summary']}")
        txt_lines.append(f"  {strict['punch_guide']}")
        txt_lines.append(f"  撤单红线：{strict['clv_redline']}")
    else:
        txt_lines.append(f"  🛑 空仓观望 (0.00U)：{strict['summary']}")
        if mb["signature"] != "PASS":
            txt_lines.extend([
                "",
                "【三、若今日必买：MustBet 零红队轻仓应急最优单 (C级 0.25U)】",
                f"  💡 备选方案：赔率 {mb['effective_odds']:.2f}x | {mb['summary']}",
                f"  {mb['punch_guide']}",
            ])

    # HTML 版（手机邮件客户端自适应卡片表格）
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
          <h3 style="margin:0 0 8px 0;color:#065f46;">✅ V3.3 严格正 EV 主推票（{strict['tier']} 级 · 建议 {strict['stake_units']:.2f}U · {strict['effective_odds']:.2f} 倍）</h3>
          <ul style="margin:6px 0;padding-left:20px;">{legs_html}</ul>
          <p style="margin:8px 0;background:#fff7ed;padding:8px 10px;border:1px dashed #ea580c;border-radius:4px;color:#9a3412;font-size:14px;">
            {html.escape(strict['punch_guide'])}
          </p>
          <p style="margin:4px 0;font-size:12px;color:#374151;"><b>撤单红线：</b>{html.escape(strict['clv_redline'])}</p>
        </div>
        """
    else:
        mb_html = ""
        if mb["signature"] != "PASS":
            mb_legs = "".join(
                f"<li><b>{html.escape(lg['code'])} {html.escape(lg['matchup'])}</b> → "
                f"<b>{html.escape(lg['market'])} {html.escape(lg['pick_label'])} @ {lg['sp']:.2f}</b> "
                f"(胜率 {lg['prob']*100:.1f}%, 外围差 {lg['ext_edge'] if lg['ext_edge'] is not None else '-'} 分)</li>"
                for lg in mb["legs"]
            )
            mb_html = f"""
            <div style="background:#eff6ff;border-left:5px solid #2563eb;padding:12px 16px;margin:14px 0;border-radius:6px;">
              <h3 style="margin:0 0 8px 0;color:#1e40af;">💡 MustBet 零红队应急最优备选（C 级轻仓 0.25U · {mb['effective_odds']:.2f} 倍）</h3>
              <p style="margin:4px 0;font-size:13px;color:#4b5563;">注：仅在你决定今日不出空仓时采用，已100%剔除全部红队禁区与体彩砍水陷阱：</p>
              <ul style="margin:6px 0;padding-left:20px;">{mb_legs}</ul>
              <p style="margin:8px 0;background:#fff7ed;padding:8px 10px;border:1px dashed #ea580c;border-radius:4px;color:#9a3412;font-size:14px;">
                {html.escape(mb['punch_guide'])}
              </p>
            </div>
            """
        strict_box = f"""
        <div style="background:#fef2f2;border-left:5px solid #dc2626;padding:12px 16px;margin:14px 0;border-radius:6px;">
          <h3 style="margin:0 0 6px 0;color:#991b1b;">🛑 V3.3 严格模式决策：空仓观望（PASS · 0.00U）</h3>
          <p style="margin:0;font-size:13px;color:#374151;">{html.escape(strict['summary'])}</p>
        </div>
        {mb_html}
        """

    rows_tr = []
    for mk in sorted(curr["matches"].keys()):
        m = curr["matches"][mk]
        if m["league"] != "NBA":
            continue
        sp_s = f"{m['jclq_spread']:+.1f} ({m['rfsf_away_sp'] or '-'}/{m['rfsf_home_sp'] or '-'})" if m["jclq_spread"] is not None else "-"
        tot_s = f"{m['jclq_total']:.1f} ({m['dxf_over_sp'] or '-'}/{m['dxf_under_sp'] or '-'})" if m["jclq_total"] is not None else "-"
        ext_s = f"让 {m['ext_fair_spread']:+.1f} / 总 {m['ext_fair_total']:.1f} ({m['ext_n_books']}庄)" if (m["ext_fair_spread"] is not None and m["ext_fair_total"] is not None) else "暂缺"
        bl_s = f"{m['blind_margin']:+.1f} / {m['blind_total']:.1f}" if m["blind_margin"] is not None else "-"
        rows_tr.append(
            f"<tr>"
            f"<td style='padding:6px;border:1px solid #e5e7eb;white-space:nowrap;'><b>{html.escape(m['code'])}</b><br>{html.escape(m['matchup'])}</td>"
            f"<td style='padding:6px;border:1px solid #e5e7eb;'>{html.escape(sp_s)}</td>"
            f"<td style='padding:6px;border:1px solid #e5e7eb;'>{html.escape(tot_s)}</td>"
            f"<td style='padding:6px;border:1px solid #e5e7eb;'>{html.escape(ext_s)}</td>"
            f"<td style='padding:6px;border:1px solid #e5e7eb;'>{html.escape(bl_s)}</td>"
            f"<td style='padding:6px;border:1px solid #e5e7eb;font-size:12px;'>{html.escape(m['injury_summary'] or '无新伤')}</td>"
            f"</tr>"
        )

    html_body = f"""
    <html><body style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,'Microsoft YaHei',sans-serif;color:#111827;line-height:1.5;max-width:860px;margin:0 auto;padding:12px;">
      <h2 style="margin:0 0 4px 0;color:#111827;">🏀 竞彩篮球 V3.3 云端自动盯盘报告</h2>
      <p style="margin:0 0 12px 0;font-size:13px;color:#6b7280;">扫描时间：{html.escape(curr['scan_time_cst'])} ｜ 当前在售：{curr['n_on_sale']} 场</p>
      <div style="background:#fffbeb;border:1px solid #f59e0b;padding:10px 14px;border-radius:6px;margin-bottom:14px;">
        <b style="color:#b45309;">🔔 本次触发提醒的盘口 / 伤停变化（{len(changes)} 项）：</b>
        <ul style="margin:6px 0 0 0;padding-left:20px;font-size:14px;">{chg_li}</ul>
      </div>
      {strict_box}
      <h3 style="margin:18px 0 8px 0;font-size:15px;">📊 当日在售 NBA 全盘实时监控表</h3>
      <table style="border-collapse:collapse;width:100%;font-size:13px;">
        <thead>
          <tr style="background:#f3f4f6;text-align:left;">
            <th style="padding:6px;border:1px solid #e5e7eb;">场次/对阵(客@主)</th>
            <th style="padding:6px;border:1px solid #e5e7eb;">竞彩让分(客/主)</th>
            <th style="padding:6px;border:1px solid #e5e7eb;">竞彩总分(大/小)</th>
            <th style="padding:6px;border:1px solid #e5e7eb;">多源美盘共识</th>
            <th style="padding:6px;border:1px solid #e5e7eb;">盲测(净/总)</th>
            <th style="padding:6px;border:1px solid #e5e7eb;">伤停净值(老伤/新伤/GTD)</th>
          </tr>
        </thead>
        <tbody>{''.join(rows_tr) or "<tr><td colspan='6' style='padding:8px;'>当前暂无在售 NBA 场次</td></tr>"}</tbody>
      </table>
    </body></html>
    """
    return subject, "\n".join(txt_lines), html_body


def send_monitor_email(subject: str, text_body: str, html_body: str) -> bool:
    """通过标准 SMTP (SSL 465 或 STARTTLS 587) 发送异动提醒邮件。"""
    host = os.environ.get("SMTP_HOST", "").strip()
    port = int(os.environ.get("SMTP_PORT", "465").strip() or "465")
    user = os.environ.get("SMTP_USER", "").strip()
    pwd = os.environ.get("SMTP_PASS", "").strip()
    to_raw = os.environ.get("NOTIFY_EMAIL", "").strip() or user

    if not (host and user and pwd and to_raw):
        print("[cloud_monitor] 未检测到完整 SMTP 环境变量 (SMTP_HOST/SMTP_USER/SMTP_PASS)，跳过发信仅保存状态。")
        return False

    recipients = [addr.strip() for addr in to_raw.replace(";", ",").split(",") if addr.strip()]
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
            server.sendmail(user, recipients, msg.as_string())
    else:
        with smtplib.SMTP(host, port, timeout=20) as server:
            server.ehlo()
            server.starttls(context=ctx)
            server.ehlo()
            server.login(user, pwd)
            server.sendmail(user, recipients, msg.as_string())

    print(f"[cloud_monitor] 邮件发送成功 -> {', '.join(recipients)} | 标题: {subject}")
    return True


def run_cloud_monitor_cycle(
    min_odds: float = 1.70,
    slate_html_path: Optional[str] = None,
    single_html_dir: Optional[str] = None,
    force_notify: bool = False,
    test_email_only: bool = False,
) -> dict:
    """执行一次完整的云端盯盘扫描、状态差分与条件邮件推送。"""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    now_cst = datetime.now(CST)
    now_cst_str = now_cst.strftime("%Y-%m-%d %H:%M:%S CST")

    if test_email_only:
        ok = send_monitor_email(
            subject=f"【竞彩篮球 V3.3 盯盘联通测试】邮箱推送配置成功 ({now_cst_str[:16]})",
            text_body="恭喜！你的 GitHub Actions / 本地竞彩篮球 V3.3 盘口异动盯盘邮件通道已成功打通。",
            html_body=(
                "<h3>✅ 竞彩篮球 V3.3 云端盯盘邮件通道测试成功！</h3>"
                f"<p>测试时间：{html.escape(now_cst_str)}</p>"
                "<p>后续每当竞彩开新盘、调盘/砍水、美盘急拉突破错价线、NBA主力伤停突变，以及每日 <b>21:15 停售前黄金窗口</b>，系统将自动发信提醒你。</p>"
            ),
        )
        return {"test_email_sent": ok}

    prev_state: Optional[dict] = None
    if STATE_JSON.exists():
        try:
            prev_state = json.loads(STATE_JSON.read_text(encoding="utf-8"))
        except Exception:
            prev_state = None

    # 每日首次云端运行时自动增量更新昨日最新完赛 NBA Box Score（耗时约 5 秒）
    today_et = (datetime.now(timezone.utc) - timedelta(hours=5)).strftime("%Y-%m-%d")
    if not prev_state or prev_state.get("last_data_refresh_et") != today_et:
        try:
            print(f"[cloud_monitor] 每日首次同步最新 NBA 完赛主库 (ET={today_et})...")
            run_fetch(seasons=[2024, 2025, 2026, 2027], max_workers=16)
            run_audit()
            sync_season_player_boxscores(MASTER_CSV, max_workers=16)
        except Exception as exc:
            print(f"[cloud_monitor] 增量同步 NBA 完赛数据跳过 ({exc})")

    if not slate_html_path:
        slate_html_path, single_html_dir = _download_cpbao_snapshots(RAW_DIR)

    leagues_cfg, aliases_cfg = _load_configs()
    suite, calibrator, final_states, final_lg_state = _fit_production_models()
    all_rows = fetch_cpbao_jclq_live(aliases_cfg, include_ended=True, slate_html_path=slate_html_path)
    jclq_rows = [r for r in all_rows if not r["ended"]]

    single_whitelist = None
    if single_html_dir:
        sdir = Path(single_html_dir)
        smap = {m: str(sdir / f"cpbao_single_{m}.html") for m in ("SF", "RFSF", "DXF") if (sdir / f"cpbao_single_{m}.html").exists()}
        if smap:
            single_whitelist = parse_cpbao_single_whitelist(smap)
            for r in all_rows:
                r["single_allowed_markets"] = sorted(single_whitelist.get(r["mk"], {"SFC"}))

    archive_jclq_rows_to_history(all_rows, snapshot_tag="cloud_monitor")

    espn_live = fetch_espn_live_nba(aliases_cfg, days_ahead=2)
    multibook_live = fetch_multibook_nba_consensus(espn_fallback=espn_live, days_ahead=2)
    box_cache_p = sync_season_player_boxscores(MASTER_CSV, max_workers=16)
    player_profiles = build_player_profiles(MASTER_CSV, box_cache_path=box_cache_p)
    live_injuries = fetch_live_nba_injuries()
    _ = _build_nba_team_fundamentals(MASTER_CSV)

    contexts: List[MatchMarketContext] = []
    matches_state: Dict[str, dict] = {}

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
        if single_whitelist is not None:
            ctx.single_allowed_markets = set(single_whitelist.get(r["mk"], {"SFC"}))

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
            )
            pred_b = suite.predict(feat_row).iloc[0]
            a_inj = audit_team_injuries(a_abbr, player_profiles.get(a_abbr, {}), live_injuries.get(a_abbr, []))
            h_inj = audit_team_injuries(h_abbr, player_profiles.get(h_abbr, {}), live_injuries.get(h_abbr, []))
            adj_blind_m = float(pred_b["mu_margin_b"]) + (h_inj.delta_team_margin_pts - a_inj.delta_team_margin_pts)
            adj_blind_t = float(pred_b["mu_total_b"]) + (h_inj.delta_total_pts + a_inj.delta_total_pts)
            adj_sig_m_b = float(np.sqrt(float(pred_b["sigma_margin_b"]) ** 2 + h_inj.gtd_sigma_add_pts ** 2 + a_inj.gtd_sigma_add_pts ** 2))

            ctx.mu_margin_blind = round(adj_blind_m, 2)
            ctx.mu_total_blind = round(adj_blind_t, 2)
            ctx.creator_wipeout_flag = bool(h_inj.creator_wipeout or a_inj.creator_wipeout)
            ctx.home_gtd_exposure_pts = h_inj.gtd_exposure_pts
            ctx.away_gtd_exposure_pts = a_inj.gtd_exposure_pts

            inj_parts = []
            if a_inj.fresh_outs or a_inj.gtd_core_players:
                inj_parts.append(f"客Δ{a_inj.delta_team_margin_pts:+.1f}({','.join((a_inj.fresh_outs + a_inj.gtd_core_players)[:2])})")
            elif a_inj.old_injuries_priced_in:
                inj_parts.append(f"客老伤已消化({len(a_inj.old_injuries_priced_in)}人)")
            if h_inj.fresh_outs or h_inj.gtd_core_players:
                inj_parts.append(f"主Δ{h_inj.delta_team_margin_pts:+.1f}({','.join((h_inj.fresh_outs + h_inj.gtd_core_players)[:2])})")
            elif h_inj.old_injuries_priced_in:
                inj_parts.append(f"主老伤已消化({len(h_inj.old_injuries_priced_in)}人)")
            ctx.injury_summary = " / ".join(inj_parts) if inj_parts else "无核心新伤"

            ctx.lg_team_ppg = round(float(feat_row["lg_team_ppg_pit"].iloc[0]), 2)
            ctx.h_l5_opp_ppg = round(float(feat_row["h_l5_opp_ppg"].iloc[0]), 1)
            ctx.a_l5_opp_ppg = round(float(feat_row["a_l5_opp_ppg"].iloc[0]), 1)
            ctx.h_season_opp_ppg = round(float(feat_row["h_season_opp_ppg"].iloc[0]), 1)
            ctx.a_season_opp_ppg = round(float(feat_row["a_season_opp_ppg"].iloc[0]), 1)
            ctx.h_l5_total_med = round(float(feat_row["h_l5_total_med"].iloc[0]), 1)
            ctx.a_l5_total_med = round(float(feat_row["a_l5_total_med"].iloc[0]), 1)
            ctx.h_ftr_pct = round(float(feat_row["h_ftr_pct"].iloc[0]), 1)
            ctx.a_ftr_pct = round(float(feat_row["a_ftr_pct"].iloc[0]), 1)

            if mb_info and (mb_info["fair_sp_now"] is not None or mb_info["fair_tot_now"] is not None):
                ctx.ext_source = mb_info["provider"]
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

                st_info = record_and_compute_intraday_steam(
                    code=r["mk"] or ctx.code,
                    jclq_spread=ctx.spread_home,
                    jclq_total=ctx.total_line,
                    ext_fair_spread=ctx.ext_fair_spread_home,
                    ext_fair_total=ctx.ext_fair_total,
                )
                ctx.late_spread_steam = st_info["late_sp_steam"]
                ctx.late_total_steam = st_info["late_tot_steam"]

            cal_out = calibrator.predict(
                np.array([adj_blind_m]),
                np.array([adj_sig_m_b]),
                np.array([ctx.ext_fair_spread_home if ctx.ext_fair_spread_home is not None else np.nan]),
                np.array([adj_blind_t]),
                np.array([float(pred_b["sigma_total_b"])]),
                np.array([ctx.ext_fair_total if ctx.ext_fair_total is not None else np.nan]),
            )
            ctx.mu_margin_cal = round(float(cal_out["mu_margin_c"][0]), 2)
            ctx.sigma_margin = round(float(cal_out["sigma_margin_c"][0]), 2)
            ctx.df_margin = round(float(cal_out["df_margin_c"][0]), 2)
            ctx.mu_total_cal = round(float(cal_out["mu_total_c"][0]), 2)
            ctx.sigma_total = round(float(cal_out["sigma_total_c"][0]), 2)
            ctx.df_total = round(float(cal_out["df_total_c"][0]), 2)
            ctx.data_verified = True

        contexts.append(ctx)

        best_unslashed = 0.0
        if ctx.spread_home is not None and ctx.ext_fair_spread_home is not None:
            eh = ctx.spread_home - ctx.ext_fair_spread_home
            if eh > 0 and (ctx.rfsf_home_sp or 0.0) >= 1.70:
                best_unslashed = round(eh, 2)
            elif (-eh) > 0 and (ctx.rfsf_away_sp or 0.0) >= 1.70:
                best_unslashed = round(-eh, 2)

        mk_key = str(r.get("mk") or ctx.code)
        matches_state[mk_key] = {
            "mk": mk_key,
            "code": ctx.code,
            "league": ctx.league,
            "matchup": f"{ctx.away_team}@{ctx.home_team}",
            "cutoff_cst": ctx.cutoff_cst,
            "jclq_spread": ctx.spread_home,
            "rfsf_away_sp": ctx.rfsf_away_sp,
            "rfsf_home_sp": ctx.rfsf_home_sp,
            "jclq_total": ctx.total_line,
            "dxf_over_sp": ctx.dxf_over_sp,
            "dxf_under_sp": ctx.dxf_under_sp,
            "ext_fair_spread": ctx.ext_fair_spread_home,
            "ext_fair_total": ctx.ext_fair_total,
            "ext_n_books": ctx.ext_n_books,
            "blind_margin": ctx.mu_margin_blind,
            "blind_total": ctx.mu_total_blind,
            "best_unslashed_rfsf_edge": best_unslashed,
            "injury_summary": ctx.injury_summary,
        }

    n_nba_on_sale = sum(1 for c in contexts if c.league == "NBA")
    use_nba_only = n_nba_on_sale >= 4

    opt_strict = optimize_tickets_over_min_odds(contexts, min_odds=min_odds, nba_only=use_nba_only, must_bet=False)
    opt_must = optimize_tickets_over_min_odds(contexts, min_odds=min_odds, nba_only=use_nba_only, must_bet=True)

    curr_state = {
        "scan_time_cst": now_cst_str,
        "last_data_refresh_et": today_et,
        "n_on_sale": len(contexts),
        "strict": _serialize_ticket(opt_strict["primary_recommendation"], str(opt_strict["verdict"]), str(opt_strict["pass_reason"])),
        "must_bet": _serialize_ticket(opt_must["primary_recommendation"], str(opt_must["verdict"]), str(opt_must["pass_reason"])),
        "matches": matches_state,
    }

    changes, tag = diff_monitor_states(prev_state, curr_state)
    if force_notify and not changes and len(contexts) > 0:
        changes = ["🔔 手动触发完整盯盘快照推送"]
        tag = "手动巡检"

    email_sent = False
    if changes:
        print(f"[cloud_monitor] 检测到 {len(changes)} 项异动 ({tag}):")
        for c in changes:
            print("  -", c)
        subj, txt_b, html_b = _build_email_html(curr_state, changes, tag)
        email_sent = send_monitor_email(subj, txt_b, html_b)
    else:
        print(f"[cloud_monitor] 本轮扫描无显著异动（在售 {len(contexts)} 场），无需发信。")

    STATE_JSON.write_text(json.dumps(curr_state, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"n_on_sale": len(contexts), "changes": changes, "email_sent": email_sent, "state_path": str(STATE_JSON)}


def main() -> None:
    parser = argparse.ArgumentParser(description="竞彩篮球 V3.3 云端异动盯盘与邮件推送")
    parser.add_argument("--min-odds", type=float, default=1.70)
    parser.add_argument("--slate-html", type=str, default=None)
    parser.add_argument("--single-dir", type=str, default=None)
    parser.add_argument("--force-notify", action="store_true", help="即使无变化也强制发送当前快照邮件")
    parser.add_argument("--test-email", action="store_true", help="发送一封联通性测试邮件立即退出")
    args = parser.parse_args()
    run_cloud_monitor_cycle(
        min_odds=args.min_odds,
        slate_html_path=args.slate_html,
        single_html_dir=args.single_dir,
        force_notify=args.force_notify,
        test_email_only=args.test_email,
    )


if __name__ == "__main__":
    main()
