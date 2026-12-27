"""北京时间巡检时刻。外部调度只负责启动，迟到不回填虚假的扫描。"""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import json
import os

# 用户当日打完实票后提前收工日期（仅对该自然日提前休盘，次日 11:00 自动恢复正常盯盘与晚间定时发信）
MANUAL_CLOSED_DATE_CST = "2026-12-27"


def hours(now: datetime) -> tuple[datetime, datetime]:
    opening = now.replace(hour=11, minute=0, second=0, microsecond=0)
    return opening, opening.replace(hour=23 if now.weekday() >= 5 else 22)


def in_hours(now: datetime) -> bool:
    opening, stop = hours(now)
    return opening <= now < stop


def window(now: datetime):
    digest = now.replace(hour=21 + (now.weekday() >= 5), minute=10, second=0, microsecond=0)
    return digest - timedelta(minutes=24), digest, digest + timedelta(minutes=26)


def final_due(now: datetime, previous: dict | None) -> bool:
    _, digest, close = window(now)
    # 周末主档 22:36 停售（部分德篮/西篮 21:35 停售），黄金出票定时邮件提前至 21:20 准点推送；工作日维持 21:10（21:36 停售前 26 分钟）。
    ticket_open = now.replace(hour=21, minute=20, second=0, microsecond=0) if now.weekday() >= 5 else digest
    return ticket_open <= now < close and (previous or {}).get("last_final_digest_date") != now.date().isoformat()


def next_scan(now: datetime, regular: int = 600, sprint: int = 180) -> datetime:
    opening, stop = hours(now)
    if now < opening:
        return opening
    if now >= stop:
        return opening + timedelta(days=1)
    start, digest, close = window(now)
    anchor = now.replace(hour=0, minute=0, second=0, microsecond=0)
    step = max(15, regular)
    if start <= now < close:
        anchor, step = start, max(15, sprint)
    periods = (now - anchor) // timedelta(seconds=step)
    tick = anchor + timedelta(seconds=(periods + 1) * step)
    due = min(t for t in (start, digest, close, tick) if t > now)
    return due if due < stop else opening + timedelta(days=1)


def shift_end(now: datetime) -> datetime:
    """白天在 12:20、16:20、20:20 交棒，晚班不得越过休息时间。"""
    boundary = now.replace(hour=now.hour // 4 * 4, minute=20, second=0, microsecond=0)
    return min(boundary if now < boundary else boundary + timedelta(hours=4), hours(now)[1])


def previous_scan(health: dict, now: datetime) -> datetime | None:
    try:
        stamp = health["date_cst"] + "T" + health["last"]["time_cst"]
        last = datetime.fromisoformat(stamp).replace(tzinfo=now.tzinfo)
        if last <= now:
            return last
    except (KeyError, TypeError, ValueError):
        pass
    return None


def resume_at(path: Path, now: datetime) -> datetime:
    """上班已成功完成本时段就等下一刻，超时或失败则立即实抓。"""
    if path.name == "scan_health.json" and now.date().isoformat() == MANUAL_CLOSED_DATE_CST:
        return hours(now)[0] + timedelta(days=1)
    if not in_hours(now):
        return next_scan(now)
    if not path.is_file():
        return now
    health = json.loads(path.read_text(encoding="utf-8"))
    last = previous_scan(health, now)
    if not last or health["last"].get("status") not in ("ok", "degraded") or health["last"].get("mail") == "failed":
        return now
    return max(now, next_scan(last))


def break_minutes(path: Path, now: datetime) -> int:
    """使用仓库的等待计时器跨过夜间，预留至少 4 分钟供班次准备。"""
    remaining = (resume_at(path, now) - now).total_seconds() / 60
    return next((m for m in (780, 720, 180, 30) if remaining >= m + 4), 0)


def next_wake(start: datetime, finished: datetime, regular: int, sprint: int, failed: bool) -> datetime:
    # 一次采集或发布跨过下一刻时，马上实抓一次。失败时仅在留有充足时间的情况下提前重试。
    due = next_scan(start, regular, sprint)
    if failed and due.date() == start.date() and (due - finished).total_seconds() > 90:
        return finished + timedelta(seconds=60)
    return max(finished, due)


def cadence(health: dict, now: datetime) -> dict:
    last = previous_scan(health, now)
    if last is None:
        return {}
    due = next_scan(last)
    elapsed = max(0, int((now - last).total_seconds()))
    if due > now:
        return {"gap_seconds": elapsed}
    # 只记未实际覆盖的整段。当前轮归入最近已到的时刻，另记启动延迟。
    missed = []
    while len(missed) < 200:
        following = next_scan(due)
        if following > now:
            break
        missed.append(due.isoformat(timespec="minutes"))
        due = following
    result = {"gap_seconds": elapsed, "delay_seconds": int((now - due).total_seconds())}
    if missed:
        result["missed"] = missed
        result["truncated"] = len(missed) == 200
    return result


def save_json(path: Path, data: dict):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def recent_moves(path: Path, now: datetime) -> dict:
    """每个窗口选最近的实际采样，允许 6 分钟误差。缺一端则该指标留空。"""
    points = {}
    if not path.is_file():
        return points
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
                age = (now.timestamp() - float(row["ts"])) / 60
                for target in (15, 60, 180):
                    if abs(age - target) <= 6:
                        by_time = points.setdefault(row["code"], {})
                        if target not in by_time or abs(age - target) < abs(by_time[target][0] - target):
                            by_time[target] = age, row
            except (ValueError, KeyError, TypeError):
                continue
    return points


def movement_report(points, spread, total, *, ext_sp_source=None, ext_tot_source=None, ext_wp_source=None):
    """让分和总分分别校验来源。独赢仅记录来源，不用于这两项的速度计算。"""
    report = {}
    for target, (minutes, row) in points.items():
        entry = {"elapsed_min": round(minutes, 1)}
        for key, current, source in (("ext_sp", spread, ext_sp_source), ("ext_tot", total, ext_tot_source)):
            old = row.get(key)
            if current is not None and old is not None and row.get(key + "_source") == source:
                delta = current - float(old)
                entry[key] = round(delta, 2)
                entry[key + "_per_hour"] = round(delta * 60 / minutes, 2)
        report[str(target)] = entry
    return report


def record_scan(path: Path, now: datetime, summary: dict):
    date = now.date().isoformat()
    today = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    previous = today.get("last", {})
    timing = cadence(today, now)
    if today.get("date_cst") != date:
        today = {"date_cst": date, "scans": []}
    # 传输成功与数据齐全分开。部分缺失仍占一个真实时段，避免交班重跑。
    sources = summary.get("source_health") or {}
    coverage = summary.get("coverage") or {}
    n = summary.get("n_on_sale") or 0
    gaps = []
    if (n and coverage.get("official", 0) < n) or sources.get("official") in ("unavailable", "unmatched", "partial"):
        gaps.append("official")
    if n and coverage.get("external_spread", 0) < n:
        gaps.append("external_spread")
    for field in ("non_nba_total", "non_nba_moneyline", "non_nba_form"):
        if coverage.get(field, 0) < coverage.get("non_nba", 0):
            gaps.append(field)
    if (sources.get("dxvs") or {}).get("issues"):
        gaps.append("dxvs")
    if sources.get("injury_unknown"):
        gaps.append("injuries")
    if sources.get("conflicts"):
        gaps.append("quote_conflicts")
    for key in ("cpbao", "wubai"):
        if sources.get(key) in ("unavailable", "unrecognized", "partial", "failed"):
            gaps.append(key)
    status = "failed" if summary.get("error") else "degraded" if gaps else "ok"
    row = {
        "time_cst": now.strftime("%H:%M:%S"),
        "on_sale": summary.get("n_on_sale"),
        "coverage": summary.get("coverage"),
        "status": status,
        "source_health": sources,
        "gaps": gaps,
        "mail": "accepted" if summary.get("email_sent") else
                "failed" if summary.get("mail_failed") else "silent",
        "run": os.getenv("GITHUB_RUN_ID", "local"),
        "event": os.getenv("GITHUB_EVENT_NAME", "local"),
        "attempt": os.getenv("GITHUB_RUN_ATTEMPT", "1"),
        "batch": os.getenv("JCLQ_BATCH", "0"),
        **timing,
    }
    identity = ("run", "attempt", "batch")
    if previous and any(previous.get(k) != row[k] for k in identity):
        row["handoff_from"] = {k: previous.get(k) for k in (*identity, "time_cst")}
    if timing.get("missed"):
        print(f"::warning::发现 {len(timing['missed'])} 个未覆盖时刻，详见 scan_health.json")
    if gaps and gaps != previous.get("gaps"):
        print("::warning title=JCLQ coverage::本轮有数据缺口 " + ", ".join(gaps))
    today["scans"].append(row)
    today["last"] = row
    save_json(path, today)
    return row


if __name__ == "__main__":
    # 只读仓库上次发布的时刻，等待阶段不连接任何行情、赛果或邮件服务。
    now = datetime.now(timezone(timedelta(hours=8)))
    path = Path("data/monitor_state/scan_health.json")
    print(f"minutes={break_minutes(path, now)}")
