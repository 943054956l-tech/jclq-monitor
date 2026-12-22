"""北京时间巡检时刻。外部调度只负责启动，迟到不回填虚假的扫描。"""
from datetime import datetime, timedelta
from pathlib import Path
import json
import os


def window(now: datetime):
    digest = now.replace(hour=21 + (now.weekday() >= 5), minute=10, second=0, microsecond=0)
    return digest - timedelta(minutes=24), digest, digest + timedelta(minutes=26)


def final_due(now: datetime, previous: dict | None) -> bool:
    _, digest, close = window(now)
    return digest <= now < close and (previous or {}).get("last_final_digest_date") != now.date().isoformat()


def next_scan(now: datetime, regular: int = 600, sprint: int = 180) -> datetime:
    start, digest, close = window(now)
    anchor = now.replace(hour=0, minute=0, second=0, microsecond=0)
    step = max(15, regular)
    if start <= now < close:
        anchor, step = start, max(15, sprint)
    periods = (now - anchor) // timedelta(seconds=step)
    tick = anchor + timedelta(seconds=(periods + 1) * step)
    return min(t for t in (start, digest, close, tick) if t > now)


def scheduled_minutes(now: datetime) -> int:
    """定时巡检只在销售时段连续采样，夜间按 cron 单次发布快照。"""
    _, _, close = window(now)
    opening = now.replace(hour=10, minute=45, second=0, microsecond=0)
    if not opening <= now < close:
        return 0
    remaining = int((close - now).total_seconds() / 60) + 1
    return min(265, remaining)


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


def movement_report(points, spread, total):
    report = {}
    for target, (minutes, row) in points.items():
        entry = {"elapsed_min": round(minutes, 1)}
        for key, current in (("ext_sp", spread), ("ext_tot", total)):
            old = row.get(key)
            if current is not None and old is not None:
                delta = current - float(old)
                entry[key] = round(delta, 2)
                entry[key + "_per_hour"] = round(delta * 60 / minutes, 2)
        report[str(target)] = entry
    return report


def record_scan(path: Path, now: datetime, summary: dict):
    date = now.date().isoformat()
    today = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if today.get("date_cst") != date:
        today = {"date_cst": date, "scans": []}
    row = {
        "time_cst": now.strftime("%H:%M:%S"),
        "on_sale": summary.get("n_on_sale"),
        "coverage": summary.get("coverage"),
        "status": "failed" if summary.get("error") else "ok",
        "mail": "accepted" if summary.get("email_sent") else
                "failed" if summary.get("mail_failed") else "silent",
        "run": os.getenv("GITHUB_RUN_ID", "local"),
    }
    today["scans"].append(row)
    today["last"] = row
    save_json(path, today)
    return row
