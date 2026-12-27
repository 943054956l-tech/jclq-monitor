"""单次联网自检，处于临时工作副本，无仓库写权限，不提交或发送任何消息。"""
import json
import os
from datetime import datetime, timedelta
from unittest.mock import patch

from jclq_model import cloud_monitor as monitor


if __name__ == "__main__":
    if any(os.environ.get(k) for k in ("SMTP_HOST", "SMTP_PASS", "NOTIFY_EMAIL")):
        raise RuntimeError("自检环境不能包含邮件配置")
    start = datetime.now(monitor.CST)
    with patch.object(monitor, "send_monitor_email", return_value=False), \
            patch.object(monitor, "publish", side_effect=AssertionError("禁止发布")):
        result = monitor.run_cloud_monitor_cycle(buy_only=True)
    if result.get("closed"):
        if os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch":
            # 人工连通性验证不运行选票、保存状态或发送通知。
            board = monitor.fetch_board(start)
            detail = "unavailable" if board is None else f"rows={len(board)}"
            print(f"::notice title=JCLQ probe::official={detail}, send=disabled, persisted=false")
        print("::notice title=JCLQ scan::休息时段，跳过正式巡检")
        raise SystemExit(0)
    if result.get("error") or result.get("email_sent"):
        raise RuntimeError("自检未通过")
    report = json.loads((monitor.STATE_DIR / "scan_health.json").read_text(encoding="utf-8"))
    row = report["last"]
    seen = datetime.fromisoformat(report["date_cst"] + "T" + row["time_cst"]).replace(tzinfo=monitor.CST)
    assert seen >= start - timedelta(seconds=1) and row["status"] in ("ok", "degraded")
    assert row["run"] == os.environ["GITHUB_RUN_ID"] and row["on_sale"] == result["n_on_sale"]
    assert isinstance(row["on_sale"], int) and row["on_sale"] >= 0
    print(f"::notice title=JCLQ non-NBA::{row['coverage']}")
    print(f"::notice title=JCLQ scan::{seen:%Y-%m-%d %H:%M:%S} CST, on_sale={row['on_sale']}, "
          f"official={row['coverage']['official']}, external_spread={row['coverage']['external_spread']}, send=disabled")
