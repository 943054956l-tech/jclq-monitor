"""仅提交监控程序生成的公开数据。push 失败时保留本地提交，重试无需新 diff。"""
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parents[2]
FILES = (
    "data/monitor_state/last_monitor_state.json",
    "data/monitor_state/scan_health.json",
    "data/monitor_state/alert_results.json",
    "data/monitor_state/non_nba_shuju_cache.json",
    "data/jclq_archive/jclq_historical_lines.csv",
    "data/jclq_archive/intraday_snapshots.jsonl",
    "data/audit/audit_summary.json",
    "data/audit/data_audit_report.md",
    "data/clean/nba_master.csv",
    "data/raw/espn_games_cache.jsonl",
    "data/raw/espn_player_boxscores_2027.jsonl",
    "data/raw/manifest.json",
)


def publish(note: str, root: Path = ROOT, attempts: int = 3) -> bool:
    def git(*args, check=True):
        return subprocess.run(["git", *args], cwd=root, capture_output=True, timeout=45, check=check)

    try:
        files = [p for p in FILES if (root / p).is_file()]
        if files:
            git("add", "--", *files)
        staged = git("diff", "--cached", "--name-only", "-z").stdout.decode().split("\0")
        if any(p and p not in files for p in staged):
            print("::error::暂存区含非监控文件，已停止发布")
            return False
        if any(staged):
            git("-c", "user.name=jclq-monitor-bot", "-c", "user.email=actions@users.noreply.github.com",
                "commit", "-m", f"chore(monitor): checkpoint ({note})")
        for attempt in range(attempts):
            if attempt:
                time.sleep(3)
            if git("fetch", "origin", "main", check=False).returncode:
                continue
            if not git("rev-list", "FETCH_HEAD..HEAD").stdout.strip():
                return True
            if git("merge-base", "--is-ancestor", "FETCH_HEAD", "HEAD", check=False).returncode:
                # 可以接纳并行代码更新。并发写入相同状态时，拒绝用旧快照覆盖新记录。
                base = git("merge-base", "HEAD", "FETCH_HEAD").stdout.decode().strip()
                if git("diff", "--quiet", base, "FETCH_HEAD", "--", *FILES, check=False).returncode:
                    print("::error::远端已有另一份监控数据，停止覆盖")
                    return False
                if git("-c", "user.name=jclq-monitor-bot", "-c",
                       "user.email=actions@users.noreply.github.com", "rebase", "FETCH_HEAD", check=False).returncode:
                    git("rebase", "--abort", check=False)
                    return False
            if not git("push", "origin", "HEAD:main", check=False).returncode:
                print(f"[monitor] 已发布 {note}")
                return True
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"[monitor] Git 操作失败 {type(exc).__name__}")
    return False


if __name__ == "__main__":
    if not publish("handoff"):
        raise SystemExit("未能发布监控记录，请核查本班交接")
