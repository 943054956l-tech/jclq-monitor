param(
  [int]$DaysBack = 45
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
$HtmlCacheDir = Join-Path $RootDir "data\jclq_archive\raw_html"
New-Item -ItemType Directory -Force -Path $HtmlCacheDir | Out-Null

$wc = New-Object System.Net.WebClient
$wc.Headers.Add("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36")

$today = Get-Date
$downloaded = 0
for ($d = $DaysBack; $d -ge 0; $d--) {
  $dtStr = $today.AddDays(-$d).ToString("yyyyMMdd")
  $outFile = Join-Path $HtmlCacheDir "ht_$dtStr.html"
  if (($d -gt 1) -and (Test-Path $outFile) -and ((Get-Item $outFile).Length -gt 5000)) {
    continue
  }
  try {
    $url = "https://www.cpbao.com/jclq/scheme!editNew.action?playType=HT&passMode=PASS&matchDate=$dtStr"
    $bytes = $wc.DownloadData($url)
    [System.IO.File]::WriteAllBytes($outFile, $bytes)
    $downloaded++
  } catch {
    Write-Warning "Failed $dtStr : $($_.Exception.Message)"
  }
}
Write-Host "[backfill_jclq_history] Downloaded/refreshed $downloaded daily JCLQ HTML snapshots."

Set-Location $RootDir
$py = @'
from pathlib import Path
from jclq_model.live_predict import _load_configs, fetch_cpbao_jclq_live
from jclq_model.market_monitor import archive_jclq_rows_to_history, JCLQ_HIST_CSV
import pandas as pd

_, aliases = _load_configs()
html_dir = Path("data/jclq_archive/raw_html")
all_rows = []
for hp in sorted(html_dir.glob("ht_*.html")):
    rows = fetch_cpbao_jclq_live(aliases, include_ended=True, slate_html_path=str(hp))
    all_rows.extend(rows)

out_csv = archive_jclq_rows_to_history(all_rows, snapshot_tag="cpbao_hist_close")
df = pd.read_csv(out_csv, dtype={"mk": str})
nba_n = int((df["league"] == "NBA").sum())
print(f"[backfill_jclq_history] Archived total real JCLQ matches: {len(df)} (NBA: {nba_n}, Non-NBA: {len(df) - nba_n}) -> {out_csv}")
'@
$py | .\.venv\Scripts\python.exe -
