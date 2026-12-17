param(
  [double]$MinOdds = 1.70,
  [switch]$RefreshData,
  [switch]$IncludeNonNba,
  [switch]$MustBet,
  [string]$NonNbaStats = ""
)

$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$py   = Join-Path $root ".venv\Scripts\python.exe"
$rawDir = Join-Path $root "data\raw"
if (-not (Test-Path $rawDir)) { New-Item -ItemType Directory -Path $rawDir -Force | Out-Null }
$slateHtml = Join-Path $rawDir "cpbao_live_latest.html"

# 使用与原 fetch_jclq_slate.ps1 一致的 .NET WebClient 冻价抓取竞彩在售全玩法快照 + 官方单关白名单快照
$wc = New-Object System.Net.WebClient
$wc.Headers.Add('User-Agent', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36')
$bytes = $wc.DownloadData('https://www.cpbao.com/jclq/scheme!editNew.action?playType=HT')
[System.IO.File]::WriteAllBytes($slateHtml, $bytes)

foreach ($pt in @("SF", "RFSF", "DXF")) {
  try {
    $sBytes = $wc.DownloadData("https://www.cpbao.com/jclq/scheme!editNew.action?playType=$pt&passMode=SINGLE")
    [System.IO.File]::WriteAllBytes((Join-Path $rawDir "cpbao_single_$pt.html"), $sBytes)
  } catch {
    Write-Warning "Single page fetch skipped for $pt : $($_.Exception.Message)"
  }
}

$env:PYTHONPATH = Join-Path $root "src"
$argsList = @("-u", "-m", "jclq_model.live_predict", "--min-odds", "$MinOdds", "--slate-html", $slateHtml, "--single-dir", $rawDir)
if ($RefreshData) { $argsList += "--refresh-data" }
if ($IncludeNonNba) { $argsList += "--include-non-nba" }
if ($MustBet) { $argsList += "--must-bet" }
if ($NonNbaStats -ne "") { $argsList += @("--non-nba-stats", $NonNbaStats) }

& $py @argsList
exit $LASTEXITCODE
