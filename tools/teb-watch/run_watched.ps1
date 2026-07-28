# Attach TEB watchpoints to a running kronos analysis.
#
# Start your analyzer run for the failing video as usual, then run this in a
# second terminal BEFORE the run finishes its first minute:
#
#   pwsh tools/teb-watch/run_watched.ps1 -Video XkLOozLJLmQ
#
# It waits for the analysis store to be created (lifecycle marker), finds the
# analyzer's python process, attaches cdb, and puts a hardware
# write-watchpoint on every thread's TEB+0x1810 — the slot that, when
# poisoned, causes the 0xC0000374 crash at DuckDB close. Every write to any
# of those slots is logged with the writing instruction and full call stack.
# Overhead is negligible; the run proceeds normally, crash included.
#
# Afterwards inspect the log:  Select-String "WATCHPOINT HIT" <log> -Context 0,40

param(
    [Parameter(Mandatory = $true)] [string]$Video,
    [string]$Season = "S87",
    [string]$LogFile = ""
)

$ErrorActionPreference = "Stop"
$repo = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$lifecycle = Join-Path $repo "outputs\youtube\$Season\analysis\.$Video.analysis.duckdb.lifecycle.jsonl"
if (-not $LogFile) {
    $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
    $LogFile = Join-Path $repo "outputs\crash-dumps\tebwatch-$Video-$stamp.log"
}
$py = Join-Path $repo ".venv\Scripts\python.exe"

$baseline = 0
if (Test-Path $lifecycle) {
    $baseline = (Get-Content $lifecycle | Measure-Object -Line).Lines
}
Write-Host "[watch] waiting for store_created in $lifecycle (baseline $baseline lines)..."
while ($true) {
    if (Test-Path $lifecycle) {
        $lines = @(Get-Content $lifecycle)
        $new = $lines | Select-Object -Skip $baseline
        if ($new | Where-Object { $_ -match '"phase": "store_created"' }) { break }
    }
    Start-Sleep -Milliseconds 500
}
Write-Host "[watch] store created; locating analyzer python process..."

$targetPid = $null
foreach ($attempt in 1..40) {
    $candidates = Get-Process python -ErrorAction SilentlyContinue | Where-Object {
        try { $_.Modules | Where-Object { $_.ModuleName -like "_duckdb*" } } catch { $false }
    }
    if ($candidates) {
        $targetPid = ($candidates | Sort-Object StartTime -Descending | Select-Object -First 1).Id
        break
    }
    Start-Sleep -Milliseconds 500
}
if (-not $targetPid) { throw "could not find a python process with duckdb loaded" }
Write-Host "[watch] attaching to pid $targetPid, log: $LogFile"

& $py (Join-Path $PSScriptRoot "watch_driver.py") $targetPid $LogFile
Write-Host "[watch] done. Inspect hits with:"
Write-Host "  Select-String 'WATCHPOINT HIT' '$LogFile' -Context 0,40"
