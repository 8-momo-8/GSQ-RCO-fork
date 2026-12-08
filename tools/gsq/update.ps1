# Rebase the GSQ-RCO patch onto the newest gufo, rebuild, and verify.
#
#   powershell -File tools/gsq/update.ps1              # update + build + smoke
#   powershell -File tools/gsq/update.ps1 -Check       # drift report only
#   powershell -File tools/gsq/update.ps1 -SkipBuild   # update only
#
# The patch lives in one commit on branch gsq-rco-iq3. Everything GSQ-RCO owns
# is in new files (gsq_*.hip.cpp / gsq_iq_dense.h); the rest is small hooks in
# upstream files, listed by `git diff` against the merge base. This script
# checks whether upstream touched any of those hook files before rebasing, so a
# semantic conflict is reported instead of silently building.
param(
  [switch]$Check,
  [switch]$SkipBuild,
  [switch]$SkipSmoke,
  [string]$BuildDir = 'build\windows-release',
  [string]$Model = 'C:\Users\moiem\Documents\Strata\Models\qwen4-35b-a3b\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf',
  [string]$Draft = 'C:\models\qwen4-sc117\DFlash2\Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf'
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path "$PSScriptRoot\..\..").Path
Set-Location $repo

# Measured on the reference machine (Strix Halo, gfx1151). A rebuild that
# drops below these has regressed, whatever the update claimed to improve.
$baseline = @{ pp2048 = 3000.0; tg128 = 60.0 }

$GitExe = (Get-Command git.exe -ErrorAction Stop).Source
function Git { param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Args) & $GitExe @Args }
function Fail($msg) { Write-Host "FAIL: $msg" -ForegroundColor Red; exit 1 }

$branch = Git rev-parse --abbrev-ref HEAD
if ($branch -ne 'gsq-rco-iq3') { Fail "on branch '$branch', expected gsq-rco-iq3" }
if (Git status --porcelain) { Fail 'working tree is dirty; commit or stash first' }

Git fetch origin --quiet
$base = (Git merge-base HEAD origin/main).Trim()
$tip = (Git rev-parse origin/main).Trim()
$behind = [int](Git rev-list --count "HEAD..$tip")
Write-Host "base    $($base.Substring(0,8))  $(Git log -1 --format='%s' $base)"
Write-Host "upstream $($tip.Substring(0,8))  $(Git log -1 --format='%s' $tip)"
Write-Host "commits behind upstream: $behind"
if ($behind -eq 0 -and -not $Check) { Write-Host 'already up to date'; }

# Drift report: which of the upstream files we hook into also changed upstream.
$ours = Git diff --name-only $base HEAD
$drift = @()
foreach ($file in $ours) {
  if (-not $file) { continue }
  $changed = (Git diff --name-only $base $tip -- $file) -join ''
  if ($changed) { $drift += $file }
}
$newFiles = $ours | Where-Object { $_ -match 'gsq_|^tools/gsq/' }
$hooks = $ours | Where-Object { $_ -notmatch 'gsq_|^tools/gsq/' }
Write-Host ''
Write-Host "GSQ-RCO files (own, never conflict): $($newFiles.Count)"
$newFiles | ForEach-Object { Write-Host "  + $_" }
Write-Host "upstream hooks (small edits): $($hooks.Count)"
$hooks | ForEach-Object { Write-Host "  ~ $_" }
Write-Host ''
if ($drift.Count -gt 0) {
  Write-Host 'UPSTREAM ALSO CHANGED THESE HOOK FILES - review the rebase:' -ForegroundColor Yellow
  $drift | ForEach-Object { Write-Host "  ! $_" -ForegroundColor Yellow }
} else {
  Write-Host 'No upstream change touches a hook file: the rebase is mechanical.' -ForegroundColor Green
}
if ($Check) { exit 0 }
if ($behind -eq 0) { exit 0 }

Write-Host ''
Write-Host 'rebasing onto origin/main ...'
Git rebase origin/main
if ($LASTEXITCODE -ne 0) { Fail 'rebase stopped; resolve, then rerun with -SkipBuild' }

if (-not $SkipBuild) {
  Write-Host ''
  $cores = [Environment]::ProcessorCount
  Write-Host "building with -j $cores ..."
  & ninja -C $BuildDir -j $cores gufo
  if ($LASTEXITCODE -ne 0) { Fail 'build failed' }
}

if (-not $SkipSmoke) {
  Write-Host ''
  Write-Host 'smoke test (stop any running gufo first) ...'
  $exe = Join-Path $repo "$BuildDir\gufo.exe"
  $out = & $exe bench -m $Model -p '2048' -n '128' -d 0 -r 1 --speculative dflash2 --dflash-model $Draft 2>&1
  $pp = ($out | Select-String -Pattern '\|\s+pp2048\s+\|\s+([\d.]+)').Matches
  $tg = ($out | Select-String -Pattern '\|\s+tg128\s+\|\s+([\d.]+)').Matches
  $ppv = if ($pp.Count) { [double]$pp[0].Groups[1].Value } else { 0 }
  $tgv = if ($tg.Count) { [double]$tg[0].Groups[1].Value } else { 0 }
  Write-Host "pp2048 $ppv t/s (baseline $($baseline.pp2048))"
  Write-Host "tg128  $tgv t/s (baseline $($baseline.tg128), spec on)"
  if ($ppv -lt $baseline.pp2048) { Fail 'prefill regressed' }
  if ($tgv -lt $baseline.tg128) { Fail 'decode regressed' }
  Write-Host 'smoke test passed' -ForegroundColor Green
}
