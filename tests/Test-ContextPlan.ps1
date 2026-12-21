$ErrorActionPreference = 'Stop'
$Repo = Split-Path $PSScriptRoot -Parent
$Script = Join-Path $Repo 'diagnostics/Optimize-BonsaiV3.ps1'
$Sweep = Join-Path $Repo 'diagnostics/Test-ContextSweep.ps1'
$Plan = @(& $Sweep -PlanOnly)
if ($Plan.Count -ne 4) { throw 'Expected four Vision context profiles' }
if (($Plan.Context -join ',') -ne '8192,16384,24576,32768') { throw 'Unexpected sweep context sequence' }
if (@($Plan | Where-Object { $_.Mode -ne 'Vision' -or $_.Draft -ne 1 -or $_.Chained -ne 0 }).Count) {
    throw 'Unexpected sweep parameters'
}
if (@($Plan.Tag | Sort-Object -Unique).Count -ne 4) { throw 'Context tags must be unique' }
$Both = @(& $Sweep -Mode Both -PlanOnly)
if ($Both.Count -ne 8 -or @($Both.Tag | Sort-Object -Unique).Count -ne 8) { throw 'Expected eight unique profiles' }
$Single = @(& $Script -Mode Text -MinDraft 1 -MaxDraft 1 -SkipChained -PlanOnly)
if ($Single.Count -ne 1 -or $Single[0].Tag -ne 'text-draft1-chain0' -or $Single[0].Context -ne 16384) {
    throw 'Legacy single-context profile changed'
}
$Rejected = $false
try { & $Script -Context 16384 -ContextSizes @(8192,16384) -PlanOnly | Out-Null }
catch { $Rejected = $true }
if (!$Rejected) { throw 'Ambiguous context arguments should be rejected' }
Write-Host 'OK: Context sweep plan, uniqueness and legacy profile'

$BenchmarkPlan = @(& (Join-Path $Repo 'scripts/Benchmark.ps1') -PlanOnly)
$Expected = @('Bonsai-2.5-27B','Bonsai-2.5-27B-MTP','Bonsai-2.5-27B-Vision','Bonsai-2.5-27B-MTP-Vision')
if (($BenchmarkPlan -join ',') -ne ($Expected -join ',')) {
    throw 'Standard benchmark must contain only the four Bonsai 2.5 profiles'
}
Write-Host 'OK: Standard benchmark excludes legacy Bonsai 2.0'
