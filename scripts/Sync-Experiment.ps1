[CmdletBinding()]
param([Parameter(Mandatory)][string]$SessionPath)

$ErrorActionPreference = 'Stop'
$Publisher = Join-Path $PSScriptRoot 'Publish-Experiment.ps1'
Write-Host "`n[SYNC] Publishing completed experiment..." -ForegroundColor Cyan
try {
    & $Publisher -SessionPath $SessionPath
    Write-Host '[SYNC] GitHub publication complete.' -ForegroundColor Green
}
catch {
    Write-Warning "[SYNC] Publication failed: $($_.Exception.Message)"
    Write-Warning "[SYNC] Benchmark results remain in $SessionPath"
    Write-Warning "[SYNC] Resolve the Git or publication error, then retry Publish-Experiment.ps1 for this exact directory."
}
