[CmdletBinding()]
param(
    [ValidateSet('Both','Plain','MTP')][string]$Model = 'Both',
    [ValidateRange(1,10)][int]$Runs = 3,
    [ValidateRange(256,8192)][int]$MaxTokens = 4096,
    [string]$Root = 'C:\LocalAI\Bonsai27B',
    [switch]$NoGpuSampler,
    [switch]$NoPublish,
    [switch]$PlanOnly
)
$ErrorActionPreference = 'Stop'
$Repo = Split-Path -Parent $PSScriptRoot
$Runner = Join-Path $PSScriptRoot 'Benchmark-Vision.py'
$Arguments = @('-u', $Runner, '--root', $Root, '--model', $Model, '--runs', "$Runs", '--max-tokens', "$MaxTokens")
if ($NoGpuSampler) { $Arguments += '--no-gpu-sampler' }
if ($PlanOnly) {
    & python @Arguments --plan-only
    if ($LASTEXITCODE -ne 0) { throw 'Vision benchmark plan failed.' }
    return
}
$Existing = @(Get-Process llama-server -ErrorAction SilentlyContinue)
if ($Existing.Count) {
    throw ('Stop inference before the vision benchmark. PIDs: ' + ($Existing.Id -join ', '))
}
if (Get-NetTCPConnection -LocalPort 8080,8081 -State Listen -ErrorAction SilentlyContinue) {
    throw 'Inference port 8080 or 8081 is occupied.'
}
if (Get-NetTCPConnection -LocalPort 8090 -State Listen -ErrorAction SilentlyContinue) {
    Write-Warning 'Monitoring is running. For controlled comparison keep its state consistent or stop it first.'
}
$Output = Join-Path $Repo ('LocalData\Benchmarks\' + (Get-Date -Format 'yyyy-MM-dd_HH-mm-ss'))
& python @Arguments --output $Output
if ($LASTEXITCODE -ne 0) { throw "Vision benchmark interrupted or failed. Partial data remains at $Output" }
if (!$NoPublish) {
    & (Join-Path $PSScriptRoot 'Sync-Experiment.ps1') -SessionPath $Output
}
