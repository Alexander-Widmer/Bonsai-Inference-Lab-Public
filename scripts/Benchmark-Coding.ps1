[CmdletBinding()]
param(
    [ValidateSet('Bonsai-2.5-27B-MTP-Vision','Bonsai-2.5-27B-Vision','Bonsai-2.5-27B-MTP','Bonsai-2.5-27B')]
    [string]$Model = 'Bonsai-2.5-27B-MTP-Vision',
    [ValidateRange(1,5)][int]$Runs = 1,
    [ValidateRange(0,3)][int]$Repairs = 2,
    [ValidateRange(256,8192)][int]$MaxTokens = 4096,
    [ValidateSet("Legacy","Native","Compiler","Agentic")][string]$Mode = "Legacy",
    [ValidateSet("Default","Off")][string]$Thinking = "Default",
    [switch]$DocsProbe,
    [string]$Tasks,
    [string]$Image = 'mcr.microsoft.com/dotnet/sdk:10.0',
    [switch]$References,
    [switch]$NoGpuSampler,
    [switch]$NoPublish,
    [switch]$PlanOnly
)
$ErrorActionPreference = 'Stop'
$Repo = Split-Path -Parent $PSScriptRoot
$Runner = Join-Path $PSScriptRoot 'Benchmark-Coding.py'
$Arguments = @('-u',$Runner,'--model',$Model,'--runs',"$Runs",'--repairs',"$Repairs",
    '--max-tokens',"$MaxTokens",'--image',$Image,'--mode',$Mode.ToLowerInvariant(),'--thinking',$Thinking.ToLowerInvariant())
if ($Tasks) { $Arguments += @('--tasks',$Tasks) }
if ($References) { $Arguments += '--references' }
if ($NoGpuSampler) { $Arguments += '--no-gpu-sampler' }
if ($DocsProbe) {
    & python @Arguments --docs-probe
    if ($LASTEXITCODE -ne 0) { throw "Microsoft Learn MCP probe failed." }
    return
}
if ($PlanOnly) {
    & python @Arguments --plan-only
    if ($LASTEXITCODE -ne 0) { throw 'Coding plan failed.' }
    return
}
# Exclusive per-workstation coding runner, held through publication.
$Mutex = [Threading.Mutex]::new($false,'Local\BonsaiCodingBenchmark')
$Locked = $false
try {
    try { $Locked = $Mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $Locked = $true }
    if (!$Locked) { throw 'Coding benchmark already running.' }
    if (!$References) {
        $Models = Invoke-RestMethod 'https://127.0.0.1:8080/v1/models' -TimeoutSec 10
        if ($Model -notin @($Models.data.id)) { throw "Router does not list $Model." }
    }
    $Output = Join-Path $Repo ('LocalData\Benchmarks\' + (Get-Date -Format 'yyyy-MM-dd_HH-mm-ss'))
    & python @Arguments --output $Output
    if ($LASTEXITCODE -ne 0) { throw "Coding benchmark failed or interrupted. Local results: $Output" }
    if (!$NoPublish -and !$References -and (Test-Path (Join-Path $Output 'Completed.json'))) {
        & (Join-Path $PSScriptRoot 'Sync-Experiment.ps1') -SessionPath $Output
    }
    Write-Host "Results: $Output"
    Write-Host "Private candidate sources and raw responses: LocalData\CodingPrivate"
}
finally {
    if ($Locked) { $Mutex.ReleaseMutex() }
    $Mutex.Dispose()
}
