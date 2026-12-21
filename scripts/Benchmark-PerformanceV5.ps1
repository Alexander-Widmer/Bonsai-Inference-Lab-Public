[CmdletBinding()]
param(
    [string]$InstallRoot = 'C:\LocalAI\Bonsai27B',
    [string]$Profiles,
    [ValidateRange(1,5)][int]$Runs = 2,
    [ValidateRange(256,2048)][int]$MaxTokens = 512,
    [int]$Seed = 42,
    [ValidateSet('Text','Vision')][string]$Mode = 'Text',
    [switch]$PlanOnly,
    [switch]$NoPublish
)
$ErrorActionPreference = 'Stop'
$Runner = Join-Path $PSScriptRoot 'Benchmark-PerformanceV5.py'
$Arguments = @('-u',$Runner,'--install-root',$InstallRoot,'--runs',"$Runs",'--tokens',"$MaxTokens",'--seed',"$Seed",'--mode',$Mode.ToLowerInvariant())
if ($Profiles) { $Arguments += @('--profiles',$Profiles) }
if ($NoPublish) { $Arguments += '--no-publish' }
if ($PlanOnly) {
    & python @Arguments --plan-only
    if ($LASTEXITCODE -ne 0) { throw 'Performance V5 plan failed.' }
    return
}
$Mutex = [Threading.Mutex]::new($false,'Local\BonsaiCodingBenchmark')
$Locked = $false
try {
    try { $Locked = $Mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $Locked = $true }
    if (!$Locked) { throw 'Coding or performance benchmark already running.' }
    if (Get-Process -Name llama-server,llama-cli,llama-completion,llama-bench,nsys,ncu -ErrorAction SilentlyContinue) {
        throw 'Stop existing inference and profiler processes before starting V5.'
    }
    if (Get-NetTCPConnection -LocalPort 8080,8081 -State Listen -ErrorAction SilentlyContinue) { throw 'Port 8080 or 8081 occupied.' }
    & python @Arguments
    if ($LASTEXITCODE -ne 0) { throw 'Performance V5 interrupted; inspect local session and private logs.' }
}
finally {
    if ($Locked) { $Mutex.ReleaseMutex() }
    $Mutex.Dispose()
}
