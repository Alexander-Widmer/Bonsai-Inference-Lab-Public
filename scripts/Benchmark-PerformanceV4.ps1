[CmdletBinding()]
param(
    [string]$InstallRoot = 'C:\LocalAI\Bonsai27B',
    [string]$Profiles,
    [ValidateRange(1,5)][int]$Runs = 2,
    [ValidateRange(256,2048)][int]$MaxTokens = 512,
    [ValidateSet('Text','Vision')][string]$Mode = 'Text',
    [switch]$PlanOnly,
    [switch]$AuditOnly,
    [switch]$NoPublish
)
$ErrorActionPreference = 'Stop'
$Runner = Join-Path $PSScriptRoot 'Benchmark-PerformanceV4.py'
$Arguments = @('-u',$Runner,'--install-root',$InstallRoot,'--runs',"$Runs",'--tokens',"$MaxTokens",'--mode',$Mode.ToLowerInvariant())
if ($Profiles) { $Arguments += @('--profiles',$Profiles) }
if ($NoPublish) { $Arguments += '--no-publish' }
if ($PlanOnly -or $AuditOnly) {
    if ($PlanOnly) { $Arguments += '--plan-only' } else { $Arguments += '--audit-only' }
    & python @Arguments
    if ($LASTEXITCODE -ne 0) { throw 'Performance V4 plan or audit failed.' }
    return
}
$Mutex = [Threading.Mutex]::new($false,'Local\BonsaiCodingBenchmark')
$Locked = $false
try {
    try { $Locked = $Mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $Locked = $true }
    if (!$Locked) { throw 'Coding or performance benchmark already running.' }
    if (Get-Process llama-server -ErrorAction SilentlyContinue) { throw 'Stop existing llama-server processes before the isolated sweep.' }
    if (Get-NetTCPConnection -LocalPort 8080,8081 -State Listen -ErrorAction SilentlyContinue) { throw 'Port 8080 or 8081 occupied; stop existing inference first.' }
    & python @Arguments
    if ($LASTEXITCODE -ne 0) { throw 'Performance V4 interrupted; inspect local session and private logs.' }
}
finally {
    if ($Locked) { $Mutex.ReleaseMutex() }
    $Mutex.Dispose()
}
