[CmdletBinding()]
param(
    [string]$InstallRoot = 'C:\LocalAI\Bonsai27B',
    [switch]$PlanOnly,
    [switch]$Reverse,
    [switch]$NoPublish
)
$ErrorActionPreference = 'Stop'
$Arguments = @('-u',(Join-Path $PSScriptRoot 'Profile-CudaV21.py'),
    '--install-root',$InstallRoot)
if ($NoPublish) { $Arguments += '--no-publish' }
if ($Reverse) { $Arguments += '--reverse' }
if ($PlanOnly) {
    & python @Arguments --plan-only
    if ($LASTEXITCODE -ne 0) { throw 'V21 plan failed.' }
    return
}
$Mutex = [Threading.Mutex]::new($false,'Local\BonsaiCodingBenchmark')
$Locked = $false
try {
    try { $Locked = $Mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $Locked = $true }
    if (!$Locked) { throw 'A coding or performance benchmark is already running.' }
    if (Get-Process -Name llama-server,llama-cli,llama-completion,llama-bench,test-backend-ops,nsys,ncu -ErrorAction SilentlyContinue) {
        throw 'Stop existing inference, backend tests and profilers before V21.'
    }
    if (Get-NetTCPConnection -LocalPort 8080,8081,8082 -State Listen -ErrorAction SilentlyContinue) { throw 'Port 8080, 8081 or 8082 occupied.' }
    & python @Arguments
    if ($LASTEXITCODE -ne 0) { throw 'V21 interrupted; inspect LocalData/ProfilingPrivate. Production remains untouched.' }
} finally {
    if ($Locked) { $Mutex.ReleaseMutex() }
    $Mutex.Dispose()
}
