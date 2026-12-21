[CmdletBinding()]
param(
    [string]$InstallRoot = 'C:\LocalAI\Bonsai27B',
    [ValidateSet(2,4)][int]$Runs = 2,
    [ValidateRange(256,2048)][int]$Tokens = 512,
    [ValidateRange(1024,8192)][int]$VisionTokens = 4096,
    [ValidateSet(1,2)][int]$Draft = 1,
    [ValidateSet('0.00','0.25')][string]$PMin = '0.00',
    [switch]$BackendOnly,
    [switch]$PlanOnly,
    [switch]$NoPublish
)
$ErrorActionPreference = 'Stop'
$Arguments = @('-u',(Join-Path $PSScriptRoot 'Benchmark-RuntimeV11.py'),
    '--install-root',$InstallRoot,'--runs',"$Runs",'--tokens',"$Tokens",
    '--vision-tokens',"$VisionTokens",'--draft',"$Draft",'--p-min',$PMin)
if ($BackendOnly) { $Arguments += '--backend-only' }
if ($NoPublish) { $Arguments += '--no-publish' }
if ($PlanOnly) {
    & python @Arguments --plan-only
    if ($LASTEXITCODE -ne 0) { throw 'V11 runtime plan failed.' }
    return
}
$Mutex = [Threading.Mutex]::new($false,'Local\BonsaiCodingBenchmark')
$Locked = $false
try {
    try { $Locked = $Mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $Locked = $true }
    if (!$Locked) { throw 'Coding or performance benchmark already running.' }
    if (Get-Process -Name llama-server,llama-cli,llama-completion,llama-bench,test-backend-ops,nsys,ncu -ErrorAction SilentlyContinue) {
        throw 'Stop existing inference, backend tests and profiler processes before V11 comparison.'
    }
    if (Get-NetTCPConnection -LocalPort 8080,8081 -State Listen -ErrorAction SilentlyContinue) {
        throw 'Port 8080 or 8081 occupied.'
    }
    & python @Arguments
    if ($LASTEXITCODE -ne 0) { throw 'V11 runtime validation interrupted; inspect LocalData\RuntimePrivate. No deployment.' }
}
finally {
    if ($Locked) { $Mutex.ReleaseMutex() }
    $Mutex.Dispose()
}
