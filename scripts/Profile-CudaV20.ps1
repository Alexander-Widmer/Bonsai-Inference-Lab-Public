[CmdletBinding()]
param(
    [string]$InstallRoot = 'C:\LocalAI\Bonsai27B',
    [ValidateRange(1,3)][int]$Runs = 1,
    [switch]$PlanOnly,
    [switch]$OrdinalOnly,
    [switch]$Probe,
    [switch]$TimingOnly,
    [switch]$NoPublish
)
$ErrorActionPreference = 'Stop'
$Runner = Join-Path $PSScriptRoot 'Profile-CudaV20.py'
$Arguments = @('-u',$Runner,'--install-root',$InstallRoot,
    '--runs',"$Runs")
if ($Probe -and $TimingOnly) { throw 'Choose -Probe or -TimingOnly, not both.' }
if ($Probe) { $Arguments += '--probe' }
if ($TimingOnly) { $Arguments += '--timing-only' }
if ($NoPublish) { $Arguments += '--no-publish' }
if ($PlanOnly) {
    & python @Arguments --plan-only
    if ($LASTEXITCODE -ne 0) { throw 'CUDA V20 plan failed.' }
    return
}
if ($OrdinalOnly) {
    & python @Arguments --ordinal-only
    if ($LASTEXITCODE -ne 0) { throw "CUDA V20 offline selection failed." }
    return
}
$Principal = [Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent())
if (!$Principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Run V20 in the administrative PowerShell validated by the Nsight Compute smoke test.'
}
$Mutex = [Threading.Mutex]::new($false,'Local\BonsaiCodingBenchmark')
$Locked = $false
try {
    try { $Locked = $Mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $Locked = $true }
    if (!$Locked) { throw 'Coding or performance benchmark already running.' }
    if (Get-Process -Name llama-server,llama-cli,llama-completion,llama-bench,test-backend-ops,nsys,ncu -ErrorAction SilentlyContinue) {
        throw 'Stop existing inference and profiler processes before V20.'
    }
    if (Get-NetTCPConnection -LocalPort 8080,8081,8082 -State Listen -ErrorAction SilentlyContinue) {
        throw 'Port 8080, 8081 or 8082 occupied.'
    }
    & python @Arguments
    if ($LASTEXITCODE -ne 0) { throw 'CUDA V20 interrupted; inspect local private profiler logs. Do not retry automatically.' }
}
finally {
    if ($Locked) { $Mutex.ReleaseMutex() }
    $Mutex.Dispose()
}
