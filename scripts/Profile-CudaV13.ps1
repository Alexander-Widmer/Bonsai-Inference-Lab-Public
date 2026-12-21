[CmdletBinding()]
param(
    [string]$InstallRoot = 'C:\LocalAI\Bonsai27B',
    [string]$Targets = 'all',
    [ValidateRange(1,3)][int]$Runs = 3,
    [ValidateRange(0,32)][int]$LaunchSkip = 0,
    [switch]$PlanOnly,
    [switch]$NoPublish
)
$ErrorActionPreference = 'Stop'
$Runner = Join-Path $PSScriptRoot 'Profile-CudaV13.py'
$Arguments = @('-u',$Runner,'--install-root',$InstallRoot,
    '--targets',$Targets,'--runs',"$Runs",'--skip',"$LaunchSkip")
if ($NoPublish) { $Arguments += '--no-publish' }
if ($PlanOnly) {
    & python @Arguments --plan-only
    if ($LASTEXITCODE -ne 0) { throw 'CUDA V13 plan failed.' }
    return
}
$Principal = [Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent())
if (!$Principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Run V13 in the administrative PowerShell validated by the Nsight Compute smoke test.'
}
$Mutex = [Threading.Mutex]::new($false,'Local\BonsaiCodingBenchmark')
$Locked = $false
try {
    try { $Locked = $Mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $Locked = $true }
    if (!$Locked) { throw 'Coding or performance benchmark already running.' }
    if (Get-Process -Name llama-server,llama-cli,llama-completion,llama-bench,test-backend-ops,nsys,ncu -ErrorAction SilentlyContinue) {
        throw 'Stop existing inference and profiler processes before V13.'
    }
    if (Get-NetTCPConnection -LocalPort 8080,8081 -State Listen -ErrorAction SilentlyContinue) {
        throw 'Port 8080 or 8081 occupied.'
    }
    & python @Arguments
    if ($LASTEXITCODE -ne 0) { throw 'CUDA V13 interrupted; inspect local private profiler logs. Do not retry automatically.' }
}
finally {
    if ($Locked) { $Mutex.ReleaseMutex() }
    $Mutex.Dispose()
}
