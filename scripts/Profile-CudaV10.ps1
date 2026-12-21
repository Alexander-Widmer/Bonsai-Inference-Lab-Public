[CmdletBinding()]
param(
    [string]$InstallRoot = 'C:\LocalAI\Bonsai27B',
    [string]$V9Session = '2026-12-17_20-56-56',
    [string]$Targets = 'gate3',
    [ValidateRange(1,3)][int]$Runs = 1,
    [ValidateRange(0,32)][int]$LaunchSkip = 0,
    [string]$RecoverSession,
    [switch]$AllowPartialRecovery,
    [switch]$PlanOnly,
    [switch]$NoPublish
)
$ErrorActionPreference = 'Stop'
$Runner = Join-Path $PSScriptRoot 'Profile-CudaV10.py'
$Arguments = @('-u',$Runner,'--install-root',$InstallRoot,'--v9-session',$V9Session,
    '--targets',$Targets,'--runs',"$Runs",'--skip',"$LaunchSkip")
if ($NoPublish) { $Arguments += '--no-publish' }
if ($AllowPartialRecovery -and !$RecoverSession) { throw 'Partial recovery requires -RecoverSession.' }
if ($RecoverSession) {
    if ($PlanOnly) { throw 'Plan-only and offline recovery are separate modes.' }
    $Arguments += @('--recover-session',$RecoverSession)
    if ($AllowPartialRecovery) { $Arguments += '--allow-partial-recovery' }
    & python @Arguments
    if ($LASTEXITCODE -ne 0) { throw 'CUDA V10 offline import failed; inspect the private logs.' }
    return
}
if ($PlanOnly) {
    & python @Arguments --plan-only
    if ($LASTEXITCODE -ne 0) { throw 'CUDA V10 plan failed.' }
    return
}
$Principal = [Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent())
if (!$Principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Run V10 in the administrative PowerShell validated by the Nsight Compute smoke test.'
}
$Mutex = [Threading.Mutex]::new($false,'Local\BonsaiCodingBenchmark')
$Locked = $false
try {
    try { $Locked = $Mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $Locked = $true }
    if (!$Locked) { throw 'Coding or performance benchmark already running.' }
    if (Get-Process -Name llama-server,llama-cli,llama-completion,llama-bench,nsys,ncu -ErrorAction SilentlyContinue) {
        throw 'Stop existing inference and profiler processes before V10.'
    }
    if (Get-NetTCPConnection -LocalPort 8080,8081 -State Listen -ErrorAction SilentlyContinue) {
        throw 'Port 8080 or 8081 occupied.'
    }
    & python @Arguments
    if ($LASTEXITCODE -ne 0) { throw 'CUDA V10 interrupted; inspect local private profiler logs. Do not retry automatically.' }
}
finally {
    if ($Locked) { $Mutex.ReleaseMutex() }
    $Mutex.Dispose()
}
