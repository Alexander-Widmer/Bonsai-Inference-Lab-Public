[CmdletBinding()]
param(
    [string]$InstallRoot = 'C:\LocalAI\Bonsai27B',
    [ValidateSet('Systems','Compute')][string]$Tool = 'Systems',
    [ValidateSet('Short','Long')][string]$Workload = 'Short',
    [ValidateRange(32,256)][int]$MaxTokens = 128,
    [ValidateSet(1,2)][int]$Draft = 1,
    [ValidateSet('0.00','0.10','0.25','0.50','0.75','0.90')][string]$PMin = '0.00',
    [ValidateSet('Graph','Node')][string]$GraphTrace = 'Graph',
    [string]$Kernel,
    [ValidateRange(0,1000000)][int]$LaunchSkip = 0,
    [ValidateRange(1,3)][int]$LaunchCount = 1,
    [switch]$PlanOnly,
    [switch]$NoPublish
)
$ErrorActionPreference = 'Stop'
$Runner = Join-Path $PSScriptRoot 'Profile-CudaV6.py'
$Arguments = @('-u',$Runner,'--install-root',$InstallRoot,'--tool',$Tool.ToLowerInvariant(),'--workload',$Workload.ToLowerInvariant(),'--tokens',"$MaxTokens",'--draft',"$Draft",'--pmin',$PMin,'--skip',"$LaunchSkip",'--count',"$LaunchCount")
if ($Tool -eq 'Compute' -and $GraphTrace -eq 'Node') { throw 'Node tracing is only supported by Systems.' }
$Arguments += @('--graph-trace',$GraphTrace.ToLowerInvariant())
if ($Kernel) { $Arguments += @('--kernel',$Kernel) }
if ($NoPublish) { $Arguments += '--no-publish' }
if ($PlanOnly) {
    & python @Arguments --plan-only
    if ($LASTEXITCODE -ne 0) { throw 'CUDA V6 plan failed.' }
    return
}
if ($Tool -eq 'Compute') {
    $Principal = [Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent())
    if (!$Principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        throw 'Nsight Compute requires the administrative PowerShell validated by the smoke test.'
    }
}
$Mutex = [Threading.Mutex]::new($false,'Local\BonsaiCodingBenchmark')
$Locked = $false
try {
    try { $Locked = $Mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $Locked = $true }
    if (!$Locked) { throw 'Coding or performance benchmark already running.' }
    if (Get-Process -Name llama-server,llama-cli,llama-completion,llama-bench,nsys,ncu -ErrorAction SilentlyContinue) {
        throw 'Stop existing inference and profiler processes before starting V6.'
    }
    if (Get-NetTCPConnection -LocalPort 8080,8081 -State Listen -ErrorAction SilentlyContinue) { throw 'Port 8080 or 8081 occupied.' }
    & python @Arguments
    if ($LASTEXITCODE -ne 0) { throw 'CUDA V6 interrupted; inspect local session and private profiler logs.' }
}
finally {
    if ($Locked) { $Mutex.ReleaseMutex() }
    $Mutex.Dispose()
}
