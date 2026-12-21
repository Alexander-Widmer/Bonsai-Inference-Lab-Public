[CmdletBinding()]
param(
    [string]$Models,
    [string]$Modes,
    [string]$Tasks,
    [ValidateRange(1,5)][int]$Runs = 1,
    [ValidateRange(0,3)][int]$Repairs = 1,
    [ValidateRange(256,8192)][int]$MaxTokens = 8192,
    [int]$Seed = 42,
    [ValidateSet('Default','Off')][string]$Thinking = 'Default',
    [string]$Image = 'mcr.microsoft.com/dotnet/sdk:10.0',
    [string]$Resume,
    [switch]$NoGpuSampler,
    [switch]$NoPublish,
    [switch]$PlanOnly
)
$ErrorActionPreference = 'Stop'
$Runner = Join-Path $PSScriptRoot 'Benchmark-CodingSuite.py'
$Arguments = @('-u',$Runner,'--runs',"$Runs",'--repairs',"$Repairs",'--max-tokens',"$MaxTokens",
    '--seed',"$Seed",'--thinking',$Thinking.ToLowerInvariant(),'--image',$Image)
if ($Models) { $Arguments += @('--models',$Models) }
if ($Modes) { $Arguments += @('--modes',$Modes) }
if ($Tasks) { $Arguments += @('--tasks',$Tasks) }
if ($Resume) { $Arguments += @('--resume',$Resume) }
if ($NoGpuSampler) { $Arguments += '--no-gpu-sampler' }
if ($NoPublish) { $Arguments += '--no-publish' }
if ($PlanOnly) {
    & python @Arguments --plan-only
    if ($LASTEXITCODE -ne 0) { throw 'Suite plan failed.' }
    return
}
# Same workstation mutex as the individual coding benchmark. No nested acquisition.
$Mutex = [Threading.Mutex]::new($false,'Local\BonsaiCodingBenchmark')
$Locked = $false
try {
    try { $Locked = $Mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $Locked = $true }
    if (!$Locked) { throw 'Coding benchmark already running.' }
    & python @Arguments
    if ($LASTEXITCODE -ne 0) { throw 'Coding suite stopped. Use the printed suite path to resume.' }
}
finally {
    if ($Locked) { $Mutex.ReleaseMutex() }
    $Mutex.Dispose()
}
