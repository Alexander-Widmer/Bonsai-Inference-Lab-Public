[CmdletBinding()]
param(
    [string]$InstallRoot = 'C:\LocalAI\Bonsai27B',
    [switch]$Preview,
    [ValidateSet('vision','text')][string]$Mode = 'vision',
    [ValidateSet('draft1','draft2')][string]$Profile = 'draft2',
    [switch]$PlanOnly,
    [switch]$NoPublish
)
$ErrorActionPreference = 'Stop'
$Arguments = @('-u',(Join-Path $PSScriptRoot 'Experiment-EfficiencyV15.py'),
    '--install-root',$InstallRoot,'--mode',$Mode.ToLowerInvariant(),'--profile',$Profile.ToLowerInvariant())
if ($Preview) { $Arguments += '--preview' }
if ($NoPublish) { $Arguments += '--no-publish' }
if ($PlanOnly) {
    & python @Arguments --plan-only
    if ($LASTEXITCODE -ne 0) { throw 'V15 plan failed.' }
    return
}
$Mutex = [Threading.Mutex]::new($false,'Local\BonsaiCodingBenchmark')
$Locked = $false
try {
    try { $Locked = $Mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $Locked = $true }
    if (!$Locked) { throw 'A coding or performance benchmark is already running.' }
    if (Get-Process -Name llama-server,llama-cli,llama-completion,llama-bench,test-backend-ops,nsys,ncu -ErrorAction SilentlyContinue) {
        throw 'Stop existing inference, backend tests and profilers before V15.'
    }
    if (Get-NetTCPConnection -LocalPort 8080,8081,8082 -State Listen -ErrorAction SilentlyContinue) { throw 'Port 8080, 8081 or 8082 occupied.' }
    & python @Arguments
    if ($LASTEXITCODE -ne 0) { throw 'V15 interrupted; inspect LocalData/RuntimePrivate. Production remains untouched.' }
} finally {
    if ($Locked) { $Mutex.ReleaseMutex() }
    $Mutex.Dispose()
}
