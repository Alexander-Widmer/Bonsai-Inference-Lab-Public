[CmdletBinding()]
param(
    [string]$InstallRoot = 'C:\LocalAI\Bonsai27B',
    [ValidateRange(1,4)][int]$Jobs = 2,
    [string]$ReuseSession,
    [switch]$PlanOnly,
    [switch]$NoPublish
)
$ErrorActionPreference = 'Stop'
$Arguments = @('-u',(Join-Path $PSScriptRoot 'Experiment-CudaV28.py'),
    '--install-root',$InstallRoot,'--jobs',"$Jobs")
if ($ReuseSession) { $Arguments += @('--reuse-session',$ReuseSession) }
if ($NoPublish) { $Arguments += '--no-publish' }
if ($PlanOnly) {
    & python @Arguments --plan-only
    if ($LASTEXITCODE -ne 0) { throw 'V28 plan failed.' }
    return
}
$Mutex = [Threading.Mutex]::new($false,'Local\BonsaiCodingBenchmark')
$Locked = $false
try {
    try { $Locked = $Mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $Locked = $true }
    if (!$Locked) { throw 'Coding or performance benchmark already running.' }
    if (Get-Process -Name llama-server,llama-cli,llama-completion,llama-bench,test-backend-ops,nsys,ncu -ErrorAction SilentlyContinue) {
        throw 'Stop existing inference and profiler processes before V28.'
    }
    if (Get-NetTCPConnection -LocalPort 8080,8081 -State Listen -ErrorAction SilentlyContinue) {
        throw 'Port 8080 or 8081 occupied.'
    }
    if ($env:VSCMD_ARG_TGT_ARCH -ne 'x64' -or !(Get-Command cl.exe -ErrorAction SilentlyContinue)) {
        $VsWhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
        if (!(Test-Path -LiteralPath $VsWhere)) { throw 'Visual Studio not found.' }
        $VsPath = & $VsWhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($LASTEXITCODE -ne 0 -or !$VsPath) { throw 'MSVC x64 development workload not found.' }
        Import-Module (Join-Path $VsPath 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll') -ErrorAction Stop
        Enter-VsDevShell -VsInstallPath $VsPath -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'
    }
    & python @Arguments
    if ($LASTEXITCODE -ne 0) { throw 'V28 not completed; inspect LocalData\BuildPrivate logs. Production remains untouched.' }
}
finally {
    if ($Locked) { $Mutex.ReleaseMutex() }
    $Mutex.Dispose()
}
