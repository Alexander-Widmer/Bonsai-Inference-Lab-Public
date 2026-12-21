[CmdletBinding()]
param(
    [string]$InstallRoot = 'C:\LocalAI\Bonsai27B',
    [ValidateRange(1,4)][int]$Jobs = 2,
    [ValidateSet(2,4)][int]$Runs = 4,
    [ValidateSet('gate34','gate4')][string]$Variant = 'gate34',
    [ValidatePattern('^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$')][string]$CandidateSession,
    [switch]$BuildOnly,
    [switch]$PlanOnly,
    [switch]$NoPublish
)
$ErrorActionPreference = 'Stop'
$Arguments = @('-u',(Join-Path $PSScriptRoot 'Experiment-CudaV14.py'),
    '--install-root',$InstallRoot,'--jobs',"$Jobs",'--runs',"$Runs",'--variant',$Variant.ToLowerInvariant())
if ($CandidateSession) { $Arguments += @('--candidate-session',$CandidateSession) }
if ($BuildOnly) { $Arguments += '--build-only' }
if ($NoPublish) { $Arguments += '--no-publish' }
if ($PlanOnly) {
    & python @Arguments --plan-only
    if ($LASTEXITCODE -ne 0) { throw 'V14 plan failed.' }
    return
}
if ($BuildOnly -and $CandidateSession) { throw 'Choose BuildOnly or CandidateSession, not both.' }
$Mutex = [Threading.Mutex]::new($false,'Local\BonsaiCodingBenchmark')
$Locked = $false
try {
    try { $Locked = $Mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $Locked = $true }
    if (!$Locked) { throw 'Coding or performance benchmark already running.' }
    if (Get-Process -Name llama-server,llama-cli,llama-completion,llama-bench,test-backend-ops,nsys,ncu -ErrorAction SilentlyContinue) {
        throw 'Stop existing inference, backend tests and profiler processes before V14.'
    }
    if (Get-NetTCPConnection -LocalPort 8080,8081 -State Listen -ErrorAction SilentlyContinue) {
        throw 'Port 8080 or 8081 occupied.'
    }
    if (!$CandidateSession -and ($env:VSCMD_ARG_TGT_ARCH -ne 'x64' -or !(Get-Command cl.exe -ErrorAction SilentlyContinue))) {
        $VsWhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
        if (!(Test-Path -LiteralPath $VsWhere)) { throw 'Visual Studio not found.' }
        $VsPath = & $VsWhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($LASTEXITCODE -ne 0 -or !$VsPath) { throw 'MSVC x64 development workload not found.' }
        Import-Module (Join-Path $VsPath 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll') -ErrorAction Stop
        Enter-VsDevShell -VsInstallPath $VsPath -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'
    }
    & python @Arguments
    if ($LASTEXITCODE -ne 0) { throw 'V14 interrupted; inspect LocalData\BuildPrivate or RuntimePrivate. Production remains untouched. Do not retry blindly.' }
}
finally {
    if ($Locked) { $Mutex.ReleaseMutex() }
    $Mutex.Dispose()
}
