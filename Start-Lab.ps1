[CmdletBinding()]
param(
    [ValidateSet('Menu','Router','Monitor','Benchmark','Tuning','Diagnostics','Verify','Status','Syntax','Vision')]
    [string]$Action = 'Menu'
)
$ErrorActionPreference = 'Stop'
$Repo = $PSScriptRoot
$Root = 'C:\LocalAI\Bonsai27B'
function Invoke-LabAction {
    param([string]$Name)
    switch ($Name) {
        'Router' { & "$Repo\scripts\StartRouter.ps1" }
        'Monitor' { & "$Repo\monitoring\StartMonitor.ps1" }
        'Vision' { & "$Repo\scripts\Benchmark-Vision.ps1" }
        'Benchmark' { & "$Repo\scripts\Benchmark.ps1" }
        'Tuning' { & "$Repo\diagnostics\Optimize-BonsaiV2.ps1" -Mode Both -Runs 3 -MaxDraft 4 -MaxTokens 2048 -SkipChained }
        'Diagnostics' { & "$Repo\diagnostics\Start-Diagnostics.ps1" -Runs 3 -SkipChained }
        'Verify' { & "$Repo\scripts\Test-InstallationManifest.ps1" }
        'Syntax' { & "$Repo\tests\Test-Syntax.ps1" }
        'Status' {
            Get-CimInstance Win32_Process -Filter "Name='llama-server.exe'" | Select-Object ProcessId,ParentProcessId,CommandLine | Format-List
            Get-NetTCPConnection -LocalPort 8080,8081,8090 -State Listen -ErrorAction SilentlyContinue | Select-Object LocalAddress,LocalPort,OwningProcess | Format-Table
            Get-ChildItem "$Repo\LocalData" -ErrorAction SilentlyContinue | Select-Object Name,LastWriteTime | Format-Table
            & nvidia-smi
        }
    }
}
Push-Location $Repo
try {
    if ($Action -ne 'Menu') { Invoke-LabAction $Action; return }
    $Menu = [ordered]@{'1'='Router';'2'='Monitor';'3'='Benchmark';'4'='Tuning';'5'='Diagnostics';'6'='Verify';'7'='Status';'8'='Syntax';'9'='Vision'}
    while ($true) {
        Write-Host "`n=== BONSAI INFERENCE LAB ===" -ForegroundColor Cyan
        foreach ($Key in $Menu.Keys) { Write-Host "$Key. $($Menu[$Key])" }
        Write-Host '0. Exit'
        $Choice = Read-Host 'Select action'
        if ($Choice -eq '0') { break }
        if ($Menu.Contains($Choice)) {
            try { Invoke-LabAction $Menu[$Choice] } catch { Write-Warning $_.Exception.Message }
        }
    }
} finally { Pop-Location }
