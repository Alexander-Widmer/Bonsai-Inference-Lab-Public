[CmdletBinding(SupportsShouldProcess)]
param()
$ErrorActionPreference = 'Stop'
$Repo = Split-Path -Parent $PSScriptRoot
$Root = 'C:\LocalAI\Bonsai27B'
$Data = Join-Path $Repo 'LocalData'
if (Get-Process llama-server -ErrorAction SilentlyContinue) { throw 'Stop inference and finish benchmarks first.' }
if (Get-NetTCPConnection -LocalPort 8090 -State Listen -ErrorAction SilentlyContinue) { throw 'Stop monitoring first.' }
$Moves = @()
foreach ($Name in @('Logs','Benchmarks','Tuning')) {
    $Source = Join-Path $Root $Name
    $Target = Join-Path $Data $Name
    if (Test-Path $Source) { $Moves += [pscustomobject]@{Source=$Source;Target=$Target} }
}
foreach ($Name in @('Diagnostics','Monitoring')) {
    $Source = Join-Path $Root $Name
    if (Test-Path $Source) {
        foreach ($Item in Get-ChildItem $Source -Force | Where-Object Name -Match '^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}(\.zip)?$') {
            $Moves += [pscustomobject]@{Source=$Item.FullName;Target=(Join-Path (Join-Path $Data $Name) $Item.Name)}
        }
    }
}
foreach ($Move in $Moves) {
    if (Test-Path $Move.Target) { throw "Destination already exists: $($Move.Target)" }
}
foreach ($Move in $Moves) {
    if ($PSCmdlet.ShouldProcess($Move.Source,"Move to $($Move.Target)")) {
        New-Item -ItemType Directory -Path (Split-Path -Parent $Move.Target) -Force | Out-Null
        Move-Item -LiteralPath $Move.Source -Destination $Move.Target
        $Move | ConvertTo-Json -Compress | Add-Content (Join-Path $Data 'Migration.jsonl')
    }
}
Write-Host 'Legacy scripts retained until repository launchers are validated.'
