$ErrorActionPreference = 'Stop'
$Root = Split-Path $PSScriptRoot -Parent
$Files = @(Get-ChildItem $Root -Recurse -Filter *.ps1 -File)
if (!$Files.Count) { throw 'No PowerShell scripts found' }
$Failed = $false
foreach ($File in $Files) {
    $Tokens = $null
    $Errors = $null
    [System.Management.Automation.Language.Parser]::ParseFile($File.FullName, [ref]$Tokens, [ref]$Errors) | Out-Null
    if ($Errors.Count) {
        $Failed = $true
        foreach ($ParseError in $Errors) { Write-Host "$($File.Name): $($ParseError.Message)" }
    } else { Write-Host "OK: $($File.Name)" }
}
if ($Failed) { throw 'PowerShell syntax validation failed' }
