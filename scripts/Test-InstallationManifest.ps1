param(
    [string]$Root = 'C:\LocalAI\Bonsai27B',
    [string]$ManifestPath = (Join-Path (Split-Path $PSScriptRoot -Parent) 'InstallationManifest.json')
)
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path -LiteralPath $Root).Path
$Manifest = Get-Content -LiteralPath $ManifestPath -Raw | ConvertFrom-Json
if ($Manifest.schemaVersion -ne 1 -or !$Manifest.hashesIncluded -or !$Manifest.artifacts.Count) { throw 'Invalid or incomplete manifest' }
$Failed = 0
foreach ($Artifact in $Manifest.artifacts) {
    if ($Artifact.path -notmatch '^(Runtime|Models)[\\/]' -or $Artifact.path -match '(^|[\\/])\.\.([\\/]|$)' -or $Artifact.sha256 -notmatch '^[a-fA-F0-9]{64}$') { throw 'Invalid artifact entry' }
    $Path = Join-Path $Root $Artifact.path
    if (!(Test-Path -LiteralPath $Path -PathType Leaf)) {
        Write-Warning "Missing: $($Artifact.path)"
        $Failed++
        continue
    }
    if ((Get-Item -LiteralPath $Path).Length -ne $Artifact.bytes -or (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -ne $Artifact.sha256) {
        Write-Warning "Mismatch: $($Artifact.path)"
        $Failed++
    } else { Write-Host "OK: $($Artifact.path)" }
}
if ($Failed) { throw "$Failed artifact(s) failed verification" }
Write-Host "Verified $($Manifest.artifacts.Count) artifacts."
