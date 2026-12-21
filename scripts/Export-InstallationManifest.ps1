param(
    [string]$Root = 'C:\LocalAI\Bonsai27B',
    [string]$OutputPath = (Join-Path (Get-Location) 'InstallationManifest.json'),
    [switch]$SkipHashes
)
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path -LiteralPath $Root).Path
$Runtime = Join-Path $Root 'Runtime\llama-server.exe'
if (!(Test-Path -LiteralPath $Runtime -PathType Leaf)) { throw "Missing runtime: $Runtime" }
$Artifacts = foreach ($Directory in @('Runtime','Models')) {
    Get-ChildItem -LiteralPath (Join-Path $Root $Directory) -File -Recurse |
        Where-Object { $_.Extension -in '.exe','.dll','.gguf' } |
        ForEach-Object {
            Write-Host "Inventory: $($_.Name)"
            [ordered]@{
                path = [IO.Path]::GetRelativePath($Root,$_.FullName)
                bytes = $_.Length
                sha256 = if (!$SkipHashes) { (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash } else { $null }
            }
        }
}
$Version = (& $Runtime --version 2>&1 | Out-String).Trim()
$Manifest = [ordered]@{
    schemaVersion = 1
    capturedUtc = [DateTime]::UtcNow.ToString('o')
    runtimeVersion = $Version
    hashesIncluded = !$SkipHashes
    os = Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,BuildNumber
    cpu = @(Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors)
    ramBytes = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
    gpu = @(& nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv,noheader,nounits)
    powershellVersion = $PSVersionTable.PSVersion.ToString()
    artifacts = @($Artifacts)
    downloadSources = @()
}
$Manifest | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $OutputPath -Encoding utf8
Write-Host "Manifest: $OutputPath"
