[CmdletBinding()]
param([switch]$Optimized)

$ErrorActionPreference = "Stop"

$Repo = Split-Path -Parent $PSScriptRoot
$Root = 'C:\LocalAI\Bonsai27B'
$Data = Join-Path $Repo 'LocalData'
$Runtime = Join-Path $Root "Runtime\llama-server.exe"
$Config = Join-Path $Repo "config\Models.ini"
$LogDirectory = Join-Path $Data "Logs"
$Certificate = Join-Path $Root "Certificates\llama-cert.pem"
$PrivateKey = Join-Path $Root "Certificates\llama-key.pem"

$Port = 8080
$Url = "https://127.0.0.1:$Port"

Clear-Host

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "       BONSAI 27B - LOCAL AI ROUTER" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

Set-Location $Root

# Validate installation and certificates
foreach ($Path in @($Runtime, $Config, $Certificate, $PrivateKey))
{
    if (-not (Test-Path $Path -PathType Leaf))
    {
        throw "Required file not found: $Path"
    }
}

# Refuse to interrupt running inference
if (Get-Process llama-server -ErrorAction SilentlyContinue) { throw 'An inference server is already running.' }


if ($Optimized) {
    $Vendor = Split-Path -Parent $Runtime
    $Gate = Join-Path $Data 'BuildPrivate\2026-12-18_12-21-36\runtime'
    $Cuda = Join-Path $Gate 'ggml-cuda.dll'
    $Expected = 'a7d3b945f1fcd35ca5be905bba9c9838d2fed833a08535247fa7b4e60350516b'
    if ((Get-FileHash -LiteralPath $Cuda -Algorithm SHA256).Hash -ne $Expected) { throw 'Gate34 fingerprint mismatch.' }
    $Stage = Join-Path $Data ('RouterTrial_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
    Copy-Item -LiteralPath $Vendor -Destination $Stage -Recurse
    Copy-Item -LiteralPath $Cuda -Destination (Join-Path $Stage 'ggml-cuda.dll') -Force
    $Runtime = Join-Path $Stage 'llama-server.exe'
    $Config = Join-Path $Stage 'Models.ini'
    (Get-Content -LiteralPath (Join-Path $Repo 'config\Models.ini') -Raw).Replace('spec-draft-n-max = 1',"spec-draft-n-max = 2`nspec-draft-p-min = 0.25") | Set-Content -LiteralPath $Config -Encoding utf8
    $Probe = & $Runtime --list-devices 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0 -or $Probe -notmatch 'CUDA0') { throw "Gate34 compatibility probe failed: $Probe" }
    Write-Warning 'Experimental vendor/Gate34 combination: device discovery passed; numerical compatibility is not yet validated.'
    Write-Host "[INFO] Isolated runtime: $Stage"
    Write-Host "[INFO] Gate34 SHA256: $Expected"
}

# Create log directory
New-Item -ItemType Directory -Path $LogDirectory -Force |
    Out-Null

$Timestamp = Get-Date -Format "yyyy-MM-dd_HH-mm-ss"
$LogFile = Join-Path $LogDirectory "Router_$Timestamp.log"

# Configure router arguments
$ServerArguments = @(
    "--models-preset", $Config
    "--models-max", "1"
    "--ui-mcp-proxy"
    "--cors-origins", "localhost"
    "--host", "127.0.0.1"
    "--port", "$Port"
    "--ssl-cert-file", $Certificate
    "--ssl-key-file", $PrivateKey
)

Write-Host "[INFO] Starting Bonsai Router..." -ForegroundColor Green
Write-Host "[INFO] WebUI: $Url" -ForegroundColor Cyan
Write-Host "[INFO] TLS: Enabled" -ForegroundColor Green
Write-Host "[INFO] Certificate: $Certificate" -ForegroundColor Cyan
Write-Host "[INFO] Log: $LogFile" -ForegroundColor Cyan
# Power is controlled externally (e.g. MSI Afterburner); read only.
$GpuTool = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
$StartupInfo = @(
    "Router launch: $([DateTime]::UtcNow.ToString('o'))"
    "Preset: $Config"
    "MTP chaining: disabled (LLAMA_MTP_CHAIN removed for router process)"
)
if ($GpuTool) {
    try {
        $Gpu = & $GpuTool.Source '--query-gpu=name,power.limit,power.draw,clocks.gr,clocks.mem' '--format=csv' 2>&1
        if ($LASTEXITCODE -eq 0) {
            $StartupInfo += @($Gpu | ForEach-Object { "$_" })
            $Gpu | ForEach-Object { Write-Host "[GPU] $_" -ForegroundColor Cyan }
        } else {
            $StartupInfo += "GPU query failed (exit $LASTEXITCODE)"
            Write-Warning "GPU power limit could not be read."
        }
    } catch {
        $StartupInfo += "GPU query failed: $($_.Exception.Message)"
        Write-Warning "GPU power limit could not be read."
    }
} else {
    $StartupInfo += 'nvidia-smi not found'
    Write-Warning "nvidia-smi not found; GPU power limit not checked."
}
$StartupInfo | Set-Content -LiteralPath $LogFile -Encoding utf8

# Do not disclose values: some LLAMA_ARG_* variables may contain credentials.
$Overrides = @(Get-ChildItem Env: | Where-Object { $_.Name -like 'LLAMA_ARG_*' } | Select-Object -ExpandProperty Name)
if ($Overrides.Count) {
    $Message = "Inherited LLAMA_ARG_* variables may change the benchmark baseline: $($Overrides -join ', ')"
    Write-Warning $Message
    $Message | Add-Content -LiteralPath $LogFile
}

Write-Host "[INFO] Vision preference: Bonsai-2.5-27B-MTP-Vision, Draft $(if ($Optimized) { 2 } else { 1 }), 16K" -ForegroundColor Green
Write-Host "[INFO] Press CTRL+C to stop." -ForegroundColor Yellow
Write-Host ""

# Open WebUI once the server responds
$BrowserJob = Start-Job -ArgumentList $Url -ScriptBlock {
    param($Url)

    for ($Attempt = 0; $Attempt -lt 60; $Attempt++)
    {
        try
        {
            Invoke-WebRequest -Uri $Url -TimeoutSec 2 -ErrorAction Stop |
                Out-Null

            Start-Process $Url
            break
        }
        catch
        {
            Start-Sleep -Seconds 1
        }
    }
}

# Match the verified benchmark's no-chaining environment without changing
# persistent user or machine settings.
$HadChain = Test-Path Env:LLAMA_MTP_CHAIN
$PreviousChain = $env:LLAMA_MTP_CHAIN
try
{
    Remove-Item Env:LLAMA_MTP_CHAIN -ErrorAction SilentlyContinue
    & $Runtime @ServerArguments 2>&1 |
        Tee-Object -FilePath $LogFile -Append
}
finally
{
    if ($HadChain) { $env:LLAMA_MTP_CHAIN = $PreviousChain }
    else { Remove-Item Env:LLAMA_MTP_CHAIN -ErrorAction SilentlyContinue }
    $BrowserJob | Remove-Job -Force -ErrorAction SilentlyContinue
}
