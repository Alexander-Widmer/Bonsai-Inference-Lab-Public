param([switch]$NoPublish, [switch]$PlanOnly)

$ErrorActionPreference = "Stop"

$Root = "C:\LocalAI\Bonsai27B"
$Repo = Split-Path -Parent $PSScriptRoot
$Data = Join-Path $Repo 'LocalData'
$Config = Join-Path $Repo 'config\Models.ini'
$BaseUrl = "https://127.0.0.1:8080"
$Timestamp = Get-Date -Format "yyyy-MM-dd_HH-mm-ss"
$OutputDir = Join-Path $Data "Benchmarks\$Timestamp"

$Models = @(
    "Bonsai-2.5-27B"
    "Bonsai-2.5-27B-MTP"
    "Bonsai-2.5-27B-Vision"
    "Bonsai-2.5-27B-MTP-Vision"
)

# Bonsai 2.0 remains an archival router preset, not a benchmark target.
if ($PlanOnly) { $Models; return }

$Prompt = @"
Erstelle eine vollständige C#-Implementierung einer generischen, threadsicheren LRU-Cache-Klasse mit XML-Dokumentation, Unit-Tests und einem Anwendungsbeispiel. Verwende keine externen Bibliotheken.
"@

$RunsPerModel = 3
$MaxTokens = 2048
$Results = @()

New-Item -ItemType Directory -Path $OutputDir -Force |
    Out-Null

Copy-Item $Config "$OutputDir\Models.ini"

Write-Host "`n========================================" -ForegroundColor Cyan
Write-Host "       BONSAI AUTOMATED BENCHMARK" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

foreach ($Model in $Models)
{
    Write-Host "`nModel: $Model" -ForegroundColor Yellow

    # Warm-up: Load model and initialize runtime
    $WarmupBody = @{
        model = $Model
        messages = @(
            @{
                role = "user"
                content = "Antworte kurz mit OK."
            }
        )
        max_tokens = 32
        stream = $false
        temperature = 0
    } | ConvertTo-Json -Depth 10

    try
    {
        Invoke-RestMethod `
            -Uri "$BaseUrl/v1/chat/completions" `
            -Method Post `
            -ContentType "application/json" `
            -Body $WarmupBody `
            -TimeoutSec 600 | Out-Null
    }
    catch
    {
        Write-Warning "Warm-up failed: $Model"
        Write-Warning $_.Exception.Message
        continue
    }

    for ($Run = 1; $Run -le $RunsPerModel; $Run++)
    {
        Write-Host "  Run $Run/$RunsPerModel..." -ForegroundColor Cyan

        $GpuLog = Join-Path $OutputDir "$Model-run$Run-gpu.csv"

        $GpuMonitor = Start-Process `
            -FilePath "nvidia-smi.exe" `
            -ArgumentList @(
                "--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,clocks.gr,clocks.mem"
                "--format=csv"
                "-l"
                "1"
                "-f"
                "`"$GpuLog`""
            ) `
            -WindowStyle Hidden `
            -PassThru

        $Body = @{
            model = $Model
            messages = @(
                @{
                    role = "user"
                    content = $Prompt
                }
            )
            max_tokens = $MaxTokens
            temperature = 1.0
            top_p = 0.95
            top_k = 20
            min_p = 0
            seed = 42
            stream = $false
            cache_prompt = $false
        } | ConvertTo-Json -Depth 10

        $Timer = [System.Diagnostics.Stopwatch]::StartNew()

        try
        {
            $Response = Invoke-RestMethod `
                -Uri "$BaseUrl/v1/chat/completions" `
                -Method Post `
                -ContentType "application/json" `
                -Body $Body `
                -TimeoutSec 1800

            $Timer.Stop()

            $Response |
                ConvertTo-Json -Depth 100 |
                Set-Content "$OutputDir\$Model-run$Run.json" -Encoding utf8

            $CompletionTokens = $Response.usage.completion_tokens
            $PromptTokens = $Response.usage.prompt_tokens
            $Duration = $Timer.Elapsed.TotalSeconds

            $EndToEndSpeed = [math]::Round(
                $CompletionTokens / $Duration, 2
            )

            $GenerationSpeed = $null
            $PromptSpeed = $null

            if ($Response.timings)
            {
                $GenerationSpeed = $Response.timings.predicted_per_second
                $PromptSpeed = $Response.timings.prompt_per_second
            }

            $Result = [PSCustomObject]@{
                Model = $Model
                Run = $Run
                PromptTokens = $PromptTokens
                CompletionTokens = $CompletionTokens
                DurationSeconds = [math]::Round($Duration, 2)
                EndToEndTokensPerSecond = $EndToEndSpeed
                GenerationTokensPerSecond = $GenerationSpeed
                PromptTokensPerSecond = $PromptSpeed
                FinishReason = $Response.choices[0].finish_reason
                Status = "OK"
            }

            $Results += $Result

            Write-Host "  Tokens: $CompletionTokens" -ForegroundColor Green
            Write-Host "  Duration: $($Result.DurationSeconds) s" -ForegroundColor Green
            Write-Host "  End-to-end: $EndToEndSpeed t/s" -ForegroundColor Green
            Write-Host "  Generation: $GenerationSpeed t/s" -ForegroundColor Green
        }
        catch
        {
            Write-Warning "Benchmark failed: $Model"
            Write-Warning $_.Exception.Message

            $Results += [PSCustomObject]@{
                Model = $Model
                Run = $Run
                Status = "FAILED"
                Error = $_.Exception.Message
            }
        }
        finally
        {
            $Timer.Stop()

            if (-not $GpuMonitor.HasExited)
            {
                Stop-Process -Id $GpuMonitor.Id -Force
            }
        }

        $Results |
            Export-Csv "$OutputDir\Results.csv" `
                -NoTypeInformation -Encoding utf8

        $Results |
            ConvertTo-Json -Depth 10 |
            Set-Content "$OutputDir\Results.json" -Encoding utf8

        Start-Sleep -Seconds 5
    }
}

$LatestLog = Get-ChildItem "$Data\Logs\Router_*.log" |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1

if ($LatestLog)
{
    Copy-Item $LatestLog.FullName "$OutputDir\Router.log"
}

Write-Host "`n========================================" -ForegroundColor Cyan
Write-Host "         BENCHMARK COMPLETED" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

$Results |
    Format-Table Model, Run, CompletionTokens,
        DurationSeconds, EndToEndTokensPerSecond,
        GenerationTokensPerSecond, Status -AutoSize

Write-Host "`nResults: $OutputDir" -ForegroundColor Green

if (!$NoPublish -and (Test-Path (Join-Path $OutputDir 'Results.csv'))) {
    & (Join-Path $PSScriptRoot 'Sync-Experiment.ps1') -SessionPath $OutputDir
}
