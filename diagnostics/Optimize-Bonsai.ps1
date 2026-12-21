param([int]$Runs = 2, [int]$MaxTokens = 2048, [switch]$SkipChained, [switch]$NoPublish)
$ErrorActionPreference = 'Stop'
$Root = 'C:\LocalAI\Bonsai27B'
$Repo = Split-Path -Parent $PSScriptRoot
$Data = Join-Path $Repo 'LocalData'
$Config = Join-Path $Repo 'config\Models.ini'
$Exe = Join-Path $Root 'Runtime\llama-server.exe'
$Model = Join-Path $Root 'Models\Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf'
$Vision = Join-Path $Root 'Models\Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf'
$Port = 8081
$Url = "http://127.0.0.1:$Port"
$Out = Join-Path $Data ('Tuning\' + (Get-Date -Format 'yyyy-MM-dd_HH-mm-ss'))
if (Get-Process llama-server -ErrorAction SilentlyContinue) { throw 'Stop the existing router and benchmark first.' }
foreach ($Path in @($Exe,$Model,$Vision)) { if (!(Test-Path $Path)) { throw "Missing: $Path" } }
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) { throw "Port $Port occupied" }
New-Item -ItemType Directory -Path $Out -Force | Out-Null
Copy-Item $Config "$Out\Models.ini"
$Prompt = 'Erstelle eine vollständige C#-Implementierung einer generischen, threadsicheren LRU-Cache-Klasse mit XML-Dokumentation, Unit-Tests und einem Anwendungsbeispiel. Verwende keine externen Bibliotheken.'
$Results = [System.Collections.Generic.List[object]]::new()
$OldChain = $env:LLAMA_MTP_CHAIN
$ChainModes = if ($SkipChained) { @(0) } else { @(0,1) }
try {
foreach ($Chain in $ChainModes) {
foreach ($Draft in 2..6) {
    $Tag = "draft${Draft}-chain${Chain}"
    $env:LLAMA_MTP_CHAIN = if ($Chain) { '1' } else { $null }
    $ArgsList = @('--host','127.0.0.1','--port',"$Port",'--model',$Model,'--mmproj',$Vision,'--alias','Tuning','--ctx-size','16384','--n-gpu-layers','99','--parallel','1','--flash-attn','on','--jinja','--cache-type-k','q8_0','--cache-type-v','q8_0','--spec-type','draft-mtp','--spec-draft-n-max',"$Draft",'--spec-draft-type-k','q4_0','--spec-draft-type-v','q4_0','--spec-draft-window','2048')
    @{arguments=$ArgsList; chained=$Chain; prompt=$Prompt; max_tokens=$MaxTokens} | ConvertTo-Json -Depth 5 | Set-Content "$Out\$Tag-config.json"
    $Server = $null
    Write-Host "`n$Tag" -ForegroundColor Cyan
    try {
        $Server = Start-Process $Exe -ArgumentList $ArgsList -PassThru -WindowStyle Hidden -RedirectStandardOutput "$Out\$Tag-stdout.log" -RedirectStandardError "$Out\$Tag-stderr.log"
        $Ready = $false
        for ($i=0;$i -lt 180;$i++) {
            if ($Server.HasExited) { throw 'Server exited; inspect logs.' }
            try { $Health = Invoke-RestMethod "$Url/health" -TimeoutSec 2; if ($Health.status -eq 'ok') { $Ready=$true; break } } catch {}
            Start-Sleep -Seconds 1
        }
        if (!$Ready) { throw 'Health timeout' }
        $Body = @{model='Tuning';messages=@(@{role='user';content='Antworte kurz mit OK.'});max_tokens=32;stream=$false;temperature=0} | ConvertTo-Json -Depth 8
        Invoke-RestMethod "$Url/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $Body -TimeoutSec 180 | Out-Null
        for ($Run=1;$Run -le $Runs;$Run++) {
            $Gpu=$null
            $Row=[ordered]@{Profile=$Tag;Draft=$Draft;Chained=$Chain;Run=$Run;StartedUtc=$null;EndedUtc=$null;Tokens=$null;Seconds=$null;Generation=$null;EndToEnd=$null;Status='FAILED';Error=''}
            try {
                $Gpu=Start-Process nvidia-smi.exe -ArgumentList @('--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,clocks.gr,clocks.mem,power.limit,pstate,pcie.link.gen.current,pcie.link.width.current','--format=csv','-l','1','-f',"$Out\$Tag-$Run-gpu.csv") -WindowStyle Hidden -PassThru
                $Body=@{model='Tuning';messages=@(@{role='user';content=$Prompt});max_tokens=$MaxTokens;stream=$false;temperature=1.0;top_p=0.95;top_k=20;min_p=0;seed=42;cache_prompt=$false} | ConvertTo-Json -Depth 8
                $Row.StartedUtc=[DateTime]::UtcNow.ToString('o')
                $Watch=[Diagnostics.Stopwatch]::StartNew()
                $Response=Invoke-RestMethod "$Url/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $Body -TimeoutSec 600
                $Watch.Stop()
                $Row.EndedUtc=[DateTime]::UtcNow.ToString('o')
                $Response | ConvertTo-Json -Depth 100 | Set-Content "$Out\$Tag-$Run.json"
                $Row.Tokens=$Response.usage.completion_tokens
                $Row.Seconds=[math]::Round($Watch.Elapsed.TotalSeconds,2)
                $Row.Generation=$Response.timings.predicted_per_second
                $Row.EndToEnd=[math]::Round($Row.Tokens/$Watch.Elapsed.TotalSeconds,2)
                $Row.Status=if ($Row.Tokens -eq $MaxTokens -and $Row.Generation -gt 0) {'OK'} else {'INCOMPLETE'}
            } catch { $Row.Error=$_.Exception.Message } finally { if ($Gpu -and !$Gpu.HasExited) { Stop-Process -Id $Gpu.Id -Force -ErrorAction SilentlyContinue } }
            $Results.Add([pscustomobject]$Row)
            $Results | Export-Csv "$Out\Results.csv" -NoTypeInformation
            Write-Host "Run $Run : $($Row.Generation) t/s [$($Row.Status)]"
            Start-Sleep -Seconds 5
        }
    } catch {
        $Results.Add([pscustomobject]@{Profile=$Tag;Draft=$Draft;Chained=$Chain;Run=0;StartedUtc=$null;EndedUtc=$null;Tokens=$null;Seconds=$null;Generation=$null;EndToEnd=$null;Status='FAILED';Error=$_.Exception.Message})
        $Results | Export-Csv "$Out\Results.csv" -NoTypeInformation
        Write-Warning $_.Exception.Message
    } finally { if ($Server -and !$Server.HasExited) { Stop-Process -Id $Server.Id -Force -ErrorAction SilentlyContinue; $Server.WaitForExit() } }
}
}
} finally { $env:LLAMA_MTP_CHAIN=$OldChain }
$Ranking = $Results | Where-Object Status -eq 'OK' | Group-Object Profile | Where-Object Count -eq $Runs | ForEach-Object {
    $Stats=$_.Group.Generation | Measure-Object -Average -Minimum -Maximum
    [pscustomobject]@{Profile=$_.Name;Runs=$_.Count;Average=[math]::Round($Stats.Average,2);Minimum=[math]::Round($Stats.Minimum,2);Maximum=[math]::Round($Stats.Maximum,2)}
} | Sort-Object Average -Descending
$Ranking | Export-Csv "$Out\Ranking.csv" -NoTypeInformation
$Ranking | Format-Table -AutoSize
Write-Host "Results: $Out"

if (!$NoPublish) {
    & (Join-Path $Repo 'scripts\Sync-Experiment.ps1') -SessionPath $Out
}
