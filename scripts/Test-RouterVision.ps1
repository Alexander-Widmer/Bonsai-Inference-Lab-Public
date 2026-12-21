[CmdletBinding()]
param(
    [ValidateSet('Bonsai-2.5-27B-Vision','Bonsai-2.5-27B-MTP-Vision')]
    [string]$Model = 'Bonsai-2.5-27B-MTP-Vision',
    [switch]$PlanOnly
)
$ErrorActionPreference = 'Stop'
$Repo = Split-Path -Parent $PSScriptRoot
$Fixture = Join-Path $Repo 'tests\fixtures\vision'
$ReferencePath = Join-Path $Fixture 'TechnicalDashboard-v1.expected.json'
$Reference = Get-Content -LiteralPath $ReferencePath -Raw | ConvertFrom-Json
$Image = Join-Path $Fixture $Reference.fixture
$Hash = (Get-FileHash -LiteralPath $Image -Algorithm SHA256).Hash.ToLowerInvariant()
if ($Hash -ne $Reference.sha256) { throw 'Vision fixture SHA256 mismatch.' }

# Match Python universal-newline reading in the standalone benchmark.
$Prompt = (Get-Content -LiteralPath (Join-Path $Fixture 'TechnicalDashboard-v1.prompt.txt') -Raw -Encoding utf8) -replace "`r`n", "`n"
$Body = @{
    model = $Model
    messages = @(
        @{
            role = 'user'
            content = @(
                @{type='text'; text=$Prompt}
                @{type='image_url'; image_url=@{url=('data:image/png;base64,' + [Convert]::ToBase64String([IO.File]::ReadAllBytes($Image)))}}
            )
        }
    )
    max_tokens = 4096
    temperature = 0.0
    top_p = 0.95
    top_k = 20
    min_p = 0
    seed = 42
    stream = $false
    cache_prompt = $false
}
$Url = 'https://127.0.0.1:8080/v1/chat/completions'
if ($PlanOnly) {
    [pscustomobject]@{
        Model=$Body.model
        Url=$Url
        ImageSha256=$Hash
        ContentTypes=@($Body.messages[0].content | ForEach-Object { $_.type })
        MaxTokens=$Body.max_tokens
        Temperature=$Body.temperature
        Seed=$Body.seed
        CachePrompt=$Body.cache_prompt
    }
    return
}

# Warm-up triggers on-demand model loading; exclude from measured time.
# Use the system's trusted certificate store; do not skip certificate validation.
$Warmup = @{
    model=$Model
    messages=@(@{role='user';content='Antworte kurz mit OK.'})
    max_tokens=32
    temperature=0
    stream=$false
} | ConvertTo-Json -Depth 8
Write-Host "Warming up $Model..."
Invoke-RestMethod -Uri $Url -Method Post -ContentType 'application/json; charset=utf-8' -Body $Warmup -TimeoutSec 600 | Out-Null
$JsonBody = $Body | ConvertTo-Json -Depth 12 -Compress
$Watch = [Diagnostics.Stopwatch]::StartNew()
try {
    $Response = Invoke-WebRequest -Uri $Url -Method Post -ContentType 'application/json; charset=utf-8' -Body $JsonBody -TimeoutSec 900
} finally { $Watch.Stop() }

# Use the exact same strict quality scorer as the standalone benchmark.
$Temporary = [IO.Path]::GetTempFileName()
try {
    [IO.File]::WriteAllText($Temporary, [string]$Response.Content, [Text.UTF8Encoding]::new($false))
    $ScoringCode = @'
import importlib.util, json, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("vision_benchmark", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
response = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8-sig"))
expected = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8-sig"))["expected"]
print(json.dumps(module.score_response(response, expected), ensure_ascii=True))
'@
    $ScoreJson = & python -c $ScoringCode (Join-Path $PSScriptRoot 'Benchmark-Vision.py') $Temporary $ReferencePath
    if ($LASTEXITCODE -ne 0) { throw 'Vision scoring failed.' }
    $Score = ($ScoreJson -join "`n") | ConvertFrom-Json -Depth 50
    $Data = $Response.Content | ConvertFrom-Json -Depth 100
    [pscustomobject]@{
        Model=$Model
        PromptTokens=$Data.usage.prompt_tokens
        CompletionTokens=$Data.usage.completion_tokens
        DurationSeconds=[math]::Round($Watch.Elapsed.TotalSeconds,3)
        GenerationTokensPerSecond=$Data.timings.predicted_per_second
        PromptTokensPerSecond=$Data.timings.prompt_per_second
        DraftTokens=$Data.timings.draft_n
        AcceptedDraftTokens=$Data.timings.draft_n_accepted
        FinishReason=$Score.finish_reason
        CorrectFields="$($Score.correct)/$($Score.total)"
        QualityStatus=$Score.status
        IncorrectFields=(@($Score.fields.PSObject.Properties | Where-Object { !$_.Value.correct } | ForEach-Object Name) -join ', ')
        JsonError=$Score.parse_error
    } | Format-List
} finally {
    Remove-Item -LiteralPath $Temporary -ErrorAction SilentlyContinue
}
