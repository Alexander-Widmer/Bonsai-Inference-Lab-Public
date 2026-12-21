[CmdletBinding()]
param([Parameter(Mandatory)][string]$SessionPath,[switch]$NoPush)
$ErrorActionPreference = 'Stop'
$Repo = Split-Path -Parent $PSScriptRoot
$Session = Get-Item -LiteralPath $SessionPath
if (-not $Session.PSIsContainer) { throw 'Expected a completed session directory.' }
$Data = [IO.Path]::GetFullPath((Join-Path $Repo 'LocalData'))
if (-not $Session.FullName.StartsWith($Data + [IO.Path]::DirectorySeparatorChar,[StringComparison]::OrdinalIgnoreCase)) { throw 'Session must be inside LocalData.' }
if ($Session.Name -notmatch '^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$') { throw 'Invalid session name.' }
$Kind = $Session.Parent.Name
if ($Kind -notin @('Diagnostics','Tuning','Benchmarks')) { throw 'Unsupported session type.' }
$Coding = Test-Path (Join-Path $Session.FullName 'CodingSummary.json')
if ($Coding -and !(Test-Path (Join-Path $Session.FullName 'Completed.json'))) { throw 'Coding session is incomplete.' }
$Relative = "research/Experiments/$Kind/$($Session.Name)"
$Target = Join-Path $Repo $Relative
function Invoke-GitChecked {
    & git -C $Repo @args
    if ($LASTEXITCODE -ne 0) { throw "Git failed: $args" }
}
$Remote = Invoke-GitChecked remote get-url origin
if ($Remote -notmatch '^(https://github\.com/|git@github\.com:|ssh://git@github\.com/)Alexander-Widmer/Bonsai-Inference-Lab(\.git)?$') { throw 'Unexpected Git remote.' }
if ((Invoke-GitChecked branch --show-current) -ne 'main') { throw 'Publication requires main.' }
if (Invoke-GitChecked status --porcelain) { throw 'Commit or stash existing changes before publication.' }
if (!$NoPush) {
    # Refresh only at session end. Never force-push or merge divergent work.
    Invoke-GitChecked fetch origin main
    Invoke-GitChecked merge --ff-only origin/main
    $Outgoing = @(Invoke-GitChecked log --format= --name-only origin/main..HEAD | Where-Object { $_ })
    if (@($Outgoing | Where-Object { $_ -notlike 'research/Experiments/*' }).Count) {
        throw 'Unpublished non-experiment changes on main; push them explicitly first.'
    }
}
if (Test-Path $Target) {
    # Retrying after a network failure must not create another commit.
    $ManifestPath = "$Relative/Manifest.json"
    $Tracked = Invoke-GitChecked ls-files -- $ManifestPath
    if (!$Tracked -or !(Test-Path (Join-Path $Target 'Manifest.json'))) {
        throw "Uncommitted or incomplete experiment exists: $Relative"
    }
    $Existing = Get-Content -LiteralPath (Join-Path $Target 'Manifest.json') -Raw | ConvertFrom-Json
    if ($Existing.session -ne $Session.Name -or $Existing.kind -ne $Kind) {
        throw "Experiment manifest mismatch: $Relative"
    }
    foreach ($Entry in $Existing.files) {
        $SourceName = $Entry.path -replace '\.txt$',''
        $SourceFile = Join-Path $Session.FullName $SourceName
        if (!(Test-Path -LiteralPath $SourceFile -PathType Leaf) -or
            (Get-FileHash -LiteralPath $SourceFile -Algorithm SHA256).Hash -ne $Entry.sha256) {
            throw "Existing experiment differs from local session: $SourceName"
        }
    }
    if (!$NoPush) { Invoke-GitChecked push origin main }
    Write-Host "Experiment already committed: $Relative"
    return
}
& python (Join-Path $PSScriptRoot 'Analyze-Experiment.py') $Session.FullName
if ($LASTEXITCODE -ne 0) { throw 'Experiment analysis failed; raw data retained locally.' }
$Files = @(Get-ChildItem -LiteralPath $Session.FullName -File -Recurse | Where-Object {
    $_.Extension -in @('.csv','.json','.jsonl','.log','.txt','.md','.ini') -and
    $_.Name -notmatch '(?i)^(GPU-before|GPU-after|Router|Models\.ini)' 
})
if ($Coding) {
    $Files = @($Files | Where-Object {
        $_.DirectoryName -eq $Session.FullName -and (
            $_.Name -in @('Results.csv','RunManifest.json','CodingSummary.json','CodingSummary.md','Completed.json','Analysis.json','Analysis.md') -or
            $_.Name -match '^\d{2}-[a-z-]+-r\d+-a\d+-gpu\.csv$')
    })
}
$Total = ($Files | Measure-Object Length -Sum).Sum
if ($Total -gt 20MB) { throw 'Experiment exceeds 20 MiB publication budget; raw data retained locally.' }
New-Item -ItemType Directory -Path $Target -Force | Out-Null
$Inventory = foreach ($File in $Files) {
    $Name = [IO.Path]::GetRelativePath($Session.FullName,$File.FullName)
    $Destination = Join-Path $Target ($Name + '.txt')
    New-Item -ItemType Directory -Path (Split-Path -Parent $Destination) -Force | Out-Null
    Copy-Item -LiteralPath $File.FullName -Destination $Destination
    [ordered]@{path=$Name + '.txt';bytes=$File.Length;sha256=(Get-FileHash -LiteralPath $File.FullName -Algorithm SHA256).Hash}
}
@{schema=1;kind=$Kind;session=$Session.Name;publishedUtc=[DateTime]::UtcNow.ToString('o');files=@($Inventory)} | ConvertTo-Json -Depth 5 | Set-Content (Join-Path $Target 'Manifest.json')
Invoke-GitChecked add -f -- $Relative
Invoke-GitChecked commit -m "research: publish $Kind experiment $($Session.Name)" -- $Relative
if (-not $NoPush) { Invoke-GitChecked push origin main }
Write-Host "Experiment committed: $Relative"
