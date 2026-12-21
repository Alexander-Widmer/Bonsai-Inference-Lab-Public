[CmdletBinding()]
param(
    [ValidateSet('Text','Vision','Both')][string]$Mode = 'Vision',
    [ValidateRange(1,10)][int]$Runs = 3,
    [switch]$NoPublish,
    [switch]$NoGpuSampler,
    [switch]$PlanOnly
)
$ErrorActionPreference = 'Stop'
# Keep the sweep in one session so the ordinary analyzer and sync can compare profiles.
& (Join-Path $PSScriptRoot 'Optimize-BonsaiV3.ps1') `
    -Mode $Mode -Runs $Runs -MinDraft 1 -MaxDraft 1 -MaxTokens 2048 `
    -ContextSizes @(8192,16384,24576,32768) -DraftWindow 2048 -SkipChained `
    -NoPublish:$NoPublish -NoGpuSampler:$NoGpuSampler -PlanOnly:$PlanOnly
