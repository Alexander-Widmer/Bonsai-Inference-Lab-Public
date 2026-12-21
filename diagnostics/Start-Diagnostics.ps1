param([int]$Runs=2,[int]$MaxTokens=2048,[int]$SampleSeconds=3,[switch]$SkipChained,[switch]$CollectOnly,[switch]$NoPublish)
$ErrorActionPreference='Stop'
$Root='C:\LocalAI\Bonsai27B'
$Repo = Split-Path -Parent $PSScriptRoot
$Data = Join-Path $Repo 'LocalData'
$Config = Join-Path $Repo 'config\Models.ini'
if (!$CollectOnly -and (Get-Process llama-server -ErrorAction SilentlyContinue)) { throw 'Stop inference before diagnostics.' }
$Before = @(Get-ChildItem "$Data\Tuning" -Directory -ErrorAction SilentlyContinue | Select-Object -ExpandProperty FullName)
$Completed = $false
$Out=Join-Path $Data ('Diagnostics\'+(Get-Date -Format 'yyyy-MM-dd_HH-mm-ss'))
New-Item -ItemType Directory -Path $Out -Force | Out-Null
$Start=Get-Date
Copy-Item $Config $Out
Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed | ConvertTo-Json | Set-Content "$Out\CPU.json"
Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,BuildNumber,TotalVisibleMemorySize | ConvertTo-Json | Set-Content "$Out\OS.json"
Get-CimInstance Win32_PhysicalMemory | Select-Object Capacity,Speed,ConfiguredClockSpeed,Manufacturer,PartNumber | ConvertTo-Json | Set-Content "$Out\RAM.json"
& nvidia-smi -q -x | Set-Content "$Out\GPU-before.xml"
& "$Root\Runtime\llama-server.exe" --version 2>&1 | Out-File "$Out\Runtime-version.txt"
& "$Root\Runtime\llama-server.exe" --help 2>&1 | Out-File "$Out\Runtime-help.txt"
Get-ChildItem "$Root\Models" -File | Select-Object Name,Length,LastWriteTimeUtc | Export-Csv "$Out\Models.csv" -NoTypeInformation
$Job=Start-Job -ArgumentList $Out,$SampleSeconds -ScriptBlock {
 param($Dir,$Interval)
 $ErrorActionPreference='Stop'
 while($true){
  $Row=[ordered]@{utc=[DateTime]::UtcNow.ToString('o')}
  foreach($Class in @('Win32_PerfFormattedData_PerfOS_Processor','Win32_PerfFormattedData_PerfOS_Memory','Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory','Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory','Win32_PerfFormattedData_PerfProc_Process','Win32_PerfFormattedData_PerfDisk_PhysicalDisk')){
   try {
    $Data=Get-CimInstance $Class
    $Row[$Class]=switch -Wildcard ($Class){
     '*_Processor' { @($Data | Where-Object Name -eq '_Total' | Select-Object Name,PercentProcessorTime) }
     '*_Memory' { @($Data | Select-Object AvailableMBytes,CommittedBytes,CommitLimit,PagesInputPersec,PagesOutputPersec) }
     '*GPUAdapterMemory' { @($Data | Select-Object Name,DedicatedUsage,SharedUsage,TotalCommitted) }
     '*GPUProcessMemory' { @($Data | Select-Object Name,DedicatedUsage,SharedUsage,TotalCommitted) }
     '*_Process' { @($Data | Where-Object Name -like 'llama-server*' | Select-Object Name,IDProcess,PercentProcessorTime,WorkingSet,WorkingSetPrivate,PrivateBytes,IOReadBytesPersec,IOWriteBytesPersec,PageFaultsPersec) }
     '*PhysicalDisk' { @($Data | Where-Object Name -eq '_Total' | Select-Object Name,DiskReadBytesPersec,DiskWriteBytesPersec,CurrentDiskQueueLength) }
    }
   } catch { $Row[$Class]=@{error=$_.Exception.Message} }
  }
  $Row | ConvertTo-Json -Depth 6 -Compress | Add-Content "$Dir\System.jsonl"
  Start-Sleep -Seconds $Interval
 }
}
try {
 if($CollectOnly){ Write-Host 'Collecting. Press Enter to finish.'; Read-Host | Out-Null }
 else { & "$PSScriptRoot\Optimize-BonsaiV2.ps1" -Runs $Runs -MaxTokens $MaxTokens -Mode Both -MaxDraft 4 -SkipChained:$SkipChained -NoPublish 2>&1 | Tee-Object "$Out\Tuning-console.txt" }
 $Completed = $true
} finally {
 Stop-Job $Job; Receive-Job $Job -ErrorAction SilentlyContinue | Out-File "$Out\Collector.log"; Remove-Job $Job
 & nvidia-smi -q -x | Set-Content "$Out\GPU-after.xml"
 if (!$CollectOnly) {
  $New = @(Get-ChildItem "$Data\Tuning" -Directory -ErrorAction SilentlyContinue | Where-Object { $_.FullName -notin $Before })
  if ($New.Count -eq 1) { Copy-Item $New[0].FullName (Join-Path $Out 'Tuning') -Recurse }
  else { $Completed = $false; Write-Warning 'Cannot uniquely associate tuning session.' }
 }
 @{start=$Start.ToUniversalTime().ToString('o');end=[DateTime]::UtcNow.ToString('o');sampleDelaySeconds=$SampleSeconds;collectOnly=[bool]$CollectOnly;completed=$Completed} | ConvertTo-Json | Set-Content "$Out\Session.json"
 Compress-Archive -Path "$Out\*" -DestinationPath "$Out.zip" -Force
 Write-Host "Diagnostics: $Out.zip"
}

if ($Completed -and !$CollectOnly -and !$NoPublish) {
 & "$Repo\scripts\Sync-Experiment.ps1" -SessionPath $Out
}
