[CmdletBinding()]
param([Parameter(Mandatory)][ValidateRange(1,2147483647)][int]$TargetPid)
$ErrorActionPreference = 'Stop'
# Bounded, optional read-only process memory counters. Never changes GPU settings.
$Deadline = [DateTime]::UtcNow.AddMinutes(30)
$Prefix = "pid_${TargetPid}_"
while ([DateTime]::UtcNow -lt $Deadline -and (Get-Process -Id $TargetPid -ErrorAction SilentlyContinue)) {
    try {
        $Items = @(Get-CimInstance -ClassName Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory `
            -Filter "Name LIKE '$Prefix%'" -OperationTimeoutSec 5 |
            Where-Object { $_.Name.StartsWith($Prefix, [StringComparison]::OrdinalIgnoreCase) })
        if ($Items.Count -gt 0 -and !($Items | Where-Object {
                $null -eq $_.DedicatedUsage -or $null -eq $_.SharedUsage -or $null -eq $_.TotalCommitted
            })) {
            [PSCustomObject]@{
                time_ms = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
                available = $true
                dedicated_bytes = [long](($Items | Measure-Object -Property DedicatedUsage -Sum).Sum)
                shared_bytes = [long](($Items | Measure-Object -Property SharedUsage -Sum).Sum)
                committed_bytes = [long](($Items | Measure-Object -Property TotalCommitted -Sum).Sum)
            } | ConvertTo-Json -Compress
        }
    } catch {
        # Provider may be unavailable; exit, leaving diagnostic coverage explicitly missing.
        [Console]::Error.WriteLine($_.Exception.Message)
        break
    }
    Start-Sleep -Milliseconds 1000
}
