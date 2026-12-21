$ErrorActionPreference = 'Stop'
$Mutex = [System.Threading.Mutex]::new($false, 'Local\BonsaiInferenceLabMonitor8090')
$Acquired = $false
try {
    try { $Acquired = $Mutex.WaitOne(0) }
    catch [System.Threading.AbandonedMutexException] { $Acquired = $true }
    if (-not $Acquired) { throw 'Monitoring is already running.' }
    $Listener = Get-NetTCPConnection -LocalPort 8090 -State Listen -ErrorAction SilentlyContinue
    if ($Listener) { throw "Monitoring port 8090 is already occupied (PID: $($Listener.OwningProcess -join ', '))." }
    $Existing = Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" |
        Where-Object { $_.CommandLine -match '(?i)\bMonitor\.py\b' }
    if ($Existing) { throw "A monitoring process is already running (PID: $($Existing.ProcessId -join ', '))." }
    Push-Location $PSScriptRoot
    try {
        & python .\Monitor.py
        if ($LASTEXITCODE -ne 0) { throw "Monitoring exited with code $LASTEXITCODE." }
    } finally { Pop-Location }
} finally {
    if ($Acquired) { $Mutex.ReleaseMutex() }
    $Mutex.Dispose()
}
