param([int]$Seconds = 120, [int]$Every = 3)
# Dedicated / shared GPU memory of every python.exe process, plus the adapter total, sampled.
$end = (Get-Date).AddSeconds($Seconds)
while ((Get-Date) -lt $end) {
    $pids = (Get-Process python -ErrorAction SilentlyContinue | ForEach-Object { $_.Id })
    $ded = (Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples
    $sha = (Get-Counter '\GPU Process Memory(*)\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples
    $tot = ((Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage').CounterSamples | Measure-Object CookedValue -Sum).Sum
    $line = "{0:HH:mm:ss} adapter_ded={1:N0}MB" -f (Get-Date), ($tot / 1MB)
    foreach ($p in $pids) {
        $d = ($ded | Where-Object { $_.InstanceName -like "pid_$($p)_*" } | Measure-Object CookedValue -Sum).Sum
        $s = ($sha | Where-Object { $_.InstanceName -like "pid_$($p)_*" } | Measure-Object CookedValue -Sum).Sum
        if ($d -gt 100MB) { $line += " | pid $p ded={0:N0}MB shared={1:N0}MB" -f ($d / 1MB), ($s / 1MB) }
    }
    Write-Output $line
    Start-Sleep -Seconds $Every
}
