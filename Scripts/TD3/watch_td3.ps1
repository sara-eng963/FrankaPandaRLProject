# Read-only live view of the TD3 runs. Ctrl+C closes the view, not the training.
param([string]$Pattern = 'full_*', [int[]]$StageEnds = @(25000,45000,120000,300000), [int]$Every = 5)
$names = 'Far sphere (easy reach)','70% far + 30% near sphere','70% near + 20% far + 10% real task','60% REAL TASK + 30% near + 10% far'
$root = Join-Path $PSScriptRoot 'results'
while ($true) {
    Clear-Host
    Write-Host ("TD3 LIVE  {0:HH:mm:ss}   (new numbers appear at each validation)" -f (Get-Date)) -ForegroundColor Cyan
    foreach ($dir in Get-ChildItem $root -Directory -Filter $Pattern) {
        $file = Join-Path $dir.FullName 'progress.txt'
        if (-not (Test-Path $file)) { continue }
        $lines = @(Get-Content $file)
        $steps = 0
        foreach ($l in $lines) { if ($l -match '\]\s+(\d+) steps') { $steps = [int]$Matches[1] } }
        $total = $StageEnds[-1]; $k = 0
        while ($k -lt $StageEnds.Count - 1 -and $steps -ge $StageEnds[$k]) { $k++ }
        $state = if ($lines -match 'TRAINING COMPLETE') { 'FINISHED' } else { "CURRICULUM STAGE $($k+1) of $($StageEnds.Count): $($names[$k])" }
        Write-Host "`n$($dir.Name)  $state" -ForegroundColor Yellow
        Write-Host ("  last report: {0:N0} of {1:N0} steps ({2:P0})" -f $steps,$total,($steps/$total))
        foreach ($l in $lines) {
            if ($l -match '^\[(.+?)\]\s+(\d+) steps.*(train far.*?%).*VAL reach\s+(\S+) \| VAL full\s+(\S+) \(coll (\d+), limit (\d+), timeout (\d+)') {
                Write-Host ("  {0} {1,7} steps  {2,-36} reach {3,5}  OBSTACLE {4,5}  coll {5,2} limit {6,2} timeout {7,2}" -f $Matches[1],$Matches[2],$Matches[3],$Matches[4],$Matches[5],$Matches[6],$Matches[7],$Matches[8])
            }
        }
    }
    Write-Host "`nScene builders:" -ForegroundColor Yellow
    foreach ($f in Get-ChildItem (Join-Path $root 'banks') -Filter 'train_full_*.log') { Write-Host "  $(Get-Content $f.FullName -Tail 1)" }
    Start-Sleep $Every
}
