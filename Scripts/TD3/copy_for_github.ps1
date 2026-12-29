# Copy the TD3 work into a clone of the team repo. Copies only; never commits or pushes.
param([Parameter(Mandatory)][string]$To)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path "$To\.git")) { throw "$To is not a git clone." }
$dst = "$To\Scripts\TD3"
New-Item -ItemType Directory -Force "$dst\results\banks", "$dst\FINAL_83_percent" | Out-Null
$team = "createTD3Agent.m", "evaluateTD3Agent.m", "createTD3EvaluationEnvironment.m", "TD3_Experiment.m"   # teammates own these
Get-ChildItem "$PSScriptRoot\*" -Include *.m, *.ps1, CHANGES_TD3.md -File | Where-Object { $_.Name -notin $team } | Copy-Item -Destination $dst -Force
Copy-Item "$PSScriptRoot\results\experiment_log.md", "$PSScriptRoot\results\check_rotation.m", "$PSScriptRoot\results\diag_failures.m", "$PSScriptRoot\results\diag_ensemble.m", "$PSScriptRoot\results\diag_mean.m" "$dst\results" -Force
Copy-Item "$PSScriptRoot\results\banks\*.mat" "$dst\results\banks" -Force
Get-ChildItem "$PSScriptRoot\FINAL_83_percent" -File | Copy-Item -Destination "$dst\FINAL_83_percent" -Force
New-Item -ItemType Directory -Force "$dst\results\test_2029" | Out-Null
Get-ChildItem "$PSScriptRoot\results\test_2029" -File | Copy-Item -Destination "$dst\results\test_2029" -Force   # best agent + its one-time test
foreach ($r in "full_paper_v3", "full_paper_ft", "full_focus_buf", "rot_1") {
    New-Item -ItemType Directory -Force "$dst\results\$r" | Out-Null
    Copy-Item "$PSScriptRoot\results\$r\config.mat", "$PSScriptRoot\results\$r\progress.txt" "$dst\results\$r" -Force
}
New-Item -ItemType Directory -Force "$dst\results\rot_1" | Out-Null
Copy-Item "$PSScriptRoot\results\rot_1\best.mat" "$dst\results\rot_1" -Force
Get-ChildItem $dst -Recurse -File | ForEach-Object { $_.IsReadOnly = $false }
"Copied to $dst"
