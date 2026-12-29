# Start or resume the full TD3 run, independent of the app that launches it.
# Safe to run again after a shutdown: it continues from the last checkpoint.
param([string]$Name = 'full_paper_v3', [string]$Extra = '')
$root = Split-Path (Split-Path $PSScriptRoot)
if (Get-CimInstance Win32_Process -Filter "Name='MATLAB.exe'" | Where-Object { $_.CommandLine -like "*'$Name'*" }) { "$Name is already running."; return }
$o = "struct('gamma',0.95,'features',true,'resume',true$Extra,'rewardOverrides',struct('obstacleWeight',0.3,'obstacleSafetyDistance',0.10))"
$exe = (Get-Command matlab).Source
$log = "$root\Scripts\TD3\results\$Name.log"
$cmd = "`"$exe`" -batch `"maxNumCompThreads(3);addpath('Scripts\TD3');trainTD3Paper('$Name',$o)`" -logfile `"$log`""
$r = Invoke-CimMethod Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; CurrentDirectory = $root }
"$Name start code $($r.ReturnValue) (0 = started), process $($r.ProcessId)"
