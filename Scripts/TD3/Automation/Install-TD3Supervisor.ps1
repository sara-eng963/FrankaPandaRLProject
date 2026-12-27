# Register a bounded supervisor for an existing TD3 run under the current Windows user.
[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string] $OriginalRun,
    [Parameter(Mandatory)] [string] $OriginalLog,
    [string] $Matlab = 'D:\Matlab\bin\matlab.exe',
    [ValidateRange(1, 12)] [int] $Hours = 12
)

$ErrorActionPreference = 'Stop'
$taskName = 'Franka Panda TD3 Supervisor'
if (Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue) {
    throw "A task named '$taskName' already exists. Review it before installing another."
}

$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..\..')).Path
$originalRunPath = (Resolve-Path -LiteralPath $OriginalRun).Path
$originalLogPath = (Resolve-Path -LiteralPath $OriginalLog).Path
if (-not (Test-Path -LiteralPath (Join-Path $originalRunPath 'initial.mat') -PathType Leaf)) {
    throw 'The original run must contain initial.mat.'
}
$matlabPath = (Resolve-Path -LiteralPath $Matlab).Path
$pythonPath = (Get-Command python.exe -ErrorAction Stop).Source
$codexCommand = Get-Command codex.exe -ErrorAction SilentlyContinue | Select-Object -First 1
$supervisor = Join-Path $PSScriptRoot 'supervise_td3.py'
$start = Get-Date
$end = $start.AddHours($Hours)
$monitorDirectory = Join-Path $originalRunPath ('Supervisor_' + $start.ToString('yyyyMMdd_HHmmss_fff'))
New-Item -ItemType Directory -Path $monitorDirectory | Out-Null
$configPath = Join-Path $monitorDirectory 'config.json'
$config = [ordered]@{
    projectRoot = $projectRoot
    originalRun = $originalRunPath
    originalLog = $originalLogPath
    matlab = $matlabPath
    codex = if ($codexCommand) { $codexCommand.Source } else { $null }
    expiresUtc = $end.ToUniversalTime().ToString('o')
    maxTrials = 2
    trialBudget = 20000
    validationSeed = 2037
    validationCases = 12
}
[IO.File]::WriteAllText($configPath, ($config | ConvertTo-Json), [Text.UTF8Encoding]::new($false))

$action = New-ScheduledTaskAction -Execute $pythonPath `
    -Argument ('-B "{0}" "{1}"' -f $supervisor, $configPath) -WorkingDirectory $projectRoot
$trigger = New-ScheduledTaskTrigger -Once -At $start.AddMinutes(30) `
    -RepetitionInterval (New-TimeSpan -Minutes 30) `
    -RepetitionDuration ((New-TimeSpan -Hours $Hours) - (New-TimeSpan -Minutes 30))
$principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) `
    -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 10) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger `
    -Principal $principal -Settings $settings -Description 'Check TD3 every 30 minutes for up to 12 hours.' | Out-Null
Start-ScheduledTask -TaskName $taskName
[pscustomobject]@{ TaskName = $taskName; MonitorDirectory = $monitorDirectory; EndsAt = $end.ToString('o') } |
    ConvertTo-Json -Compress
