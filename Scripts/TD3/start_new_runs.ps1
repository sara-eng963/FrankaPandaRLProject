# Start or resume the two improved runs (safe to run again after a shutdown).
$b = ",'valMinClearance',0,'validationCases',120,'emaRate',5e-4,'replayWindow',200000,'stages',[25000 1 0 .05 .3;45000 .7 .3 .05 .5;120000 .2 .7 .05 .5;200000 .1 .3 .05 .5;300000 0 .15 .05 .5],'schedule',[0 3e-4 .35 .3;100000 1e-4 .20 .3;200000 1e-4 .20 .6;270000 3e-5 .10 .6]"
& "$PSScriptRoot\start_td3.ps1" -Name new_all -Extra ($b + ",'minStartClearance',0")
& "$PSScriptRoot\start_td3.ps1" -Name new_clear -Extra ($b + ",'minStartClearance',0.03")
