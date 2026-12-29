function T = compareFinalistsTD3(runNames,pattern)
%COMPAREFINALISTSTD3 Score policies ("run/best" or "run/final") on holdout validation scenes.
%   pattern: scene files to use, e.g. "holdout2_full_*.mat" (seed 2028, never trained on).
    runNames = string(runNames); here = fileparts(mfilename('fullpath')); template = td3FixedTemplate(struct()); scenes = [];
    f = dir(fullfile(here,'results','banks',char(pattern))); assert(~isempty(f));
    for k = 1:numel(f)
        b = load(fullfile(f(k).folder,f(k).name)); assert(b.split=="validation");
        scenes = [scenes b.bank(1:b.n)]; %#ok<AGROW>
    end
    clear3 = [scenes.startClearance].' >= 0.03; T = table();
    for r = runNames
        d = load(fullfile(here,"results",r+".mat")); R = rolloutTD3(d.nets,scenes,template);
        ok = R.Code==0;
        T = [T; table(r,d.nets.steps,nnz(ok),numel(ok),nnz(ok&clear3),nnz(clear3),nnz(R.Code==3), ...
            nnz(R.Code==2),nnz(R.Code==4),mean(R.Error),'VariableNames',{'Run','BestAtStep', ...
            'Solved','Scenes','SolvedClear','ScenesClear','Collisions','JointLimits','Timeouts','MeanError'})]; %#ok<AGROW>
    end
    disp(T); writetable(T,fullfile(here,"results","finalists_holdout_"+replace(runNames(1),"/","_")+".csv"));
end
