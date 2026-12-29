function checkTD3Export(runName,count)
%CHECKTD3EXPORT Compare the exported rlTD3Agent with the trained weights.
%   Validation scenes only (seed 2028).
    here = fileparts(mfilename('fullpath'));
    d = load(fullfile(here,'results',runName,'best.mat')); nets = d.nets;
    template = td3FixedTemplate(struct()); fx = isfield(nets,"features") && nets.features;
    b = load(fullfile(here,'results','banks','val_full_1.mat')); scenes = b.bank(1:count);
    mine = rolloutTD3(nets,scenes,template);
    tb = evaluateTD3Agent(td3ReplayEnv(scenes,template,fx),exportTD3Agent(nets),NumEpisodes=count);
    fprintf('%s, %d inputs: %d/%d same outcome, %d/%d same step count, max final-error gap %.2g m\n', ...
        runName,numel(nets.mu),nnz(mine.Code==tb.FailureCode),count, ...
        nnz(mine.Steps==tb.Steps),count,max(abs(mine.Error-tb.FinalDistance_m)));
end
