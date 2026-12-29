function finalTestTD3(runName)
%FINALTESTTD3 One-time test of a frozen policy on seed-2027 scenes.
%   Set A: the shared environment exactly as it is (course comparison set).
%   Set B: same seed and generator, start clearance >= 0.03 m required.
%   Neither set may exist before this call, and neither feeds back into training.
    here = fileparts(mfilename('fullpath')); runDir = fullfile(here,'results',runName);
    frozen = fullfile(runDir,'frozen_policy.mat');
    assert(isfile(frozen),'Freeze a policy first (frozen_policy.mat).');
    out = fullfile(runDir,'final_test.mat');
    assert(~isfile(out),'The final test was already run for this policy.');
    d = load(frozen); nets = d.nets;
    projectRoot = fileparts(fileparts(here)); addpath(projectRoot);
    environmentMode = "training"; %#ok<NASGU>
    run(fullfile(projectRoot,'Scripts','create_rl_environment.m'));
    template = td3FixedTemplate(struct());               % shared reward, unchanged
    A = sample(initialState,cfg.evalSeed,cfg.numEvalCases,0);
    B = sample(initialState,cfg.evalSeed,cfg.numEvalCases,0.03);

    files = dir(fullfile(here,'results','banks','*.mat')); used = [];
    for f = files.', b = load(fullfile(f.folder,f.name)); used = [used b.bank(1:b.n)]; end %#ok<AGROW>
    U = [cat(1,used.q) [used.target].']; T = [cat(1,A.q) [A.target].'; cat(1,B.q) [B.target].'];
    nearest = arrayfun(@(k) min(max(abs(U-T(k,:)),[],2)),1:size(T,1));
    assert(~any(ismember(T,U,'rows')) && min(nearest)>1e-3,'TD3:Leakage','Test scene seen before.');
    fprintf('LEAKAGE CHECK: 0 of %d test scenes in %d used scenes; closest differs by %.3f.\n', ...
        size(T,1),size(U,1),min(nearest));

    t = tic; resultsA = rolloutTD3(nets,A,template); secondsA = toc(t);
    resultsB = rolloutTD3(nets,B,template);
    agent = exportTD3Agent(nets);
    fx = isfield(nets,"features") && nets.features;
    toolbox = evaluateTD3Agent(td3ReplayEnv(A,template,fx),agent,NumEpisodes=numel(A));
    agreement = nnz(toolbox.FailureCode==resultsA.Code);
    fprintf('rlTD3Agent export: %d/%d identical outcomes.\n',agreement,numel(A));
    show('A shared environment',resultsA); show('B start clearance >= 0.03 m',resultsB);
    fprintf('Set A wall time %.1f s\n',secondsA);
    save(out,'A','B','resultsA','resultsB','toolbox','secondsA','nearest');
    save(fullfile(runDir,'td3_agent.mat'),'agent');
    writetable(resultsA,fullfile(runDir,'test_A_shared.csv'));
    writetable(resultsB,fullfile(runDir,'test_B_clearance003.csv'));
end
function bank = sample(state,seed,count,minClear)
    rng(seed,'twister'); bank = [];
    while numel(bank) < count
        [~,s] = environment.main.resetEpisodeWithRetries(state);
        if min(s.obstacleClearances) < minClear, continue; end
        bank = [bank struct('q',s.q,'target',s.target,'center',s.obstacle.Pose(1:3,4), ...
            'radius',s.obstacle.Radius)]; %#ok<AGROW>
    end
end
function show(name,T)
    fprintf(['TEST %s: %d/%d success, %d collisions, %d joint limits, %d timeouts, ' ...
        'final error %.4f +/- %.4f m, median steps %.0f\n'],name,nnz(T.Code==0),height(T), ...
        nnz(T.Code==3),nnz(T.Code==2),nnz(T.Code==4),mean(T.Error),std(T.Error),median(T.Steps));
end
