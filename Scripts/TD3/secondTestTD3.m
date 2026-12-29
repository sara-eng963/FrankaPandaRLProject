function secondTestTD3(stage,part,seed,count,outDir)
%SECONDTESTTD3 One-time test on new scenes (seed 2029), after the seed-2027 result was known.
%   secondTestTD3("sample",k)  builds scenes for part k (independent stream k, shared generator).
%   secondTestTD3("run")       tests <outDir>/frozen_policy.mat once on all parts.
%   finalTestTD3.m (seed 2027) stays the official test and is not changed.
    arguments
        stage (1,1) string {mustBeMember(stage,["sample","run"])}
        part (1,1) double = 1
        seed (1,1) double = 2029
        count (1,1) double = 25
        outDir (1,1) string = fullfile(fileparts(mfilename('fullpath')),"results","test_2029")
    end
    here = fileparts(mfilename('fullpath')); projectRoot = fileparts(fileparts(here)); addpath(projectRoot);
    assert(~ismember(seed,[2026 2027 2028]),'This seed is already used.');
    assert(isfile(fullfile(outDir,'frozen_policy.mat')),'Freeze a policy first.');
    if stage=="sample"
        out = fullfile(outDir,"scenes_"+part+".mat"); assert(~isfile(out),'These scenes already exist.');
        environmentMode = "training"; %#ok<NASGU>
        run(fullfile(projectRoot,'Scripts','create_rl_environment.m'));
        RandStream.setGlobalStream(RandStream.create('Threefry','NumStreams',64,'StreamIndices',part,'Seed',seed));
        bank = [];
        while numel(bank) < count
            [~,s] = environment.main.resetEpisodeWithRetries(initialState);   % unmodified, no filter
            bank = [bank struct('q',s.q,'target',s.target,'center',s.obstacle.Pose(1:3,4), ...
                'radius',s.obstacle.Radius,'startClearance',min(s.obstacleClearances))]; %#ok<AGROW>
        end
        save(out,'bank','seed','part'); fprintf('SCENES part %d: %d\n',part,numel(bank)); return
    end
    out = fullfile(outDir,'second_test.mat'); assert(~isfile(out),'This test was already run.');
    d = load(fullfile(outDir,'frozen_policy.mat')); nets = d.nets; template = td3FixedTemplate(struct());
    A = readBanks(fullfile(outDir,'scenes_*.mat')); used = readBanks(fullfile(here,'results','banks','*.mat'));
    old = load(fullfile(here,'FINAL_83_percent','final_test.mat'));
    U = [cat(1,used.q) [used.target].'; cat(1,old.A.q) [old.A.target].'; cat(1,old.B.q) [old.B.target].'];
    T = [cat(1,A.q) [A.target].'];
    nearest = arrayfun(@(k) min(max(abs(U-T(k,:)),[],2)),1:size(T,1));
    assert(size(unique(T,'rows'),1)==size(T,1) && min(nearest)>1e-3,'TD3:Leakage','Scene seen before.');
    fprintf('LEAKAGE CHECK: 0 of %d test scenes in %d used scenes; closest differs by %.3f.\n',size(T,1),size(U,1),min(nearest));
    results = rolloutTD3(nets,A,template); clear3 = [A.startClearance].' >= 0.03;
    save(out,'A','results','nearest','clear3'); writetable(results,fullfile(outDir,'second_test.csv'));
    fprintf(['SECOND TEST: %d/%d success (%d/%d with start clearance >= 0.03 m), %d collisions, %d joint limits, ' ...
        '%d timeouts, final error %.4f +/- %.4f m, median steps %.0f\n'],nnz(results.Code==0),height(results), ...
        nnz(results.Code==0&clear3),nnz(clear3),nnz(results.Code==3),nnz(results.Code==2),nnz(results.Code==4), ...
        mean(results.Error),std(results.Error),median(results.Steps));
end
function bank = readBanks(pattern)
    f = dir(pattern); assert(~isempty(f)); bank = [];
    for k = 1:numel(f)
        b = load(fullfile(f(k).folder,f(k).name)); x = b.bank;
        if isfield(b,'n'), x = x(1:b.n); end
        for g = setdiff(fieldnames(x),{'q','target','center','radius','startClearance'}).', x = rmfield(x,g{1}); end
        bank = [bank x]; %#ok<AGROW>
    end
end
