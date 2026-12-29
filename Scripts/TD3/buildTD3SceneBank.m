function buildTD3SceneBank(outFile, kind, split, count, streamIndex)
%BUILDTD3SCENEBANK Sample scenes from the UNCHANGED shared environment.
%   kind  "full"  : shared randomized task (start, target, sphere, RRT-checked)
%         "reach" : shared start/target sampling, sphere parked behind the base
%   split "train" -> base seed 2026, "validation" -> base seed 2028.
%   "test" is refused here: seed 2027 is opened only by finalTestTD3, after
%   the policy has been frozen. Each stream is an independent Threefry stream.
%   The start clearance is stored so callers can require e.g. >= 0.03 m.
    arguments
        outFile (1,1) string
        kind (1,1) string {mustBeMember(kind,["full","reach"])}
        split (1,1) string {mustBeMember(split,["train","validation"])}
        count (1,1) double
        streamIndex (1,1) double
    end
    seeds = struct('train',2026,'validation',2028);
    seed = seeds.(split);
    projectRoot = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    addpath(projectRoot);
    environmentMode = "training"; %#ok<NASGU>
    run(fullfile(projectRoot,'Scripts','create_rl_environment.m'));
    assert(seed ~= cfg.evalSeed,'The reserved test seed cannot be used here.');
    RandStream.setGlobalStream(RandStream.create('Threefry','NumStreams',64, ...
        'StreamIndices',streamIndex,'Seed',seed));

    state = initialState;
    if kind=="reach"
        drop = {'obstacleFractionRange','obstacleOffsetRange','obstacleRadiusRange', ...
            'obstacleSamplingMode','armSamplingProbability','armSweepFractions', ...
            'maxObstacleAttempts','rrt'};
        state.params = rmfield(state.params,intersect(drop,fieldnames(state.params)));
        state.params.minTargetDistance = 0.05;
    end
    bank = repmat(struct('q',[],'target',[],'center',[],'radius',[], ...
        'startClearance',[],'distance',[]),1,count);
    n = 0; tStart = tic;
    while n < count
        if kind=="full"
            try
                [~,s] = environment.main.resetEpisodeWithRetries(state);
            catch err
                if contains(err.identifier,'Exhausted'), continue; end
                rethrow(err);
            end
        else
            state.obstacle = collisionSphere(0.03+0.03*rand);
            state.obstacle.Pose = trvec2tform([-0.9+0.3*rand, -0.3+0.6*rand, 0.15+0.45*rand]);
            [~,s,status] = environment.main.resetFunction(state);
            if ~status.success, continue; end
        end
        n = n+1;
        bank(n) = struct('q',s.q,'target',s.target,'center',s.obstacle.Pose(1:3,4), ...
            'radius',s.obstacle.Radius,'startClearance',min(s.obstacleClearances), ...
            'distance',norm(s.target-s.pEE));
        if mod(n,50)==0
            fprintf('%s %s stream %d: %d/%d scenes, %.0f s\n',split,kind,streamIndex,n,count,toc(tStart));
            save(outFile,'bank','kind','split','seed','streamIndex','n');
        end
    end
    save(outFile,'bank','kind','split','seed','streamIndex','n');
    fprintf('BANK COMPLETE %s\n',outFile);
end
