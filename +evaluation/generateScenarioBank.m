function scenarios = generateScenarioBank(sourceEnv, count, seed)
%GENERATESCENARIOBANK Freeze the public inputs of each validated reset.
%   The reset may use IK/RRT to validate a case. Its solution and route are
%   deliberately excluded from the saved bank.
    arguments
        sourceEnv (1,1) rl.env.rlFunctionEnv
        count (1,1) double {mustBeInteger,mustBePositive}
        seed (1,1) double {mustBeInteger,mustBeInRange(seed,0,4294967295)}
    end
    callerRng = rng;
    restoreRng = onCleanup(@() rng(callerRng));
    rng(seed,'twister');
    sampleScenario = sourceEnv.ResetFcn;
    scenarios = repmat(struct('q',[],'target',[],'center',[],'radius',[]),count,1);
    for k = 1:count
        [~, state] = sampleScenario();
        scenarios(k) = struct('q',state.q,'target',state.target, ...
            'center',state.obstacle.Pose(1:3,4),'radius',state.obstacle.Radius);
    end
end
