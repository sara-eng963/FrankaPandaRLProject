function state = td3FixedTemplate(rewardOverrides)
%TD3FIXEDTEMPLATE Shared environment state without reset randomization.
    projectRoot = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    addpath(projectRoot);
    environmentMode = "training"; %#ok<NASGU>
    run(fullfile(projectRoot,'Scripts','create_rl_environment.m'));
    state = initialState;
    random = {'startJointRanges','ikSolver','obstacleFractionRange','obstacleOffsetRange', ...
        'obstacleRadiusRange','obstacleSamplingMode','armSamplingProbability', ...
        'armSweepFractions','maxObstacleAttempts','rrt'};
    state.params = rmfield(state.params,intersect(random,fieldnames(state.params)));
    for f = fieldnames(rewardOverrides).', state.params.reward.(f{1}) = rewardOverrides.(f{1}); end
end
