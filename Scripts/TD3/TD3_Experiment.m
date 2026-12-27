function result = TD3_Experiment(options)
%TD3_EXPERIMENT Set up the shared Franka Panda environment for TD3.
%   result = TD3_Experiment() uses randomized scenarios and setup seed 2026.
%   result = TD3_Experiment(EnvironmentMode="diagnostic", Seed=7) uses
%   the shared fixed fixture. The seed covers environment construction,
%   including its automatic validation reset and step. The caller's RNG
%   state is restored when setup exits.
%   MaxScenarioAttempts sets the bounded randomized reset retry limit.
%
%   result.env, result.obsInfo, and result.actInfo expose the environment
%   and its specs. result.cfg contains the shared robot and task settings.
%   result.environmentMode and result.seed record the setup options.

    arguments
        options.EnvironmentMode (1,1) string {mustBeMember(options.EnvironmentMode, ["training", "diagnostic"])} = "training"
        options.Seed (1,1) double {mustBeInteger, mustBeInRange(options.Seed, 0, 4294967295)} = 2026
        options.MaxScenarioAttempts (1,1) double {mustBeFinite, mustBeInteger, mustBePositive} = 10
    end

    scriptsDirectory = fileparts(fileparts(mfilename("fullpath")));
    callerRng = rng;
    restoreRng = onCleanup(@() rng(callerRng));
    rng(options.Seed, "twister");

    environmentMode = options.EnvironmentMode;
    environmentMaxScenarioAttempts = options.MaxScenarioAttempts;
    run(fullfile(scriptsDirectory, "create_rl_environment.m"));

    result = struct( ...
        'env', env, ...
        'obsInfo', getObservationInfo(env), ...
        'actInfo', getActionInfo(env), ...
        'cfg', cfg, ...S
        'environmentMode', environmentMode, ...
        'seed', options.Seed);
end
