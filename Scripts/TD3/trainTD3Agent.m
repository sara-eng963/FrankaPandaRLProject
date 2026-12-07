function runDirectory = trainTD3Agent(options)
%TRAINTD3AGENT Train a fresh TD3 agent in the shared Panda environment.
%   runDirectory = trainTD3Agent() uses the project step target and starts
%   training explicitly. Each run saves its initial agent, frozen evaluation
%   cases, periodic checkpoints, final agent, and pre/post evaluation.
%   StepBudget sets the target checked at the end of each episode.
%   A StepBudget or EvaluationCases of zero uses the project default.
%   CheckpointEvery, Seed and OutputRoot can be overridden.

    arguments
        options.StepBudget (1,1) double {mustBeFinite, mustBeInteger, mustBeNonnegative} = 0
        options.EvaluationCases (1,1) double {mustBeFinite, mustBeInteger, mustBeNonnegative} = 0
        options.CheckpointEvery (1,1) double {mustBeFinite, mustBeInteger, mustBePositive} = 50
        options.Seed (1,1) double {mustBeInteger, mustBeInRange(options.Seed, 0, 4294967295)} = 2026
        options.OutputRoot (1,1) string = ""
    end

    callerRng = rng;
    restoreRng = onCleanup(@() rng(callerRng));
    rng(options.Seed, "twister");
    setup = TD3_Experiment(EnvironmentMode="training", Seed=options.Seed);
    assert(options.Seed ~= setup.cfg.evalSeed, 'TD3:TrainingSeed', ...
        'Choose a training seed different from the reserved evaluation seed.');

    stepBudget = options.StepBudget;
    if stepBudget == 0, stepBudget = setup.cfg.budgetSteps; end
    numCases = options.EvaluationCases;
    if numCases == 0, numCases = setup.cfg.numEvalCases; end
    outputRoot = options.OutputRoot;
    if strlength(outputRoot) == 0
        projectRoot = fileparts(fileparts(fileparts(mfilename("fullpath"))));
        outputRoot = fullfile(projectRoot, "Training_Results", "TD3");
    end
    runDirectory = reserveRun(outputRoot);
    fprintf('TD3 run directory: %s\n', runDirectory);

    agent = createTD3Agent(setup.obsInfo, setup.actInfo);
    agent.AgentOptions.SampleTime = setup.cfg.dt;
    agent.AgentOptions.InfoToSave = struct('Optimizer', true, 'PolicyState', true, ...
        'Target', true, 'ExperienceBuffer', true);

    trainingOptions = rlTrainingOptions(MaxEpisodes=stepBudget, ...
        MaxStepsPerEpisode=min(stepBudget, setup.cfg.maxSteps), ...
        StopTrainingCriteria="GlobalStepCount", StopTrainingValue=stepBudget, ...
        SaveAgentCriteria="EpisodeFrequency", SaveAgentValue=options.CheckpointEvery, ...
        SaveAgentDirectory=fullfile(runDirectory, "checkpoints"), ...
        UseParallel=false, Plots="none", Verbose=true);
    configuration = struct('trainingSeed', options.Seed, 'evaluationSeed', setup.cfg.evalSeed, ...
        'stepBudget', stepBudget, 'numEvaluationCases', numCases, ...
        'matlabRelease', version('-release'), 'task', setup.cfg);

    fprintf('Evaluating the initial policy on %d frozen cases.\n', numCases);
    [evaluationEnv, scenarios] = createTD3EvaluationEnvironment(setup.env, ...
        NumCases=numCases, Seed=setup.cfg.evalSeed);
    baseline = evaluateTD3Agent(evaluationEnv, agent, NumEpisodes=numCases, Seed=setup.cfg.evalSeed);
    trainingRng = rng;
    save(fullfile(runDirectory, "initial.mat"), 'agent', 'trainingOptions', ...
        'configuration', 'trainingRng', 'scenarios', 'baseline', '-v7.3');
    fprintf('Initial frozen-case success: %d/%d.\n', nnz(baseline.Success), numCases);

    fprintf('Starting TD3 training with a target of %d interactions.\n', stepBudget);
    stats = train(agent, setup.env, trainingOptions);
    episodes = table(stats.EpisodeIndex(:), stats.EpisodeSteps(:), ...
        stats.TotalAgentSteps(:), stats.EpisodeReward(:), ...
        'VariableNames', {'Episode', 'Steps', 'TotalSteps', 'Return'});
    trainingRng = rng;
    save(fullfile(runDirectory, "final.mat"), 'agent', 'episodes', 'configuration', 'trainingRng', '-v7.3');
    fprintf('Training ended after %d interactions. Evaluating the final policy.\n', episodes.TotalSteps(end));

    finalEvaluation = evaluateTD3Agent(evaluationEnv, agent, NumEpisodes=numCases, Seed=setup.cfg.evalSeed);
    save(fullfile(runDirectory, "evaluation.mat"), 'baseline', 'finalEvaluation', 'scenarios');
    fprintf('Frozen-case success: %d/%d before training, %d/%d after training.\n', ...
        nnz(baseline.Success), numCases, nnz(finalEvaluation.Success), numCases);
end

function runDirectory = reserveRun(outputRoot)
    if ~isfolder(outputRoot)
        [created, message] = mkdir(outputRoot);
        assert(created, 'TD3:OutputRoot', 'Cannot create the output directory: %s', message);
    end
    timestamp = string(datetime('now', 'TimeZone', 'UTC', 'Format', 'yyyyMMdd_HHmmss_SSS'));
    runDirectory = fullfile(outputRoot, "Run_" + timestamp);
    directory = java.io.File(char(runDirectory));
    assert(directory.mkdir(), 'TD3:RunDirectory', 'Cannot reserve the run directory %s.', runDirectory);
end
