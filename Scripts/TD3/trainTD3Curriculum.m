function runDirectory = trainTD3Curriculum(options)
%TRAINTD3CURRICULUM Train and validate one stage of the Panda TD3 curriculum.
%   Stages include "reach-varied" and its matched "path-detour-short" task.
%   InitialAgent loads a saved TD3 agent. Start from a plain bootstrap.mat
%   when fitting a new anchor. BootstrapCases sets the number of verified
%   training-only expert paths used for optional actor initialization.
%   The validation bank is frozen with a different seed before training.
%   best.mat ranks the online checkpoints. bootstrap.mat records warm start.
%   CriticWarmupSteps can hold the actor fixed for an initial training block.
%   ResidualScale bounds online actor corrections around the starting policy.
%   DistantReachCheckpoint preserves a fitted reaching actor on distant
%   sphere cases. NearObstacleWeight applies during the optional warm start.

    arguments
        options.Stage (1,1) string {mustBeMember(options.Stage, ...
            ["reach", "reach-varied", "detour", "detour-wide", "path-detour", ...
            "path-detour-short", "p25", "p50", "p100"])} = "reach"
        options.StepBudget (1,1) double {mustBeFinite, mustBeInteger, mustBePositive} = 20000
        options.EvaluateEvery (1,1) double {mustBeFinite, mustBeInteger, mustBePositive} = 4000
        options.ValidationCases (1,1) double {mustBeFinite, mustBeInteger, mustBePositive} = 20
        options.BootstrapCases (1,1) double {mustBeFinite, mustBeInteger, mustBeNonnegative} = 64
        options.BootstrapEpochs (1,1) double {mustBeFinite, mustBeInteger, mustBePositive} = 40
        options.NearObstacleWeight (1,1) double {mustBeFinite, mustBeNonnegative} = 0
        options.CriticWarmupSteps (1,1) double {mustBeFinite, mustBeInteger, mustBeNonnegative} = 0
        options.ActorLearnRate (1,1) double {mustBeFinite, mustBePositive} = 1e-4
        options.PolicyUpdateFrequency (1,1) double {mustBeFinite, mustBeInteger, mustBePositive} = 2
        options.ResidualScale (1,1) double {mustBeInRange(options.ResidualScale, 0, 0.5)} = 0
        options.TrainSeed (1,1) double {mustBeInteger, mustBeInRange(options.TrainSeed, 0, 4294967295)} = 3100
        options.BootstrapSeed (1,1) double {mustBeInteger, mustBeInRange(options.BootstrapSeed, 0, 4294967295)} = 3101
        options.ValidationSeed (1,1) double {mustBeInteger, mustBeInRange(options.ValidationSeed, 0, 4294967295)} = 3102
        options.InitialAgent (1,1) string = ""
        options.DistantReachCheckpoint (1,1) string = ""
        options.OutputRoot (1,1) string = ""
    end

    seeds = [options.TrainSeed, options.BootstrapSeed, options.ValidationSeed];
    assert(numel(unique(seeds)) == numel(seeds) && ~any(seeds == 2027), ...
        'TD3:CurriculumSeeds', 'Use distinct training, bootstrap and validation seeds outside the original held-out seed.');
    hasObstacle = ~startsWith(options.Stage, "reach");
    assert(hasObstacle || options.DistantReachCheckpoint == "", 'TD3:DistantReachStage', ...
        'Select an obstacle stage when supplying a distant reaching checkpoint.');
    callerRng = rng;
    restoreRng = onCleanup(@() rng(callerRng));
    rng(options.TrainSeed, "twister");

    runDirectory = reserveRun(options.OutputRoot, options.Stage);
    fprintf('TD3 curriculum run: %s\n', runDirectory);
    fprintf('Stage %s. Interaction cap: %d. Validation cases: %d.\n', ...
        options.Stage, options.StepBudget, options.ValidationCases);

    [trainingEnv, ~, setup] = createTD3Curriculum(Stage=options.Stage, Seed=options.TrainSeed);
    horizon = setup.cfg.maxSteps;
    assert(options.CriticWarmupSteps == 0 || options.CriticWarmupSteps + horizon < options.StepBudget, ...
        'TD3:CurriculumWarmupBudget', 'Reserve training interactions for actor updates after the critic warm-up.');
    [validationEnv, validationBank] = createTD3Curriculum(Stage=options.Stage, ...
        Seed=options.ValidationSeed, NumCases=options.ValidationCases);
    pairedEnv = [];
    if hasObstacle
        pairedBank = validationBank;
        for index = 1:numel(pairedBank)
            pairedBank(index).center = [3;3;3];
        end
        pairedEnv = createTD3EvaluationEnvironment(trainingEnv, Scenarios=pairedBank);
    end

    if strlength(options.InitialAgent) > 0
        startingPoint = load(options.InitialAgent, 'agent');
        agent = startingPoint.agent;
        assert(isa(agent, 'rl.agent.rlTD3Agent'), 'TD3:CurriculumAgent', 'Expected a saved TD3 agent.');
    else
        agent = createTD3Agent(getObservationInfo(trainingEnv), getActionInfo(trainingEnv));
        configurePilot(agent, setup.cfg.dt);
    end
    agent.AgentOptions.ActorOptimizerOptions.LearnRate = options.ActorLearnRate;
    agent.AgentOptions.PolicyUpdateFrequency = options.PolicyUpdateFrequency;
    configuration = options;
    agentOptions = agent.AgentOptions;
    save(fullfile(runDirectory, 'configuration.mat'), 'configuration', 'agentOptions', 'validationBank');

    [initial, initialMetrics] = validatePolicy(validationEnv, pairedEnv, agent, options, 0, "initial");
    save(fullfile(runDirectory, 'initial.mat'), 'agent', 'initial', 'initialMetrics', '-v7.3');
    bootstrapReport = [];
    if options.BootstrapCases > 0
        [expertEnv, expertBank] = createTD3Curriculum(Stage=options.Stage, ...
            Seed=options.BootstrapSeed, NumCases=options.BootstrapCases);
        if hasObstacle
            pairCount = ceil(numel(expertBank)/2);
            if startsWith(options.Stage, "detour")
                pairCount = ceil(numel(expertBank)/4);
            end
            [expertBank, directCount] = addTD3DistantDemonstrations( ...
                expertBank, expertEnv.Info, NumPairs=pairCount);
            expertEnv = createTD3EvaluationEnvironment(expertEnv, Scenarios=expertBank);
            fprintf('Added %d paired distant-sphere demonstrations with %d direct routes.\n', ...
                pairCount, directCount);
        end
        bootstrapReport = bootstrapTD3Actor(agent, expertEnv, expertBank, ...
            Seed=options.BootstrapSeed, Epochs=options.BootstrapEpochs, ...
            NearObstacleWeight=options.NearObstacleWeight);
        [warm, warmMetrics] = validatePolicy(validationEnv, pairedEnv, agent, options, 0, "bootstrap");
        save(fullfile(runDirectory, 'bootstrap.mat'), 'agent', 'bootstrapReport', 'warm', 'warmMetrics', '-v7.3');
    end

    if options.ResidualScale > 0
        anchorReport = anchorTD3Actor(agent, ResidualScale=options.ResidualScale);
        [anchored, anchorMetrics] = validatePolicy(validationEnv, pairedEnv, agent, options, 0, "anchor");
        save(fullfile(runDirectory, 'anchor.mat'), 'agent', 'anchorReport', 'anchored', 'anchorMetrics', '-v7.3');
    end

    if options.DistantReachCheckpoint ~= ""
        reaching = load(options.DistantReachCheckpoint,'agent');
        branchReport = addTD3DistantReachPolicy(agent, reaching.agent);
        [branched, branchMetrics] = validatePolicy(validationEnv, pairedEnv, agent, options, 0, "distant-branch");
        save(fullfile(runDirectory, 'distant-branch.mat'), 'agent', 'branchReport', 'branched', 'branchMetrics', '-v7.3');
    end

    trainOpts = rlTrainingOptions(MaxEpisodes=options.StepBudget, MaxStepsPerEpisode=horizon, ...
        StopTrainingCriteria="GlobalStepCount", StopTrainingValue=options.StepBudget, ...
        SaveAgentCriteria="none", UseParallel=false, Plots="none", Verbose=true);
    trainOpts.SimulationStorageType = "none";
    totalSteps = 0;
    stats = [];
    bestScore = [-Inf, -Inf, -Inf, -Inf];
    history = struct([]);
    while totalSteps < options.StepBudget
        remaining = options.StepBudget - totalSteps;
        criticOnly = totalSteps < options.CriticWarmupSteps;
        finalBlock = ~criticOnly && remaining <= options.EvaluateEvery + horizon - 1;
        if criticOnly
            agent.AgentOptions.PolicyUpdateFrequency = options.StepBudget + 1;
            trainOpts.StopTrainingValue = options.CriticWarmupSteps;
            phase = "critic-warmup";
        elseif finalBlock
            % The stop criterion is checked after an episode. Reserve room
            % for that final episode to keep the total within StepBudget.
            trainOpts.MaxStepsPerEpisode = min(horizon, remaining);
            trainOpts.StopTrainingValue = options.StepBudget - trainOpts.MaxStepsPerEpisode + 1;
        else
            trainOpts.StopTrainingValue = totalSteps + options.EvaluateEvery;
        end
        if ~criticOnly
            agent.AgentOptions.PolicyUpdateFrequency = options.PolicyUpdateFrequency;
            phase = "online";
        end
        fprintf('Starting %s TD3 block at %d interactions, stop threshold %d.\n', ...
            phase, totalSteps, trainOpts.StopTrainingValue);
        if isempty(stats)
            stats = train(agent, trainingEnv, trainOpts);
        else
            stats.TrainingOptions = trainOpts;
            stats = train(agent, trainingEnv, stats);
        end
        newTotal = stats.TotalAgentSteps(end);
        assert(newTotal > totalSteps && newTotal <= options.StepBudget, ...
            'TD3:CurriculumBudget', 'TD3 did not advance within the interaction cap.');
        totalSteps = newTotal;
        episodes = table(stats.EpisodeIndex(:), stats.EpisodeSteps(:), ...
            stats.TotalAgentSteps(:), stats.EpisodeReward(:), ...
            'VariableNames', {'Episode', 'Steps', 'TotalSteps', 'Return'});
        trainingRng = rng;
        save(fullfile(runDirectory, sprintf('Agent%06d.mat', totalSteps)), ...
            'agent', 'stats', 'episodes', 'trainingRng', '-v7.3');

        [validation, metrics, score] = validatePolicy(validationEnv, pairedEnv, agent, options, totalSteps, phase);
        entry = struct('steps', totalSteps, 'metrics', metrics, 'validation', validation);
        history = [history; entry]; %#ok<AGROW>
        if ~criticOnly && isBetter(score, bestScore)
            bestScore = score;
            save(fullfile(runDirectory, 'best.mat'), 'agent', 'metrics', 'validation', 'configuration', '-v7.3');
        end
        save(fullfile(runDirectory, 'progress.mat'), 'history', 'episodes', 'initialMetrics', 'bootstrapReport');
        if (~criticOnly && metrics.passed) || finalBlock
            break;
        end
    end

    save(fullfile(runDirectory, 'final.mat'), 'agent', 'history', 'episodes', 'configuration', '-v7.3');
    fprintf('Curriculum stage %s completed at %d interactions. Promotion gate: %d.\n', ...
        options.Stage, totalSteps, history(end).metrics.passed);
end

function configurePilot(agent, sampleTime)
    opts = agent.AgentOptions;
    opts.SampleTime = sampleTime;
    opts.ExperienceBufferLength = 100000;
    opts.NumWarmStartSteps = 512;
    opts.MiniBatchSize = 128;
    opts.LearningFrequency = 1;
    opts.MaxMiniBatchPerEpoch = 1;
    for index = 1:numel(opts.CriticOptimizerOptions)
        opts.CriticOptimizerOptions(index).LearnRate = 3e-4;
    end
    opts.ExplorationModel.StandardDeviation = 0.12;
    opts.TargetPolicySmoothModel.StandardDeviation = 0.20;
    opts.InfoToSave = struct('Optimizer', true, 'PolicyState', true, 'Target', true, 'ExperienceBuffer', true);
    agent.AgentOptions = opts;
end

function [validation, metrics, score] = validatePolicy(env, pairedEnv, agent, options, steps, phase)
    count = options.ValidationCases;
    [active, diagnostics] = evaluateTD3Agent(env, agent, NumEpisodes=count, Seed=options.ValidationSeed);
    validation = struct('active', active, 'diagnostics', diagnostics, 'paired', table());
    metrics = struct('phase', phase, 'steps', steps, 'active', summarize(active), 'paired', [], 'passed', false);
    combinedSuccess = metrics.active.successes;
    combinedFailures = metrics.active.constraints;
    pairedPass = true;
    if ~isempty(pairedEnv)
        validation.paired = evaluateTD3Agent(pairedEnv, agent, NumEpisodes=count, Seed=options.ValidationSeed);
        metrics.paired = summarize(validation.paired);
        combinedSuccess = min(combinedSuccess, metrics.paired.successes);
        combinedFailures = combinedFailures + metrics.paired.constraints;
        pairedPass = passes(metrics.paired, count);
        fprintf('%s at %d interactions, paired distant sphere: %d/%d successes, %d constraint failures.\n', ...
            phase, steps, metrics.paired.successes, count, metrics.paired.constraints);
    end
    metrics.passed = passes(metrics.active, count) && pairedPass;
    score = [combinedSuccess, metrics.active.successes, -combinedFailures, -metrics.active.medianDistance];
    fprintf('%s at %d interactions: %d/%d successes, %d collisions, %d joint limits, median error %.3f m, saturation %.1f%%. Gate: %d.\n', ...
        phase, steps, metrics.active.successes, count, metrics.active.collisions, ...
        metrics.active.jointLimits, metrics.active.medianDistance, 100*mean(diagnostics.SaturationFraction), metrics.passed);
end

function metrics = summarize(results)
    metrics = struct('successes', nnz(results.Success), 'collisions', nnz(results.FailureCode == 3), ...
        'jointLimits', nnz(results.FailureCode == 2), 'medianDistance', median(results.FinalDistance_m));
    metrics.constraints = nnz(ismember(results.FailureCode, [1, 2, 3]));
end

function flag = passes(metrics, count)
    flag = metrics.successes >= ceil(0.8 * count) && metrics.constraints <= floor(0.1 * count);
end

function flag = isBetter(score, best)
    firstChange = find(score ~= best, 1);
    flag = ~isempty(firstChange) && score(firstChange) > best(firstChange);
end

function directory = reserveRun(outputRoot, stage)
    if strlength(outputRoot) == 0
        root = fileparts(fileparts(fileparts(mfilename("fullpath"))));
        outputRoot = fullfile(root, "Training_Results", "TD3", "Curriculum");
    end
    if ~isfolder(outputRoot)
        [created, detail] = mkdir(outputRoot);
        assert(created, 'TD3:CurriculumDirectory', 'Cannot create run root: %s', detail);
    end
    stamp = string(datetime('now', TimeZone='UTC', Format='yyyyMMdd_HHmmss_SSS'));
    directory = fullfile(outputRoot, stage + "_" + stamp);
    reservation = java.io.File(char(directory));
    assert(reservation.mkdir(), 'TD3:CurriculumDirectory', 'Cannot reserve run directory %s.', directory);
end
