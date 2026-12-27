function td3_supervisor_job(requestPath)
%TD3_SUPERVISOR_JOB Execute one supervisor request in a separate MATLAB session.

    request = jsondecode(fileread(requestPath));
    jobDirectory = fileparts(requestPath);
    addpath(fullfile(request.projectRoot, 'Scripts', 'TD3'));
    set(groot, 'defaultFigureVisible', 'off');
    original = load(fullfile(request.originalRun, 'initial.mat'), 'configuration');
    configuration = original.configuration;

    if strcmp(request.mode, 'heldout')
        data = load(request.checkpointPaths{1}, 'agent');
        result = evaluateHeldout(data.agent, request.originalRun, jobDirectory, configuration);
        writeResult(jobDirectory, result);
        return;
    end

    [agent, stats, checkpointPath] = loadCheckpoint(request.checkpointPaths);
    result = struct('checkpoint', checkpointPath, 'episode', stats.EpisodeIndex(end), ...
        'totalSteps', stats.TotalAgentSteps(end));

    switch request.mode
        case 'validate'
            result.validation = evaluateValidation(agent, request, jobDirectory, 'validation');
        case {'recover', 'trial'}
            result = continueTraining(agent, stats, result, request, jobDirectory, configuration);
        otherwise
            error('TD3:SupervisorMode', 'Unknown supervisor mode: %s.', request.mode);
    end
    writeResult(jobDirectory, result);
end

function [agent, stats, checkpointPath] = loadCheckpoint(paths)
    for index = 1:numel(paths)
        checkpointPath = paths{index};
        try
            loaded = load(checkpointPath, 'saved_agent', 'savedAgentResult');
            agent = loaded.saved_agent;
            stats = loaded.savedAgentResult;
            assert(isscalar(agent) && isa(agent, 'rl.agent.rlTD3Agent') && ...
                all(structfun(@logical, agent.AgentOptions.InfoToSave)) && ...
                agent.ExperienceBuffer.Length > 0 && ~agent.AgentOptions.ResetExperienceBufferBeforeTraining, ...
                'Checkpoint does not retain a resumable TD3 agent and replay.');
            assert(~isempty(stats.EpisodeIndex) && stats.TotalAgentSteps(end) > 0 && ...
                strcmpi(stats.TrainingOptions.StopTrainingCriteria, 'GlobalStepCount'), ...
                'Checkpoint training history is incomplete.');
            fprintf('Loaded checkpoint %s at episode %d, %d interactions, %d replay entries.\n', ...
                checkpointPath, stats.EpisodeIndex(end), stats.TotalAgentSteps(end), agent.ExperienceBuffer.Length);
            return;
        catch cause
            fprintf(2, 'Unable to load %s: %s\n', checkpointPath, cause.message);
        end
    end
    error('TD3:SupervisorCheckpoint', 'No requested checkpoint could be loaded.');
end

function result = continueTraining(agent, stats, result, request, jobDirectory, configuration)
    isTrial = strcmp(request.mode, 'trial');
    startSteps = result.totalSteps;
    target = configuration.stepBudget;
    opts = stats.TrainingOptions;

    if isTrial
        result.before = evaluateValidation(agent, request, jobDirectory, 'before');
        agentOptions = agent.AgentOptions;
        switch request.preset
            case 'lower-exploration'
                agentOptions.ExplorationModel.StandardDeviation = 0.18;
            case 'higher-discount'
                agentOptions.DiscountFactor = 0.995;
            otherwise
                error('TD3:SupervisorPreset', 'Unknown trial preset: %s.', request.preset);
        end
        agent.AgentOptions = agentOptions;
        % GlobalStepCount is checked at episode end. Reserve room for the
        % last full episode so the actual interaction cap is never exceeded.
        validateattributes(request.trialBudget, {'double'}, {'scalar','integer','positive','<=',20000});
        opts.MaxStepsPerEpisode = min(opts.MaxStepsPerEpisode, request.trialBudget);
        target = startSteps + request.trialBudget - opts.MaxStepsPerEpisode + 1;
        opts.MaxEpisodes = max(opts.MaxEpisodes, stats.EpisodeIndex(end) + request.trialBudget);
    end

    assert(startSteps < target, 'Checkpoint has already reached the training target.');
    rng(request.trainingSeed, 'twister');
    % Keep the same sampled mode and feasibility checks across more attempts.
    setup = TD3_Experiment(EnvironmentMode="training", Seed=configuration.trainingSeed, MaxScenarioAttempts=40);
    checkpointDirectory = fullfile(jobDirectory, 'checkpoints');
    mkdir(checkpointDirectory);
    opts.StopTrainingValue = target;
    opts.SaveAgentDirectory = checkpointDirectory;
    opts.SaveAgentValue = 10;
    opts.Plots = "none";
    opts.Verbose = true;
    stats.TrainingOptions = opts;
    fprintf('Training from %d interactions toward %d. Reset attempt limit: %d.\n', ...
        startSteps, target, setup.env.Info.params.maxScenarioAttempts);
    stats = train(agent, setup.env, stats);
    result.finalEpisode = stats.EpisodeIndex(end);
    result.finalSteps = stats.TotalAgentSteps(end);
    assert(result.finalSteps > startSteps, 'Training did not advance past the checkpoint.');
    if isTrial
        assert(result.finalSteps - startSteps <= request.trialBudget, 'Trial exceeded its interaction cap.');
    end
    episodes = table(stats.EpisodeIndex(:), stats.EpisodeSteps(:), stats.TotalAgentSteps(:), ...
        stats.EpisodeReward(:), 'VariableNames', {'Episode','Steps','TotalSteps','Return'});
    trainingRng = rng;
    save(fullfile(jobDirectory, 'final.mat'), 'agent', 'episodes', 'configuration', 'trainingRng', '-v7.3');

    if isTrial
        result.after = evaluateValidation(agent, request, jobDirectory, 'after');
    else
        result.heldout = evaluateHeldout(agent, request.originalRun, jobDirectory, configuration);
    end
end

function metrics = evaluateValidation(agent, request, jobDirectory, name)
    if isfile(request.validationBank)
        bank = load(request.validationBank, 'scenarios');
        scenarios = bank.scenarios;
        setup = TD3_Experiment(EnvironmentMode="diagnostic");
        evaluationEnv = createTD3EvaluationEnvironment(setup.env, Scenarios=scenarios);
    else
        setup = TD3_Experiment(EnvironmentMode="training", Seed=request.validationSeed);
        [evaluationEnv, scenarios] = createTD3EvaluationEnvironment(setup.env, ...
            NumCases=request.validationCases, Seed=request.validationSeed);
        temporaryBank = [request.validationBank '.tmp'];
        save(temporaryBank, 'scenarios', '-mat');
        movefile(temporaryBank, request.validationBank);
    end
    fprintf('Evaluating %d validation cases (%s).\n', numel(scenarios), name);
    results = evaluateTD3Agent(evaluationEnv, agent, NumEpisodes=numel(scenarios), Seed=request.validationSeed);
    save(fullfile(jobDirectory, [name '.mat']), 'results');
    metrics = summarize(results);
end

function report = evaluateHeldout(agent, originalDirectory, jobDirectory, configuration)
    original = load(fullfile(originalDirectory, 'initial.mat'), 'scenarios', 'baseline');
    scenarios = original.scenarios;
    baseline = original.baseline;
    setup = TD3_Experiment(EnvironmentMode="diagnostic");
    evaluationEnv = createTD3EvaluationEnvironment(setup.env, Scenarios=scenarios);
    finalEvaluation = evaluateTD3Agent(evaluationEnv, agent, NumEpisodes=numel(scenarios), ...
        Seed=configuration.evaluationSeed);
    save(fullfile(jobDirectory, 'evaluation.mat'), 'baseline', 'finalEvaluation', 'scenarios');
    report = struct('initial', summarize(baseline), 'final', summarize(finalEvaluation));
end

function metrics = summarize(results)
    metrics = struct('cases', height(results), 'successes', nnz(results.Success), ...
        'collisions', nnz(results.FailureCode == 3), 'jointLimits', nnz(results.FailureCode == 2), ...
        'timeouts', nnz(results.FailureCode == 4), 'medianDistance', median(results.FinalDistance_m));
end

function writeResult(directory, result)
    target = fullfile(directory, 'result.json');
    temporary = [target '.tmp'];
    file = fopen(temporary, 'wt');
    assert(file >= 0, 'Cannot open job result file.');
    cleanup = onCleanup(@() fclose(file));
    fprintf(file, '%s\n', jsonencode(result, PrettyPrint=true));
    clear cleanup;
    movefile(temporary, target);
end
