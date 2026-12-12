function report = trainTD3WaypointPilot(source, training, development, distant, options)
%TRAINTD3WAYPOINTPILOT Train residual or lookahead TD3 on planned routes.
%   Set LookaheadSteps to run a single lookahead trial. The simulator guard
%   is used for lookahead training and evaluation and for residual training.

    arguments
        source (1,1) rl.env.rlFunctionEnv
        training (1,:) struct
        development (1,:) struct
        distant (1,:) struct
        options.OutputDirectory (1,1) string
        options.ResidualScales (1,:) double {mustBeFinite,mustBePositive,mustBeLessThanOrEqual(options.ResidualScales,1)} = [0.05 0.12]
        options.LookaheadSteps (1,1) double {mustBeFinite,mustBeInteger,mustBeNonnegative} = 0
        options.StepBudget (1,1) double {mustBeFinite,mustBeInteger,mustBePositive} = 1400
        options.CriticWarmupSteps (1,1) double {mustBeFinite,mustBeInteger,mustBeGreaterThanOrEqual(options.CriticWarmupSteps,64)} = 320
        options.MaxMiniBatchPerEpoch (1,1) double {mustBeFinite,mustBeInteger,mustBePositive} = 1
        options.Seed (1,1) double {mustBeInteger,mustBeInRange(options.Seed,0,4294967295)} = 4701
    end

    assert(isfolder(options.OutputDirectory),'TD3:WaypointOutput','Create the pilot output directory first.');
    assert(~isfile(fullfile(options.OutputDirectory,'waypoint-development.mat')), ...
        'TD3:WaypointOutput','Choose an unused pilot output directory.');
    pathExists = arrayfun(@(caseData) ~isempty(caseData.trajectory),training);
    assert(any(pathExists),'TD3:WaypointTrainingBank','No successfully planned training routes.');
    assert(~isempty(development) && numel(development)==numel(distant), ...
        'TD3:WaypointValidation','Provide matched active and distant development cases.');
    horizon = source.Info.params.maxSteps;
    assert(options.CriticWarmupSteps + 2*horizon - 2 < options.StepBudget, ...
        'TD3:WaypointBudget','Allow room for episode overshoot and an online update block.');

    callerRng = rng;
    restoreRng = onCleanup(@() rng(callerRng));
    lookaheadSteps = options.LookaheadSteps;
    useLookahead = lookaheadSteps>0;
    trialScales = options.ResidualScales;
    if useLookahead
        trialScales = 0;
    end
    active = evaluateTD3WaypointPolicy(source,development,LookaheadSteps=lookaheadSteps, ...
        Guard=useLookahead,Seed=options.Seed);
    paired = evaluateTD3WaypointPolicy(source,distant,LookaheadSteps=lookaheadSteps, ...
        Guard=useLookahead,Seed=options.Seed);
    baseline = struct('active',active,'distant',paired,'score',merit(active,paired));
    trials = struct('scale',{},'steps',{},'active',{},'distant',{},'score',{},'checkpoint',{});
    selected = struct('scale',0,'lookaheadSteps',0,'checkpoint',"",'score',baseline.score);
    configuration = options;
    printMetrics("Planner only, active",active);
    printMetrics("Planner only, distant",paired);
    output = fullfile(options.OutputDirectory,'waypoint-development.mat');
    save(output,'baseline','trials','selected','configuration');

    if ~passes(active) || ~passes(paired)
        fprintf('Planner-only baseline missed the paired gate. TD3 training held.\n');
        report = struct('baseline',baseline,'trials',trials,'selected',selected);
        return;
    end
    for index = 1:numel(trialScales)
        scale = trialScales(index);
        label = sprintf('Residual %.2f',scale);
        if useLookahead
            label = sprintf('Lookahead window %d',lookaheadSteps);
        end
        rng(options.Seed,'twister');
        env = createTD3WaypointEnvironment(source,training(pathExists),ResidualScale=scale, ...
            LookaheadSteps=lookaheadSteps,Guard=true,Shuffle=true,Seed=options.Seed);
        agent = createTD3Agent(getObservationInfo(env),getActionInfo(env));
        setZeroOutput(agent);
        agentOptions = agent.AgentOptions;
        agentOptions.ExperienceBufferLength = 20000;
        agentOptions.NumWarmStartSteps = 64;
        agentOptions.MiniBatchSize = 64;
        agentOptions.LearningFrequency = 1;
        agentOptions.NumEpoch = 1;
        agentOptions.MaxMiniBatchPerEpoch = options.MaxMiniBatchPerEpoch;
        agentOptions.ActorOptimizerOptions.LearnRate = 1e-4;
        for critic = 1:numel(agentOptions.CriticOptimizerOptions)
            agentOptions.CriticOptimizerOptions(critic).LearnRate = 3e-4;
        end
        agentOptions.ExplorationModel.StandardDeviation = 0.30;
        agentOptions.TargetPolicySmoothModel.StandardDeviation = 0.15;
        agentOptions.InfoToSave = struct('Optimizer',true,'PolicyState',true,'Target',true,'ExperienceBuffer',true);
        agentOptions.PolicyUpdateFrequency = options.StepBudget*options.MaxMiniBatchPerEpoch + 1;
        agent.AgentOptions = agentOptions;

        trainOptions = rlTrainingOptions(MaxEpisodes=options.StepBudget,MaxStepsPerEpisode=horizon, ...
            StopTrainingCriteria="GlobalStepCount",StopTrainingValue=options.CriticWarmupSteps, ...
            SaveAgentCriteria="none",Plots="none",UseParallel=false,Verbose=true);
        trainOptions.SimulationStorageType = "none";
        fprintf('%s. Critic warm-up threshold %d, up to %d replay batches per step.\n', ...
            label,options.CriticWarmupSteps,options.MaxMiniBatchPerEpoch);
        stats = train(agent,env,trainOptions);
        before = stats.TotalAgentSteps(end);
        beforeParameters = getLearnableParameters(getActor(agent));
        assert(stats.ActorGradientSteps(end)==0 && stats.CriticGradientSteps(end)>0, ...
            'TD3:WaypointWarmup','Warm-up must update the critics without updating the actor.');
        trainOptions.StopTrainingValue = options.StepBudget - horizon + 1;
        agent.AgentOptions.PolicyUpdateFrequency = 4;
        stats.TrainingOptions = trainOptions;
        fprintf('%s. Actor updates enabled after %d interactions.\n',label,before);
        stats = train(agent,env,stats);
        steps = stats.TotalAgentSteps(end);
        afterParameters = getLearnableParameters(getActor(agent));
        assert(steps>before && steps<=options.StepBudget && ...
            any(cellfun(@(a,b) ~isequal(a,b),beforeParameters,afterParameters)), ...
            'TD3:WaypointUpdates','The bounded run must update the actor within the cap.');
        fprintf('%s completed %d interactions and %d actor updates.\n', ...
            label,steps,stats.ActorGradientSteps(end));

        checkpoint = fullfile(options.OutputDirectory,sprintf('waypoint-trial-%d.mat',index));
        agentOptions = agent.AgentOptions;
        save(checkpoint,'agent','stats','scale','lookaheadSteps','agentOptions','-v7.3');
        active = evaluateTD3WaypointPolicy(source,development,Agent=agent, ...
            ResidualScale=scale,LookaheadSteps=lookaheadSteps,Guard=useLookahead,Seed=options.Seed);
        paired = evaluateTD3WaypointPolicy(source,distant,Agent=agent, ...
            ResidualScale=scale,LookaheadSteps=lookaheadSteps,Guard=useLookahead,Seed=options.Seed);
        printMetrics(sprintf('%s, active',label),active);
        printMetrics(sprintf('%s, distant',label),paired);
        score = merit(active,paired);
        trials(end+1) = struct('scale',scale,'steps',steps,'active',active,'distant',paired, ...
            'score',score,'checkpoint',checkpoint); %#ok<AGROW>
        if useLookahead
            preferred = improvesLookahead(active,baseline.active) && ...
                preservesPerformance(paired,baseline.distant);
        else
            difference = find(score~=selected.score,1);
            preferred = ~isempty(difference) && score(difference)>selected.score(difference);
        end
        if preferred
            selected = struct('scale',scale,'lookaheadSteps',lookaheadSteps, ...
                'checkpoint',checkpoint,'score',score);
        end
        save(output,'baseline','trials','selected','configuration');
    end
    fprintf('Development selection: residual scale %.2f, lookahead window %d.\n', ...
        selected.scale,selected.lookaheadSteps);
    report = struct('baseline',baseline,'trials',trials,'selected',selected);
end

function setZeroOutput(agent)
    actor = getActor(agent);
    network = getModel(actor);
    layer = string(network.Layers(end-1).Name);
    parameters = getLearnableParameters(actor);
    outputParameters = find(string(network.Learnables.Layer)==layer);
    for index = outputParameters(:).'
        parameters{index} = zeros(size(parameters{index}),'like',parameters{index});
    end
    actor = setLearnableParameters(actor,parameters);
    setActor(agent,actor);
end

function value = merit(active,distant)
    successes = [nnz(active.Success),nnz(distant.Success)];
    failures = nnz(ismember(active.FailureCode,[1 2 3])) + nnz(ismember(distant.FailureCode,[1 2 3]));
    value = [passes(active)&&passes(distant),min(successes),sum(successes),-failures, ...
        mean([active.TaskReturn;distant.TaskReturn],'omitnan')];
end

function flag = passes(results)
    count = height(results);
    flag = nnz(results.Success)>=ceil(0.8*count) && nnz(ismember(results.FailureCode,[1 2 3]))<=floor(0.1*count);
end

function flag = improvesLookahead(candidate,baseline)
    both = candidate.Success & baseline.Success;
    flag = preservesPerformance(candidate,baseline) && ...
        any(both) && median(candidate.Steps(both)-baseline.Steps(both))<0;
end

function flag = preservesPerformance(candidate,baseline)
    pairedSuccess = candidate.Success & baseline.Success;
    hardCodes = [1 2 3];
    flag = passes(candidate) && all(candidate.Success | ~baseline.Success) && ...
        nnz(ismember(candidate.FailureCode,hardCodes))<=nnz(ismember(baseline.FailureCode,hardCodes)) && ...
        all(candidate.MinClearance_m(pairedSuccess)>=baseline.MinClearance_m(pairedSuccess)-0.001);
end

function printMetrics(label,results)
    fprintf('%s: %d/%d successes, %d planning failures, %d collisions, %d joint limits, %d timeouts, mean task return %.3f, median clearance %.4f m, median steps %.1f.\n', ...
        label,nnz(results.Success),height(results),nnz(~results.Planned),nnz(results.FailureCode==3), ...
        nnz(results.FailureCode==2),nnz(results.FailureCode==4),mean(results.TaskReturn,'omitnan'), ...
        median(results.MinClearance_m(results.Planned),'omitnan'),median(results.Steps(results.Success),'omitnan'));
end
