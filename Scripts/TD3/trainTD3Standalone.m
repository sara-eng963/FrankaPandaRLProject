function report = trainTD3Standalone(options)
%TRAINTD3STANDALONE Train one seven-action TD3 agent from simulator rewards.
%   The cumulative StepTargets cover short reaching, varied reaching,
%   offset spheres and blocked reaches. Each phase keeps the same agent,
%   critics, replay buffer and optimizer state.

    arguments
        options.OutputDirectory (1,1) string
        options.Seed (1,1) double {mustBeInteger,mustBeInRange(options.Seed,0,4294967295)} = 5601
        options.StepTargets (1,4) double {mustBeFinite,mustBeInteger,mustBePositive} = [3000 7000 12000 18000]
        options.EvaluationCases (1,1) double {mustBeFinite,mustBeInteger,mustBePositive} = 12
    end

    assert(isfolder(options.OutputDirectory),'TD3:StandaloneOutput','Create the output directory first.');
    configurationPath = fullfile(options.OutputDirectory,'configuration.mat');
    assert(~isfile(configurationPath),'TD3:StandaloneOutput','Choose an unused output directory.');
    callerRng = rng;
    restoreRng = onCleanup(@() rng(callerRng));
    setup = TD3_Experiment(EnvironmentMode="diagnostic",Seed=options.Seed);
    source = setup.env;
    horizon = setup.cfg.maxSteps;
    assert(options.StepTargets(1)>=512 && all(diff(options.StepTargets)>=horizon), ...
        'TD3:StandaloneBudget','Leave room for replay warm-up and a full episode between targets.');

    names = ["Short reach","Varied reach","Offset sphere","Blocked reach"];
    trainingSeeds = mod(options.Seed+(1:4),2^32);
    developmentSeeds = mod(options.Seed+40+(1:4),2^32);
    heldoutSeed = mod(options.Seed+100,2^32);
    configuration = struct('options',options,'trainingSeeds',trainingSeeds, ...
        'developmentSeeds',developmentSeeds,'heldoutSeed',heldoutSeed,'stages',names, ...
        'release',version('-release'),'task',setup.cfg);

    rng(options.Seed,'twister');
    agent = createTD3Agent(setup.obsInfo,setup.actInfo);
    agentOptions = agent.AgentOptions;
    agentOptions.SampleTime = setup.cfg.dt;
    agentOptions.ExperienceBufferLength = 50000;
    agentOptions.NumWarmStartSteps = 512;
    agentOptions.MiniBatchSize = 128;
    agentOptions.LearningFrequency = 1;
    agentOptions.NumEpoch = 1;
    agentOptions.MaxMiniBatchPerEpoch = 1;
    agentOptions.PolicyUpdateFrequency = 2;
    agentOptions.ActorOptimizerOptions.LearnRate = 2e-4;
    for index = 1:numel(agentOptions.CriticOptimizerOptions)
        agentOptions.CriticOptimizerOptions(index).LearnRate = 3e-4;
    end
    agentOptions.ExplorationModel.StandardDeviation = 0.45;
    agentOptions.ExplorationModel.StandardDeviationMin = 0.22;
    agentOptions.ExplorationModel.StandardDeviationDecayRate = 4e-5;
    agentOptions.TargetPolicySmoothModel.StandardDeviation = 0.15;
    agentOptions.InfoToSave = struct('Optimizer',true,'PolicyState',true,'Target',true,'ExperienceBuffer',true);
    agent.AgentOptions = agentOptions;
    save(configurationPath,'configuration','agentOptions');
    save(fullfile(options.OutputDirectory,'initial.mat'),'agent','-v7.3');

    trainOptions = rlTrainingOptions(MaxEpisodes=options.StepTargets(end), ...
        MaxStepsPerEpisode=horizon,StopTrainingCriteria="GlobalStepCount", ...
        StopTrainingValue=options.StepTargets(1),SaveAgentCriteria="none", ...
        Plots="none",UseParallel=false,Verbose=true);
    trainOptions.SimulationStorageType = "none";
    for stage = 1:numel(names)
        env = createTD3StandaloneCurriculum(source,Stage=stage,Seed=trainingSeeds(stage));
        fprintf('STAGE %d %s. Cumulative interaction target %d.\n',stage,names(stage),options.StepTargets(stage));
        trainOptions.StopTrainingValue = options.StepTargets(stage);
        if stage==1
            stats = train(agent,env,trainOptions);
        else
            stats.TrainingOptions = trainOptions;
            stats = train(agent,env,stats);
        end
        steps = stats.TotalAgentSteps(end);
        trainingRng = rng;
        checkpoint = fullfile(options.OutputDirectory,sprintf('stage-%d.mat',stage));
        save(checkpoint,'agent','stats','configuration','stage','trainingRng','-v7.3');
        fprintf('CHECKPOINT stage %d, %d interactions, %d actor updates in this block.\n', ...
            stage,steps,stats.ActorGradientSteps(end));
        development = createTD3StandaloneCurriculum(source,Stage=stage, ...
            Seed=developmentSeeds(stage),NumCases=options.EvaluationCases);
        [results,diagnostics] = evaluateTD3Agent(development,agent, ...
            NumEpisodes=options.EvaluationCases,Seed=developmentSeeds(stage));
        summarize(names(stage)+" development",results);
        save(fullfile(options.OutputDirectory,sprintf('development-%d.mat',stage)),'results','diagnostics');
    end

    fprintf('FROZEN BLOCKED AUDIT. Seed %d, %d matched cases.\n',heldoutSeed,options.EvaluationCases);
    [activeEnv,active] = createTD3StandaloneCurriculum(source,Stage=4, ...
        NumCases=options.EvaluationCases,Seed=heldoutSeed);
    distant = active;
    for index = 1:numel(distant)
        distant(index).center = [3;3;3];
    end
    distantEnv = createTD3EvaluationEnvironment(source,Scenarios=distant,Seed=heldoutSeed);
    initial = load(fullfile(options.OutputDirectory,'initial.mat'),'agent');
    [trainedActive,activeDiagnostics] = evaluateTD3Agent(activeEnv,agent, ...
        NumEpisodes=options.EvaluationCases,Seed=heldoutSeed);
    [trainedDistant,distantDiagnostics] = evaluateTD3Agent(distantEnv,agent, ...
        NumEpisodes=options.EvaluationCases,Seed=heldoutSeed);
    initialActive = evaluateTD3Agent(activeEnv,initial.agent, ...
        NumEpisodes=options.EvaluationCases,Seed=heldoutSeed);
    initialDistant = evaluateTD3Agent(distantEnv,initial.agent, ...
        NumEpisodes=options.EvaluationCases,Seed=heldoutSeed);
    summarize("Initial active",initialActive);
    summarize("Trained active",trainedActive);
    summarize("Initial distant",initialDistant);
    summarize("Trained distant",trainedDistant);
    report = struct('steps',steps,'checkpoint',checkpoint,'initialActive',initialActive, ...
        'trainedActive',trainedActive,'initialDistant',initialDistant,'trainedDistant',trainedDistant);
    save(fullfile(options.OutputDirectory,'audit.mat'), ...
        'report','active','distant','activeDiagnostics','distantDiagnostics');
    fprintf('STANDALONE TD3 TRAINING AND AUDIT COMPLETE.\n');
end

function summarize(label,results)
    fprintf('%s: %d/%d successes, %d collisions, %d joint limits, %d timeouts, median error %.3f m.\n', ...
        label,nnz(results.Success),height(results),nnz(results.FailureCode==3), ...
        nnz(results.FailureCode==2),nnz(results.FailureCode==4),median(results.FinalDistance_m));
end
