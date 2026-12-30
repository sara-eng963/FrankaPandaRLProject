function report = trainTD3Hindsight(options)
%TRAINTD3HINDSIGHT Continue a standalone reaching agent with hindsight.
%   Stage 1 trains on short reaches. Stage 2 mixes medium and short reaches
%   and requires both ranges to pass development and a fresh audit. Stage 3
%   adds offset obstacles with matched distant-sphere controls. A previous
%   hindsight checkpoint can continue with different clearance costs
%   and the full evaluation horizon. A directional focus can oversample
%   a cone of Cartesian goal offsets during training.
%   A positive ActorLearnRate overrides the saved actor learning rate.
%   RecoveryFraction mixes RecoveryScenes into live training resets.
%   ObstacleRecoveryFraction mixes pre-contact resets into live training.
%   BlockedFraction mixes full obstacle tasks into live training. Supply both
%   held-out blocked banks to select and audit on matched blocked-offset tasks.
%   DetourReplayFile and DetourReplayCopies weight successful exploratory
%   commands from blocked training scenes in the native one-step buffer.
%   SphereClearanceProgressWeight applies a signed gain within the margin.
%   ShortReachFraction distributes the remaining Stage 2 resets by range.
%   ReplayAnchorTransitions keeps a suffix of complete saved replay batches.
%   WarmupCriticsFirstBlock delays actor updates until after the first block.

    arguments
        options.Checkpoint (1,1) string
        options.OutputDirectory (1,1) string
        options.Stage (1,1) double {mustBeMember(options.Stage,[1 2 3])} = 1
        options.Seed (1,1) double {mustBeInteger,mustBeInRange(options.Seed,0,4294967295)} = 5801
        options.StepTargets (1,:) double {mustBeFinite,mustBeInteger,mustBePositive} = [2000 4000 6000]
        options.ActorLearnRate (1,1) double {mustBeNonnegative,mustBeFinite} = 0
        options.PolicyUpdateFrequency (1,1) double {mustBeInteger,mustBeNonnegative,mustBeFinite} = 0
        options.WarmupCriticsFirstBlock (1,1) logical = false
        options.MatchAuditHorizon (1,1) logical = false
        options.Joint5RewardWeight (1,1) double {mustBeNonnegative,mustBeFinite} = 0
        options.Joint5MarginRad (1,1) double {mustBePositive,mustBeFinite} = 2.25
        options.Joint7RewardWeight (1,1) double {mustBeNonnegative,mustBeFinite} = 0
        options.Joint7MarginRad (1,1) double {mustBePositive,mustBeFinite} = 2.0
        options.Joint7ActionWeight (1,1) double {mustBeNonnegative,mustBeFinite} = 0
        options.SelfClearancePairs (:,2) string = strings(0,2)
        options.SelfClearanceWeight (1,1) double {mustBeNonnegative,mustBeFinite} = 0
        options.SelfClearanceMarginM (1,1) double {mustBePositive,mustBeFinite} = 0.035
        options.ReachFocusDirection (3,1) double {mustBeFinite} = zeros(3,1)
        options.ReachFocusFraction (1,1) double {mustBeInRange(options.ReachFocusFraction,0,1)} = 0
        options.ReachFocusHalfAngleDeg (1,1) double {mustBePositive,mustBeLessThanOrEqual(options.ReachFocusHalfAngleDeg,180)} = 60
        options.RecoveryScenes struct = struct([])
        options.RecoveryFraction (1,1) double {mustBeInRange(options.RecoveryFraction,0,1)} = 0
        options.ObstacleRecoveryScenes struct = struct([])
        options.ObstacleRecoveryFraction (1,1) double {mustBeInRange(options.ObstacleRecoveryFraction,0,1)} = 0
        options.BlockedScenes struct = struct([])
        options.BlockedFraction (1,1) double {mustBeInRange(options.BlockedFraction,0,1)} = 0
        options.BlockedDevelopmentScenes struct = struct([])
        options.BlockedAuditScenes struct = struct([])
        options.DetourReplayFile (1,1) string = ""
        options.DetourReplayCopies (1,1) double {mustBeInteger,mustBeNonnegative,mustBeFinite} = 0
        options.SphereClearanceProgressWeight (1,1) double {mustBeNonnegative,mustBeFinite} = 0
        options.SphereClearanceProgressMarginM (1,1) double {mustBePositive,mustBeFinite} = 0.030
        options.ShortReachFraction (1,1) double {mustBeInRange(options.ShortReachFraction,0,1)} = 0.30
        options.OffsetDistanceRangeM (1,2) double {mustBePositive,mustBeFinite} = [0.10 0.22]
        options.OffsetStartClearanceM (1,1) double {mustBeNonnegative,mustBeFinite} = 0.004
        options.OffsetLateralRadiusRange (1,2) double {mustBePositive,mustBeFinite} = [1.10 1.70]
        options.OffsetPlacementAttempts (1,1) double {mustBeInteger,mustBePositive,mustBeFinite} = 1
        options.ReplayAnchorTransitions (1,1) double {mustBeInteger,mustBeNonnegative,mustBeFinite} = 0
    end

    assert(isfolder(options.OutputDirectory),'TD3:HindsightOutput','Create the output directory first.');
    configurationPath = fullfile(options.OutputDirectory,'configuration.mat');
    assert(~isfile(configurationPath),'TD3:HindsightOutput','Choose an unused output directory.');
    assert(isfile(options.Checkpoint),'TD3:HindsightCheckpoint','The starting checkpoint was not found.');
    validateBlockedBanks(options);
    originalRng = rng;
    restoreRng = onCleanup(@() rng(originalRng));
    rng(options.Seed,'twister');

    fields = whos('-file',char(options.Checkpoint));
    savedFields = cellstr(intersect(string({fields.name}), ...
        ["agent","stats","configuration","stage","replayHistory","archivedPhysicalSteps"]));
    starting = load(options.Checkpoint,savedFields{:});
    resumedHindsight = isfield(starting,'replayHistory');
    assert(resumedHindsight || (isfield(starting,'stage') && ismember(starting.stage,[1 2])), ...
        'TD3:HindsightStage','Use a standalone or hindsight reaching checkpoint.');
    agent = starting.agent;
    stats = starting.stats;
    observationSpec = getObservationInfo(agent);
    actionSpec = getActionInfo(agent);
    assert(isequal(observationSpec.Dimension,[21 1]) && isequal(actionSpec.Dimension,[7 1]) && ...
        agent.AgentOptions.NumStepsToLookAhead==1, ...
        'TD3:HindsightInterface','Use the standard Panda actor and one-step TD3 targets.');
    startSteps = stats.TotalAgentSteps(end);
    replay = agent.ExperienceBuffer;
    archivedPhysicalSteps = 0;
    if isfield(starting,'archivedPhysicalSteps')
        archivedPhysicalSteps = starting.archivedPhysicalSteps;
    end
    if resumedHindsight
        replayHistory = starting.replayHistory;
        if ~isfield(replayHistory,'detour')
            [replayHistory.detour] = deal(0);
        end
        assert(sum([replayHistory.physical])+archivedPhysicalSteps==startSteps && ...
            sum([replayHistory.physical])+sum([replayHistory.relabeled])+sum([replayHistory.detour])==replay.Length, ...
            'TD3:HindsightReplay','The saved replay counts must match the checkpoint and step history.');
        if options.ReplayAnchorTransitions>0
            [replayHistory,removedSteps] = retainRecentReplay(replay,replayHistory,options.ReplayAnchorTransitions);
            archivedPhysicalSteps = archivedPhysicalSteps+removedSteps;
        end
    else
        assert(replay.Length==startSteps,'TD3:HindsightReplay','The checkpoint must hold the original full replay.');
        replayHistory = [];
    end
    oldOptions = starting.configuration.options;
    alreadyMatched = isfield(oldOptions,'MatchAuditHorizon') && oldOptions.MatchAuditHorizon;
    options.MatchAuditHorizon = options.MatchAuditHorizon || alreadyMatched;

    setup = TD3_Experiment(EnvironmentMode="diagnostic",Seed=options.Seed);
    source = setup.env;
    trainingSeed = mod(options.Seed+1,2^32);
    developmentSeed = mod(options.Seed+40,2^32);
    auditSeed = mod(options.Seed+100,2^32);
    configuration = struct('options',options,'startingConfiguration',starting.configuration, ...
        'startSteps',startSteps,'archivedPhysicalSteps',archivedPhysicalSteps, ...
        'trainingSeed',trainingSeed,'developmentSeed',developmentSeed,'auditSeed',auditSeed);
    training = createTD3StandaloneCurriculum(source,Stage=options.Stage,Seed=trainingSeed, ...
        MatchAuditHorizon=options.MatchAuditHorizon, ...
        Joint5RewardWeight=options.Joint5RewardWeight,Joint5MarginRad=options.Joint5MarginRad, ...
        Joint7RewardWeight=options.Joint7RewardWeight,Joint7MarginRad=options.Joint7MarginRad, ...
        Joint7ActionWeight=options.Joint7ActionWeight, ...
        SelfClearancePairs=options.SelfClearancePairs,SelfClearanceWeight=options.SelfClearanceWeight, ...
        SelfClearanceMarginM=options.SelfClearanceMarginM, ...
        ReachFocusDirection=options.ReachFocusDirection,ReachFocusFraction=options.ReachFocusFraction, ...
        ReachFocusHalfAngleDeg=options.ReachFocusHalfAngleDeg, ...
        RecoveryScenes=options.RecoveryScenes,RecoveryFraction=options.RecoveryFraction, ...
        ObstacleRecoveryScenes=options.ObstacleRecoveryScenes,ObstacleRecoveryFraction=options.ObstacleRecoveryFraction, ...
        BlockedScenes=options.BlockedScenes,BlockedFraction=options.BlockedFraction, ...
        SphereClearanceProgressWeight=options.SphereClearanceProgressWeight, ...
        SphereClearanceProgressMarginM=options.SphereClearanceProgressMarginM, ...
        ShortReachFraction=options.ShortReachFraction, ...
        OffsetDistanceRangeM=options.OffsetDistanceRangeM,OffsetStartClearanceM=options.OffsetStartClearanceM, ...
        OffsetLateralRadiusRange=options.OffsetLateralRadiusRange,OffsetPlacementAttempts=options.OffsetPlacementAttempts);
    development = createReachBanks(source,options,developmentSeed,options.BlockedDevelopmentScenes);
    minimumBlock = training.Info.params.maxSteps;
    assert(~isempty(options.StepTargets) && all(diff([0,options.StepTargets])>=minimumBlock), ...
        'TD3:HindsightBudget','Allow at least one full episode in each block.');
    assert(~options.WarmupCriticsFirstBlock || numel(options.StepTargets)>1, ...
        'TD3:HindsightWarmupBudget','Include an actor-training block after the critic warm-up.');
    detourReplay = [];
    assert((options.DetourReplayCopies>0)==(strlength(options.DetourReplayFile)>0), ...
        'TD3:DetourReplayOptions','Supply both a detour replay file and a positive copy count.');
    if options.DetourReplayCopies>0
        assert(options.Stage==3 && options.BlockedFraction>0 && isfile(options.DetourReplayFile), ...
            'TD3:DetourReplayOptions','Use verified detour replay with a Stage 3 blocked training bank.');
        savedDetours = load(options.DetourReplayFile,'detours');
        detourReplay = replayTD3SuccessfulDetours(training,savedDetours.detours,options.BlockedScenes,trainingSeed);
    end
    % A spare slot keeps allExperiences in chronological order throughout.
    detourCopies = options.DetourReplayCopies*numel(detourReplay);
    totalPossible = replay.Length+detourCopies+2*(options.StepTargets(end)+minimumBlock);
    if ~resumedHindsight
        totalPossible = totalPossible+startSteps;
    end
    if totalPossible>=replay.MaxLength
        growReplay(agent,1000*ceil((totalPossible+1)/1000));
        replay = agent.ExperienceBuffer;
    end
    if options.ActorLearnRate>0
        agentOptions = agent.AgentOptions;
        savedRate = agentOptions.ActorOptimizerOptions.LearnRate;
        agentOptions.ActorOptimizerOptions.LearnRate = options.ActorLearnRate;
        agent.AgentOptions = agentOptions;
        fprintf('Actor learning rate %.4g from saved rate %.4g.\n', ...
            agent.AgentOptions.ActorOptimizerOptions.LearnRate,savedRate);
    end
    if options.PolicyUpdateFrequency>0
        agent.AgentOptions.PolicyUpdateFrequency = options.PolicyUpdateFrequency;
    end
    configuration.replayCapacity = replay.MaxLength;
    save(configurationPath,'configuration');
    fprintf('HINDSIGHT START. %s reaching from %d simulator interactions and %d replay transitions.\n', ...
        development(1).name,startSteps,replay.Length);
    fprintf('Training horizon %d. Joint 5 cost %.2f at %.2f rad, joint 7 cost %.2f at %.2f rad.\n', ...
        minimumBlock,options.Joint5RewardWeight,options.Joint5MarginRad, ...
        options.Joint7RewardWeight,options.Joint7MarginRad);
    if options.SelfClearanceWeight > 0
        fprintf('Self-clearance weight %.2f at %.0f mm for %d selected body pairs.\n', ...
            options.SelfClearanceWeight,1000*options.SelfClearanceMarginM, ...
            numel(training.Info.params.selfClearance.indices));
    end
    if options.Joint7ActionWeight>0
        fprintf('Joint 7 action cost at full normalized command: %.3f.\n',options.Joint7ActionWeight);
    end
    if options.ReachFocusFraction > 0
        fprintf('Short-reach focus: %.0f%% in a %.0f-degree cone around [%+.2f %+.2f %+.2f].\n', ...
            100*options.ReachFocusFraction,options.ReachFocusHalfAngleDeg,options.ReachFocusDirection);
    end
    if options.RecoveryFraction > 0
        fprintf('Recovery resets: %.0f%% drawn from %d near-miss scenes.\n', ...
            100*options.RecoveryFraction,numel(options.RecoveryScenes));
    end
    if options.ObstacleRecoveryFraction>0
        fprintf('Obstacle recovery resets: %.0f%% drawn from %d pre-contact scenes.\n', ...
            100*options.ObstacleRecoveryFraction,numel(options.ObstacleRecoveryScenes));
    end
    if options.BlockedFraction>0
        fprintf('Blocked-path resets: %.0f%% drawn from %d original active-sphere scenes.\n', ...
            100*options.BlockedFraction,numel(options.BlockedScenes));
    end
    if options.SphereClearanceProgressWeight>0
        fprintf('Sphere clearance progress: %.1f reward per meter inside %.0f mm.\n', ...
            options.SphereClearanceProgressWeight,1000*options.SphereClearanceProgressMarginM);
    end
    if options.Stage==2
        ordinaryFraction = 1-options.RecoveryFraction-options.ObstacleRecoveryFraction;
        fprintf('Reset mix: %.1f%% medium, %.1f%% short, %.1f%% recovery.\n', ...
            100*ordinaryFraction*(1-options.ShortReachFraction), ...
            100*ordinaryFraction*options.ShortReachFraction,100*(1-ordinaryFraction));
    end
    if options.Stage==3
        fprintf('Offset goal range %.0f-%.0f mm. Minimum initial sphere clearance %.0f mm. Lateral offset %.1f-%.1f sphere radii.\n', ...
            1000*options.OffsetDistanceRangeM,1000*options.OffsetStartClearanceM,options.OffsetLateralRadiusRange);
    end
    if options.WarmupCriticsFirstBlock
        fprintf('Critics train alone in the first block. Subsequent actor update interval: %d.\n', ...
            agent.AgentOptions.PolicyUpdateFrequency);
    end
    startingDevelopment = evaluateReachBanks(development,agent,"Starting checkpoint development");
    baseline = startingDevelopment(1).results;
    developmentBank = development(1).scenes;
    save(fullfile(options.OutputDirectory,'development.mat'),'baseline','developmentBank', ...
        'startingDevelopment');

    rescoreReplay(replay,training.Info,replayHistory,oldOptions,options, ...
        options.MatchAuditHorizon && ~alreadyMatched);
    if ~resumedHindsight
        replayHistory = appendNewGoals(replay,0,training.Info,options.Seed);
    end
    if detourCopies>0
        beforeDetours = replay.Length;
        append(replay,repmat(detourReplay,options.DetourReplayCopies,1));
        assert(replay.Length==beforeDetours+detourCopies, ...
            'TD3:DetourReplayAppend','The detour append must preserve existing replay and every new transition.');
        replayHistory(end+1) = struct('physical',0,'relabeled',0,'relabelSuccesses',0,'detour',detourCopies);
        fprintf('DETOUR REPLAY VERIFIED. %d original transitions, %d weighted entries, %.1f%% of the starting buffer.\n', ...
            numel(detourReplay),detourCopies,100*detourCopies/replay.Length);
    end
    assert(sum([replayHistory.relabelSuccesses])>0, ...
        'TD3:HindsightSeedReplay','The starting replay yielded no reached hindsight goals.');
    best = struct('path',"",'score',[],'block',0,'steps',0);
    trainOptions = stats.TrainingOptions;
    trainOptions.MaxEpisodes = max(trainOptions.MaxEpisodes,startSteps+options.StepTargets(end));
    trainOptions.MaxStepsPerEpisode = max(trainOptions.MaxStepsPerEpisode,minimumBlock);
    optionsUsed = agent.AgentOptions;
    for block = 1:numel(options.StepTargets)
        trainOptions.StopTrainingValue = startSteps+options.StepTargets(block);
        stats.TrainingOptions = trainOptions;
        beforeReplay = replay.Length;
        beforeSteps = stats.TotalAgentSteps(end);
        warmup = options.WarmupCriticsFirstBlock && block==1;
        if warmup
            parameters = getLearnableParameters(getActor(agent));
            critics = getCritic(agent);
            criticParameters = getLearnableParameters(critics(1));
            agent.AgentOptions.PolicyUpdateFrequency = 1e9;
        end
        fprintf('HINDSIGHT BLOCK %d. Target %d new interactions.\n',block,options.StepTargets(block));
        stats = train(agent,training,stats);
        steps = stats.TotalAgentSteps(end);
        assert(steps>beforeSteps && replay.Length-beforeReplay==steps-beforeSteps, ...
            'TD3:HindsightContinuation','Native training did not preserve the replay or add the expected transitions.');
        if warmup
            critics = getCritic(agent);
            criticChanged = ~isequaln(criticParameters,getLearnableParameters(critics(1)));
            assert(criticChanged && isequaln(parameters,getLearnableParameters(getActor(agent))), ...
                'TD3:HindsightWarmup','Warm-up must update the critics while leaving actor parameters intact.');
            agent.AgentOptions.PolicyUpdateFrequency = optionsUsed.PolicyUpdateFrequency;
            fprintf('Critic-only warm-up verified after %d interactions. Actor updates enabled.\n',steps-startSteps);
        end
        replayHistory(end+1) = appendNewGoals(replay,beforeReplay,training.Info,mod(options.Seed+block,2^32)); %#ok<AGROW>
        checkpoint = fullfile(options.OutputDirectory,sprintf('%s-%d.mat',lower(development(1).name),block));
        trainingRng = rng;
        save(checkpoint,'agent','stats','configuration','replayHistory','archivedPhysicalSteps', ...
            'trainingRng','optionsUsed','-v7.3');
        if warmup
            trainedDevelopment = startingDevelopment;
        else
            trainedDevelopment = evaluateReachBanks(development,agent,"Trained development");
        end
        results = trainedDevelopment(1).results;
        diagnostics = trainedDevelopment(1).diagnostics;
        save(fullfile(options.OutputDirectory,sprintf('development-%d.mat',block)), ...
            'results','diagnostics','trainedDevelopment');
        if warmup
            continue;
        end
        trialScore = jointScore(trainedDevelopment);
        if isempty(best.score) || isBetterScore(trialScore,best.score)
            best = struct('path',checkpoint,'score',trialScore,'block',block,'steps',steps-startSteps);
        end
        if trialScore(1)
            fprintf('DEVELOPMENT GATE PASSED. Freezing the selected actor for the fresh audit.\n');
            break;
        end
    end

    audit = createReachBanks(source,options,auditSeed,options.BlockedAuditScenes);
    copyStart = load(options.Checkpoint,'agent');
    copyBest = load(best.path,'agent');
    startingAudits = evaluateReachBanks(audit,copyStart.agent,"Starting checkpoint fresh audit");
    trainedAudits = evaluateReachBanks(audit,copyBest.agent,"Hindsight checkpoint fresh audit");
    auditScore = jointScore(trainedAudits);
    passed = logical(best.score(1) && auditScore(1));
    report = struct('initialAudit',startingAudits(1).results,'trainedAudit',trainedAudits(1).results, ...
        'startingAudits',startingAudits,'trainedAudits',trainedAudits,'best',best, ...
        'newInteractions',steps-startSteps,'passed',passed,'replayHistory',replayHistory, ...
        'archivedPhysicalSteps',archivedPhysicalSteps);
    artifact = struct('report',report,'auditBank',audit(1).scenes, ...
        'auditDiagnostics',trainedAudits(1).diagnostics,'initialAuditDiagnostics',startingAudits(1).diagnostics, ...
        'auditSelfCollisions',trainedAudits(1).selfCollisions, ...
        'initialAuditSelfCollisions',startingAudits(1).selfCollisions);
    save(fullfile(options.OutputDirectory,'audit.mat'),'-struct','artifact');
    fprintf('HINDSIGHT AUDIT COMPLETE. %s-reach promotion gate passed: %d.\n',development(1).name,passed);
end

function validateBlockedBanks(options)
    development = options.BlockedDevelopmentScenes;
    audit = options.BlockedAuditScenes;
    if isempty(development) && isempty(audit)
        return;
    end
    assert(options.Stage==3 && numel(development)==12 && numel(audit)==12, ...
        'TD3:BlockedEvaluationBanks','Supply 12 blocked development cases and 12 blocked audit cases for Stage 3.');
    assert(all(any([development.center]~=3,1)) && all(any([audit.center]~=3,1)), ...
        'TD3:BlockedEvaluationBanks','The blocked development and audit spheres must be active.');
    devTargets = reshape([development.target],3,[]).';
    auditTargets = reshape([audit.target],3,[]).';
    trainTargets = zeros(0,3);
    trainSets = {options.BlockedScenes,options.RecoveryScenes,options.ObstacleRecoveryScenes};
    for index = 1:numel(trainSets)
        scenes = trainSets{index};
        if ~isempty(scenes)
            trainTargets = [trainTargets; reshape([scenes.target],3,[]).']; %#ok<AGROW>
        end
    end
    both = [devTargets; auditTargets];
    assert(size(unique(both,'rows'),1)==size(both,1) && ~any(ismember(both,trainTargets,'rows')), ...
        'TD3:BlockedEvaluationOverlap','Blocked development and audit targets must be disjoint from each other and training.');
end

function banks = createReachBanks(source,options,baseSeed,blocked)
    stage = options.Stage;
    names = ["Short","Medium","Offset"];
    for index = 1:stage
        level = stage-index+1;
        seed = mod(baseSeed+index-1,2^32);
        if level==3 && ~isempty(blocked)
            names(3) = "Blocked";
            scenes = blocked;
            env = createTD3EvaluationEnvironment(source,Scenarios=scenes,Seed=seed);
        else
            [env,scenes] = createTD3StandaloneCurriculum(source,Stage=level,Seed=seed,NumCases=12, ...
                OffsetDistanceRangeM=options.OffsetDistanceRangeM,OffsetStartClearanceM=options.OffsetStartClearanceM, ...
                OffsetLateralRadiusRange=options.OffsetLateralRadiusRange,OffsetPlacementAttempts=options.OffsetPlacementAttempts);
        end
        banks(index) = struct('env',env,'scenes',scenes,'seed',seed,'name',names(level)); %#ok<AGROW>
    end
    if stage==3
        distantScenes = banks(1).scenes;
        for index = 1:numel(distantScenes)
            distantScenes(index).center = [3;3;3];
        end
        seed = banks(1).seed;
        env = createTD3EvaluationEnvironment(source,Scenarios=distantScenes,Seed=seed);
        banks(end+1) = struct('env',env,'scenes',distantScenes,'seed',seed,'name',banks(1).name+" distant");
    end
end

function [history,removedSteps] = retainRecentReplay(replay,history,minimumTransitions)
    batchLengths = [history.physical]+[history.relabeled]+[history.detour];
    keepCount = find(cumsum(batchLengths(end:-1:1))>=minimumTransitions,1);
    removedSteps = 0;
    if isempty(keepCount) || keepCount==numel(history)
        return;
    end

    removed = 1:numel(history)-keepCount;
    removedSteps = sum([history(removed).physical]);
    removedTransitions = sum(batchLengths(removed));
    data = allExperiences(replay);
    retained = data(removedTransitions+1:end);
    reset(replay);
    append(replay,retained(:));
    assert(isequaln(allExperiences(replay),retained(:)), ...
        'TD3:HindsightAnchor','Replay compaction must preserve all selected transitions in order.');
    history(removed) = [];
    fprintf('Replay anchor: kept %d transitions from %d complete batches; archived %d older transitions.\n', ...
        replay.Length,keepCount,removedTransitions);
end

function evaluations = evaluateReachBanks(banks,agent,label)
    for index = 1:numel(banks)
        bank = banks(index);
        [results,diagnostics,selfCollisions] = evaluateTD3Agent(bank.env,agent, ...
            NumEpisodes=numel(bank.scenes),Seed=bank.seed);
        printResults(label+" ("+lower(bank.name)+")",results);
        evaluations(index) = struct('name',bank.name,'scenes',bank.scenes,'seed',bank.seed, ...
            'results',results,'diagnostics',diagnostics,'selfCollisions',selfCollisions); %#ok<AGROW>
    end
end

function growReplay(agent,capacity)
    replay = agent.ExperienceBuffer;
    oldCapacity = replay.MaxLength;
    experiences = allExperiences(replay);
    agentOptions = agent.AgentOptions;
    agentOptions.ExperienceBufferLength = capacity;
    agent.AgentOptions = agentOptions;
    assert(agent.ExperienceBuffer.MaxLength==capacity && ...
        isequaln(experiences,allExperiences(agent.ExperienceBuffer)), ...
        'TD3:HindsightCapacity','Replay growth must retain the complete chronological buffer.');
    fprintf('Expanded replay from %d to %d slots and preserved all %d existing transitions.\n', ...
        oldCapacity,capacity,numel(experiences));
end

function rescoreReplay(replay,state,history,oldOptions,newOptions,extendHorizon)
    params = state.params;
    oldWeights = [0;0];
    oldMargins = [newOptions.Joint5MarginRad;newOptions.Joint7MarginRad];
    oldActionWeight = 0;
    if isfield(oldOptions,'Joint7ActionWeight')
        oldActionWeight = oldOptions.Joint7ActionWeight;
    end
    newActionWeight = newOptions.Joint7ActionWeight;
    oldSphereWeight = 0;
    newSphereWeight = newOptions.SphereClearanceProgressWeight;
    newSphereMargin = newOptions.SphereClearanceProgressMarginM;
    oldSphereMargin = newSphereMargin;
    if isfield(oldOptions,'SphereClearanceProgressWeight')
        oldSphereWeight = oldOptions.SphereClearanceProgressWeight;
        oldSphereMargin = oldOptions.SphereClearanceProgressMarginM;
    end
    changedSphereReward = oldSphereWeight~=newSphereWeight || ...
        (oldSphereWeight>0 && oldSphereMargin~=newSphereMargin);
    if isfield(oldOptions,'Joint5RewardWeight')
        oldWeights(1) = oldOptions.Joint5RewardWeight;
        oldMargins(1) = oldOptions.Joint5MarginRad;
    end
    if isfield(oldOptions,'Joint7RewardWeight')
        oldWeights(2) = oldOptions.Joint7RewardWeight;
        oldMargins(2) = oldOptions.Joint7MarginRad;
    end
    newWeights = [newOptions.Joint5RewardWeight;newOptions.Joint7RewardWeight];
    newMargins = [newOptions.Joint5MarginRad;newOptions.Joint7MarginRad];
    disabled = collision.selfClearanceProfile(state.robot,params.skipPairs,strings(0,2),0,0);
    oldProfile = disabled;
    newProfile = disabled;
    if isfield(oldOptions,'SelfClearanceWeight') && oldOptions.SelfClearanceWeight > 0
        oldProfile = collision.selfClearanceProfile(state.robot,params.skipPairs, ...
            oldOptions.SelfClearancePairs,oldOptions.SelfClearanceWeight,oldOptions.SelfClearanceMarginM);
    end
    if isfield(params,'selfClearance')
        newProfile = params.selfClearance;
    end
    changedSelfCost = ~isequal(oldProfile,newProfile);
    if ~extendHorizon && ~changedSelfCost && ~changedSphereReward && oldActionWeight==newActionWeight && ...
            isequal(oldWeights,newWeights) && all(oldWeights==0 | oldMargins==newMargins)
        return;
    end

    data = allExperiences(replay);
    nextCells = [data.NextObservation];
    next = double([nextCells{:}]);
    flags = [data.IsDone];
    reached = vecnorm(next(8:10,:))<=params.positionTolerance/0.10;
    costApplies = flags~=1 | reached;
    joints = [5;7];
    limits = params.jointLimits(joints,:);
    oldCost = td3JointProximityCost(next(joints,:),limits,oldWeights,oldMargins);
    newCost = td3JointProximityCost(next(joints,:),limits,newWeights,newMargins);
    truncated = false(size(flags));
    if extendHorizon
        [truncated,baseCost] = earlierReachingTimeouts(data,history,next,params,reached);
    end
    eligible = costApplies | truncated;
    if any(eligible) && (oldActionWeight~=newActionWeight || (any(truncated) && newActionWeight>0))
        actionCells = [data(eligible).Action];
        actions = double([actionCells{:}]);
        effort = actions(7,:).^2;
        oldCost(eligible) = oldCost(eligible) + oldActionWeight*effort;
        newCost(eligible) = newCost(eligible) + newActionWeight*effort;
    end
    if changedSelfCost || (any(truncated) && newProfile.weight>0)
        [oldSelfCost,newSelfCost] = replaySelfClearanceCosts(state,next(1:7,eligible),oldProfile,newProfile);
        oldCost(eligible) = oldCost(eligible) + oldSelfCost;
        newCost(eligible) = newCost(eligible) + newSelfCost;
    end
    if any(eligible) && (changedSphereReward || (any(truncated) && newSphereWeight>0))
        observations = [data(eligible).Observation];
        current = double([observations{:}]);
        scale = params.linkClearanceMapping.NormalizationDistance;
        beforeM = scale*min(current(15:21,:),[],1);
        afterM = scale*min(next(15:21,eligible),[],1);
        oldGain = td3SphereClearanceProgress(beforeM,afterM,oldSphereWeight,oldSphereMargin);
        newGain = td3SphereClearanceProgress(beforeM,afterM,newSphereWeight,newSphereMargin);
        oldCost(eligible) = oldCost(eligible)-oldGain;
        newCost(eligible) = newCost(eligible)-newGain;
        fprintf('Sphere clearance progress changed on %d eligible replay transitions.\n',nnz(oldGain~=newGain));
    end
    rewards = [data.Reward] + costApplies.*(oldCost-newCost);
    if extendHorizon
        rewards(truncated) = rewards(truncated)+params.reward.failure-baseCost-newCost(truncated);
        flags(truncated) = 2;
    end
    rewards = num2cell(rewards);
    [data.Reward] = rewards{:};
    done = num2cell(flags);
    [data.IsDone] = done{:};
    % The checkpoint stays on disk while the uniform one-step buffer changes.
    reset(replay);
    append(replay,data(:));
    assert(replay.Length==numel(data),'TD3:HindsightRescore','Replay length changed after reward adjustment.');
    fprintf('RESCORED REPLAY. %d transitions had clearance reward changes, %d earlier timeouts became truncations.\n', ...
        nnz(costApplies.*(oldCost-newCost)),nnz(truncated));
end

function [oldCost,newCost] = replaySelfClearanceCosts(state,normalizedJoints,oldProfile,newProfile)
    limits = state.params.jointLimits;
    arm = limits(:,1) + 0.5*(normalizedJoints+1).*diff(limits,1,2);
    % Hindsight copies share the original trajectory's physical states.
    [poses,~,index] = unique(arm.','rows');
    oldDistances = zeros(numel(oldProfile.indices),size(poses,1));
    newDistances = zeros(numel(newProfile.indices),size(poses,1));
    fprintf('Checking self-clearance for %d distinct replay poses.\n',size(poses,1));
    for pose = 1:size(poses,1)
        q = [poses(pose,:) state.q(8:9)];
        [~,distances] = checkCollision(state.robot,q, ...
            SkippedSelfCollisions=state.params.skipPairs,Exhaustive="on");
        oldDistances(:,pose) = distances(oldProfile.indices);
        newDistances(:,pose) = distances(newProfile.indices);
    end
    % A near-contact pose can fall into contact after observation decoding.
    % Score that clearance as zero without changing its recorded outcome.
    oldDistances(isnan(oldDistances)) = 0;
    newDistances(isnan(newDistances)) = 0;
    oldCosts = zeros(1,size(poses,1));
    newCosts = oldCosts;
    if oldProfile.weight > 0
        oldCosts = collision.selfClearanceCost(oldDistances,oldProfile);
    end
    if newProfile.weight > 0
        newCosts = collision.selfClearanceCost(newDistances,newProfile);
    end
    oldCost = oldCosts(index);
    newCost = newCosts(index);
end

function [timeouts,cost] = earlierReachingTimeouts(data,history,next,params,reached)
    % Identify physical, accepted timeouts by the recorded move and reward.
    % A truncation ends the recorded episode while allowing a TD3 bootstrap.
    physical = true(1,numel(data));
    first = 1;
    for block = history
        firstSynthetic = first+block.physical;
        first = firstSynthetic+block.relabeled+block.detour;
        physical(firstSynthetic:first-1) = false;
    end
    candidates = find(physical & [data.IsDone]==1 & ~reached);
    timeouts = false(1,numel(data));
    if isempty(candidates)
        cost = zeros(1,0);
        return;
    end
    oldCells = [data(candidates).Observation];
    actionCells = [data(candidates).Action];
    old = double([oldCells{:}]);
    actions = double([actionCells{:}]);
    following = next(:,candidates);
    span = diff(params.jointLimits,1,2);
    proposed = old(1:7,:)+2*params.maxIncrement(:).*actions./span;
    moved = any(following(1:7,:)~=old(1:7,:),1) | all(actions==0,1);
    accepted = moved & all(abs(actions)<=1,1) & all(abs(proposed)<=1,1) & ...
        all(abs(following(1:7,:)-proposed)<1e-7,1);
    expected = params.reward.progress*0.10*(vecnorm(old(8:10,:))-vecnorm(following(8:10,:))) ...
        -params.reward.step-params.reward.failure;
    matches = accepted & abs([data(candidates).Reward]-expected)<1e-5;
    timeouts(candidates(matches)) = true;
    assert(all(abs(next(11:13,timeouts)-1)<1e-7,'all'), ...
        'TD3:HindsightTimeoutObstacle','The earlier timeouts must come from the distant-sphere reaching curriculum.');
    clearance = 0.5*span.*(1-abs(next(1:7,timeouts)));
    cost = params.reward.jointLimitWeight*sum(max(0,1-clearance/params.reward.jointLimitMarginRad).^2,1);
end

function summary = appendNewGoals(replay,previousLength,state,seed)
    data = allExperiences(replay);
    fresh = data(previousLength+1:end);
    [new,trace] = relabelTD3ReachingEpisodes(fresh(:),state,Seed=seed);
    before = replay.Length;
    append(replay,new);
    assert(replay.Length==before+numel(new),'TD3:HindsightAppend','Replay lost original transitions.');
    summary = struct('physical',numel(fresh),'relabeled',height(trace), ...
        'relabelSuccesses',nnz([new.IsDone]==1),'detour',0);
    fprintf('REPLAY: %d physical transitions, %d added hindsight transitions, %d hindsight successes.\n', ...
        summary.physical,summary.relabeled,summary.relabelSuccesses);
end

function value = score(results)
    successes = nnz(results.Success);
    hard = nnz(ismember(results.FailureCode,[1 2 3]));
    value = [successes>=10 && hard<=1,successes,-hard,-median(results.FinalDistance_m)];
end

function value = jointScore(evaluations)
    primary = score(evaluations(1).results);
    value = primary;
    if numel(evaluations)>1
        secondary = zeros(numel(evaluations)-1,numel(primary));
        for index = 2:numel(evaluations)
            secondary(index-1,:) = score(evaluations(index).results);
        end
        % Favor performance retained on companion banks before the primary score.
        value = [primary(1) && all(secondary(:,1)),sum(secondary(:,1)), ...
            primary(2:end),reshape(secondary(:,2:end).',1,[])];
    end
end

function better = isBetterScore(candidate,best)
    firstDifference = find(candidate~=best,1);
    better = ~isempty(firstDifference) && candidate(firstDifference)>best(firstDifference);
end

function printResults(label,results)
    fprintf('%s: %d/%d reached, %d collisions, %d joint limits, %d timeouts, median error %.3f m.\n', ...
        label,nnz(results.Success),height(results),nnz(results.FailureCode==3), ...
        nnz(results.FailureCode==2),nnz(results.FailureCode==4),median(results.FinalDistance_m));
end
