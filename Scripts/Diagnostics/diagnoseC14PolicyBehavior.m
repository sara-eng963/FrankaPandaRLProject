function report = diagnoseC14PolicyBehavior(diagnosticMode)
%DIAGNOSEC14POLICYBEHAVIOR Read-only starting/final policy comparison for C14.
% Deterministic: 120 fixed + 120 random starts per agent.
% Stochastic: five repetitions of EACH of those same 240 saved scenarios.
% Default/"reaching" preserves that diagnostic. "obstacles" instead evaluates
% the exact four saved active-obstacle banks (40 cases per P25/P50/P75/P100).
% Returns episode/trajectory tables and plots; never writes files or learns.
    if nargin<1, diagnosticMode="reaching"; end
    diagnosticMode = string(diagnosticMode);
    assert(isscalar(diagnosticMode) && any(diagnosticMode==["reaching","obstacles"]), ...
        'SAC:C14BehaviorMode','Choose reaching or obstacles.');
    obstacleMode = diagnosticMode=="obstacles";
    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    addpath(root,fullfile(root,'Scripts'),fullfile(root,'Scripts','SAC'));
    runDirectory = fullfile(root,'Training_Results/SAC/C14/Run_001');
    files = [string(fullfile(runDirectory,'starting.mat')); ...
        string(fullfile(runDirectory,'final.mat')); string(fullfile(runDirectory,'config.mat'))];
    assert(all(isfile(files)),'SAC:C14BehaviorSource','Missing C14 Run_001 starting/final/config files.');
    beforeRng = rng;
    rngGuard = onCleanup(@() rng(beforeRng)); %#ok<NASGU>
    evaluationSeed = 2089;
    if obstacleMode, evaluationSeed=2099; end
    rng(evaluationSeed,'twister');
    beforeHashes = strings(size(files));
    for i = 1:numel(files), beforeHashes(i)=fileSHA256(files(i)); end

    saved = load(files(3),'cfg','envCfg','pathBanks');
    assert(all(isfield(saved,{'cfg','envCfg','pathBanks'})) && saved.cfg.curriculum==14 && ...
        saved.envCfg.curriculum==13 && saved.envCfg.c13LinkClearanceObservations && ...
        saved.envCfg.c13UseC09Hyperparameters && ~saved.envCfg.c12ExpertDemonstrations, ...
        'SAC:C14BehaviorSource','Expected the exact saved 21-input autonomous C14 environment configuration.');
    assert(~saved.cfg.agentInitializationOptions.UseRNN, ...
        'SAC:C14BehaviorInterface','This diagnostic expects the saved nonrecurrent C14 actors.');
    % Template skips scenario generation and constructor validation rollouts.
    % All actual resets below replay saved numerical starts/targets directly.
    [base,observationInfo,actionInfo] = SAC_Environment("template",saved.envCfg);
    assert(isequal(observationInfo.Dimension,[21 1]) && isequal(actionInfo.Dimension,[7 1]));
    assert(base.params.positionTolerance==0.02 && ~isfield(base,'expertCoordinator'), ...
        'SAC:C14BehaviorEnvironment','Expected the original 2 cm success rule and autonomous environment.');
    if obstacleMode
        scenarios = savedObstacleScenarios(saved,base);
        startNames = ["P25","P50","P75","P100"];
    else
        startMetadata = load(files(1),'baseline');
        scenarios = savedReachingScenarios(startMetadata,saved.pathBanks,base);
        clear startMetadata;
        startNames = ["Fixed","Randomized"];
    end

    agentNames = ["Starting","Final"];
    policyNames = ["Deterministic","Stochastic"];
    blockCount = 2*2*numel(startNames);
    episodeBlocks = cell(blockCount,1); traceBlocks = cell(blockCount,1);
    summaries = cell(blockCount,1); repetitionSummaries = {};
    preservation = cell(2,1); block = 0;
    if obstacleMode
        fprintf('\n=== C14 ACTIVE OBSTACLES: EXACT SAVED P25/P50/P75/P100 BANKS ===\n');
        fprintf('Two agents; 40 scenarios per level; deterministic once and stochastic five times: 1920 episodes total.\n');
        fprintf('Collisions include self-collision; obstacle contacts are counted independently from physical surface distances.\n');
        fprintf('Minimum clearance includes initial/retained states and collision-rejected candidates; contact/overlap is reported as zero.\n');
    else
        fprintf('\n=== C14 POLICY BEHAVIOR: SAME SAVED 120 FIXED / 120 RANDOM SCENARIOS ===\n');
        fprintf('Two agents; deterministic once and stochastic five times per scenario: 2880 episodes total.\n');
        fprintf('Action magnitude = normalized seven-action L2 norm; physical increment L2 is also reported in radians.\n');
        fprintf('Near-goal percentage uses all episodes with 2 < final error <= 3 cm; timeout tails use final 50 steps.\n');
    end
    for agentIndex = 1:2
        loaded = load(files(agentIndex),'agent');
        assert(isfield(loaded,'agent') && isa(loaded.agent,'rl.agent.rlSACAgent'), ...
            'SAC:C14BehaviorSource','Saved file must contain the complete SAC agent.');
        agent = loaded.agent;
        assert(isequal(getObservationInfo(agent).Dimension,[21 1]) && ...
            isequal(getActionInfo(agent).Dimension,[7 1]) && ...
            isequal(getActionInfo(agent).LowerLimit,-ones(7,1)) && ...
            isequal(getActionInfo(agent).UpperLimit,ones(7,1)), ...
            'SAC:C14BehaviorInterface','Saved agent does not match the 21/7 normalized interface.');
        learningBefore = captureLearningState(agent);
        for policyIndex = 1:2
            if policyIndex==1
                policy = getGreedyPolicy(agent);
                repetitions = 1;
            else
                % SAC's actual stochastic actor policy, not added action noise.
                % No assignment to agent.UseExplorationPolicy or agent options.
                % https://www.mathworks.com/help/reinforcement-learning/ref/rl.agent.rlmbpoagent.getexplorationpolicy.html
                policy = getExplorationPolicy(agent);
                repetitions = 5;
            end
            assert(isprop(policy,'UseMaxLikelihoodAction') && ...
                logical(policy.UseMaxLikelihoodAction)==(policyIndex==1), ...
                'SAC:C14BehaviorPolicy','Unexpected deterministic/stochastic policy extraction.');
            for startIndex = 1:numel(startNames)
                block = block+1;
                bank = scenarios.(startNames(startIndex));
                fprintf('Evaluating %s / %s / %s (%d episodes)...\n', ...
                    agentNames(agentIndex),policyNames(policyIndex),startNames(startIndex), ...
                    size(bank.InitialQ,1)*repetitions);
                [episodes,traces] = evaluateScenarios(policy,base,bank, ...
                    agentNames(agentIndex),policyNames(policyIndex),startNames(startIndex), ...
                    repetitions,evaluationSeed,startIndex,obstacleMode);
                episodeBlocks{block} = episodes;
                traceBlocks{block} = traces;
                if obstacleMode
                    summary = summarizeObstacleEpisodes(episodes);
                else
                    summary = summarizeEpisodes(episodes);
                end
                summaries{block} = summary;
                for repetition = 1:repetitions
                    subset = episodes([episodes.Repetition]==repetition);
                    if obstacleMode, one=summarizeObstacleEpisodes(subset); else, one=summarizeEpisodes(subset); end
                    one.Repetition = repetition;
                    repetitionSummaries{end+1,1} = one; %#ok<AGROW>
                end
                if obstacleMode, printObstacleSummary(summary); else, printSummary(summary); end
            end
            clear policy;
        end
        preservation{agentIndex} = verifyLearningState(learningBefore,agent,agentNames(agentIndex));
        % Only one agent and its replay inspection snapshot are held at a time.
        clear learningBefore agent loaded;
    end
    afterHashes = strings(size(files));
    for i = 1:numel(files), afterHashes(i)=fileSHA256(files(i)); end
    assert(isequal(beforeHashes,afterHashes),'SAC:C14BehaviorState','A source MAT file changed during evaluation.');
    allEpisodes = vertcat(episodeBlocks{:});
    allTraces = vertcat(traceBlocks{:});
    episodeTable = struct2table(allEpisodes);
    if obstacleMode
        figureHandle = gobjects(0);
        plotSelection = table();
    else
        [figureHandle,plotSelection] = plotRepresentativeFailures(episodeTable,allTraces);
    end
    report = struct();
    report.EvaluationOnly = true;
    report.DiagnosticMode = diagnosticMode;
    report.TrainingStarted = false;
    report.RunDirectory = string(runDirectory);
    report.Configuration = saved.cfg;
    report.EnvironmentConfiguration = saved.envCfg;
    report.Scenarios = scenarios;
    report.Summary = struct2table(vertcat(summaries{:}));
    report.PerRepetition = struct2table(vertcat(repetitionSummaries{:}));
    report.Episodes = episodeTable;
    report.Trajectories = allTraces;
    report.PlotSelection = plotSelection;
    report.Figure = figureHandle;
    report.StatePreservation = struct2table(vertcat(preservation{:}));
    report.SourceFiles = files;
    report.SourceSHA256 = beforeHashes;
    report.SourceFilesUnchanged = true;
    report.FilesWritten = false;
    report.EvaluationSeed = evaluationSeed;
    if obstacleMode
        report.EpisodeSeedDefinition = "2099 + 100000*(level-1) + 1000*(repetition-1) + scenario";
        report.SavedPathBanks = saved.pathBanks;
        report.ObstacleClearanceDefinition = ...
            "Minimum full-robot physical surface separation over initial/retained states and collision-rejected candidates; overlap/contact=0 m";
        allLevels = cell(4,1); aggregateIndex = 0;
        for agentIndex = 1:2
            for policyIndex = 1:2
                mask = [allEpisodes.Agent]==agentNames(agentIndex) & [allEpisodes.Policy]==policyNames(policyIndex);
                aggregateIndex = aggregateIndex+1;
                allLevels{aggregateIndex} = summarizeObstacleEpisodes(allEpisodes(mask));
            end
        end
        report.AllLevelsSummary = struct2table(vertcat(allLevels{:}));
    else
        report.EpisodeSeedDefinition = "2089 + 100000*(startSet-1) + 1000*(repetition-1) + scenario";
    end
    report.SuccessThresholdM = base.params.positionTolerance;
    report.NearGoalIntervalM = [0.02 0.03]; % Lower endpoint excluded; upper included.
    report.TimeoutTailSteps = 50;
    report.TimeoutTailAggregation = "Mean of per-timeout-episode means; NaN if there are no timeouts";
    fprintf('Read-only checks passed for both agents and all three source MAT files. Results returned in report; no files written.\n');
end

function scenarios = savedReachingScenarios(metadata,pathBanks,base)
% Reuse saved C14 reaching data. Missing data is an error, not a resampling cue.
    assert(isfield(metadata,'baseline') && isfield(metadata.baseline,'pathTraining') && ...
        isfield(metadata.baseline.pathTraining,'Retention'), ...
        'SAC:C14BehaviorScenarios','Missing saved C14 reaching validation data in starting.mat.');
    reaching = metadata.baseline.pathTraining.Retention;
    assert(all(isfield(reaching,{'AbsoluteTargets','InitialQ','InitialPositions','Fixed','Random'})), ...
        'SAC:C14BehaviorScenarios','Incomplete saved reaching bank.');
    validateattributes(reaching.AbsoluteTargets,{'double'},{'size',[120 3],'real','finite'});
    validateattributes(reaching.InitialQ,{'double'},{'size',[120 9],'real','finite'});
    validateattributes(reaching.InitialPositions,{'double'},{'size',[120 3],'real','finite'});
    assert(numel(pathBanks)==4 && pathBanks(4).RemainingFraction==1 && ...
        isequaln(pathBanks(4).InitialQ,pathBanks(4).OriginalInitialQ), ...
        'SAC:C14BehaviorScenarios','Missing exact saved P100 parent starts for the fixed ready pose.');
    parents = pathBanks(4).OriginalInitialQ;
    fixedQ = parents(1,:);
    assert(isequal(parents,repmat(fixedQ,size(parents,1),1)) && isequal(fixedQ,base.q), ...
        'SAC:C14BehaviorScenarios','Saved fixed starts do not match the configured ready pose.');
    assert(isequal(size(reaching.Fixed.Goals),[120 3]) && ...
        isequal(reaching.Fixed.Goals,reaching.Random.Goals), ...
        'SAC:C14BehaviorScenarios','Fixed/random reaching sets must share ordered targets.');
    readyPositions = reaching.AbsoluteTargets-reaching.Fixed.Goals;
    assert(max(abs(readyPositions-repmat(base.pEE.',120,1)),[],'all')<1e-9, ...
        'SAC:C14BehaviorScenarios','Saved target offsets do not match the configured ready EE position.');
    common = struct('AbsoluteTargets',reaching.AbsoluteTargets, ...
        'ObstacleCenter',base.obstacle.Pose(1:3,4).','ObstacleRadius',base.obstacle.Radius);
    fixed = common;
    fixed.InitialQ = repmat(fixedQ,120,1);
    fixed.InitialPositions = readyPositions;
    randomized = common;
    randomized.InitialQ = reaching.InitialQ;
    randomized.InitialPositions = reaching.InitialPositions;
    scenarios = struct('Fixed',fixed,'Randomized',randomized, ...
        'Source',"starting.mat baseline.pathTraining.Retention; fixed q from saved P100 parent starts");
end

function scenarios = savedObstacleScenarios(saved,base)
% Keep the original arrays/order; never generate replacement validation cases.
    banks = saved.pathBanks;
    assert(isfield(saved.envCfg,'c12PathValidationBank') && ...
        isequaln(banks(:),saved.envCfg.c12PathValidationBank(:)), ...
        'SAC:C14BehaviorScenarios','Saved path banks differ from the exact C14 environment configuration.');
    required = {'Seed','Stage','PathGuided','RemainingFraction','InitialQ','InitialPositions', ...
        'AbsoluteTargets','ObstacleCenters','ObstacleRadii'};
    assert(numel(banks)==4 && all(isfield(banks,required)), ...
        'SAC:C14BehaviorScenarios','Expected the complete saved four-level active-obstacle bank.');
    names = ["P25","P50","P75","P100"]; fractions = [0.25 0.50 0.75 1];
    scenarios = struct();
    for level = 1:4
        bank = banks(level);
        assert(bank.Seed==2061 && string(bank.Stage)=="A" && isequal(bank.PathGuided,true) && ...
            bank.RemainingFraction==fractions(level), ...
            'SAC:C14BehaviorScenarios','Expected seed-2061 P25/P50/P75/P100 banks in their saved order.');
        validateattributes(bank.InitialQ,{'double'},{'size',[40 9],'real','finite'});
        validateattributes(bank.InitialPositions,{'double'},{'size',[40 3],'real','finite'});
        validateattributes(bank.AbsoluteTargets,{'double'},{'size',[40 3],'real','finite'});
        validateattributes(bank.ObstacleCenters,{'double'},{'size',[40 3],'real','finite'});
        validateattributes(bank.ObstacleRadii,{'double'},{'size',[40 1],'real','finite','positive'});
        assert(all(bank.ObstacleRadii==0.02) && ...
            all(vecnorm(bank.AbsoluteTargets-bank.InitialPositions,2,2)>base.params.positionTolerance), ...
            'SAC:C14BehaviorScenarios','Saved obstacle radii or initial target distances are inconsistent.');
        shared = {'AbsoluteTargets','ObstacleCenters','ObstacleRadii'};
        for field = 1:numel(shared)
            assert(isequaln(bank.(shared{field}),banks(1).(shared{field})), ...
                'SAC:C14BehaviorScenarios','Levels must preserve their matched parent targets and physical obstacles.');
        end
        scenarios.(names(level)) = bank;
    end
    scenarios.Source = "Exact config.mat pathBanks; active physical spheres, no resampling";
end

function [episodes,traces] = evaluateScenarios(policy,base,bank,agentName,policyName,startName, ...
        repetitions,evaluationSeed,startIndex,obstacleMode)
    scenarioCount = size(bank.InitialQ,1);
    count = scenarioCount*repetitions;
    records = cell(count,1); traces = cell(count,1);
    maxSteps = base.params.maxSteps;
    scale = base.params.maxIncrement;
    if isscalar(scale), scale=repmat(scale,7,1); end
    assert(numel(scale)==7 && maxSteps>=50,'SAC:C14BehaviorEnvironment','Unexpected action scale or episode horizon.');
    for repetition = 1:repetitions
        for scenario = 1:scenarioCount
            index = (repetition-1)*scenarioCount+scenario;
            episodeSeed = evaluationSeed+100000*(startIndex-1)+1000*(repetition-1)+scenario;
            rng(episodeSeed,'twister');
            reset(policy); % Policy only; never reset(agent) or its replay.
            state = base;
            state.q = bank.InitialQ(scenario,:);
            state.target = bank.AbsoluteTargets(scenario,:).';
            if obstacleMode
                obstacleRadius = bank.ObstacleRadii(scenario);
                obstacleCenter = bank.ObstacleCenters(scenario,:);
            else
                obstacleRadius = bank.ObstacleRadius;
                obstacleCenter = bank.ObstacleCenter;
            end
            state.obstacle = collisionSphere(obstacleRadius);
            state.obstacle.Pose = trvec2tform(obstacleCenter);
            assert(~isfield(state.params,'startJointRanges') && ~isfield(state.params,'ikSolver') && ...
                ~isfield(state.params,'obstacleFractionRange') && ~isfield(state,'pathTrainingEpisodeID'), ...
                'SAC:C14BehaviorScenarios','Replay reset must not sample scenarios or track training.');
            [raw,state] = environment.main.resetFunction(state);
            assert(isequal(state.q,bank.InitialQ(scenario,:)) && ...
                isequal(state.target,bank.AbsoluteTargets(scenario,:).') && ...
                state.obstacle.Radius==obstacleRadius && ...
                isequal(state.obstacle.Pose(1:3,4).',obstacleCenter) && ...
                norm(state.pEE-bank.InitialPositions(scenario,:).')<1e-9, ...
                'SAC:C14BehaviorScenarios','Numerical replay changed a saved start or target.');
            observation = SAC_Environment("encode",raw,state);
            distance = zeros(maxSteps+1,1);
            actionMagnitude = zeros(maxSteps,1); incrementMagnitude = zeros(maxSteps,1);
            distance(1) = norm(state.target-state.pEE);
            if obstacleMode
                clearance = zeros(maxSteps+1,1); retainedClearance = zeros(maxSteps+1,1);
                contacts = false(maxSteps+1,1); rejectedClearance = NaN(maxSteps,1);
                [clearance(1),contacts(1)] = clearanceMetrics(state.obstacleClearances);
                retainedClearance(1) = clearance(1);
                rejectedContact = false;
            end
            done = false;
            for step = 1:maxSteps
                assert(isequal(size(observation),[21 1]) && all(isfinite(observation)), ...
                    'SAC:C14BehaviorObservation','Expected finite 21-input observations.');
                actionCell = getAction(policy,{observation});
                assert(iscell(actionCell) && numel(actionCell)==1 && ...
                    isequal(size(actionCell{1}),[7 1]) && all(isfinite(actionCell{1})) && ...
                    all(abs(actionCell{1})<=1), ...
                    'SAC:C14BehaviorAction','Policy returned invalid normalized joint actions.');
                action = actionCell{1};
                actionMagnitude(step) = norm(double(action),2);
                incrementMagnitude(step) = norm(double(action(:)).*scale(:),2);
                if obstacleMode
                    candidateQ = state.q;
                    candidateAction = action(:).*scale(:); % Same arithmetic/types as normalizedStep.
                    candidateQ(1:7) = candidateQ(1:7)+candidateAction(:).';
                end
                [observation,~,done,state] = SAC_Environment("step",action,state);
                distance(step+1) = norm(state.target-state.pEE);
                assert(all(isfinite(observation)) && isfinite(distance(step+1)), ...
                    'SAC:C14BehaviorObservation','Nonfinite observation or target distance.');
                if obstacleMode
                    % Valid steps/reset already computed these full-body distances.
                    % Rejections retain the previous pose's cache by design.
                    [retainedClearance(step+1),contacts(step+1)] = clearanceMetrics(state.obstacleClearances);
                    clearance(step+1) = retainedClearance(step+1);
                    if state.failureCode==3
                        % Measure the tested candidate, not just the retained q.
                        % One-output world-only query: no copied-model verification
                        % and no extra collision query on ordinary accepted steps.
                        candidateDistances = collision.physicalBodyObstacleClearances( ...
                            state.robot,candidateQ,state.obstacle);
                        [candidateClearance,candidateContact] = clearanceMetrics(candidateDistances);
                        rejectedClearance(step) = candidateClearance;
                        clearance(step+1) = min(clearance(step+1),candidateClearance);
                        contacts(step+1) = contacts(step+1) || candidateContact;
                        rejectedContact = rejectedContact || candidateContact;
                    end
                end
                if done, break; end
            end
            assert(done,'SAC:C14BehaviorTermination','Environment failed to terminate at its saved horizon.');
            finalError = distance(step+1);
            success = state.failureCode==0 && finalError<=state.params.positionTolerance;
            tailCount = 0; tailAction = NaN; tailIncrement = NaN; tailDistance = NaN;
            if state.failureCode==4
                tailIndices = max(1,step-49):step;
                tailCount = numel(tailIndices);
                tailAction = mean(actionMagnitude(tailIndices));
                tailIncrement = mean(incrementMagnitude(tailIndices));
                tailDistance = mean(distance(tailIndices+1)); % Post-action distance.
            end
            records{index} = struct('Agent',agentName,'Policy',policyName,'StartSet',startName, ...
                'Scenario',scenario,'Repetition',repetition,'Seed',episodeSeed, ...
                'Success',success,'FinalErrorM',finalError,'FailureCode',state.failureCode,'Steps',step, ...
                'Between2And3Cm',finalError>0.02 && finalError<=0.03, ...
                'TimeoutTailSteps',tailCount,'TimeoutTailMeanNormalizedActionL2',tailAction, ...
                'TimeoutTailMeanJointIncrementL2Rad',tailIncrement, ...
                'TimeoutTailMeanTargetDistanceM',tailDistance);
            traces{index} = struct('Step',(0:step).','TargetDistanceM',distance(1:step+1), ...
                'NormalizedActionL2',actionMagnitude(1:step),'JointIncrementL2Rad',incrementMagnitude(1:step), ...
                'InitialQ',bank.InitialQ(scenario,:),'AbsoluteTarget',bank.AbsoluteTargets(scenario,:));
            if obstacleMode
                records{index}.Level = startName;
                records{index}.RemainingFraction = bank.RemainingFraction;
                records{index}.ObstacleContactEpisode = any(contacts(1:step+1));
                records{index}.ObstacleContactOnRejectedAction = rejectedContact;
                records{index}.InitialObstacleClearanceM = clearance(1);
                records{index}.MinimumObstacleClearanceM = min(clearance(1:step+1));
                records{index}.FinalRetainedObstacleClearanceM = retainedClearance(step+1);
                traces{index}.ObstacleCenter = obstacleCenter;
                traces{index}.ObstacleRadius = obstacleRadius;
                traces{index}.ObstacleClearanceM = clearance(1:step+1);
                traces{index}.RetainedObstacleClearanceM = retainedClearance(1:step+1);
                traces{index}.RejectedCandidateObstacleClearanceM = rejectedClearance(1:step);
                traces{index}.ObstacleContact = contacts(1:step+1);
            end
        end
    end
    episodes = vertcat(records{:});
end

function summary = summarizeEpisodes(episodes)
    success = [episodes.Success]; timeout = [episodes.FailureCode]==4;
    successfulSteps = NaN; tailAction = NaN; tailIncrement = NaN; tailDistance = NaN;
    if any(success), successfulSteps=mean([episodes(success).Steps]); end
    if any(timeout)
        tailAction = mean([episodes(timeout).TimeoutTailMeanNormalizedActionL2]);
        tailIncrement = mean([episodes(timeout).TimeoutTailMeanJointIncrementL2Rad]);
        tailDistance = mean([episodes(timeout).TimeoutTailMeanTargetDistanceM]);
    end
    summary = struct('Agent',episodes(1).Agent,'Policy',episodes(1).Policy,'StartSet',episodes(1).StartSet, ...
        'Repetitions',numel(unique([episodes.Repetition])),'Episodes',numel(episodes), ...
        'Successes',sum(success),'SuccessRate',mean(success),'MeanFinalErrorM',mean([episodes.FinalErrorM]), ...
        'MedianFinalErrorM',median([episodes.FinalErrorM]),'Collisions',sum([episodes.FailureCode]==3), ...
        'JointLimitFailures',sum([episodes.FailureCode]==2),'Timeouts',sum(timeout), ...
        'InvalidActions',sum([episodes.FailureCode]==1),'MeanSuccessfulSteps',successfulSteps, ...
        'Between2And3CmCount',sum([episodes.Between2And3Cm]), ...
        'Between2And3CmPercent',100*mean([episodes.Between2And3Cm]), ...
        'TimeoutTailMeanNormalizedActionL2',tailAction,'TimeoutTailMeanJointIncrementL2Rad',tailIncrement, ...
        'TimeoutTailMeanTargetDistanceM',tailDistance);
end

function [clearance,contact] = clearanceMetrics(distances)
% Same physical surface/contact definition as the established path evaluator.
% NaN denotes overlap. Zero is contact, not an extra termination condition.
    assert(isvector(distances) && ~isempty(distances) && ...
        all(isnan(distances(:)) | distances(:)>=0), ...
        'SAC:C14BehaviorClearance','Invalid physical obstacle distance vector.');
    distances = distances(:);
    contact = any(isnan(distances) | distances==0);
    distances(isnan(distances)) = 0;
    clearance = min(distances);
    assert(isfinite(clearance),'SAC:C14BehaviorClearance','No finite physical robot/obstacle separation.');
end

function summary = summarizeObstacleEpisodes(episodes)
    summary = summarizeEpisodes(episodes);
    levels = unique([episodes.Level]);
    if numel(levels)==1
        summary.Level = levels(1);
        summary.RemainingFraction = episodes(1).RemainingFraction;
    else
        summary.Level = "AllLevels";
        summary.StartSet = "AllLevels";
        summary.RemainingFraction = NaN;
    end
    summary.LevelCount = numel(levels);
    summary.ObstacleContactEpisodes = sum([episodes.ObstacleContactEpisode]);
    summary.ObstacleContactRate = mean([episodes.ObstacleContactEpisode]);
    summary.ObstacleContactsOnRejectedActions = sum([episodes.ObstacleContactOnRejectedAction]);
    summary.MinimumObstacleClearanceM = min([episodes.MinimumObstacleClearanceM]);
    summary.MeanEpisodeMinimumObstacleClearanceM = mean([episodes.MinimumObstacleClearanceM]);
end

function printObstacleSummary(s)
    fprintf(['%s | %s | %s: %d/%d (%.1f%%); collisions %d, obstacle-contact episodes %d, ' ...
        'joint limits %d, timeouts %d; mean error %.3f cm; minimum clearance %.4g m\n'], ...
        s.Agent,s.Policy,s.Level,s.Successes,s.Episodes,100*s.SuccessRate, ...
        s.Collisions,s.ObstacleContactEpisodes,s.JointLimitFailures,s.Timeouts, ...
        100*s.MeanFinalErrorM,s.MinimumObstacleClearanceM);
end

function printSummary(s)
    fprintf(['%s | %s | %s: %d/%d (%.1f%%); error mean/median %.3f/%.3f cm; ' ...
        'C/J/T %d/%d/%d; success steps %.1f; 2-3 cm %.1f%%; ' ...
        'timeout tail |a| %.4g (%.4g rad), distance %.3f cm\n'], ...
        s.Agent,s.Policy,s.StartSet,s.Successes,s.Episodes,100*s.SuccessRate, ...
        100*s.MeanFinalErrorM,100*s.MedianFinalErrorM,s.Collisions,s.JointLimitFailures,s.Timeouts, ...
        s.MeanSuccessfulSteps,s.Between2And3CmPercent,s.TimeoutTailMeanNormalizedActionL2, ...
        s.TimeoutTailMeanJointIncrementL2Rad,100*s.TimeoutTailMeanTargetDistanceM);
end

function [fig,selection] = plotRepresentativeFailures(episodes,traces)
% Prefer near-goal timeouts, then paired failures, then any other failed case.
% Both curves in a panel use the SAME saved scenario and repetition/seed.
    fig = figure('Name','C14 starting vs final: representative reaching failures','Color','w');
    layout = tiledlayout(fig,2,2,'TileSpacing','compact','Padding','compact');
    policyNames = ["Deterministic","Stochastic"]; startNames = ["Fixed","Randomized"];
    choices = {};
    for policyIndex = 1:2
        for startIndex = 1:2
            policyName = policyNames(policyIndex); startName = startNames(startIndex);
            starting = find(episodes.Agent=="Starting" & episodes.Policy==policyName & episodes.StartSet==startName);
            final = find(episodes.Agent=="Final" & episodes.Policy==policyName & episodes.StartSet==startName);
            assert(isequal(episodes.Scenario(starting),episodes.Scenario(final)) && ...
                isequal(episodes.Repetition(starting),episodes.Repetition(final)) && ...
                isequal(episodes.Seed(starting),episodes.Seed(final)), ...
                'SAC:C14BehaviorPlots','Paired trajectory scenarios/seeds do not match.');
            failed = ~episodes.Success(starting) | ~episodes.Success(final);
            ax = nexttile(layout);
            title(ax,policyName+" / "+startName); xlabel(ax,'Step'); ylabel(ax,'Target distance (cm)');
            hold(ax,'on'); grid(ax,'on');
            if ~any(failed)
                yline(ax,2,'k--','2 cm success threshold');
                ylim(ax,[0 3]);
                text(ax,0.5,0.5,'No failed episodes in this comparison','Units','normalized', ...
                    'HorizontalAlignment','center');
                continue;
            end
            timeouts = (episodes.FailureCode(starting)==4)+(episodes.FailureCode(final)==4);
            nearTimeout = (episodes.FailureCode(starting)==4 & episodes.Between2And3Cm(starting)) | ...
                (episodes.FailureCode(final)==4 & episodes.Between2And3Cm(final));
            pairedFailures = ~episodes.Success(starting) & ~episodes.Success(final);
            priority = 100*double(nearTimeout)+10*double(pairedFailures)+double(timeouts);
            priority(~failed) = -Inf;
            [~,index] = max(priority);
            first = starting(index); last = final(index);
            plot(ax,traces{first}.Step,100*traces{first}.TargetDistanceM,'LineWidth',1.4,'DisplayName','Starting');
            plot(ax,traces{last}.Step,100*traces{last}.TargetDistanceM,'LineWidth',1.4,'DisplayName','Final');
            yline(ax,2,'k--','DisplayName','2 cm success threshold');
            maximumCm = 100*max([traces{first}.TargetDistanceM;traces{last}.TargetDistanceM]);
            ylim(ax,[0 max(3,1.05*maximumCm)]);
            legend(ax,'Location','best');
            title(ax,sprintf('%s / %s: scenario %d, repetition %d', ...
                policyName,startName,episodes.Scenario(first),episodes.Repetition(first)));
            choices{end+1,1} = struct('Policy',policyName,'StartSet',startName, ...
                'Scenario',episodes.Scenario(first),'Repetition',episodes.Repetition(first), ...
                'Seed',episodes.Seed(first),'StartingEpisodeRow',first,'FinalEpisodeRow',last, ...
                'StartingFailureCode',episodes.FailureCode(first),'FinalFailureCode',episodes.FailureCode(last)); %#ok<AGROW>
        end
    end
    title(layout,'Identical saved scenarios; near-goal timeouts preferred for display');
    if isempty(choices), selection=table(); else, selection=struct2table(vertcat(choices{:})); end
end

function state = captureLearningState(agent)
% Same read-only R2025b inspection convention as the existing C14 preflight.
    saved = saveobj(agent);
    required = {'Actor','Critic','TargetCritic','ActorOptimizer','CriticOptimizer','EntropyOptimizer','PolicyState'};
    assert(all(isfield(saved,required)) && numel(saved.Critic)==2 && numel(saved.TargetCritic)==2, ...
        'SAC:C14BehaviorState','Complete serialized SAC learning state is required.');
    state = struct();
    state.Actor = getLearnableParameters(saved.Actor);
    state.ActorState = saved.Actor.State;
    for i = 1:2
        state.Critics{i} = getLearnableParameters(saved.Critic(i));
        state.CriticStates{i} = saved.Critic(i).State;
        state.Targets{i} = getLearnableParameters(saved.TargetCritic(i));
        state.TargetStates{i} = saved.TargetCritic(i).State;
    end
    previousWarning = warning('off','MATLAB:structOnObject');
    warningGuard = onCleanup(@() warning(previousWarning)); %#ok<NASGU>
    state.ActorOptimizer = struct(saved.ActorOptimizer);
    for i = 1:numel(saved.CriticOptimizer), state.CriticOptimizer{i}=struct(saved.CriticOptimizer(i)); end
    state.EntropyOptimizer = struct(saved.EntropyOptimizer);
    state.PolicyState = saved.PolicyState;
    state.Options = optionSnapshot(agent.AgentOptions);
    state.UseExplorationPolicy = agent.UseExplorationPolicy;
    state.ReplayLength = agent.ExperienceBuffer.Length;
    state.Replay = allExperiences(agent.ExperienceBuffer);
end

function result = verifyLearningState(before,agent,name)
    after = captureLearningState(agent);
    fields = fieldnames(before);
    for i = 1:numel(fields)
        assert(isequaln(before.(fields{i}),after.(fields{i})), ...
            'SAC:C14BehaviorState','Evaluation changed %s agent state: %s.',name,fields{i});
    end
    result = struct('Agent',name,'ReplayLength',after.ReplayLength,'WeightsUnchanged',true, ...
        'TargetNetworksUnchanged',true,'OptimizersUnchanged',true,'ReplayUnchanged',true, ...
        'PolicyStateAndOptionsUnchanged',true);
end

function snapshot = optionSnapshot(value)
    if isempty(value) || isstring(value) || isnumeric(value) || islogical(value) || ischar(value)
        snapshot = value;
    elseif iscell(value)
        snapshot = cell(size(value));
        for i = 1:numel(value), snapshot{i}=optionSnapshot(value{i}); end
    elseif isstruct(value) || isobject(value)
        entries = cell(size(value));
        for i = 1:numel(value)
            if isstruct(value), names=fieldnames(value(i)); else, names=properties(value(i)); end
            item = struct();
            for j = 1:numel(names), item.(names{j})=optionSnapshot(value(i).(names{j})); end
            entries{i} = item;
        end
        if isscalar(value), snapshot=entries{1}; else, snapshot=entries; end
    else
        snapshot = value;
    end
end

function hash = fileSHA256(file)
    fid = fopen(file,'rb');
    assert(fid>=0,'SAC:C14BehaviorSource','Cannot read source MAT file.');
    fileGuard = onCleanup(@() fclose(fid)); %#ok<NASGU>
    digest = java.security.MessageDigest.getInstance('SHA-256');
    while ~feof(fid), digest.update(fread(fid,1048576,'*uint8')); end
    hash = string(lower(reshape(dec2hex(typecast(digest.digest(),'uint8'),2).',1,[])));
end
