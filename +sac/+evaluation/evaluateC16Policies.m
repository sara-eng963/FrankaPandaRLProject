function evaluation = evaluateC16Policies(agent,base,pathBanks,reachingBank,repetitions,seeds)
%EVALUATEC16POLICIES Native SAC policies on immutable saved validation tasks.
% Screens use native stochastic execution only. Five-repetition confirmation
% also includes one native deterministic comparison per saved scenario.
% No agent reset, option assignment, training call or replay insertion occurs.
    validateattributes(repetitions,{'double'},{'scalar','integer','positive'});
    assert(any(repetitions==[1 5]),'SAC:C16Evaluation','Use one screening or five confirmation repetitions.');
    callerRng = rng;
    rngGuard = onCleanup(@() rng(callerRng)); %#ok<NASGU>
    assert(isequal(getObservationInfo(agent).Dimension,[21 1]) && ...
        isequal(getActionInfo(agent).Dimension,[7 1]) && ...
        base.params.positionTolerance==0.02 && numel(pathBanks)==4, ...
        'SAC:C16Evaluation','Expected the unchanged 21/7 interface and 2 cm success rule.');
    assert(~isfield(base,'expertCoordinator') && ~isfield(base,'pathTrainingEpisodeID'), ...
        'SAC:C16Autonomy','Evaluation must not participate in training.');
    labels = ["P25","P50","P75","P100"];
    policyNames = "Stochastic";
    if repetitions==5, policyNames=["Stochastic","Deterministic"]; end
    evaluation = struct();
    for policyIndex = 1:numel(policyNames)
        if policyIndex==1
            policy = getExplorationPolicy(agent);
            count = repetitions;
        else
            policy = getGreedyPolicy(agent);
            count = 1;
        end
        assert(isprop(policy,'UseMaxLikelihoodAction') && ...
            logical(policy.UseMaxLikelihoodAction)==(policyIndex==2), ...
            'SAC:C16Policy','Expected MATLAB native stochastic/greedy policies.');
        levels = cell(4,1); rows = cell(10,1); repetitionRows = {};
        for level = 1:4
            bank = pathBanks(level);
            inactiveBank = bank;
            inactiveBank.ObstacleCenters = repmat(base.obstacle.Pose(1:3,4).',40,1);
            % Same seeds for matched conditions, checkpoints and policies.
            active = rollouts(policy,base,bank,count,seeds.Obstacles,level);
            inactive = rollouts(policy,base,inactiveBank,count,seeds.Obstacles,level);
            % The inactive bank must describe its distant physical sphere,
            % not retain the active parent's clearance metadata. Reset has
            % already cached these distances; no extra collision query is used.
            inactiveBank.InitialObstacleClearances = inactive.InitialObstacleClearances(1:40);
            levels{level} = struct('Name',labels(level),'RemainingFraction',bank.RemainingFraction, ...
                'Bank',bank,'InactiveBank',inactiveBank,'Active',active,'Inactive',inactive, ...
                'ActiveRate',mean(active.Success),'InactiveRate',mean(inactive.Success));
            rows{2*level-1} = summaryRow(active,policyNames(policyIndex),labels(level)+"Active",0);
            rows{2*level} = summaryRow(inactive,policyNames(policyIndex),labels(level)+"Inactive",0);
            for repetition = 1:count
                repetitionRows{end+1,1} = summaryRow(active,policyNames(policyIndex), ...
                    labels(level)+"Active",repetition); %#ok<AGROW>
                repetitionRows{end+1,1} = summaryRow(inactive,policyNames(policyIndex), ...
                    labels(level)+"Inactive",repetition); %#ok<AGROW>
            end
        end
        fixedBank = reachingBank;
        fixedBank.InitialQ = repmat(base.q,120,1);
        fixedBank.InitialPositions = repmat(base.pEE.',120,1);
        fixedBank.ObstacleCenters = repmat(base.obstacle.Pose(1:3,4).',120,1);
        fixedBank.ObstacleRadii = repmat(base.obstacle.Radius,120,1);
        randomBank = fixedBank;
        randomBank.InitialQ = reachingBank.InitialQ;
        randomBank.InitialPositions = reachingBank.InitialPositions;
        fixed = rollouts(policy,base,fixedBank,count,seeds.Reaching,1);
        randomized = rollouts(policy,base,randomBank,count,seeds.Reaching,2);
        rows{9} = summaryRow(fixed,policyNames(policyIndex),"Fixed",0);
        rows{10} = summaryRow(randomized,policyNames(policyIndex),"Random",0);
        for repetition = 1:count
            repetitionRows{end+1,1} = summaryRow(fixed,policyNames(policyIndex),"Fixed",repetition); %#ok<AGROW>
            repetitionRows{end+1,1} = summaryRow(randomized,policyNames(policyIndex),"Random",repetition); %#ok<AGROW>
        end
        report = struct();
        report.Policy = policyNames(policyIndex);
        report.Repetitions = count;
        report.Levels = vertcat(levels{:});
        report.Fixed = fixed; report.Random = randomized;
        report.FixedRate = mean(fixed.Success); report.RandomRate = mean(randomized.Success);
        report.P25ActiveRate = report.Levels(1).ActiveRate;
        report.P50ActiveRate = report.Levels(2).ActiveRate;
        report.P75ActiveRate = report.Levels(3).ActiveRate;
        report.P100ActiveRate = report.Levels(4).ActiveRate;
        report.Retention = struct('Fixed',fixed,'Random',randomized, ...
            'FixedRate',report.FixedRate,'RandomRate',report.RandomRate, ...
            'AbsoluteTargets',reachingBank.AbsoluteTargets,'InitialQ',reachingBank.InitialQ, ...
            'InitialPositions',reachingBank.InitialPositions);
        report.Summary = struct2table(vertcat(rows{:}));
        report.PerRepetition = struct2table(vertcat(repetitionRows{:}));
        report.TrainingOutcomes = base.pathTrainingTracker.snapshot();
        report.EvaluationSeeds = seeds;
        report.SeedDefinition = "benchmark seed + 100000*(set-1) + 1000*(repetition-1) + scenario";
        evaluation.(policyNames(policyIndex)) = report;
        fprintf('\nC16 %s evaluation (%d repetition(s)); rates pool all scenario/repetition outcomes.\n', ...
            policyNames(policyIndex),count);
        disp(report.Summary);
        clear policy;
    end
end

function data = rollouts(policy,base,bank,repetitions,seed,setIndex)
    n = size(bank.InitialQ,1); total = n*repetitions;
    assert(n==40 || n==120,'SAC:C16Evaluation','Unexpected saved scenario count.');
    data = struct('Goals',repmat(bank.AbsoluteTargets-base.pEE.',repetitions,1), ...
        'Success',false(total,1),'FinalErrors',zeros(total,1), ...
        'FailureCodes',zeros(total,1),'Steps',zeros(total,1), ...
        'EpisodeReturns',zeros(total,1),'Repetition',zeros(total,1), ...
        'Scenario',zeros(total,1),'EpisodeSeeds',zeros(total,1), ...
        'InitialTargetDistances',zeros(total,1),'InitialObstacleClearances',zeros(total,1));
    for repetition = 1:repetitions
        for scenario = 1:n
            index = (repetition-1)*n+scenario;
            episodeSeed = seed+100000*(setIndex-1)+1000*(repetition-1)+scenario;
            rng(episodeSeed,'twister');
            reset(policy); % Extracted policy only; never reset the trained agent.
            state = base;
            state.q = bank.InitialQ(scenario,:);
            state.target = bank.AbsoluteTargets(scenario,:).';
            state.obstacle = collisionSphere(bank.ObstacleRadii(scenario));
            state.obstacle.Pose = trvec2tform(bank.ObstacleCenters(scenario,:));
            assert(~isfield(state.params,'startJointRanges') && ...
                ~isfield(state.params,'ikSolver') && ~isfield(state.params,'obstacleFractionRange'), ...
                'SAC:C16Evaluation','Saved scenario resets must not resample validation tasks.');
            [raw,state] = environment.main.resetFunction(state);
            assert(isequal(state.q,bank.InitialQ(scenario,:)) && ...
                isequal(state.target,bank.AbsoluteTargets(scenario,:).') && ...
                state.obstacle.Radius==bank.ObstacleRadii(scenario) && ...
                isequal(state.obstacle.Pose(1:3,4).',bank.ObstacleCenters(scenario,:)) && ...
                norm(state.pEE-bank.InitialPositions(scenario,:).')<1e-9, ...
                'SAC:C16Evaluation','Reset changed an exact saved initial state or target.');
            data.InitialTargetDistances(index) = norm(state.target-state.pEE);
            data.InitialObstacleClearances(index) = min(state.obstacleClearances,[],'all');
            observation = SAC_Environment("encode",raw,state);
            done = false; episodeReturn = 0;
            for step = 1:base.params.maxSteps
                assert(isequal(size(observation),[21 1]) && all(isfinite(observation)), ...
                    'SAC:C16Observation','Expected finite normalized 21-input observations.');
                action = getAction(policy,{observation});
                assert(iscell(action) && numel(action)==1 && ...
                    isequal(size(action{1}),[7 1]) && all(isfinite(action{1})) && ...
                    all(abs(action{1})<=1),'SAC:C16Action','Invalid native SAC action.');
                [observation,reward,done,state] = SAC_Environment("step",action{1},state);
                episodeReturn = episodeReturn+reward;
                if done, break; end
            end
            assert(done && all(isfinite(observation)), ...
                'SAC:C16Evaluation','Expected a finite terminal observation within the saved horizon.');
            data.FinalErrors(index) = norm(state.target-state.pEE);
            data.FailureCodes(index) = state.failureCode;
            data.Steps(index) = step;
            data.Success(index) = state.failureCode==0 && ...
                data.FinalErrors(index)<=base.params.positionTolerance;
            data.EpisodeReturns(index) = episodeReturn;
            data.Repetition(index) = repetition; data.Scenario(index) = scenario;
            data.EpisodeSeeds(index) = episodeSeed;
        end
    end
    data.OverallSuccessRate = mean(data.Success);
end

function row = summaryRow(data,policy,benchmark,repetition)
    subset = true(size(data.Success));
    if repetition>0, subset=data.Repetition==repetition; end
    success = data.Success(subset); failures = data.FailureCodes(subset);
    steps = data.Steps(subset); errors = data.FinalErrors(subset);
    row = struct('Policy',policy,'Benchmark',benchmark,'Repetition',repetition, ...
        'Successes',sum(success),'Episodes',sum(subset),'SuccessRate',mean(success), ...
        'Collisions',sum(failures==3),'CollisionRate',mean(failures==3), ...
        'JointLimitFailures',sum(failures==2),'Timeouts',sum(failures==4), ...
        'MeanFinalError',mean(errors),'MeanSuccessfulSteps',mean(steps(success)));
end
