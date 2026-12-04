function report = diagnoseC13LinkClearanceObservations()
%DIAGNOSEC13LINKCLEARANCEOBSERVATIONS Lightweight evaluation only; no files/learning.
% Builds static environments and fresh interface-only agents. No checkpoint,
% validation-bank load, scenario planning, demonstrations or replay insertion.
% Includes independent isolated-geometry robot copies, not another cache check.
    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    addpath(root,fullfile(root,'Scripts'),fullfile(root,'Scripts','SAC'));
    before = rng;
    guard = onCleanup(@() rng(before)); %#ok<NASGU>
    rng(2073,'twister');
    cfg = struct('curriculum',13,'mode',"evaluate", ...
        'c13LinkClearanceObservations',true,'c12Stage',"A", ...
        'c12PathGuidedTraining',true,'c12PathRemainingFraction',0.25, ...
        'goalX',[0.12 0.20],'goalY',[-0.05 0.05],'goalZ',[-0.12 -0.04], ...
        'familiarProbability',0.5,'obstacleWeight',0.10,'obstacleSafetyDistance',0.05);
    [base,oi21,ai] = SAC_Environment("template",cfg);
    tolerance = 1e-7;
    assert(isequal(oi21.Dimension,[21 1]) && isequal(ai.Dimension,[7 1]));
    assert(isequal(ai.LowerLimit,-ones(7,1)) && isequal(ai.UpperLimit,ones(7,1)));
    mapping = base.params.linkClearanceMapping;
    assert(mapping.Verified && isequal(mapping.Groups,expectedGroups()));
    assert(strcmp(mapping.DistanceRowNames{end},base.robot.BaseName));

    % Reset a static inactive scene. No scenario generator or RRT is invoked.
    [inactiveObs,inactive] = staticReset(base);
    inactiveError = verifySnapshot(inactive,inactiveObs,tolerance);
    assert(isequal(inactiveObs(15:21),ones(7,1)),'Inactive sphere must encode seven ones.');
    legacy = withoutLinkObservations(inactive);
    [legacyObs,legacy] = staticReset(legacy);
    assert(isequal(legacyObs,inactiveObs(1:14)));

    % Check both real rlFunctionEnv interfaces and fresh network input/output
    % dimensions, without training or applying a policy-generated action.
    env21 = rlFunctionEnv(oi21,ai,@diagnosticStep,@() staticReset(inactive));
    oi14 = rlNumericSpec([14 1],Name="PandaObservations");
    env14 = rlFunctionEnv(oi14,ai,@diagnosticStep,@() staticReset(legacy));
    environments = {env14,env21};
    for index = 1:2
        env = environments{index};
        agent = rlSACAgent(getObservationInfo(env),getActionInfo(env), ...
            rlAgentInitializationOptions(NumHiddenUnit=128,UseRNN=false,Normalization="none"));
        [observation,~] = staticReset(legacy);
        if index==2, [observation,~]=staticReset(inactive); end
        assert(isequal(getObservationInfo(agent).Dimension,size(observation)));
        policy = getGreedyPolicy(agent);
        action = getAction(policy,{observation});
        assert(iscell(action) && isequal(size(action{1}),[7 1]) && ...
            all(isfinite(action{1})) && all(abs(action{1})<=1));
        assert(agent.ExperienceBuffer.Length==0,'Diagnostic must not collect replay.');
    end

    active = activeScene(base);
    [activeObs,active] = staticReset(active);
    activeError = verifySnapshot(active,activeObs,tolerance);
    assert(any(activeObs(15:21)<1),'Active diagnostic must exercise unsaturated clearances.');
    assert(any(active.obstacleClearances<active.params.reward.obstacleSafetyDistance), ...
        'Active diagnostic must exercise a nonzero obstacle-proximity reward.');
    moving = zeros(7,1); moving(1)=0.01;
    rows = cell(8,1);
    rows{1} = compareTransition(active,moving,0,"valid motion",false,tolerance);
    rows{2} = compareTransition(active,1.01*ones(7,1),1,"invalid bounds",true,tolerance);
    rows{3} = compareTransition(active,NaN(7,1),1,"nonfinite rejected action",true,tolerance);
    rows{4} = compareTransition(inactive,zeros(7,1),0,"inactive valid step",false,tolerance);
    success = active; success.target=success.pEE;
    rows{5} = compareTransition(success,zeros(7,1),0,"success",false,tolerance);
    timeout = active; timeout.stepCount=timeout.params.maxSteps-1;
    rows{6} = compareTransition(timeout,zeros(7,1),4,"timeout",false,tolerance);
    [collisionState,collisionAction] = collisionRejection(active);
    rows{7} = compareTransition(collisionState,collisionAction,3,"collision rejection",true,tolerance);
    % A physical joint-limit rejection at an otherwise valid retained pose:
    % find a safe boundary configuration, disabling only reset's start-workspace
    % constraint while constructing this diagnostic state (step does not use it).
    [limitState,limitAction] = jointLimitRejection(inactive);
    rows{8} = compareTransition(limitState,limitAction,2,"joint-limit rejection",true,tolerance);

    dimensionRejected = false;
    try
        SAC_Environment("step",zeros(6,1),active);
    catch cause
        dimensionRejected = contains(string(cause.message),"seven normalized joint actions");
        if ~dimensionRejected, rethrow(cause); end
    end
    assert(dimensionRejected,'Wrong action dimensions must be rejected.');
    checks = struct2table(vertcat(rows{:}));
    report = struct('Passed',true,'EvaluationOnly',true,'TrainingStarted',false, ...
        'ObservationDimensions',[14 21],'ActionDimension',7,'Mapping',mapping, ...
        'InactiveClearances',inactiveObs(15:21),'ActiveClearances',activeObs(15:21), ...
        'MaximumResetPhysicalError',max(inactiveError,activeError), ...
        'PhysicalVerificationMethod',mapping.VerificationMethod, ...
        'WrongActionDimensionRejected',dimensionRejected,'Checks',checks, ...
        'CheckpointsLoaded',false,'ReplayInserted',false,'FilesWritten',false);
    disp(checks);
    fprintf('PASS: C13 14/21 interfaces, named-body mapping, physical clearances, reset/step/rejection caches, rewards and termination.\n');
end

function groups = expectedGroups()
    groups = {{'panda_link1'}; {'panda_link2'}; {'panda_link3'}; ...
        {'panda_link4'}; {'panda_link5'}; {'panda_link6'}; ...
        {'panda_link7','panda_link8','panda_hand','panda_leftfinger','panda_rightfinger'}};
end

function state = withoutLinkObservations(state)
    state.params.linkClearanceObservations = false;
    if isfield(state.params,'linkClearanceMapping')
        state.params = rmfield(state.params,'linkClearanceMapping');
    end
    if isfield(state,'obstacleClearances'), state=rmfield(state,'obstacleClearances'); end
end

function [observation,state] = staticReset(state)
    [raw,state] = environment.main.resetFunction(state);
    observation = SAC_Environment("encode",raw,state);
end

function [obs,reward,done,state] = diagnosticStep(action,state)
    [obs,reward,done,state] = SAC_Environment("step",action,state);
end

function error = verifySnapshot(state,observation,tolerance)
    assert(isequal(size(observation),[21 1]) && all(isfinite(observation)));
    [physical,independent,physicalNames] = collision.physicalBodyObstacleClearances( ...
        state.robot,state.q,state.obstacle);
    expectedNames = [state.robot.BodyNames(:); {state.robot.BaseName}];
    assert(isequal(physicalNames,expectedNames) && ...
        isequal(state.params.linkClearanceMapping.DistanceRowNames,physicalNames));
    cached = state.obstacleClearances;
    assert(isequal(size(cached),size(physical)) && isequal(size(independent),size(physical)));
    assert(~any(isnan(physical)) && ~any(isnan(independent)) && ...
        ~any(isnan(cached)) && isequal(isinf(cached),isinf(physical)) && ...
        isequal(isinf(physical),isinf(independent)));
    finite = isfinite(independent);
    error = max([0;abs(cached(finite)-independent(finite)); ...
        abs(physical(finite)-independent(finite))]);
    assert(error<tolerance,'Cached/world-only distances differ from isolated-body physical separations.');
    groups = expectedGroups();
    expected = zeros(7,1);
    for group = 1:7
        % Resolve names independently of the production mapping.Rows reduction.
        [present,indices] = ismember(groups{group},physicalNames);
        assert(all(present));
        expected(group) = min(min(independent(indices))/0.20,1);
    end
    assert(all(isfinite(expected)) && max(abs(observation(15:21)-expected))<tolerance);
end

function row = compareTransition(state,action,expectedCode,label,retained,tolerance)
    assert(isequal(size(action),[7 1]));
    original = withoutLinkObservations(state);
    [obs21,r21,d21,next21] = SAC_Environment("step",action,state);
    [obs14,r14,d14,next14] = SAC_Environment("step",action,original);
    assert(isequal(size(obs14),[14 1]) && all(isfinite(obs14)));
    assert(isequal(obs21(1:14),obs14) && abs(r21-r14)<1e-12 && d21==d14);
    assert(isequal(next21.q,next14.q) && isequal(next21.pEE,next14.pEE) && ...
        next21.failureCode==next14.failureCode && next21.failureCode==expectedCode);
    physicalError = verifySnapshot(next21,obs21,tolerance);
    if retained
        assert(isequal(next21.q,state.q) && ...
            isequal(next21.obstacleClearances,state.obstacleClearances));
    end
    if any(expectedCode==[1 2 3 4]) || label=="success", assert(d21); end
    if label=="valid motion", assert(~isequal(next21.q,state.q)); end
    row = struct('Case',label,'FailureCode',next21.failureCode,'Done',d21, ...
        'Reward',r21,'RewardDifference',abs(r21-r14),'MaximumPhysicalError',physicalError, ...
        'FiniteObservations',all(isfinite(obs21)),'Passed',true);
end

function state = activeScene(base)
    directions = [eye(3);-eye(3)];
    for radius = [0.08 0.12 0.16]
        for direction = 1:size(directions,1)
            state = base;
            state.obstacle = collisionSphere(0.02);
            state.obstacle.Pose = trvec2tform(base.pEE.'+radius*directions(direction,:));
            [contact,distances] = collision.checkRobotCollision( ...
                state.robot,state.q,state.obstacle,state.params.skipPairs);
            if ~contact && min(distances)>0.005 && min(distances)<0.19
                % Exercise reward shaping as well as unsaturated observations.
                % This static diagnostic sphere is not a training scenario.
                state.obstacle = collisionSphere(0.02+max(0,min(distances)-0.025));
                state.obstacle.Pose = trvec2tform(base.pEE.'+radius*directions(direction,:));
                return;
            end
        end
    end
    error('SAC:ClearanceDiagnostic','Could not construct a safe unsaturated active scene.');
end

function [state,action] = collisionRejection(base)
    % Place a sphere boundary between a retained pose and a nearby candidate.
    % Only diagnostic actions are constructed; they never enter SAC or replay.
    originalDistance = min(base.obstacleClearances);
    for joint = 1:7
        for direction = [-1 1]
            action = zeros(7,1); action(joint)=direction;
            qCandidate = base.q;
            qCandidate(joint) = qCandidate(joint)+direction*base.params.maxIncrement;
            [contact,distances] = collision.checkRobotCollision( ...
                base.robot,qCandidate,base.obstacle,base.params.skipPairs);
            candidateDistance = min(distances);
            if contact || candidateDistance>=originalDistance-1e-6, continue; end
            state = base;
            state.obstacle = collisionSphere(base.obstacle.Radius+ ...
                (originalDistance+candidateDistance)/2);
            state.obstacle.Pose = base.obstacle.Pose;
            retainedContact = collision.checkRobotCollision( ...
                state.robot,state.q,state.obstacle,state.params.skipPairs);
            rejectedContact = collision.checkRobotCollision( ...
                state.robot,qCandidate,state.obstacle,state.params.skipPairs);
            if ~retainedContact && rejectedContact
                [~,state] = staticReset(state);
                return;
            end
        end
    end
    error('SAC:ClearanceDiagnostic','Could not construct a valid-to-colliding action.');
end

function [state,action] = jointLimitRejection(base)
    for joint = 1:7
        for side = 1:2
            state = base;
            state.q(joint) = state.params.jointLimits(joint,side);
            if collision.checkRobotCollision(state.robot,state.q,state.obstacle,state.params.skipPairs)
                continue;
            end
            state.params = rmfield(state.params,'workspaceBox');
            [~,state] = staticReset(state);
            action = zeros(7,1); action(joint)=2*side-3;
            return;
        end
    end
    error('SAC:ClearanceDiagnostic','Could not construct a safe joint-limit diagnostic pose.');
end
