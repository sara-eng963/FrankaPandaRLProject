%% Small rlFunctionEnv integration check; run manually, not during training.
% trainingEnvironmentTestOptions = struct('nResets',5,'seed',314159);
% Constructor validation, explicit validation and replay add a few resets to
% the consecutive-reset sample below. This is not the reliability benchmark.
if ~exist('trainingEnvironmentTestOptions','var')
    trainingEnvironmentTestOptions = struct();
end
controls = trainingEnvironmentTestOptions;
nResets = option(controls,'nResets',5);
seed = option(controls,'seed',314159);
validateattributes(nResets,{'double'},{'scalar','integer','>=',2});
validateattributes(seed,{'double'},{'scalar','integer','nonnegative','<=',2^32-1});
projectRoot = fileparts(fileparts(mfilename('fullpath')));
addpath(projectRoot);
rngBefore = rng;
checkEnvironments(projectRoot,nResets,seed);
assert(isequal(rngBefore,rng),'Integration test changed the caller RNG.');
disp('PASS: training/diagnostic rlFunctionEnv integration, state handoff and seeded replay.');

function checkEnvironments(projectRoot,nResets,seed)
    caller = RandStream.getGlobalStream;
    streamGuard = onCleanup(@() RandStream.setGlobalStream(caller));
    RandStream.setGlobalStream(RandStream('mt19937ar','Seed',0));
    visibility = get(groot,'DefaultFigureVisible');
    figuresBefore = findall(groot,'Type','figure','Name','Franka Panda - Robot Setup & FK');
    figureGuard = onCleanup(@() restoreSetupFigures(visibility,figuresBefore));
    set(groot,'DefaultFigureVisible','off');
    % Resolve the reserved seed through the actual course setup before any
    % randomized training constructor/reset uses the requested test seed.
    run(fullfile(projectRoot,'Scripts','create_rl_environment.m'));
    defaultEnv = env;
    checkStandardTransitions(initialState);
    assert(environmentMode=="diagnostic" && seed~=cfg.evalSeed, ...
        'Expected the fixed default; do not use the reserved evaluation seed.');
    defaultFixed = reset(defaultEnv);
    RandStream.setGlobalStream(RandStream('mt19937ar','Seed',seed));
    environmentMode = "training";
    run(fullfile(projectRoot,'Scripts','create_rl_environment.m'));
    trainingEnv = env;
    assert(environmentMode=="training" && ~cfg.visualizeRobot);
    assert(isequal(trainingEnv.StepFcn,@environment.main.stepFunction));
    checkSpecifications(trainingEnv);
    % The environment constructor already validates. Also exercise the public
    % validation entry point explicitly; it may leave Info after a test step.
    validateEnvironment(trainingEnv);
    observations = zeros(21,nResets);
    targets = zeros(3,nResets);
    for k = 1:nResets
        obs = reset(trainingEnv);
        state = trainingEnv.Info; % Documented public state handoff in R2025b.
        verifyTrainingReset(obs,state);
        observations(:,k) = obs;
        targets(:,k) = state.target;
        [next,reward,done] = step(trainingEnv,zeros(7,1));
        stepped = trainingEnv.Info;
        verifyObservation(next,stepped);
        assert(isscalar(reward) && isfinite(reward));
        assert(isscalar(done) && islogical(done) && ~done);
        assert(stepped.stepCount==1 && stepped.failureCode==0);
        assert(isequal(next,obs) && isequal(stepped.q,state.q));
        assert(abs(reward-expectedReward(state,stepped))<1e-12);
    end
    assert(any(any(diff(observations(1:7,:),1,2)~=0)), ...
        'Consecutive resets did not vary starting joints.');
    assert(any(any(diff(targets,1,2)~=0)), ...
        'Consecutive resets did not vary Cartesian goals.');
    % External replay only: restore both global-stream ownership and the RNG
    % snapshot. Assigning State on a saved handle alone does not ensure that
    % handle is still the global stream used by the next reset.
    stream = RandStream.getGlobalStream;
    replayState = rng;
    first = reset(trainingEnv); firstInfo = trainingEnv.Info;
    firstEndRNG = rng;
    firstChangedStream = ~isequal(stream,RandStream.getGlobalStream);
    RandStream.setGlobalStream(stream);
    rng(replayState);
    assert(isequal(replayState,rng), ...
        'Replay test did not restore the initial global RNG configuration.');
    replay = reset(trainingEnv); replayInfo = trainingEnv.Info;
    replayEndRNG = rng;
    replayChangedStream = ~isequal(stream,RandStream.getGlobalStream);
    replayFields = ["observation","start joints","target","IK goal", ...
        "obstacle pose","retry diagnostics"];
    replayMatches = [isequal(first,replay),isequal(firstInfo.q,replayInfo.q), ...
        isequal(firstInfo.target,replayInfo.target), ...
        isequal(firstInfo.sampledGoalQ,replayInfo.sampledGoalQ), ...
        isequal(firstInfo.obstacle.Pose,replayInfo.obstacle.Pose), ...
        isequaln(firstInfo.resetRetryDiagnostics,replayInfo.resetRetryDiagnostics)];
    assert(all(replayMatches), ...
        ['Externally seeded training reset replay changed: %s. ' ...
         'Global stream changed during first/replay reset: %d/%d. ' ...
         'Ending global RNG configurations match: %d.'], ...
        char(strjoin(replayFields(~replayMatches),', ')), ...
        firstChangedStream,replayChangedStream,isequal(firstEndRNG,replayEndRNG));

    % Switch in the SAME workspace: stale randomized fields must not survive.
    environmentMode = "diagnostic";
    run(fullfile(projectRoot,'Scripts','create_rl_environment.m'));
    diagnosticEnv = env;
    assert(isequal(diagnosticEnv.StepFcn,trainingEnv.StepFcn));
    checkSpecifications(diagnosticEnv);
    fixed = reset(diagnosticEnv); fixedInfo = diagnosticEnv.Info;
    assert(isequal(fixedInfo.q,qReference) && fixedInfo.stepCount==0 && fixedInfo.failureCode==0);
    assert(isequal(fixedInfo.obstacle.Pose(1:3,4),[3;3;3]) && fixedInfo.obstacle.Radius==0.03);
    assert(~isfield(fixedInfo.params,'ikSolver') && ...
        ~isfield(fixedInfo.params,'startJointRanges') && ~isfield(fixedInfo,'resetRetryDiagnostics'));
    assert(isequal(fixed,reset(diagnosticEnv)),'Diagnostic reset must stay deterministic.');
    [next,reward,done] = step(diagnosticEnv,zeros(7,1));
    verifyObservation(next,diagnosticEnv.Info);
    assert(isscalar(reward) && isfinite(reward) && islogical(done) && ~done && ...
        diagnosticEnv.Info.stepCount==1 && diagnosticEnv.Info.failureCode==0);
    assert(isequal(defaultFixed,fixed) && isequal(defaultFixed,reset(defaultEnv)), ...
        'Default and explicit diagnostic environments must stay identical.');
    % Reassigning script variables must not alter the old training callback.
    obs = reset(trainingEnv);
    verifyTrainingReset(obs,trainingEnv.Info);
    fprintf('Checked %d consecutive randomized resets, zero-action steps, mode switches and replay.\n',nResets);
end

function checkSpecifications(env)
    observation = getObservationInfo(env);
    action = getActionInfo(env);
    assert(isequal(observation.Dimension,[21 1]));
    assert(isequal(action.Dimension,[7 1]) && ...
        isequal(action.LowerLimit,-ones(7,1)) && ...
        isequal(action.UpperLimit,ones(7,1)));
end

function verifyTrainingReset(obs,s)
    verifyObservation(obs,s);
    p = s.params; r = s.resetRetryDiagnostics;
    assert(s.stepCount==0 && s.failureCode==0 && r.success);
    assert(p.obstacleSamplingMode=="mixed" && p.armSamplingProbability==0.5 && ...
        p.maxScenarioAttempts==10 && r.completeAttempts>=1 && r.completeAttempts<=10);
    assert(any(r.obstacleSamplingMode==["ee_tube","arm_sweep"]));
    assert(~p.recordScenarioDiagnostics && ~p.recordObstacleSamplingGeometry && ...
        ~isfield(s,'scenarioDiagnostics') && isnan(r.totalSeconds));
    assert(p.maxSteps==400 && p.maxIncrement==0.01);
    assert(isequal(s.q(8:9),[0.04 0.04]) && isequal(s.sampledGoalQ(8:9),s.q(8:9)));
    assert(isfinite(s.rrtRouteSteps) && s.rrtRouteSteps>0 && ...
        s.rrtRouteSteps==floor(s.rrtRouteSteps) && s.rrtRouteSteps<=400);
    assert(all(s.pEE>=p.workspaceBox(:,1) & s.pEE<=p.workspaceBox(:,2)) && ...
        all(s.target>=p.workspaceBox(:,1) & s.target<=p.workspaceBox(:,2)));
    distance = norm(s.target-s.pEE);
    assert(distance>=0.15 && distance<=0.50);
    center = s.obstacle.Pose(1:3,4); radius = s.obstacle.Radius;
    assert(radius>=0.03 && radius<=0.06 && ...
        all(center-radius>=p.workspaceBox(:,1)-1e-12) && ...
        all(center+radius<=p.workspaceBox(:,2)+1e-12));
end

function verifyObservation(obs,s)
    assert(isequal(size(obs),[21 1]) && all(isfinite(obs)));
    p = s.params;
    physical = collision.physicalBodyObstacleClearances(s.robot,s.q,s.obstacle);
    assert(~any(isnan(physical)) && isequal(isinf(physical),isinf(s.obstacleClearances)));
    finite = isfinite(physical);
    assert(all(abs(physical(finite)-s.obstacleClearances(finite))<1e-7));
    links = collision.normalizedPandaLinkClearances(physical,p.linkClearanceMapping);
    expected = [2*(s.q(1:7).'-p.jointLimits(:,1))./diff(p.jointLimits,1,2)-1; ...
        (s.target-s.pEE)/0.10; s.obstacle.Pose(1:3,4)/3.0; s.obstacle.Radius/0.10; links];
    assert(max(abs(obs-expected))<1e-7,'Observation contains an incorrect state component.');
end

function restoreSetupFigures(visibility,previous)
    set(groot,'DefaultFigureVisible',visibility);
    figures = findall(groot,'Type','figure','Name','Franka Panda - Robot Setup & FK');
    for h = figures(:).'
        if ~any(h==previous), delete(h); end
    end
end

function value = option(s,name,default)
    if isfield(s,name), value=s.(name); else, value=default; end
end

function checkStandardTransitions(base)
    % Static fixtures isolate mechanics from IK/RRT and leave legacy tests intact.
    w = base.params.reward;
    assert(isequal([w.progress w.step w.success w.failure w.jointLimitWeight ...
        w.jointLimitMarginRad w.obstacleWeight w.obstacleSafetyDistance], ...
        [20 0.01 10 10 0.02 0.20 0.10 0.05]));
    assert(base.params.normalizedInterface && base.params.maxIncrement==0.01);
    [obs,base] = environment.main.resetFunction(base);
    verifyObservation(obs,base);
    assert(isequal(obs(15:21),ones(7,1)),'Distant sphere must saturate all clearances.');
    groups = {{'panda_link1'}; {'panda_link2'}; {'panda_link3'}; ...
        {'panda_link4'}; {'panda_link5'}; {'panda_link6'}; ...
        {'panda_link7','panda_link8','panda_hand','panda_leftfinger','panda_rightfinger'}};
    mapping = base.params.linkClearanceMapping;
    assert(isequal(mapping.Groups,groups) && mapping.NormalizationDistance==0.20);
    synthetic = Inf(numel(mapping.DistanceRowNames),1);
    for group = 1:7
        synthetic(mapping.Rows{group}) = 0.02*group;
    end
    synthetic(mapping.Rows{7}(end)) = 0.01; % Distal group must take minimum.
    expected = [(0.02:0.02:0.12).'/0.20; 0.01/0.20];
    actual = collision.normalizedPandaLinkClearances(synthetic,mapping);
    assert(max(abs(actual-expected))<1e-12);
    assert(isequal(collision.normalizedPandaLinkClearances(Inf(size(synthetic)),mapping),ones(7,1)));
    synthetic(mapping.Rows{1}(1)) = NaN;
    rejected = false;
    try
        collision.normalizedPandaLinkClearances(synthetic,mapping);
    catch cause
        rejected = strcmp(cause.identifier,'SAC:ClearanceObservation');
    end
    assert(rejected,'NaN clearance must never be encoded as safe.');

    action = [1; -0.5; 0; 0; 0; 0; 0];
    [next,reward,done,moved] = environment.main.stepFunction(action,base);
    assert(~done && moved.failureCode==0);
    assert(max(abs(moved.q(1:7).'-base.q(1:7).'-0.01*action))<1e-12);
    assert(isequal(moved.q(8:9),base.q(8:9)));
    verifyObservation(next,moved);
    assert(abs(reward-expectedReward(base,moved))<1e-12);

    % Explicit low-level legacy contract: physical actions, raw observations,
    % obstacle reward once, and joint shaping left to historical adapters.
    legacy = base; legacy.params = rmfield(legacy.params,'normalizedInterface');
    [raw,legacy] = environment.main.resetFunction(legacy);
    assert(isequal(size(raw),[14 1]) && isequal(raw(1:7),base.q(1:7).'));
    [raw,legacyReward,legacyDone,legacyNext] = environment.main.stepFunction(0.01*action,legacy);
    assert(isequal(moved.q,legacyNext.q) && done==legacyDone && numel(raw)==14);
    assert(abs(reward-(legacyReward-jointPenalty(moved)))<1e-12);

    for invalid = [1.01 -1.01 NaN Inf -Inf]
        a = zeros(7,1); a(1) = invalid;
        [retained,r,d,s] = environment.main.stepFunction(a,base);
        assert(d && s.failureCode==1 && r==-10);
        assert(isequal(s.q,base.q) && isequal(s.obstacleClearances,base.obstacleClearances));
        assert(isequal(retained,obs) && s.stepCount==base.stepCount+1);
    end
    rejected = false;
    try
        environment.main.stepFunction(zeros(6,1),base);
    catch
        rejected = true;
    end
    assert(rejected,'Incorrect action dimension must assert.');

    near = base;
    near.params = rmfield(near.params,'workspaceBox'); % Isolate hard joint boundary.
    near.q(1) = near.params.jointLimits(1,2)-0.005;
    [nearObs,near] = environment.main.resetFunction(near);
    [next,r,d,s] = environment.main.stepFunction(zeros(7,1),near);
    assert(~d && jointPenalty(s)>0 && abs(r-expectedReward(near,s))<1e-12);
    verifyObservation(next,s);
    [next,r,d,s] = environment.main.stepFunction([1;zeros(6,1)],near);
    assert(d && s.failureCode==2 && r==-10 && isequal(next,nearObs));
    assert(isequal(s.q,near.q) && isequal(s.obstacleClearances,near.obstacleClearances));

    % Same established large-motion collision fixture as testStepFunction.
    % Its increment override is diagnostic only; standard scaling was checked above.
    impact = base; impact.params.maxIncrement = deg2rad(45);
    qImpact = impact.q; qImpact(1) = qImpact(1)+impact.params.maxIncrement;
    transform = kinematics.forwardKinematics(impact.robot,qImpact,impact.eeFrame);
    impact.obstacle = collisionSphere(0.025);
    impact.obstacle.Pose = trvec2tform(transform(1:3,4).');
    [impactObs,impact] = environment.main.resetFunction(impact);
    assert(collision.checkRobotCollision(impact.robot,qImpact,impact.obstacle,impact.params.skipPairs));
    [next,r,d,s] = environment.main.stepFunction([1;zeros(6,1)],impact);
    assert(d && s.failureCode==3 && r==-10 && isequal(next,impactObs));
    assert(isequal(s.q,impact.q) && isequal(s.obstacleClearances,impact.obstacleClearances));

    % A safe near-surface sphere exercises nonzero all-body obstacle shaping.
    active = activeFixture(base);
    active.obstacleClearances = NaN(size(base.obstacleClearances)); % Stale template cache must be replaced.
    [activeObs,active] = environment.main.resetFunction(active);
    verifyObservation(activeObs,active);
    assert(any(activeObs(15:21)<1) && any(active.obstacleClearances<0.05));
    [next,r,d,s] = environment.main.stepFunction(zeros(7,1),active);
    assert(~d && abs(r-expectedReward(active,s))<1e-12);
    verifyObservation(next,s);
    legacy = active; legacy.params = rmfield(legacy.params,'normalizedInterface');
    [raw,legacy] = environment.main.resetFunction(legacy);
    [~,lr,ld,ls] = environment.main.stepFunction(zeros(7,1),legacy);
    assert(numel(raw)==14 && ~ld && isequal(ls.q,s.q));
    assert(abs(r-(lr-jointPenalty(s)))<1e-12);

    success = active; success.target = success.pEE;
    [~,r,d,s] = environment.main.stepFunction(zeros(7,1),success);
    assert(d && s.failureCode==0 && abs(r-expectedReward(success,s))<1e-12);
    timeout = near; timeout.stepCount = timeout.params.maxSteps-1;
    [~,r,d,s] = environment.main.stepFunction(zeros(7,1),timeout);
    assert(d && s.failureCode==4 && abs(r+10.01)<1e-12);
    timeout = active; timeout.stepCount = timeout.params.maxSteps-1;
    [~,r,d,s] = environment.main.stepFunction(zeros(7,1),timeout);
    assert(d && s.failureCode==4 && abs(r+10.01)<1e-12);
    success.stepCount = success.params.maxSteps-1;
    [next,r,d,s] = environment.main.stepFunction(zeros(7,1),success);
    assert(d && s.failureCode==0 && abs(r-expectedReward(success,s))<1e-12);
    verifyObservation(next,s);
    fprintf('PASS: standard scaling, reward, clearances/cache, rejections, terminal precedence and legacy parity.\n');
end

function reward = expectedReward(before,after)
    % Explicit coefficients form the reward oracle; cache is checked independently.
    if any(after.failureCode==[1 2 3]), reward=-10; return; end
    reward = 20*(norm(before.target-before.pEE)-norm(after.target-after.pEE))-0.01;
    if after.failureCode==4, reward=reward-10; return; end
    if norm(after.target-after.pEE)<=0.02, reward=reward+10; end
    reward = reward+0.10*sum(min(after.obstacleClearances/0.05-1,0))-jointPenalty(after);
end

function penalty = jointPenalty(s)
    q=s.q(1:7).'; limits=s.params.jointLimits;
    nearest=min(q-limits(:,1),limits(:,2)-q);
    penalty=0.02*sum(max(0,1-nearest/0.20).^2);
end

function state = activeFixture(base)
    directions = [eye(3);-eye(3)];
    for offset = [0.08 0.12 0.16]
        for k = 1:size(directions,1)
            state = base;
            center = base.pEE.'+offset*directions(k,:);
            state.obstacle = collisionSphere(0.02);
            state.obstacle.Pose = trvec2tform(center);
            [contact,distances] = collision.checkRobotCollision( ...
                state.robot,state.q,state.obstacle,state.params.skipPairs);
            if ~contact && min(distances)>0.005 && min(distances)<0.19
                state.obstacle = collisionSphere(0.02+max(0,min(distances)-0.025));
                state.obstacle.Pose = trvec2tform(center);
                return;
            end
        end
    end
    error('environment:TestFixture','Could not construct a safe active sphere.');
end
