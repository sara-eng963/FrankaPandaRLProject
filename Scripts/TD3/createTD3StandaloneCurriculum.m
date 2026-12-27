function [env, bank] = createTD3StandaloneCurriculum(source, options)
%CREATETD3STANDALONECURRICULUM Sample endpoint geometry for learned control.
%   Live environments mix the current stage with earlier tasks. NumCases
%   freezes the exact requested stage for evaluation with the shared reward.
%   Starts and goals use forward kinematics and endpoint collision tests.
%   MatchAuditHorizon, clearance costs and directional focus apply to live
%   training. Directional focus selects a cone for a share of short reaches.
%   RecoveryScenes can supply perturbed starts near their original targets.

    arguments
        source (1,1) rl.env.rlFunctionEnv
        options.Stage (1,1) double {mustBeInteger,mustBeInRange(options.Stage,1,4)} = 1
        options.Seed (1,1) double {mustBeInteger,mustBeInRange(options.Seed,0,4294967295)} = 5601
        options.NumCases (1,1) double {mustBeInteger,mustBeNonnegative,mustBeFinite} = 0
        options.MatchAuditHorizon (1,1) logical = false
        options.Joint5RewardWeight (1,1) double {mustBeNonnegative,mustBeFinite} = 0
        options.Joint5MarginRad (1,1) double {mustBePositive,mustBeFinite} = 2.25
        options.Joint7RewardWeight (1,1) double {mustBeNonnegative,mustBeFinite} = 0
        options.Joint7MarginRad (1,1) double {mustBePositive,mustBeFinite} = 2.0
        options.SelfClearancePairs (:,2) string = strings(0,2)
        options.SelfClearanceWeight (1,1) double {mustBeNonnegative,mustBeFinite} = 0
        options.SelfClearanceMarginM (1,1) double {mustBePositive,mustBeFinite} = 0.035
        options.ReachFocusDirection (3,1) double {mustBeFinite} = zeros(3,1)
        options.ReachFocusFraction (1,1) double {mustBeInRange(options.ReachFocusFraction,0,1)} = 0
        options.ReachFocusHalfAngleDeg (1,1) double {mustBePositive,mustBeLessThanOrEqual(options.ReachFocusHalfAngleDeg,180)} = 60
        options.RecoveryScenes struct = struct([])
        options.RecoveryFraction (1,1) double {mustBeInRange(options.RecoveryFraction,0,1)} = 0
    end

    template = source.Info;
    assert(strcmp(func2str(source.StepFcn),'environment.main.stepFunction') && ...
        ~any(isfield(template.params,{'startJointRanges','ikSolver','obstacleFractionRange','rrt'})), ...
        'TD3:StandaloneSource','Use the diagnostic shared environment.');
    stream = RandStream('mt19937ar','Seed',options.Seed);
    bank = struct('q',{},'target',{},'center',{},'radius',{});
    if options.NumCases > 0
        for index = 1:options.NumCases
            bank(index) = sampleScene(template,stream,options.Stage);
        end
        env = createTD3EvaluationEnvironment(source,Scenarios=bank,Seed=options.Seed);
        return;
    end

    stageWeights = [1 0 0 0; 0.30 0.70 0 0; 0.10 0.25 0.65 0; 0.05 0.15 0.25 0.55];
    stageCumulative = cumsum(stageWeights(options.Stage,:));
    focusDirection = options.ReachFocusDirection;
    focusAlignment = cosd(options.ReachFocusHalfAngleDeg);
    if options.ReachFocusFraction > 0
        assert(norm(focusDirection)>0,'TD3:ReachFocusDirection','Specify a nonzero reach focus direction.');
        focusDirection = focusDirection/norm(focusDirection);
    end
    if options.RecoveryFraction > 0
        validateRecoveryScenes(template,options.RecoveryScenes);
    end
    if ~options.MatchAuditHorizon
        template.params.maxSteps = 150 + 15*(options.Stage-1);
    end
    % Stronger, dense target progress and a shorter clearance shaping range
    % encourage local recovery while retaining physical terminal penalties.
    template.params.reward.progress = 50;
    template.params.reward.step = 0.02;
    template.params.reward.jointLimitWeight = 0.06;
    template.params.reward.obstacleSafetyDistance = 0.025;
    template.params.reward.obstacleWeight = 0.08;
    if options.SelfClearanceWeight > 0
        template.params.selfClearance = collision.selfClearanceProfile(template.robot, ...
            template.params.skipPairs,options.SelfClearancePairs, ...
            options.SelfClearanceWeight,options.SelfClearanceMarginM);
    end
    sharedStep = source.StepFcn;
    stepFcn = sharedStep;
    joints = [5;7];
    weights = [options.Joint5RewardWeight;options.Joint7RewardWeight];
    margins = [options.Joint5MarginRad;options.Joint7MarginRad];
    if any(weights>0)
        stepFcn = @stepWithJointCost;
    end
    env = rlFunctionEnv(getObservationInfo(source),getActionInfo(source),stepFcn,@resetScene);
    reset(stream);

    function [observation,reward,done,state] = stepWithJointCost(action,state)
        [observation,reward,done,state] = sharedStep(action,state);
        if state.failureCode==0
            reward = reward-td3JointProximityCost(observation(joints),template.params.jointLimits(joints,:), ...
                weights,margins);
        end
    end

    function [observation,state] = resetScene()
        if options.RecoveryFraction>0 && rand(stream)<options.RecoveryFraction
            scene = sampleRecoveryScene(template,stream,options.RecoveryScenes);
        else
            level = find(rand(stream) <= stageCumulative,1);
            if level==1 && options.ReachFocusFraction>0 && rand(stream)<options.ReachFocusFraction
                scene = sampleScene(template,stream,level,focusDirection,focusAlignment);
            else
                scene = sampleScene(template,stream,level);
            end
            if level>=3 && rand(stream)<0.20
                scene.center = [3;3;3];
            end
        end
        state = template;
        state.q = scene.q;
        state.target = scene.target;
        state.obstacle = collisionSphere(scene.radius);
        state.obstacle.Pose = trvec2tform(scene.center.');
        [observation,state] = environment.main.resetFunction(state);
    end
end

function validateRecoveryScenes(state,scenes)
    assert(~isempty(scenes) && all(isfield(scenes,{'q','target','center','radius'})), ...
        'TD3:RecoveryScenes','Supply recovery start joints, Cartesian targets and sphere geometry.');
    for index = 1:numel(scenes)
        scene = scenes(index);
        validateattributes(scene.q,{'numeric'},{'size',[1 9],'real','finite'});
        validateattributes(scene.target,{'numeric'},{'size',[3 1],'real','finite'});
        validateattributes(scene.center,{'numeric'},{'numel',3,'real','finite'});
        validateattributes(scene.radius,{'numeric'},{'scalar','positive','real','finite'});
        assert(isequal(scene.q(8:9),state.q(8:9)) && validTD3RecoveryPose(state,scene,recoverySphere(scene)), ...
            'TD3:RecoveryStart','Each recovery start must satisfy the near-goal pose checks.');
    end
end

function scene = sampleRecoveryScene(state,stream,scenes)
    scene = scenes(randi(stream,numel(scenes)));
    sphere = recoverySphere(scene);
    for attempt = 1:12
        candidate = scene;
        candidate.q(1:7) = scene.q(1:7) + 0.025*(2*rand(stream,1,7)-1);
        if validTD3RecoveryPose(state,candidate,sphere)
            scene = candidate;
            return;
        end
    end
    % The collected start was validated before creating the environment.
end

function sphere = recoverySphere(scene)
    sphere = collisionSphere(scene.radius);
    sphere.Pose = trvec2tform(scene.center(:).');
end

function scene = sampleScene(state,stream,level,focusDirection,focusAlignment)
    arguments
        state
        stream
        level
        focusDirection = zeros(3,1)
        focusAlignment = -1
    end
    p = state.params;
    distanceRange = [0.023 0.058; 0.042 0.13; 0.10 0.22; 0.13 0.28];
    radiusRange = [0.018 0.028; 0.023 0.037];
    qCenter = [0 -0.60 0 -2.42 0 1.95 0.785 state.q(8:9)];
    startWidth = (0.07 + 0.035*level)*[1.5 1 1.2 1 1 1 1.4];
    goalWidth = (0.14 + 0.078*level)*[1.1 1.25 1.1 1 0.85 1 0.7];
    far = [3;3;3];
    distantSphere = collisionSphere(0.03);
    distantSphere.Pose = trvec2tform(far.');
    lower = p.jointLimits(:,1).' + 0.14;
    upper = p.jointLimits(:,2).' - 0.14;
    for startAttempt = 1:64
        qStart = qCenter;
        qStart(1:7) = qStart(1:7) + startWidth.*(2*rand(stream,1,7)-1);
        if any(qStart(1:7)<lower | qStart(1:7)>upper)
            continue;
        end
        origin = position(state,qStart);
        if ~inWorkspace(origin,p.workspaceBox) || ...
                collision.checkRobotCollision(state.robot,qStart,distantSphere,p.skipPairs)
            continue;
        end
        for goalAttempt = 1:36
            qGoal = qStart;
            qGoal(1:7) = qGoal(1:7) + goalWidth.*(2*rand(stream,1,7)-1);
            if any(qGoal(1:7)<lower | qGoal(1:7)>upper)
                continue;
            end
            target = position(state,qGoal);
            delta = target-origin;
            distance = norm(delta);
            if distance<distanceRange(level,1) || distance>distanceRange(level,2) || ...
                    ~inWorkspace(target,p.workspaceBox) || dot(delta,focusDirection)<focusAlignment*distance
                continue;
            end
            if level<=2
                center = far;
                radius = distantSphere.Radius;
                if collision.checkRobotCollision(state.robot,qGoal,distantSphere,p.skipPairs)
                    continue;
                end
            else
                range = radiusRange(level-2,:);
                radius = range(1)+diff(range)*rand(stream);
                center = obstacleCenter(stream,origin,delta/distance,distance,radius,level);
                if ~inWorkspace(center-radius,p.workspaceBox) || ~inWorkspace(center+radius,p.workspaceBox)
                    continue;
                end
                sphere = collisionSphere(radius);
                sphere.Pose = trvec2tform(center.');
                [startHit,startClearance] = collision.checkRobotCollision(state.robot,qStart,sphere,p.skipPairs);
                if startHit || min(startClearance)<0.004 || ...
                        collision.checkRobotCollision(state.robot,qGoal,sphere,p.skipPairs)
                    continue;
                end
            end
            scene = struct('q',qStart,'target',target,'center',center,'radius',radius);
            return;
        end
    end
    error('TD3:StandaloneSampling','Endpoint sampling exhausted in stage %d.',level);
end

function center = obstacleCenter(stream,origin,direction,distance,radius,level)
    lateral = randn(stream,3,1);
    lateral = lateral-direction*dot(direction,lateral);
    lateral = lateral/max(eps,norm(lateral));
    if level==3
        shift = radius*(1.10+0.60*rand(stream));
    else
        shift = radius*0.40*rand(stream);
    end
    center = origin + (0.43+0.14*rand(stream))*distance*direction + shift*lateral;
end

function xyz = position(state,q)
    transform = kinematics.forwardKinematics(state.robot,q,state.eeFrame);
    xyz = transform(1:3,4);
end

function valid = inWorkspace(xyz,box)
    valid = all(xyz>=box(:,1) & xyz<=box(:,2));
end
