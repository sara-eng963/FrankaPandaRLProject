function [env, bank] = createTD3StandaloneCurriculum(source, options)
%CREATETD3STANDALONECURRICULUM Sample endpoint geometry for learned control.
%   Live environments mix the current stage with earlier tasks. NumCases
%   freezes the exact requested stage for evaluation with the shared reward.
%   Starts and goals use forward kinematics and endpoint collision tests.

    arguments
        source (1,1) rl.env.rlFunctionEnv
        options.Stage (1,1) double {mustBeInteger,mustBeInRange(options.Stage,1,4)} = 1
        options.Seed (1,1) double {mustBeInteger,mustBeInRange(options.Seed,0,4294967295)} = 5601
        options.NumCases (1,1) double {mustBeInteger,mustBeNonnegative,mustBeFinite} = 0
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
    template.params.maxSteps = 150 + 15*(options.Stage-1);
    % Stronger, dense target progress and a shorter clearance shaping range
    % encourage local recovery while retaining physical terminal penalties.
    template.params.reward.progress = 50;
    template.params.reward.step = 0.02;
    template.params.reward.jointLimitWeight = 0.06;
    template.params.reward.obstacleSafetyDistance = 0.025;
    template.params.reward.obstacleWeight = 0.08;
    env = rlFunctionEnv(getObservationInfo(source),getActionInfo(source),source.StepFcn,@resetScene);
    reset(stream);

    function [observation,state] = resetScene()
        level = find(rand(stream) <= stageCumulative,1);
        scene = sampleScene(template,stream,level);
        if level>=3 && rand(stream)<0.20
            scene.center = [3;3;3];
        end
        state = template;
        state.q = scene.q;
        state.target = scene.target;
        state.obstacle = collisionSphere(scene.radius);
        state.obstacle.Pose = trvec2tform(scene.center.');
        [observation,state] = environment.main.resetFunction(state);
    end
end

function scene = sampleScene(state,stream,level)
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
                    ~inWorkspace(target,p.workspaceBox)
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
