function [blocked,evidence] = selectTD3BlockedScenes(source,agent,scenes,options)
%SELECTTD3BLOCKEDSCENES Find sphere intersections on successful distant rollouts.
% Each scene is replayed with the sphere moved away. Check accepted poses
% against the original sphere and keep the original scene if the distant
% rollout reaches the target and at least one of its poses intersects.
% With InsetRadiusM, mark whether the same route also intersects a smaller
% sphere at that center. The original selected geometry is preserved.

    arguments
        source (1,1) rl.env.rlFunctionEnv
        agent (1,1) rl.agent.rlTD3Agent
        scenes (1,:) struct
        options.Seed (1,1) double {mustBeInteger,mustBeInRange(options.Seed,0,4294967295)} = 11001
        options.InsetRadiusM (1,1) double {mustBeNonnegative,mustBeFinite} = 0
    end

    assert(~isempty(scenes) && all(any([scenes.center]~=3,1)), ...
        'TD3:BlockedScenes','Supply a nonempty bank of active spheres.');
    checkInset = options.InsetRadiusM>0;
    assert(all([scenes.radius]>options.InsetRadiusM), ...
        'TD3:BlockedSceneInset','The inset must leave a positive sphere radius.');
    callerRng = rng;
    restoreRng = onCleanup(@() rng(callerRng));
    rng(options.Seed,'twister');
    distant = scenes;
    [distant.center] = deal([3;3;3]);
    env = createTD3EvaluationEnvironment(source,Scenarios=distant,Seed=options.Seed);
    policy = getGreedyPolicy(agent);
    count = numel(scenes);
    contactStep = NaN(count,1);
    insetContact = false(count,1);
    distantSteps = zeros(count,1);
    reached = false(count,1);
    for index = 1:count
        scene = scenes(index);
        sphere = collisionSphere(scene.radius);
        sphere.Pose = trvec2tform(scene.center(:).');
        if checkInset
            inset = collisionSphere(scene.radius-options.InsetRadiusM);
            inset.Pose = sphere.Pose;
        end
        obs = reset(env);
        reset(policy);
        state = env.Info;
        assert(isequal(state.q,scene.q) && isequal(state.target,scene.target), ...
            'TD3:BlockedSceneOrder','The distant replay must preserve scene order and endpoints.');
        assert(~collision.checkRobotCollision(state.robot,state.q,sphere,state.params.skipPairs), ...
            'TD3:BlockedSceneStart','The original start must be collision-free.');
        for stepIndex = 1:state.params.maxSteps
            action = getAction(policy,{obs});
            [obs,~,done] = step(env,action{1});
            state = env.Info;
            if state.failureCode==0 && isnan(contactStep(index)) && ...
                    collision.checkRobotCollision(state.robot,state.q,sphere,state.params.skipPairs)
                contactStep(index) = stepIndex;
            end
            if checkInset && state.failureCode==0 && ~isnan(contactStep(index)) && ~insetContact(index)
                insetContact(index) = collision.checkRobotCollision(state.robot,state.q,inset,state.params.skipPairs);
            end
            if done
                break;
            end
        end
        distantSteps(index) = state.stepCount;
        reached(index) = done && state.failureCode==0 && ...
            norm(state.target-state.pEE)<=state.params.positionTolerance;
    end
    selected = reached & ~isnan(contactStep);
    blocked = scenes(selected);
    evidence = table((1:count).',reached,distantSteps,contactStep,selected, ...
        VariableNames={'Case','DistantReached','DistantSteps','FirstContactStep','Selected'});
    if checkInset
        evidence.InsetContact = insetContact;
    end
end
