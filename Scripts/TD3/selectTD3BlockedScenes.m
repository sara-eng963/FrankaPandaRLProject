function [blocked,evidence] = selectTD3BlockedScenes(source,agent,scenes,options)
%SELECTTD3BLOCKEDSCENES Find sphere intersections on successful distant rollouts.
% Each scene is replayed with the sphere moved away. Check accepted poses
% against the original sphere and keep the original scene if the distant
% rollout reaches the target and at least one of its poses intersects.

    arguments
        source (1,1) rl.env.rlFunctionEnv
        agent (1,1) rl.agent.rlTD3Agent
        scenes (1,:) struct
        options.Seed (1,1) double {mustBeInteger,mustBeInRange(options.Seed,0,4294967295)} = 11001
    end

    assert(~isempty(scenes) && all(any([scenes.center]~=3,1)), ...
        'TD3:BlockedScenes','Supply a nonempty bank of active spheres.');
    callerRng = rng;
    restoreRng = onCleanup(@() rng(callerRng));
    rng(options.Seed,'twister');
    distant = scenes;
    [distant.center] = deal([3;3;3]);
    env = createTD3EvaluationEnvironment(source,Scenarios=distant,Seed=options.Seed);
    policy = getGreedyPolicy(agent);
    count = numel(scenes);
    contactStep = NaN(count,1);
    distantSteps = zeros(count,1);
    reached = false(count,1);
    for index = 1:count
        scene = scenes(index);
        sphere = collisionSphere(scene.radius);
        sphere.Pose = trvec2tform(scene.center(:).');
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
end
