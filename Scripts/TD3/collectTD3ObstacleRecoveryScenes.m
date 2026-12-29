function [recovery,evidence] = collectTD3ObstacleRecoveryScenes(source,agent,scenes,options)
%COLLECTTD3OBSTACLERECOVERYSCENES Save safe poses before sphere collisions.
%   Each qualifying greedy rollout supplies one accepted pose with its
%   original goal and sphere. Callers provide independent training scenes.

    arguments
        source (1,1) rl.env.rlFunctionEnv
        agent (1,1) rl.agent.rlTD3Agent
        scenes struct
        options.Seed (1,1) double {mustBeInteger,mustBeInRange(options.Seed,0,4294967295)} = 9401
    end

    assert(~isempty(scenes) && all(any([scenes.center]~=3,1)), ...
        'TD3:ObstacleRecoveryScenes','Supply a nonempty bank of active-sphere scenes.');
    env = createTD3EvaluationEnvironment(source,Scenarios=scenes,Seed=options.Seed);
    [results,~,selfCollisions,~,approaches] = evaluateTD3Agent(env,agent, ...
        NumEpisodes=numel(scenes),Seed=options.Seed);
    sphereFailures = results.FailureCode==3 & ~ismember(results.Episode,selfCollisions.Episode);
    recovery = scenes([]);
    selected = false(height(results),1);
    for index = find(sphereFailures).'
        scene = scenes(index);
        if isempty(approaches(index).q)
            continue;
        end
        scene.q = approaches(index).q;
        sphere = collisionSphere(scene.radius);
        sphere.Pose = trvec2tform(scene.center(:).');
        if validTD3RecoveryPose(source.Info,scene,sphere,"obstacle")
            recovery(end+1) = scene; %#ok<AGROW>
            selected(index) = true;
        end
    end
    evidence = table(repmat(options.Seed,height(results),1),results.Episode,results.Steps, ...
        sphereFailures,[approaches.step].',[approaches.clearance].',selected, ...
        VariableNames={'Seed','Episode','TerminalStep','SphereFailure','RecoveryStep','RecoveryClearance_m','Selected'});
    fprintf('OBSTACLE RECOVERY SCENES. Seed %d: %d starts from %d sphere failures in %d rollouts.\n', ...
        options.Seed,nnz(selected),nnz(sphereFailures),numel(scenes));
end
