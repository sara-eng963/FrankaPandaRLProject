function [recovery, evidence] = collectTD3RecoveryScenes(source,agent,options)
%COLLECTTD3RECOVERYSCENES Save accepted start poses from failed medium reaches.
%   The greedy actor controls each episode. Each qualifying episode provides
%   one scene at closest approach with its original Cartesian goal.

    arguments
        source (1,1) rl.env.rlFunctionEnv
        agent (1,1) rl.agent.rlTD3Agent
        options.Seed (1,1) double {mustBeInteger,mustBeInRange(options.Seed,0,4294967295)} = 7501
        options.NumCases (1,1) double {mustBeInteger,mustBePositive,mustBeFinite} = 48
    end

    [env,scenes] = createTD3StandaloneCurriculum(source,Stage=2, ...
        Seed=options.Seed,NumCases=options.NumCases);
    [results,diagnostics,~,poses] = evaluateTD3Agent(env,agent, ...
        NumEpisodes=options.NumCases,Seed=options.Seed);
    params = source.Info.params;
    reachError = diagnostics.ClosestDistance_m;
    eligible = ~results.Success & reachError>params.positionTolerance & ...
        reachError<=0.040 & reachError<diagnostics.InitialDistance_m;
    recovery = scenes([]);
    selected = false(height(results),1);
    for index = find(eligible).'
        scene = scenes(index);
        scene.q = poses(index,:);
        sphere = collisionSphere(scene.radius);
        sphere.Pose = trvec2tform(scene.center(:).');
        if validTD3RecoveryPose(source.Info,scene,sphere)
            recovery(end+1) = scene; %#ok<AGROW>
            selected(index) = true;
        end
    end
    evidence = table(repmat(options.Seed,height(results),1),results.Episode, ...
        results.FailureCode,diagnostics.InitialDistance_m,reachError,selected, ...
        VariableNames={'Seed','Episode','FailureCode','InitialDistance_m','ClosestDistance_m','Selected'});
    fprintf('RECOVERY SCENES. Seed %d: %d/%d rollouts supplied valid starts.\n', ...
        options.Seed,numel(recovery),options.NumCases);
end
