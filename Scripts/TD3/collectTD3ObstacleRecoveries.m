function [recoveries, report] = collectTD3ObstacleRecoveries(agent, sourceEnv, scenes, options)
%COLLECTTD3OBSTACLERECOVERIES Build expert routes from a learner's failed rollouts.
%   SCENES contains training-only active-obstacle cases with verified
%   trajectories. The greedy learner runs in the shared simulator. A
%   correction starts at a legal pose before a collision or joint-limit
%   failure and reconnects to a checked suffix of the expert route. The
%   returned cases can be replayed by bootstrapTD3Actor.

    arguments
        agent (1,1) rl.agent.rlTD3Agent
        sourceEnv (1,1) rl.env.rlFunctionEnv
        scenes (1,:) struct
        options.Seed (1,1) double {mustBeInteger, mustBeInRange(options.Seed, 0, 4294967295)} = 4101
    end

    assert(~isempty(scenes), 'TD3:RecoveryCases', 'Supply at least one training case.');
    callerRng = rng;
    restoreRng = onCleanup(@() rng(callerRng));
    rng(options.Seed, "twister");
    env = createTD3EvaluationEnvironment(sourceEnv, Scenarios=scenes, Seed=options.Seed);
    policy = getGreedyPolicy(agent);
    recoveries = scenes([]);
    failureCodes = zeros(numel(scenes),1);
    counts = failureCodes;

    for index = 1:numel(scenes)
        scene = scenes(index);
        observation = reset(env);
        reset(policy);
        state = env.Info;
        path = scene.trajectory;
        assert(isequal(path(1,:), state.q) && size(path,2) == 9 && size(path,1) >= 2, ...
            'TD3:RecoveryTrajectory', 'Each expert path must start at its replayed configuration.');
        horizon = state.params.maxSteps;
        poses = zeros(horizon,9);
        positions = zeros(3,horizon);

        for stepIndex = 1:horizon
            poses(stepIndex,:) = state.q;
            positions(:,stepIndex) = state.pEE;
            action = getAction(policy, {observation});
            [observation, ~, done] = step(env, action{1});
            state = env.Info;
            if done
                break;
            end
        end
        assert(done, 'TD3:RecoveryHorizon', 'The shared simulator must terminate at its episode horizon.');

        failureCodes(index) = state.failureCode;
        if ~ismember(state.failureCode, [2 3])
            continue;
        end

        % Look back from the unsuccessful action while leaving the robot
        % enough room to turn away. Retain the original task and obstacle.
        for start = unique(max(2, stepIndex - [4 14]), 'stable')
            if start > stepIndex
                continue;
            end
            workspace = state.params.workspaceBox;
            xyz = positions(:,start);
            if any(xyz < workspace(:,1) | xyz > workspace(:,2)) || ...
                    norm(scene.target - xyz) <= state.params.positionTolerance
                continue;
            end
            route = reconnect(state, poses(1:start,:), path);
            if isempty(route)
                continue;
            end
            repaired = scene;
            repaired.q = route(1,:);
            repaired.trajectory = route;
            repaired.routeSteps = size(route,1) - 1;
            repaired.initialDistance = norm(scene.target - xyz);
            recoveries(end+1) = repaired; %#ok<AGROW>
            counts(index) = counts(index) + 1;
        end
    end

    report = table((1:numel(scenes)).', failureCodes, counts, ...
        'VariableNames', {'Episode','FailureCode','RecoveryCount'});
end

function route = reconnect(state, history, expert)
    route = [];
    maxIndex = size(history,1);
    % Going back along retained learner states keeps hard-failure states
    % out of the route. A short retreat can expose a feasible connector.
    for index = unique(max(1, maxIndex - [0 8 20 40]), 'stable')
        q = history(index,:);
        distances = max(abs(expert(:,1:7) - q(1:7)),[],2);
        [~, closest] = min(distances);
        last = size(expert,1);
        candidates = unique([last, min(last, closest+[14 7 2]), closest], 'stable');
        retreatSteps = maxIndex - index;
        for next = candidates
            [connection, valid] = connectToExpert(state, q, expert(next,:));
            if valid && retreatSteps + size(connection,1) - 1 + last - next <= state.params.maxSteps
                route = [history(maxIndex:-1:index+1,:); connection; expert(next+1:end,:)];
                return;
            end
        end
    end
end

function [path, valid] = connectToExpert(state, qFrom, qTo)
    delta = qTo - qFrom;
    increments = state.params.maxIncrement(:).';
    steps = max(1, ceil(max(abs(delta(1:7)) ./ (0.9 * increments))));
    path = qFrom + ((0:steps).' / steps) .* delta;
    path(end,:) = qTo;
    valid = false;
    for index = 2:size(path,1)
        if collision.checkRobotCollision(state.robot, path(index,:), ...
                state.obstacle, state.params.skipPairs)
            return;
        end
    end
    valid = true;
end
