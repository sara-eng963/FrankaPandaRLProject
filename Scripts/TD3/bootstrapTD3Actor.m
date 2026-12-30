function report = bootstrapTD3Actor(agent, replayEnv, scenarios, options)
%BOOTSTRAPTD3ACTOR Fit the actor to executable trajectories from training cases.
%   Supply a replay environment that resets through scenarios in order and
%   trajectories whose first rows match the reset configurations. The helper
%   executes each trajectory in the shared environment and collects actions
%   up to the first successful step. The agent's replay buffer is untouched.
%   NearObstacleWeight adds loss weight to demonstrated actions inside the
%   simulator's obstacle safety distance, based on current link clearance.

    arguments
        agent (1,1) rl.agent.rlTD3Agent
        replayEnv (1,1) rl.env.rlFunctionEnv
        scenarios (1,:) struct
        options.Epochs (1,1) double {mustBeFinite, mustBeInteger, mustBePositive} = 20
        options.MiniBatchSize (1,1) double {mustBeFinite, mustBeInteger, mustBePositive} = 128
        options.LearnRate (1,1) double {mustBeFinite, mustBePositive} = 1e-3
        options.Seed (1,1) double {mustBeInteger, mustBeInRange(options.Seed, 0, 4294967295)} = 2036
        options.NearObstacleWeight (1,1) double {mustBeFinite, mustBeNonnegative} = 0
    end

    assert(~isempty(scenarios), 'TD3:BootstrapCases', 'At least one training trajectory is required.');
    callerRng = rng;
    restoreRng = onCleanup(@() rng(callerRng));
    rng(options.Seed, 'twister');

    [observations, actions, expertSteps, weights] = replayExpertCases(replayEnv, scenarios, options.NearObstacleWeight);
    fit = fitTD3ActorActions(agent,observations,actions,weights, ...
        options.Epochs,options.MiniBatchSize,options.LearnRate);
    count = size(observations,2);

    report = struct('NumScenarios', numel(scenarios), 'NumTransitions', count, ...
        'InitialLoss', fit.InitialLoss, 'FinalLoss', fit.FinalLoss, 'EpochLoss', fit.EpochLoss, ...
        'ExpertSteps', expertSteps, 'NearObstacleWeight', options.NearObstacleWeight, ...
        'WeightedTransitions', nnz(weights > 1));
    fprintf('Actor warm start: %d verified expert steps from %d cases. MSE %.4g to %.4g.\n', ...
        count, numel(scenarios), fit.InitialLoss, fit.FinalLoss);
    if ~isempty(weights)
        fprintf('Clearance weighting applied to %d/%d transitions.\n', report.WeightedTransitions, count);
    end
end

function [observations, actions, steps, weights] = replayExpertCases(env, scenarios, nearObstacleWeight)
    obsInfo = getObservationInfo(env);
    actInfo = getActionInfo(env);
    capacity = sum(arrayfun(@(scene) size(scene.trajectory,1)-1, scenarios));
    observations = zeros(obsInfo.Dimension(1), capacity, 'single');
    actions = zeros(actInfo.Dimension(1), capacity, 'single');
    steps = zeros(numel(scenarios),1);
    weights = [];
    if nearObstacleWeight > 0
        weights = ones(1, capacity, 'single');
    end
    cursor = 0;

    for caseIndex = 1:numel(scenarios)
        scene = scenarios(caseIndex);
        path = scene.trajectory;
        validateattributes(path, {'double'}, {'2d','ncols',9,'finite','real'});
        assert(size(path,1) >= 2, 'TD3:BootstrapTrajectory', 'Training path %d has no actions.', caseIndex);
        observation = reset(env);
        state = env.Info;
        assert(isequal(state.q, scene.q, path(1,:)) && isequal(state.target, scene.target(:)) && ...
            isequal(state.obstacle.Pose(1:3,4), scene.center(:)) && state.obstacle.Radius == scene.radius, ...
            'TD3:BootstrapReset', 'Replayed training case %d differs from its saved scenario.', caseIndex);
        assert(state.params.normalizedInterface, 'TD3:BootstrapInterface', 'Normalized joint actions are required.');
        done = false;

        for pathRow = 2:size(path,1)
            nextQ = path(pathRow,:);
            action = (nextQ(1:7) - state.q(1:7)).'./state.params.maxIncrement(:);
            assert(all(abs(action) <= 1+1e-9), 'TD3:BootstrapAction', ...
                'Training path %d has an out-of-range increment at step %d.', caseIndex, pathRow-1);
            action = min(1,max(-1,action));
            cursor = cursor+1;
            observations(:,cursor) = observation;
            actions(:,cursor) = action;
            if ~isempty(weights)
                margin = state.params.reward.obstacleSafetyDistance;
                clearance = min(state.obstacleClearances);
                weights(cursor) = 1 + nearObstacleWeight * max(0, 1 - clearance / margin);
            end
            [observation, ~, done] = step(env, action);
            state = env.Info;
            assert(state.failureCode == 0 && norm(state.q-nextQ,Inf) <= 1e-9, ...
                'TD3:BootstrapTransition', 'Training path %d failed at step %d (failure code %d).', ...
                caseIndex, pathRow-1, state.failureCode);
            if done
                break;
            end
        end

        assert(done && norm(state.target-state.pEE) <= state.params.positionTolerance, ...
            'TD3:BootstrapGoal', 'Training path %d did not reach its goal.', caseIndex);
        steps(caseIndex) = state.stepCount;
    end

    observations = observations(:,1:cursor);
    actions = actions(:,1:cursor);
    if ~isempty(weights)
        weights = weights(1:cursor);
    end
end
