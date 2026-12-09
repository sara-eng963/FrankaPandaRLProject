function report = bootstrapTD3Actor(agent, replayEnv, scenarios, options)
%BOOTSTRAPTD3ACTOR Fit the actor to executable trajectories from training cases.
%   Supply a replay environment that resets through scenarios in order and
%   trajectories whose first rows match the reset configurations. The helper
%   executes each trajectory in the shared environment and collects actions
%   up to the first successful step. The agent's replay buffer is untouched.

    arguments
        agent (1,1) rl.agent.rlTD3Agent
        replayEnv (1,1) rl.env.rlFunctionEnv
        scenarios (1,:) struct
        options.Epochs (1,1) double {mustBeFinite, mustBeInteger, mustBePositive} = 20
        options.MiniBatchSize (1,1) double {mustBeFinite, mustBeInteger, mustBePositive} = 128
        options.LearnRate (1,1) double {mustBeFinite, mustBePositive} = 1e-3
        options.Seed (1,1) double {mustBeInteger, mustBeInRange(options.Seed, 0, 4294967295)} = 2036
    end

    assert(~isempty(scenarios), 'TD3:BootstrapCases', 'At least one training trajectory is required.');
    callerRng = rng;
    restoreRng = onCleanup(@() rng(callerRng));
    rng(options.Seed, 'twister');

    [observations, actions, expertSteps] = replayExpertCases(replayEnv, scenarios);
    actor = getActor(agent);
    network = getModel(actor);
    initialLoss = regressionLoss(network, observations, actions);
    firstMoment = [];
    secondMoment = [];
    iteration = 0;
    count = size(observations,2);
    epochLoss = zeros(options.Epochs,1);

    for epoch = 1:options.Epochs
        order = randperm(count);
        totalLoss = 0;
        for startIndex = 1:options.MiniBatchSize:count
            batch = order(startIndex:min(startIndex+options.MiniBatchSize-1,count));
            inputs = dlarray(observations(:,batch), 'CB');
            targets = dlarray(actions(:,batch), 'CB');
            [loss, gradients] = dlfeval(@actorGradients, network, inputs, targets);
            iteration = iteration + 1;
            [network, firstMoment, secondMoment] = adamupdate(network, gradients, ...
                firstMoment, secondMoment, iteration, options.LearnRate);
            totalLoss = totalLoss + numel(batch)*double(extractdata(loss));
        end
        epochLoss(epoch) = totalLoss/count;
    end

    finalLoss = regressionLoss(network, observations, actions);
    assert(isfinite(finalLoss), 'TD3:BootstrapLoss', 'Actor regression produced a nonfinite loss.');
    actor = setModel(actor, network);
    setActor(agent, actor);

    report = struct('NumScenarios', numel(scenarios), 'NumTransitions', count, ...
        'InitialLoss', initialLoss, 'FinalLoss', finalLoss, 'EpochLoss', epochLoss, ...
        'ExpertSteps', expertSteps);
    fprintf('Actor warm start: %d verified expert steps from %d cases. MSE %.4g to %.4g.\n', ...
        count, numel(scenarios), initialLoss, finalLoss);
end

function [observations, actions, steps] = replayExpertCases(env, scenarios)
    obsInfo = getObservationInfo(env);
    actInfo = getActionInfo(env);
    capacity = sum(arrayfun(@(scene) size(scene.trajectory,1)-1, scenarios));
    observations = zeros(obsInfo.Dimension(1), capacity, 'single');
    actions = zeros(actInfo.Dimension(1), capacity, 'single');
    steps = zeros(numel(scenarios),1);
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
end

function mse = regressionLoss(network, observations, actions)
    predictions = predict(network, dlarray(observations,'CB'));
    difference = extractdata(predictions)-actions;
    mse = double(mean(difference.^2,'all'));
end

function [loss, gradients] = actorGradients(network, inputs, targets)
    predictions = forward(network, inputs);
    loss = mean((predictions-targets).^2,'all');
    gradients = dlgradient(loss,network.Learnables);
end
