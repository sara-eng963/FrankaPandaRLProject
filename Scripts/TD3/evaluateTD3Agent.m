function [results, diagnostics] = evaluateTD3Agent(env, agent, options)
%EVALUATETD3AGENT Evaluate the greedy policy in the shared Panda environment.
%   results = evaluateTD3Agent(env, agent, NumEpisodes=10, Seed=2027)
%   runs seeded resets and returns a table with one row per episode.
%   Defaults are one episode and seed 2027. The caller's RNG is restored,
%   and env.Info reflects the last evaluated episode.
%
%   MinClearance_m covers the initial pose and all accepted poses. A
%   rejected collision is recorded by FailureCode. Codes are 0 success,
%   1 invalid action, 2 joint limit, 3 collision, and 4 timeout.
%   The optional diagnostics table reports goal approach, joint margins,
%   action summaries and the joints whose terminal commands exceed a limit.
%   SaturationFraction counts action components with magnitude >= 0.95.

    arguments
        env (1,1) rl.env.rlFunctionEnv
        agent (1,1) rl.agent.rlTD3Agent
        options.NumEpisodes (1,1) double {mustBeFinite, mustBeInteger, mustBePositive} = 1
        options.Seed (1,1) double {mustBeInteger, mustBeInRange(options.Seed, 0, 4294967295)} = 2027
    end

    callerRng = rng;
    restoreRng = onCleanup(@() rng(callerRng));
    rng(options.Seed, "twister");
    policy = getGreedyPolicy(agent);

    results = table('Size', [options.NumEpisodes 7], ...
        'VariableTypes', {'double', 'logical', 'double', 'double', 'double', 'double', 'double'}, ...
        'VariableNames', {'Episode', 'Success', 'FailureCode', 'Steps', 'Return', ...
        'FinalDistance_m', 'MinClearance_m'});
    collectDiagnostics = nargout >= 2;
    if collectDiagnostics
        initialDistances = zeros(options.NumEpisodes,1);
        closestDistances = initialDistances;
        minimumMargins = initialDistances;
        saturationFractions = initialDistances;
        meanActions = zeros(options.NumEpisodes,7);
        lastActions = meanActions;
        failedJoints = cell(options.NumEpisodes,1);
    end

    for episode = 1:options.NumEpisodes
        observation = reset(env);
        reset(policy);
        state = env.Info;
        minClearance = min(state.obstacleClearances);
        episodeReturn = 0;
        isDone = false;
        if collectDiagnostics
            initialDistances(episode) = norm(state.target - state.pEE);
            closestDistances(episode) = initialDistances(episode);
            minimumMargins(episode) = minimumJointMargin(state);
            actionSum = zeros(1,7);
            saturatedComponents = 0;
        end

        for stepIndex = 1:state.params.maxSteps
            action = getAction(policy, {observation});
            if collectDiagnostics
                previousJoints = state.q(1:7);
                rawAction = action{1}(:).';
                commandedAction = double(rawAction);
                actionSum = actionSum + commandedAction;
                saturatedComponents = saturatedComponents + nnz(abs(commandedAction) >= 0.95);
            end
            [observation, reward, isDone] = step(env, action{1});
            state = env.Info;
            episodeReturn = episodeReturn + reward;
            minClearance = min(minClearance, min(state.obstacleClearances));
            if collectDiagnostics
                closestDistances(episode) = min(closestDistances(episode), norm(state.target - state.pEE));
                minimumMargins(episode) = min(minimumMargins(episode), minimumJointMargin(state));
            end
            if isDone
                break;
            end
        end

        assert(isDone, 'TD3:EvaluationHorizon', ...
            'The environment did not terminate within the configured episode horizon.');
        finalDistance = norm(state.target - state.pEE);
        success = state.failureCode == 0 && finalDistance <= state.params.positionTolerance;
        results(episode,:) = {episode, success, state.failureCode, state.stepCount, ...
            episodeReturn, finalDistance, minClearance};
        if collectDiagnostics
            meanActions(episode,:) = actionSum / stepIndex;
            lastActions(episode,:) = commandedAction;
            saturationFractions(episode) = saturatedComponents / numel(commandedAction) / stepIndex;
            if state.failureCode == 2
                candidate = double(previousJoints + rawAction .* state.params.maxIncrement(:).');
                limits = state.params.jointLimits;
                failedJoints{episode} = find(candidate < limits(:,1).' | candidate > limits(:,2).');
            end
        end
    end
    if collectDiagnostics
        diagnostics = table(results.Episode, initialDistances, closestDistances, minimumMargins, ...
            saturationFractions, meanActions, lastActions, failedJoints, ...
            'VariableNames', {'Episode', 'InitialDistance_m', 'ClosestDistance_m', 'MinJointMargin_rad', ...
            'SaturationFraction', 'MeanAction', 'FinalAction', 'TerminalLimitJoints'});
    end
end

function distance = minimumJointMargin(state)
    limits = state.params.jointLimits;
    joints = state.q(1:7).';
    distance = min(min(joints-limits(:,1), limits(:,2)-joints));
end
