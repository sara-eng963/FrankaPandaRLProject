function results = evaluateTD3Agent(env, agent, options)
%EVALUATETD3AGENT Evaluate the greedy policy in the shared Panda environment.
%   results = evaluateTD3Agent(env, agent, NumEpisodes=10, Seed=2027)
%   runs seeded resets and returns a table with one row per episode.
%   Defaults are one episode and seed 2027. The caller's RNG is restored,
%   and env.Info reflects the last evaluated episode.
%
%   MinClearance_m covers the initial pose and all accepted poses. A
%   rejected collision is recorded by FailureCode. Codes are 0 success,
%   1 invalid action, 2 joint limit, 3 collision, and 4 timeout.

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

    for episode = 1:options.NumEpisodes
        observation = reset(env);
        reset(policy);
        state = env.Info;
        minClearance = min(state.obstacleClearances);
        episodeReturn = 0;
        isDone = false;

        for stepIndex = 1:state.params.maxSteps
            action = getAction(policy, {observation});
            [observation, reward, isDone] = step(env, action{1});
            state = env.Info;
            episodeReturn = episodeReturn + reward;
            minClearance = min(minClearance, min(state.obstacleClearances));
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
    end
end
