
function [statistic, scores, data] = ...
    evaluatePandaCurriculum(agent, ~, ~, baseState)
%EVALUATEPANDACURRICULUM
% Evaluate SAC reaching performance without training.
%
% Compatible with MATLAB rlCustomEvaluator.
%
% Tests:
%   9 targets in the previously mastered region
%   5 targets just outside that region
%
% Uses deterministic actions and identical starting states.
%
% Outputs:
%   statistic - Overall success rate [0,1]
%   scores    - Binary success for each target
%   data      - Detailed evaluation results

    %% 1. Define evaluation targets [m]

    [X,Y] = ndgrid( ...
        [0.03 0.035 0.04], ...
        [-0.005 0 0.005]);

    masteredGoals = [ ...
        X(:), Y(:), zeros(numel(X),1)];

    extensionGoals = [
        0.045  -0.005   0
        0.045   0.005   0
        0.050   0       0
        0.040  -0.010   0
        0.040   0.010   0
    ];

    goals = [masteredGoals; extensionGoals];

    N = size(goals,1);

    %% 2. Initialize results

    scores = zeros(N,1);
    finalErrors = zeros(N,1);
    failureCodes = zeros(N,1);
    stepCounts = zeros(N,1);

    %% 3. Use the deterministic learned policy

    policy = getGreedyPolicy(agent);

    %% 4. Evaluate every target

    for i = 1:N

        state0 = baseState;

        state0.target = ...
            baseState.pEE + goals(i,:).';

        [obs,state] = ...
            environment.main.resetFunction(state0);

        for k = 1:400

            actionCell = getAction(policy,{obs});

            [obs,~,done,state] = ...
                sac.legacy.stepNormalizedWithLimitPenalty( ...
                    actionCell{1},state);

            if done
                break;
            end
        end

        finalErrors(i) = norm(obs(8:10));
        failureCodes(i) = state.failureCode;
        stepCounts(i) = k;

        scores(i) = ...
            (finalErrors(i) <= 0.02) && ...
            (state.failureCode == 0);

    end

    %% 5. Calculate success statistics

    statistic = mean(scores);

    masteredSuccess = mean(scores(1:9));
    extensionSuccess = mean(scores(10:14));

    %% 6. Return diagnostic data

    data = struct();

    data.Goals = goals;
    data.Success = logical(scores);
    data.FinalErrors = finalErrors;
    data.FailureCodes = failureCodes;
    data.Steps = stepCounts;

    data.MasteredSuccessRate = masteredSuccess;
    data.ExtensionSuccessRate = extensionSuccess;
    data.OverallSuccessRate = statistic;

    %% 7. Print the evaluation

    fprintf("\n=== CURRICULUM EVALUATION ===\n");

    fprintf("Mastered region: %d/9\n", ...
        sum(scores(1:9)));

    fprintf("Extended region: %d/5\n", ...
        sum(scores(10:14)));

    fprintf("Overall success: %.1f%%\n", ...
        100*statistic);

end
