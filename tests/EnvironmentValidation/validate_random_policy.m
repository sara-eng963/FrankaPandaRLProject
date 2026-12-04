%% Progress 2 - Random Policy Baseline
clear;
clc;
close all;

%% 1. Create the main environment
projectRoot = fileparts(fileparts(fileparts(mfilename('fullpath'))));

rng(42, 'twister'); % Seed before constructor validation.
environmentMode = "training";
run(fullfile(projectRoot, "Scripts", "create_rl_environment.m"));

%% 2. Test configuration
numEpisodes = 30;
maxSteps = initialState.params.maxSteps;
successTolerance = initialState.params.positionTolerance;

actionSpec = getActionInfo(env);

lowerBound = actionSpec.LowerLimit;
upperBound = actionSpec.UpperLimit;

%% 3. Preallocate results
episodeReturns = zeros(numEpisodes, 1);
episodeSteps = zeros(numEpisodes, 1);
success = false(numEpisodes, 1);
failureCode = zeros(numEpisodes, 1);
finalDistance = zeros(numEpisodes, 1);

%% 4. Execute random-policy episodes
for ep = 1:numEpisodes

    reset(env);
    totalReward = 0;

    for k = 1:maxSteps

        % Uniformly distributed random action
        action = lowerBound + ...
            (upperBound - lowerBound) .* ...
            rand(actionSpec.Dimension);

        % Execute action
        [~, reward, done] = step(env, action);

        totalReward = totalReward + reward;

        if done
            break;
        end
    end

    % Record episode results
    info = env.Info;

    episodeReturns(ep) = totalReward;
    episodeSteps(ep) = k;
    failureCode(ep) = info.failureCode;

    finalDistance(ep) = norm(info.target(:) - info.pEE(:));

    success(ep) = done && ...
                  failureCode(ep) == 0 && ...
                  finalDistance(ep) <= successTolerance;

    fprintf('Episode %02d/%02d | Return: %.3f | Success: %d\n', ...
        ep, numEpisodes, totalReward, success(ep));

end

%% 5. Display results
results = table((1:numEpisodes)', episodeSteps, ...
    episodeReturns, finalDistance, success, failureCode, ...
    'VariableNames', {'Episode', 'Steps', 'Return', ...
    'FinalDistance_m', 'Success', 'FailureCode'});

disp(results);

fprintf('\n=== RANDOM POLICY BASELINE ===\n');
fprintf('Success rate: %.2f %%\n', 100 * mean(success));
fprintf('Mean return: %.4f\n', mean(episodeReturns));
fprintf('Return standard deviation: %.4f\n', std(episodeReturns));
fprintf('Mean episode steps: %.2f\n', mean(episodeSteps));

%% 6. Visualization
figure('Name', 'Random Policy Baseline');

bar(episodeReturns);
hold on;
yline(mean(episodeReturns), '--r', 'Mean Return');

xlabel('Episode');
ylabel('Cumulative Reward');
title('Random Policy - 30 Episodes');
grid on;