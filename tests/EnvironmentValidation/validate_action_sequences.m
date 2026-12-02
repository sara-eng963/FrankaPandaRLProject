%% Progress 2 - Hand-Constructed Action Sequences
clear;
clc;
close all;

%% 1. Create main environment
projectRoot = fileparts(fileparts(fileparts(mfilename('fullpath'))));

environmentMode = "diagnostic";
run(fullfile(projectRoot, "Scripts", "create_rl_environment.m"));

reset(env);
initial = env.Info;

%% 2. Construct deterministic actions
positiveAction = zeros(7,1);
positiveAction(1) = 1; % Normalized: 0.01 rad per step.

negativeAction = -positiveAction;

%% 3. Construct a reachable test target
% Determine the EE position after 20 valid positive steps.
probe = initial;

% Prevent premature success during target construction.
probe.target = probe.pEE + 10;

for k = 1:20
    [~, ~, done, probe] = ...
        environment.main.stepFunction(positiveAction, probe);

    assert(~done, 'Target construction failed.');
end

initial.target = reshape(probe.pEE, size(initial.target));

assert(norm(initial.target(:) - initial.pEE(:)) > 0.02);

%% 4. Execute both sequences
successCase = runSequence(initial, positiveAction, initial.params.maxSteps);
failureCase = runSequence(initial, negativeAction, initial.params.maxSteps);

assert(successCase.Done(end) && successCase.FailureCode == 0);
assert(failureCase.Done(end) && ...
    ismember(failureCase.FailureCode, [2 3]));

%% 5. Plot results
figure('Name', 'Hand-Constructed Action Sequences');
tiledlayout(3,2);

cases = {successCase, failureCase};
names = ["Successful Reaching", "Constraint Violation"];

for i = 1:2
    data = cases{i};

    nexttile(i);
    plot(data.Reward, 'LineWidth', 1.5);
    title(names(i));
    ylabel('Reward');
    grid on;

    nexttile(i+2);
    stairs(double(data.Done), 'LineWidth', 1.5);
    ylabel('IsDone');
    ylim([-0.1 1.1]);
    grid on;

    nexttile(i+4);
    plot(data.Distance, 'LineWidth', 1.5);
    yline(0.02, '--', 'Success tolerance');
    ylabel('Distance (m)');
    xlabel('Step');
    grid on;

    fprintf('\n%s\n', names(i));
    fprintf('Steps: %d\n', length(data.Reward));
    fprintf('Return: %.4f\n', sum(data.Reward));
    fprintf('Failure code: %d\n', data.FailureCode);
end

%% Local function
function result = runSequence(info, action, maxSteps)

    for k = 1:maxSteps

        [~, reward, done, info] = ...
            environment.main.stepFunction(action, info);

        result.Reward(k) = reward;
        result.Done(k) = done;
        result.Distance(k) = ...
            norm(info.target(:) - info.pEE(:));

        if done
            break;
        end
    end

    result.FailureCode = info.failureCode;
end