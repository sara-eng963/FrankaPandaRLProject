function [evaluationEnv, scenarios] = createTD3EvaluationEnvironment(sourceEnv, options)
%CREATETD3EVALUATIONENVIRONMENT Freeze randomized Panda scenarios for replay.
%   [evaluationEnv, scenarios] = createTD3EvaluationEnvironment(sourceEnv, ...
%       NumCases=30, Seed=2027) captures cases using the shared reset callback.
%   Pass Scenarios=scenarios to replay a saved bank. Each reset advances one
%   case in order. A rollout of numel(scenarios) episodes visits every case.

    arguments
        sourceEnv (1,1) rl.env.rlFunctionEnv
        options.NumCases (1,1) double {mustBeFinite, mustBeInteger, mustBePositive} = 30
        options.Seed (1,1) double {mustBeInteger, mustBeInRange(options.Seed, 0, 4294967295)} = 2027
        options.Scenarios struct = struct([])
    end

    callerRng = rng;
    restoreRng = onCleanup(@() rng(callerRng));
    rng(options.Seed, "twister");

    scenarios = options.Scenarios;
    if isempty(scenarios)
        sampleScenario = sourceEnv.ResetFcn;
        scenarios = repmat(struct('q', [], 'target', [], 'center', [], 'radius', []), ...
            1, options.NumCases);
        for index = 1:options.NumCases
            [~, sample] = sampleScenario();
            scenarios(index) = struct('q', sample.q, 'target', sample.target, ...
                'center', sample.obstacle.Pose(1:3,4), 'radius', sample.obstacle.Radius);
        end
    end

    template = sourceEnv.Info;
    resetFields = {'startJointRanges', 'ikSolver', 'obstacleFractionRange', 'rrt'};
    template.params = rmfield(template.params, intersect(fieldnames(template.params), resetFields));
    scenarioFields = {'sampledGoalQ', 'rrtRouteSteps', 'resetRetryDiagnostics'};
    template = rmfield(template, intersect(fieldnames(template), scenarioFields));

    evaluationEnv = createReplayEnvironment(sourceEnv, template, scenarios);
end

function evaluationEnv = createReplayEnvironment(sourceEnv, template, scenarios)
    nextCase = 1;
    evaluationEnv = rlFunctionEnv(getObservationInfo(sourceEnv), getActionInfo(sourceEnv), ...
        sourceEnv.StepFcn, @resetCase);
    % Toolbox validation calls reset. The first evaluation starts at case one.
    nextCase = 1;

    function [observation, state] = resetCase()
        scenario = scenarios(nextCase);
        state = template;
        state.q = scenario.q;
        state.target = scenario.target;
        state.obstacle = collisionSphere(scenario.radius);
        state.obstacle.Pose = trvec2tform(scenario.center.');
        [observation, state] = environment.main.resetFunction(state);
        nextCase = mod(nextCase, numel(scenarios)) + 1;
    end
end
