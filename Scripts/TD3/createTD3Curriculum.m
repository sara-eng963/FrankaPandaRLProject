function [env, bank, setup] = createTD3Curriculum(options)
%CREATETD3CURRICULUM Build a TD3 reaching or path-guided obstacle task.
%   [env, bank, setup] = createTD3Curriculum(Stage="reach") constructs an
%   environment that samples a fresh case at each reset. Stage can also be
%   "p25", "p50", or "p100", indicating the fraction of a verified route
%   remaining at the start of an active-obstacle episode.
%   "detour" is a short active-obstacle task with a blocked direct reach.
%   "detour-wide" rotates that task around the base to vary the heading.
%   "path-detour" keeps the shortest sampled suffix of a verified RRT route
%   whose direct reach is blocked by the sphere.
%   "path-detour-short" limits those cases to 0.30 m and 100 route steps.
%   "reach-varied" uses those same starts and targets with the sphere distant.
%   NumCases freezes a numerical bank; Scenarios replays a supplied bank.
%   Generated cases retain the verified joint trajectory for diagnostics.
%   Seed controls construction and bank generation. Online resets use the
%   caller's active training stream after construction returns.
%   Online setups expose setup.sampleScenario for independent bank generation.

    arguments
        options.Stage (1,1) string {mustBeMember(options.Stage, ...
            ["reach", "reach-varied", "detour", "detour-wide", "path-detour", ...
            "path-detour-short", "p25", "p50", "p100"])} = "reach"
        options.Seed (1,1) double {mustBeInteger, mustBeInRange(options.Seed, 0, 4294967295)} = 2026
        options.NumCases (1,1) double {mustBeFinite, mustBeInteger, mustBeNonnegative} = 0
        options.Scenarios struct = struct([])
    end

    assert(options.NumCases == 0 || isempty(options.Scenarios), ...
        'TD3:CurriculumBank', 'Choose either NumCases or Scenarios.');
    callerRng = rng;
    restoreRng = onCleanup(@() rng(callerRng));
    rng(options.Seed, "twister");

    setup = TD3_Experiment(EnvironmentMode="diagnostic", Seed=options.Seed);
    template = setup.env.Info;
    bank = options.Scenarios;
    if isempty(bank)
        sample = createSampler(template, options.Stage);
        if options.NumCases > 0
            first = sample();
            bank = repmat(first, 1, options.NumCases);
            for index = 2:options.NumCases
                bank(index) = sample();
            end
        end
    end

    if isempty(bank)
        env = rlFunctionEnv(setup.obsInfo, setup.actInfo, setup.env.StepFcn, ...
            @() resetSample(template, sample));
        setup.sampleScenario = sample;
    else
        env = createTD3EvaluationEnvironment(setup.env, Scenarios=bank, Seed=options.Seed);
    end
    setup.env = env;
    setup.environmentMode = "curriculum";
    setup.stage = options.Stage;
end

function sample = createSampler(template, stage)
    if stage == "detour" || stage == "detour-wide"
        yawRange = deg2rad(25) * (stage == "detour-wide");
        sample = createTD3DetourSampler(template, yawRange);
        return;
    end
    qReady = template.q(1:7);
    if stage == "reach"
        controls = struct('targetDistanceRange', [0.05 0.10], 'ikMaxInitialGuesses', 1);
        p = environment.scenario.configureScenarioParameters( ...
            template.robot, qReady, template.params, controls);
        p = rmfield(p, {'obstacleFractionRange', 'rrt'});

        % Center the small starting-pose jitter away from workspace edges.
        center = mean(p.workspaceBox, 2);
        qCenter = p.ikSolver(template.eeFrame, trvec2tform(center.'), ...
            [0 0 0 1 1 1], template.q);
        qCenter(8:9) = template.q(8:9);
        transform = kinematics.forwardKinematics(template.robot, qCenter, template.eeFrame);
        assert(norm(transform(1:3,4) - center) <= p.ikPositionTolerance && ...
            all(qCenter(1:7).' >= p.jointLimits(:,1) & qCenter(1:7).' <= p.jointLimits(:,2)) && ...
            ~collision.checkRobotCollision(template.robot, qCenter, template.obstacle, p.skipPairs), ...
            'TD3:CurriculumStart', 'Could not find the central reaching start.');

        jitter = deg2rad(5);
        qCenterArm = qCenter(1:7).';
        p.startJointRanges = [max(p.jointLimits(:,1), qCenterArm - jitter), ...
                              min(p.jointLimits(:,2), qCenterArm + jitter)];
        p.targetSamplingBox = [max(p.workspaceBox(:,1), center - 0.14), ...
                               min(p.workspaceBox(:,2), center + 0.14)];
        template.q = qCenter;
        template.params = p;
        sample = @() sampleReachScenario(template);
        return;
    end

    controls = struct('obstacleSamplingMode', "mixed");
    template.scenarioParams = environment.scenario.configureScenarioParameters( ...
        template.robot, qReady, template.params, controls);
    template.scenarioParams.maxScenarioAttempts = 40;
    if stage == "path-detour"
        sample = @() sampleTD3PathDetourScenario(template);
        return;
    end
    if stage == "path-detour-short" || stage == "reach-varied"
        sample = @() sampleShortPath(template, stage == "reach-varied");
        return;
    end
    fractions = [0.25, 0.50, 1];
    fraction = fractions(stage == ["p25", "p50", "p100"]);
    sample = @() sampleObstacleScenario(template, fraction);
end

function scenario = sampleShortPath(template, useDistant)
    scenario = sampleTD3PathDetourScenario(template, MaxRouteSteps=100, MaxInitialDistance=0.30);
    if useDistant
        [pair, direct] = addTD3DistantDemonstrations(scenario, template, NumPairs=1);
        assert(direct == 1, 'TD3:VariedReachDirectPath', 'Expected a verified distant route for the matched reach.');
        scenario = pair(2);
    end
end

function scenario = sampleReachScenario(template)
    p = template.params;
    for attempt = 1:25
        [~, state, status] = environment.main.resetFunction(template);
        if ~status.success
            continue;
        end

        % Verify the nearby IK solution at an executable sampling interval.
        % Use the direct path for short reaches to keep online resets cheap.
        travel = state.sampledGoalQ - state.q;
        steps = ceil(max(abs(travel(1:7))) / (0.9 * p.maxIncrement));
        if steps < 1 || steps > p.maxSteps
            continue;
        end
        trajectory = state.q + ((0:steps).' / steps) .* travel;
        if collisionFreePath(state, trajectory)
            distance = norm(state.target - state.pEE);
            scenario = packScenario(state, state.q, trajectory, distance);
            return;
        end
    end
    error('TD3:CurriculumReachExhausted', 'Unable to sample a verified short reaching case.');
end

function valid = collisionFreePath(state, trajectory)
    valid = false;
    for index = 2:size(trajectory,1)
        if collision.checkRobotCollision(state.robot, trajectory(index,:), ...
                state.obstacle, state.params.skipPairs)
            return;
        end
    end
    valid = true;
end

function scenario = sampleObstacleScenario(template, fraction)
    [state, selection, ~, trajectory] = ...
        environment.curriculum.samplePathGuidedScenario(template, fraction);
    scenario = packScenario(state, selection.InitialQ(1,:), trajectory, selection.InitialTargetDistances(1));
end

function scenario = packScenario(state, q, trajectory, distance)
    scenario = struct('q', q, 'target', state.target, 'center', state.obstacle.Pose(1:3,4), ...
        'radius', state.obstacle.Radius, 'trajectory', trajectory, 'initialDistance', distance, ...
        'routeSteps', size(trajectory,1) - 1);
end

function [observation, state] = resetSample(template, sample)
    scenario = sample();
    state = template;
    state.q = scenario.q;
    state.target = scenario.target;
    state.obstacle = collisionSphere(scenario.radius);
    state.obstacle.Pose = trvec2tform(scenario.center.');
    [observation, state] = environment.main.resetFunction(state);
end
