function report = auditTD3Curriculum(options)
%AUDITTD3CURRICULUM Evaluate a saved agent on freshly seeded curriculum cases.
%   Obstacle audits replay identical starts and targets with the sampled
%   sphere and with the same sphere placed at [3;3;3]. RequireBlocked keeps
%   cases where the sphere interrupts a discretized direct joint path that
%   reaches the goal tolerance with the sphere distant. A verified alternate
%   route is retained in the bank. MaxDraws bounds filtering, and a partial
%   audit reports the actual denominator and requested count.

    arguments
        options.Checkpoint (1,1) string
        options.Stage (1,1) string {mustBeMember(options.Stage, ...
            ["reach", "reach-varied", "detour", "detour-wide", "path-detour", ...
            "path-detour-short", "p25", "p50", "p100"])} = "p100"
        options.Seed (1,1) double {mustBeInteger, mustBeInRange(options.Seed, 0, 4294967295)} = 42026
        options.NumCases (1,1) double {mustBeFinite, mustBeInteger, mustBePositive} = 20
        options.RequireBlocked (1,1) logical = false
        options.MaxDraws (1,1) double {mustBeFinite, mustBeInteger, mustBeNonnegative} = 0
        options.OutputFile (1,1) string = ""
    end

    assert(isfile(options.Checkpoint), 'TD3:AuditCheckpoint', 'The checkpoint does not exist.');
    assert(options.OutputFile == "" || ~isfile(options.OutputFile), ...
        'TD3:AuditOutput', 'Choose a new audit output file.');
    withObstacle = ~startsWith(options.Stage, "reach");
    assert(withObstacle || ~options.RequireBlocked, 'TD3:AuditStage', ...
        'Sphere-blocked filtering requires an obstacle curriculum stage.');

    callerRng = rng;
    restoreRng = onCleanup(@() rng(callerRng));
    rng(options.Seed, "twister");
    agent = loadAgent(options.Checkpoint);
    [sourceEnv, ~, setup] = createTD3Curriculum(Stage=options.Stage, Seed=options.Seed);

    maxDraws = options.MaxDraws;
    if maxDraws == 0
        maxDraws = options.NumCases;
        if options.RequireBlocked
            maxDraws = 10 * maxDraws;
        end
    end
    [bank, blocked, draws] = sampleBank(setup.sampleScenario, sourceEnv.Info, ...
        withObstacle, options.RequireBlocked, options.NumCases, maxDraws);
    report = struct('checkpoint', options.Checkpoint, 'stage', options.Stage, ...
        'seed', options.Seed, 'requireBlocked', options.RequireBlocked, 'scenarios', bank, ...
        'sphereBlocksDirectPath', blocked, 'results', table(), 'distant', table());
    summary = struct('requested', options.NumCases, 'draws', draws, ...
        'cases', numel(bank), 'blockedCases', nnz(blocked), 'successes', 0, ...
        'blockedSuccesses', 0, 'distantSuccesses', NaN, 'distantBlockedSuccesses', NaN);

    if ~isempty(bank)
        replay = createTD3EvaluationEnvironment(sourceEnv, Scenarios=bank, Seed=options.Seed);
        report.results = evaluateTD3Agent(replay, agent, NumEpisodes=numel(bank), Seed=options.Seed);
        summary.successes = nnz(report.results.Success);
        summary.blockedSuccesses = nnz(report.results.Success(blocked));
        if withObstacle
            distantBank = bank;
            for index = 1:numel(distantBank)
                distantBank(index).center = [3; 3; 3];
            end
            distantReplay = createTD3EvaluationEnvironment(sourceEnv, Scenarios=distantBank, Seed=options.Seed);
            report.distant = evaluateTD3Agent(distantReplay, agent, NumEpisodes=numel(bank), Seed=options.Seed);
            summary.distantSuccesses = nnz(report.distant.Success);
            summary.distantBlockedSuccesses = nnz(report.distant.Success(blocked));
        end
    end
    report.summary = summary;
    fprintf('Audit %s: %d/%d successful, %d cases requested, %d draws.\n', ...
        options.Stage, summary.successes, summary.cases, summary.requested, draws);
    if withObstacle
        fprintf('Sphere-blocked direct paths: %d, %d solved with sphere active.\n', ...
            summary.blockedCases, summary.blockedSuccesses);
    end
    if options.OutputFile ~= ""
        save(options.OutputFile, 'report', '-v7.3');
    end
end

function agent = loadAgent(checkpoint)
    variables = whos('-file', checkpoint);
    names = {variables.name};
    if ismember('agent', names)
        loaded = load(checkpoint, 'agent');
        agent = loaded.agent;
    else
        assert(ismember('saved_agent', names), 'TD3:AuditCheckpoint', ...
            'Expected a saved agent or an episode checkpoint.');
        loaded = load(checkpoint, 'saved_agent');
        agent = loaded.saved_agent;
    end
    assert(isscalar(agent) && isa(agent, 'rl.agent.rlTD3Agent'), ...
        'TD3:AuditCheckpoint', 'The checkpoint must contain one TD3 agent.');
end

function [bank, blocked, draws] = sampleBank(sample, state, withObstacle, requireBlocked, count, maxDraws)
    accepted = cell(1, count);
    blocked = false(count, 1);
    acceptedCount = 0;
    for draws = 1:maxDraws
        scenario = sample();
        isBlocked = withObstacle && sphereBlocksDirectReach(state, scenario);
        if requireBlocked && ~isBlocked
            continue;
        end
        acceptedCount = acceptedCount + 1;
        accepted{acceptedCount} = scenario;
        blocked(acceptedCount) = isBlocked;
        if acceptedCount == count
            break;
        end
    end
    bank = struct([]);
    if acceptedCount > 0
        bank = [accepted{1:acceptedCount}];
    end
    blocked = blocked(1:acceptedCount);
end

function blocked = sphereBlocksDirectReach(state, scenario)
    obstacle = collisionSphere(scenario.radius);
    obstacle.Pose = trvec2tform(scenario.center.');
    blocked = environment.scenario.sphereBlocksDirectReach( ...
        state, scenario.q, scenario.trajectory(end,:), scenario.target, obstacle);
end
