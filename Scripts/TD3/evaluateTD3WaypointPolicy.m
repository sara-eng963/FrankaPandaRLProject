function results = evaluateTD3WaypointPolicy(source, bank, options)
%EVALUATETD3WAYPOINTPOLICY Score a planner with optional learned corrections.
%   Missing routes count as planning failures. The guard is off by default.
%   Use the same bank and guard for comparisons. TaskReturn excludes the
%   guard penalty used by TD3. Pass the saved residual scale or lookahead
%   window with an agent. FixedLookaheadAction tests a constant controller.
%   StepObserver is an optional display callback taking the previous and
%   current simulator states and the terminal flag.

    arguments
        source (1,1) rl.env.rlFunctionEnv
        bank (1,:) struct
        options.Agent = []
        options.ResidualScale (1,1) double {mustBeFinite, mustBeInRange(options.ResidualScale,0,1)} = 0
        options.LookaheadSteps (1,1) double {mustBeFinite,mustBeInteger,mustBeNonnegative} = 0
        options.FixedLookaheadAction (1,1) double {mustBeFinite,mustBeInRange(options.FixedLookaheadAction,-1,1)} = 0
        options.Guard (1,1) logical = false
        options.StepObserver = []
        options.Seed (1,1) double {mustBeInteger, mustBeInRange(options.Seed,0,4294967295)} = 4701
    end

    assert(isempty(options.Agent) || (isscalar(options.Agent) && isa(options.Agent,'rl.agent.rlTD3Agent')), ...
        'TD3:WaypointAgent','Expected one TD3 agent or an empty planner-only policy.');
    useLookahead = options.LookaheadSteps>0;
    assert(isempty(options.Agent) || options.ResidualScale>0 || useLookahead, ...
        'TD3:WaypointScale','Pass the trained agent''s residual scale or lookahead window.');
    assert(options.FixedLookaheadAction==0 || (useLookahead && isempty(options.Agent)), ...
        'TD3:WaypointFixedAction','A fixed lookahead action requires lookahead mode without an agent.');
    observe = ~isempty(options.StepObserver);
    assert(~observe || (isa(options.StepObserver,'function_handle') && isscalar(options.StepObserver)), ...
        'TD3:WaypointObserver','StepObserver must be a scalar function handle.');
    count = numel(bank);
    indices = (1:count).';
    planned = arrayfun(@(scene) ~isempty(scene.trajectory),bank).';
    results = table(indices,planned,false(count,1),5*ones(count,1),zeros(count,1), ...
        nan(count,1),nan(count,1),nan(count,1),nan(count,1),nan(count,1), ...
        zeros(count,1),zeros(count,1),zeros(count,1),zeros(count,1),zeros(count,1),zeros(count,1), ...
        'VariableNames',{'Episode','Planned','Success','FailureCode','Steps','TaskReturn', ...
        'FinalDistance_m','MinClearance_m','MinJointMargin_rad','ClearanceDeficit', ...
        'Interventions','Holds','JointTravel_rad','ProposedAdjustment_rad','ExecutedAdjustment_rad','RolloutSeconds'});
    if ~any(planned)
        return;
    end

    callerRng = rng;
    restoreRng = onCleanup(@() rng(callerRng));
    rng(options.Seed,'twister');
    env = createTD3WaypointEnvironment(source,bank(planned), ...
        ResidualScale=options.ResidualScale,LookaheadSteps=options.LookaheadSteps, ...
        Guard=options.Guard,Seed=options.Seed);
    fixed = isempty(options.Agent);
    if fixed
        fixedAction = zeros(7,1);
        if useLookahead
            fixedAction = options.FixedLookaheadAction;
        end
    else
        agentActions = getActionInfo(options.Agent);
        environmentActions = getActionInfo(env);
        assert(isequal(agentActions.Dimension,environmentActions.Dimension), ...
            'TD3:WaypointActionSize','The checkpoint action size must match the waypoint control mode.');
        policy = getGreedyPolicy(options.Agent);
    end

    for index = find(planned).'
        timer = tic;
        observation = reset(env);
        if ~fixed
            reset(policy);
        end
        state = env.Info;
        clearance = min(state.obstacleClearances);
        margin = jointMargin(state);
        travel = 0;
        done = false;
        for stepIndex = 1:state.params.maxSteps
            if fixed
                action = fixedAction;
            else
                policyAction = getAction(policy,{observation});
                action = policyAction{1};
            end
            previousQ = state.q;
            if observe
                previous = state;
            end
            [observation,~,done] = step(env,action);
            state = env.Info;
            if observe
                options.StepObserver(previous,state,done);
            end
            travel = travel + sum(abs(state.q(1:7)-previousQ(1:7)));
            clearance = min(clearance,min(state.obstacleClearances));
            margin = min(margin,jointMargin(state));
            if done
                break;
            end
        end
        assert(done,'TD3:WaypointHorizon','The simulator did not terminate at its episode horizon.');
        distance = norm(state.target-state.pEE);
        results(index,:) = {index,true,state.failureCode==0 && distance<=state.params.positionTolerance, ...
            state.failureCode,state.stepCount,state.taskReturn,distance,clearance,margin,state.clearanceDeficit, ...
            state.interventions,state.holdSteps,travel,state.proposedAdjustment,state.executedAdjustment,toc(timer)};
    end
end

function margin = jointMargin(state)
    q = state.q(1:7).';
    limits = state.params.jointLimits;
    margin = min(min(q-limits(:,1),limits(:,2)-q));
end
