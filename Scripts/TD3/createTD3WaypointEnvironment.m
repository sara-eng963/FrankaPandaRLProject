function env = createTD3WaypointEnvironment(source, bank, options)
%CREATETD3WAYPOINTENVIRONMENT Learn bounded adjustments to a planned route.
%   Bank contains checked joint trajectories from planTD3ReferenceRoutes.
%   A zero action follows the planner. A positive LookaheadSteps option
%   replaces the seven residual actions with one continuous lookahead action.
%   Observations add the joint offset, upcoming direction and route progress.

    arguments
        source (1,1) rl.env.rlFunctionEnv
        bank (1,:) struct
        options.ResidualScale (1,1) double {mustBeFinite, mustBeInRange(options.ResidualScale, 0, 1)} = 0.05
        options.LookaheadSteps (1,1) double {mustBeFinite,mustBeInteger,mustBeNonnegative} = 0
        options.Guard (1,1) logical = true
        options.Shuffle (1,1) logical = false
        options.Seed (1,1) double {mustBeInteger, mustBeInRange(options.Seed,0,4294967295)} = 4701
    end

    template = source.Info;
    obsInfo = getObservationInfo(source);
    actInfo = getActionInfo(source);
    useLookahead = options.LookaheadSteps > 0;
    if useLookahead
        actInfo = rlNumericSpec([1 1],LowerLimit=-1,UpperLimit=1,Name="waypointLookahead");
    end
    assert(template.params.normalizedInterface && isequal(obsInfo.Dimension,[21 1]), ...
        'TD3:WaypointInterface','Expected the standard normalized Panda environment.');
    assert(~isempty(bank), 'TD3:WaypointBank', 'At least one planned route is required.');
    increments = template.params.maxIncrement(:);
    for index = 1:numel(bank)
        path = bank(index).trajectory;
        assert(size(path,1) >= 2 && size(path,1)-1 <= template.params.maxSteps && ...
            size(path,2) == 9 && isequal(path(1,:),bank(index).q) && all(isfinite(path),'all') && ...
            all(abs(diff(path(:,1:7),1,1)) <= increments.' + 1e-9,'all') && ...
            all(diff(path(:,8:9),1,1) == 0,'all'), 'TD3:WaypointRoute','Invalid checked route in case %d.',index);
    end

    resetFields = {'startJointRanges','ikSolver','obstacleFractionRange','rrt'};
    template.params = rmfield(template.params,intersect(fieldnames(template.params),resetFields));
    scenarioFields = {'sampledGoalQ','rrtRouteSteps','resetRetryDiagnostics'};
    template = rmfield(template,intersect(fieldnames(template),scenarioFields));
    observationSpec = rlNumericSpec([36 1], Name="pandaWaypointObservation");
    next = 1;
    stream = RandStream('mt19937ar','Seed',options.Seed);
    baseStep = source.StepFcn;
    env = rlFunctionEnv(observationSpec,actInfo,@stepRoute,@resetRoute);
    next = 1;
    reset(stream);

    function [observation,state] = resetRoute()
        if options.Shuffle
            next = randi(stream,numel(bank));
        end
        scene = bank(next);
        next = mod(next,numel(bank))+1;
        state = template;
        state.q = scene.q;
        state.target = scene.target;
        state.obstacle = collisionSphere(scene.radius);
        state.obstacle.Pose = trvec2tform(scene.center(:).');
        [raw,state] = environment.main.resetFunction(state);
        state.route = scene.trajectory;
        state.waypoint = 2;
        state.interventions = 0;
        state.holdSteps = 0;
        state.clearanceDeficit = 0;
        state.taskReturn = 0;
        state.proposedAdjustment = 0;
        state.executedAdjustment = 0;
        observation = encodeWaypoint(raw,state,increments);
    end

    function [observation,reward,done,state] = stepRoute(input,state)
        input = double(input(:));
        nominal = boundedDirection(offsetToWaypoint(state,increments));
        aim = state.waypoint;
        if useLookahead
            [action,aim] = lookaheadAction(state,increments,nominal,input,options.LookaheadSteps);
        else
            action = clamp(nominal + options.ResidualScale*input);
            if any(~isfinite(input) | abs(input)>1)
                action = input;
            end
        end
        proposed = action;
        previousQ = state.q;
        [raw,reward,done,nextState] = baseStep(action,state);
        changed = options.Guard && ismember(nextState.failureCode,[2 3]);
        if changed
            % Probe each replacement from the same retained simulator state.
            halfAim = state.waypoint;
            if useLookahead
                [half,halfAim] = lookaheadAction(state,increments,nominal,0.5*input,options.LookaheadSteps);
            else
                half = clamp(nominal+0.5*options.ResidualScale*input);
            end
            alternatives = [half,nominal,0.5*nominal,zeros(7,1)];
            candidateAims = [halfAim,repmat(state.waypoint,1,3)];
            for alternative = 1:size(alternatives,2)
                action = alternatives(:,alternative);
                [raw,reward,done,nextState] = baseStep(action,state);
                aim = candidateAims(alternative);
                if ~ismember(nextState.failureCode,[1 2 3])
                    break;
                end
            end
        end

        state = nextState;
        state.interventions = state.interventions + double(changed);
        state.holdSteps = state.holdSteps + double(all(action==0));
        state.taskReturn = state.taskReturn + reward;
        if all(isfinite(proposed))
            state.proposedAdjustment = state.proposedAdjustment + sum(abs((proposed-nominal).*increments));
            state.executedAdjustment = state.executedAdjustment + sum(abs((action-nominal).*increments));
        end
        % Map the training reward to discouraging use of the guard while
        % preserving a separate, comparable return from the shared task.
        reward = reward - 0.10*double(changed);
        margin = state.params.reward.obstacleSafetyDistance;
        state.clearanceDeficit = state.clearanceDeficit + sum(max(0,1-state.obstacleClearances/margin));
        if ~done
            state = advanceWaypoint(state,increments,previousQ,aim);
        end
        observation = encodeWaypoint(raw,state,increments);
    end
end

function [action,aim] = lookaheadAction(state,increments,nominal,input,maxLookahead)
    aim = state.waypoint;
    if ~isfinite(input) || abs(input)>1
        action = nan(7,1);
        return;
    end
    if input<=0
        action = (1+0.25*input)*nominal;
        return;
    end
    aim = min(size(state.route,1),state.waypoint+maxLookahead*input);
    goal = pointOnRoute(state.route,aim);
    action = boundedDirection((goal-state.q(1:7)).'./increments);
end

function state = advanceWaypoint(state,increments,previousQ,aim)
    % Consume a waypoint when the arm is within a quarter of one joint step.
    last = size(state.route,1);
    if aim>state.waypoint
        % A lookahead move can pass close to several dense waypoints at once.
        indices = state.waypoint:ceil(aim);
        relative = (state.route(indices,1:7)-previousQ(1:7))./increments.';
        move = (state.q(1:7)-previousQ(1:7))./increments.';
        fraction = min(1,max(0,(relative*move.')/max(eps,dot(move,move))));
        passed = find(all(abs(relative-fraction.*move)<=0.25,2),1,'last');
        if ~isempty(passed)
            state.waypoint = min(last,indices(passed)+1);
        end
        % A fractional aim lies between waypoints and need not reach either.
        if all(abs((pointOnRoute(state.route,aim)-state.q(1:7))./increments.')<=0.25)
            state.waypoint = max(state.waypoint,min(last,floor(aim)+1));
        end
    elseif state.waypoint<last && all(abs(offsetToWaypoint(state,increments))<=0.25)
        state.waypoint = state.waypoint+1;
    end
end

function q = pointOnRoute(route,index)
    start = floor(index);
    fraction = index-start;
    q = route(start,1:7) + fraction*(route(ceil(index),1:7)-route(start,1:7));
end

function observation = encodeWaypoint(raw,state,increments)
    offset = offsetToWaypoint(state,increments);
    future = min(size(state.route,1),state.waypoint+4);
    direction = (state.route(future,1:7)-state.route(state.waypoint,1:7)).'./(4*increments);
    remaining = (size(state.route,1)-state.waypoint)/(size(state.route,1)-1);
    observation = [raw; min(3,max(-3,offset)); clamp(direction); remaining];
end

function offset = offsetToWaypoint(state,increments)
    offset = (state.route(state.waypoint,1:7)-state.q(1:7)).'./increments;
end

function values = clamp(values)
    values = min(1,max(-1,values));
end

function values = boundedDirection(values)
    values = values/max(1,max(abs(values)));
end
