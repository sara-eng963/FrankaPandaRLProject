function env = createTD3WaypointEnvironment(source, bank, options)
%CREATETD3WAYPOINTENVIRONMENT Learn bounded adjustments to a planned route.
%   Bank contains checked joint trajectories from planTD3ReferenceRoutes.
%   A zero residual follows the planner. The observations add the current
%   joint offset, the direction of the upcoming route and the remaining
%   fraction of the route. Episode success uses the original Panda task.

    arguments
        source (1,1) rl.env.rlFunctionEnv
        bank (1,:) struct
        options.ResidualScale (1,1) double {mustBeFinite, mustBeInRange(options.ResidualScale, 0, 1)} = 0.05
        options.Guard (1,1) logical = true
        options.Shuffle (1,1) logical = false
        options.Seed (1,1) double {mustBeInteger, mustBeInRange(options.Seed,0,4294967295)} = 4701
    end

    template = source.Info;
    obsInfo = getObservationInfo(source);
    actInfo = getActionInfo(source);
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
    env = rlFunctionEnv(observationSpec,actInfo,@stepResidual,@resetRoute);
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

    function [observation,reward,done,state] = stepResidual(residual,state)
        residual = double(residual(:));
        nominal = offsetToWaypoint(state,increments);
        nominal = nominal/max(1,max(abs(nominal)));
        action = clamp(nominal + options.ResidualScale*residual);
        if any(~isfinite(residual) | abs(residual)>1)
            action = residual;
        end
        proposed = action;
        [raw,reward,done,nextState] = baseStep(action,state);
        changed = options.Guard && ismember(nextState.failureCode,[2 3]);
        if changed
            % Probe each replacement from the same retained simulator state.
            alternatives = [clamp(nominal+0.5*options.ResidualScale*residual),nominal, ...
                0.5*nominal,zeros(7,1)];
            for alternative = 1:size(alternatives,2)
                action = alternatives(:,alternative);
                [raw,reward,done,nextState] = baseStep(action,state);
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
            state = advanceWaypoint(state,increments);
        end
        observation = encodeWaypoint(raw,state,increments);
    end
end

function state = advanceWaypoint(state,increments)
    % Consume a waypoint when the arm is within a quarter of one joint step.
    if state.waypoint < size(state.route,1) && ...
            all(abs(offsetToWaypoint(state,increments)) <= 0.25)
        state.waypoint = state.waypoint + 1;
    end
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
