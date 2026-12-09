function sample = createTD3DetourSampler(template, yawRange)
%CREATETD3DETOURSAMPLER Sample short, sphere-blocked approaches around +Z.
%   Starts and targets vary within a local workspace. The reference follows
%   two offset waypoints and is verified with the real shared simulator.
%   yawRange sets the maximum absolute base rotation in radians.

    arguments
        template (1,1) struct
        yawRange (1,1) double {mustBeFinite, mustBeNonnegative} = 0
    end

    params = environment.scenario.configureScenarioParameters( ...
        template.robot, template.q(1:7), template.params);
    solver = params.ikSolver;
    [centerQ, valid] = solvePosition(template, solver, [0.43; 0; 0.41], template.q);
    assert(valid && ~collides(template, centerQ, template.obstacle), ...
        'TD3:DetourStart', 'Could not find the central detour start.');
    sample = @() sampleDetour(template, solver, centerQ, yawRange);
end

function scenario = sampleDetour(template, solver, centerQ, yawRange)
    rejects = zeros(1, 5);
    for attempt = 1:80
        qStart = centerQ;
        qStart(1:7) = qStart(1:7) + deg2rad(2) * (2 * rand(1,7) - 1);
        if yawRange > 0
            yaw = yawRange * (2 * rand - 1);
            qStart(1) = qStart(1) + yaw;
            yawRotation = [cos(yaw), -sin(yaw), 0; sin(yaw), cos(yaw), 0; 0, 0, 1];
        end
        start = positionAt(template, qStart);
        if ~validPose(template, qStart, start)
            rejects(1) = rejects(1) + 1;
            continue;
        end

        targetOffset = [0.18 + 0.02 * rand; 0.012 * (rand - 0.5); 0.012 * (rand - 0.5)];
        if yawRange > 0
            targetOffset = yawRotation * targetOffset;
        end
        target = start + targetOffset;
        [qGoal, valid] = solvePosition(template, solver, target, qStart);
        if ~valid
            rejects(2) = rejects(2) + 1;
            continue;
        end

        radius = 0.017 + 0.003 * rand;
        sphere = collisionSphere(radius);
        fraction = 0.43 + 0.04 * rand;
        routePoint = positionAt(template, qStart + fraction * (qGoal - qStart));
        sphereOffset = [0; 0.006 * (rand - 0.5); -0.004 * rand];
        if yawRange > 0
            sphereOffset = yawRotation * sphereOffset;
        end
        center = routePoint + sphereOffset;
        sphere.Pose = trvec2tform(center.');
        box = template.params.workspaceBox;
        if any(center - radius < box(:,1) | center + radius > box(:,2)) || ...
                collides(template, qStart, sphere) || collides(template, qGoal, sphere)
            rejects(3) = rejects(3) + 1;
            continue;
        end
        if ~environment.scenario.sphereBlocksDirectReach(template, qStart, qGoal, target, sphere)
            rejects(4) = rejects(4) + 1;
            continue;
        end

        state = template;
        state.q = qStart;
        state.target = target;
        state.obstacle = sphere;
        trajectory = findDetour(state, solver, qGoal, start);
        if ~isempty(trajectory)
            scenario = struct('q', qStart, 'target', target, 'center', center, 'radius', radius, ...
                'trajectory', trajectory, 'initialDistance', norm(target - start), ...
                'routeSteps', size(trajectory,1) - 1);
            return;
        end
        rejects(5) = rejects(5) + 1;
    end
    error('TD3:DetourExhausted', ['Detour sampling exhausted 80 attempts. ' ...
        'Rejects by cause: start %d, goal IK %d, sphere placement %d, clear direct %d, detour %d.'], ...
        rejects);
end

function trajectory = findDetour(state, solver, qGoal, start)
    trajectory = [];
    delta = state.target - start;
    for clearance = [0.12, 0.135]
        offset = [0; 0; clearance];
        [first, valid] = solvePosition(state, solver, start + 0.20 * delta + offset, state.q);
        if ~valid
            continue;
        end
        [second, valid] = solvePosition(state, solver, start + 0.80 * delta + offset, first);
        if ~valid
            continue;
        end
        route = interpolateRoute([state.q; first; second; qGoal], state.params.maxIncrement);
        if verifySharedSteps(state, route)
            trajectory = route;
            return;
        end
    end
end

function trajectory = interpolateRoute(waypoints, maxIncrement)
    differences = diff(waypoints, 1, 1);
    steps = max(1, ceil(max(abs(differences(:,1:7)), [], 2) / (0.9 * maxIncrement)));
    trajectory = zeros(sum(steps) + 1, 9);
    trajectory(1,:) = waypoints(1,:);
    cursor = 1;
    for segment = 1:numel(steps)
        count = steps(segment);
        trajectory(cursor + (1:count),:) = waypoints(segment,:) + ...
            ((1:count).' / count) .* differences(segment,:);
        trajectory(cursor + count,:) = waypoints(segment+1,:);
        cursor = cursor + count;
    end
end

function valid = verifySharedSteps(state, trajectory)
    p = state.params;
    minimumClearance = 0.004;
    valid = false;
    if size(trajectory,1) - 1 > p.maxSteps
        return;
    end
    [~, state] = environment.main.resetFunction(state);
    if min(state.obstacleClearances) < minimumClearance
        return;
    end
    for index = 2:size(trajectory,1)
        action = (trajectory(index,1:7) - state.q(1:7)).' / p.maxIncrement;
        [~, ~, done, state] = environment.main.stepFunction(action, state);
        if state.failureCode ~= 0 || min(state.obstacleClearances) < minimumClearance
            return;
        end
        % Keep checking to the common IK goal even if the tolerance is
        % reached earlier. This preserves the endpoint of the paired test.
    end
    valid = done && norm(state.target - state.pEE) <= p.positionTolerance;
end

function [q, valid] = solvePosition(state, solver, xyz, guess)
    q = solver(state.eeFrame, trvec2tform(xyz.'), [0 0 0 1 1 1], guess);
    q(8:9) = state.q(8:9);
    actual = positionAt(state, q);
    valid = norm(actual - xyz) < 0.001 && validPose(state, q, actual);
end

function xyz = positionAt(state, q)
    transform = kinematics.forwardKinematics(state.robot, q, state.eeFrame);
    xyz = transform(1:3,4);
end

function valid = validPose(state, q, xyz)
    p = state.params;
    arm = q(1:7).';
    valid = all(arm >= p.jointLimits(:,1) & arm <= p.jointLimits(:,2)) && ...
        all(xyz >= p.workspaceBox(:,1) & xyz <= p.workspaceBox(:,2));
end

function flag = collides(state, q, obstacle)
    flag = collision.checkRobotCollision(state.robot, q, obstacle, state.params.skipPairs);
end
