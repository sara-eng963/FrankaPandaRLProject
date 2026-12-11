function [bank, report] = planTD3ReferenceRoutes(sourceEnv, scenes, options)
%PLANTD3REFERENCEROUTES Compute reference motions from frozen scene geometry.
%   Each scene supplies q, target, center and radius. The planner uses these
%   fields and the environment's robot and limits. Trajectories and route
%   lengths in the input are replaced. A failed plan has no trajectory.

    arguments
        sourceEnv (1,1) rl.env.rlFunctionEnv
        scenes struct
        options.Seed (1,1) double {mustBeInteger, mustBeInRange(options.Seed, 0, 4294967295)} = 2026
        options.MaxGoalAttempts (1,1) double {mustBeFinite, mustBeInteger, mustBePositive} = 8
    end

    callerRng = rng;
    restoreRng = onCleanup(@() rng(callerRng));
    rng(options.Seed, "twister");
    model = sourceEnv.Info;
    p = environment.scenario.configureScenarioParameters( ...
        model.robot, mean(model.params.jointLimits,2), model.params);
    count = numel(scenes);
    bank = reshape(scenes,1,[]);
    success = false(count,1);
    planningSeconds = zeros(count,1);
    routeSteps = zeros(count,1);
    goalAttempts = zeros(count,1);
    method = strings(count,1);
    finalDistance = nan(count,1);
    minClearance = nan(count,1);
    minJointMargin = nan(count,1);

    for index = 1:count
        timer = tic;
        [path, result, scene] = planScene(model.robot, model.eeFrame, p, bank(index), options.MaxGoalAttempts);
        planningSeconds(index) = toc(timer);
        bank(index) = scene;
        bank(index).trajectory = path;
        bank(index).routeSteps = max(0,size(path,1)-1);
        success(index) = ~isempty(path);
        routeSteps(index) = bank(index).routeSteps;
        goalAttempts(index) = result.goalAttempts;
        method(index) = result.method;
        finalDistance(index) = result.finalDistance;
        minClearance(index) = result.minClearance;
        minJointMargin(index) = result.minJointMargin;
    end

    report = table((1:count).', success, planningSeconds, method, goalAttempts, routeSteps, ...
        finalDistance, minClearance, minJointMargin, 'VariableNames', ...
        {'Case','Success','PlanningSeconds','Method','GoalAttempts','RouteSteps', ...
         'FinalDistance_m','MinObstacleClearance_m','MinJointMargin_rad'});
end

function [path, result, scene] = planScene(robot, eeFrame, p, scene, maxGoalAttempts)
    validateattributes(scene.q, {'numeric'}, {'vector','numel',9,'real','finite'});
    validateattributes(scene.target, {'numeric'}, {'vector','numel',3,'real','finite'});
    validateattributes(scene.center, {'numeric'}, {'vector','numel',3,'real','finite'});
    validateattributes(scene.radius, {'numeric'}, {'scalar','real','finite','positive'});
    scene.q = double(scene.q(:).');
    scene.target = double(scene.target(:));
    scene.center = double(scene.center(:));
    scene.radius = double(scene.radius);
    qStart = scene.q;
    target = scene.target;
    obstacle = collisionSphere(scene.radius);
    obstacle.Pose = trvec2tform(scene.center.');
    path = zeros(0,9);
    result = struct('method',"failed",'goalAttempts',0,'finalDistance',NaN, ...
        'minClearance',NaN,'minJointMargin',NaN);
    startMargin = jointMargin(p.jointLimits, qStart);
    if startMargin < 0
        return;
    end
    transform = kinematics.forwardKinematics(robot,qStart,eeFrame);
    start = transform(1:3,4);
    if isfield(p,'workspaceBox') && ...
            any([start,target] < p.workspaceBox(:,1) | [start,target] > p.workspaceBox(:,2),'all')
        return;
    end
    [startCollision, startClearances] = collision.checkRobotCollision(robot,qStart,obstacle,p.skipPairs);
    if startCollision
        return;
    end

    startClearance = min(startClearances);
    % Preserve a small planning margin where the supplied start permits it.
    minClearance = min(0.001,startClearance);
    minJointMargin = min(0.002,startMargin);
    targetPose = trvec2tform(target.');
    if norm(start-target) <= p.positionTolerance
        path = [qStart; qStart];
        result = recordSuccess(result,"direct",robot,eeFrame,path,target,startClearance,startMargin);
        return;
    end

    goals = zeros(maxGoalAttempts,9);
    goalCount = 0;
    for attempt = 1:maxGoalAttempts
        result.goalAttempts = attempt;
        guess = goalGuess(qStart, p.jointLimits, attempt);
        goal = p.ikSolver(eeFrame, targetPose, [0 0 0 1 1 1], guess);
        goal(8:9) = qStart(8:9);
        if any(~isfinite(goal)) || jointMargin(p.jointLimits,goal) < minJointMargin || ...
                distanceToTarget(robot,eeFrame,goal,target) > min(p.ikPositionTolerance,p.positionTolerance)
            continue;
        end
        [goalCollision, goalClearances] = collision.checkRobotCollision(robot,goal,obstacle,p.skipPairs);
        if goalCollision || min(goalClearances) < minClearance
            continue;
        end
        goalCount = goalCount + 1;
        goals(goalCount,:) = goal;

        candidate = directPath(qStart,goal,p.maxIncrement,p.maxSteps);
        [valid, clearance, margin] = verifyPath(robot,p,obstacle,candidate,startClearance, ...
            minClearance,minJointMargin);
        if valid
            path = candidate;
            result = recordSuccess(result,"direct",robot,eeFrame,path,target,clearance,margin);
            return;
        end
    end

    for index = 1:goalCount
        [feasible, ~, ~, candidate] = environment.scenario.checkScenarioFeasibility( ...
            robot,qStart,goals(index,:),obstacle,p.skipPairs,p.maxIncrement,p.maxSteps,p.rrt);
        if ~feasible || distanceToTarget(robot,eeFrame,candidate(end,:),target) > p.positionTolerance
            continue;
        end
        [valid, clearance, margin] = verifyPath(robot,p,obstacle,candidate,startClearance, ...
            minClearance,minJointMargin);
        if valid
            path = candidate;
            result = recordSuccess(result,"rrt",robot,eeFrame,path,target,clearance,margin);
            return;
        end
    end
end

function guess = goalGuess(qStart, limits, attempt)
    guess = qStart;
    if attempt == 1
        return;
    end
    lower = limits(:,1).';
    upper = limits(:,2).';
    if attempt <= 4
        guess(1:7) = min(upper,max(lower,qStart(1:7) + 0.6*(2*rand(1,7)-1)));
    else
        guess(1:7) = lower + rand(1,7).*(upper-lower);
    end
end

function path = directPath(qStart, goal, maxIncrement, maxSteps)
    delta = goal - qStart;
    steps = max(1,ceil(max(abs(delta(1:7))) / (0.9*maxIncrement)));
    path = zeros(0,9);
    if steps <= maxSteps
        path = qStart + ((0:steps).'/steps).*delta;
        path(1,:) = qStart;
        path(end,:) = goal;
    end
end

function [valid, clearance, margin] = verifyPath(robot, p, obstacle, path, startClearance, minClearance, minMargin)
    valid = false;
    clearance = startClearance;
    margin = NaN;
    if size(path,1) < 2 || any(abs(diff(path(:,1:7),1,1)) > p.maxIncrement+1e-12,'all')
        return;
    end
    margin = jointMargin(p.jointLimits,path);
    if margin < minMargin
        return;
    end
    for index = 2:size(path,1)
        [hit, distances] = collision.checkRobotCollision(robot,path(index,:),obstacle,p.skipPairs);
        if hit || min(distances) < minClearance
            return;
        end
        clearance = min(clearance,min(distances));
    end
    valid = true;
end

function margin = jointMargin(limits, path)
    arm = path(:,1:7);
    margin = min(min(arm-limits(:,1).',limits(:,2).'-arm),[],'all');
end

function distance = distanceToTarget(robot, eeFrame, q, target)
    transform = kinematics.forwardKinematics(robot,q,eeFrame);
    distance = norm(transform(1:3,4)-target);
end

function result = recordSuccess(result, method, robot, eeFrame, path, target, clearance, margin)
    result.method = method;
    result.finalDistance = distanceToTarget(robot,eeFrame,path(end,:),target);
    result.minClearance = clearance;
    result.minJointMargin = margin;
end
