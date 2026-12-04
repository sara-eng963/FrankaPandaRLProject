
function [isFeasible, routeSteps, stats, verifiedTrajectory] = checkScenarioFeasibility( ...
    robot, qStart, qGoal, obstacle, skipPairs, ...
    maxIncrement, maxSteps, opts)
%CHECKSCENARIOFEASIBILITY Validate an obstacle-avoidance scenario.
%
% Uses RRT only for scenario validation, never for RL control.
% Keeps the two gripper joints fixed.
%
% A successful result demonstrates a discretely collision-free
% route within the action-increment and episode-step limits.
%
% Outputs:
%   isFeasible - True if a valid route was found and verified
%   routeSteps - Number of required joint-increment steps
%                NaN if validation failed
%   stats      - Optional setup, planning and verification times (seconds),
%                and full-arm collisionChecks during post-planning verification
%   verifiedTrajectory - Optional (routeSteps+1)-by-9 numerical configurations:
%                original start, then every verified executable subdivision,
%                ending at the fixed-gripper goal. Empty on ANY failure.
%                Scenario diagnostics only; never policy inputs/demonstrations.

    isFeasible = false;
    routeSteps = NaN;
    verifiedTrajectory = [];
    captureTrajectory = nargout >= 4;
    recordStats = nargout >= 3;
    if recordStats
        stats = struct('setupSeconds', 0, 'planningSeconds', 0, ...
            'verificationSeconds', 0, 'collisionChecks', 0);
    end

    assert(numel(qStart) == 9 && numel(qGoal) == 9, ...
        "Expected nine-joint Panda configurations.");

    assert(isequal(qStart(8:9), qGoal(8:9)), ...
        "Gripper positions must remain fixed.");
    if captureTrajectory
        validateattributes(qStart,{'double'},{'size',[1 9],'real','finite'});
        validateattributes(qGoal,{'double'},{'size',[1 9],'real','finite'});
        validateattributes(maxIncrement,{'double'},{'scalar','real','finite','positive'});
        validateattributes(maxSteps,{'double'},{'scalar','integer','finite','positive'});
        % Build locally; never expose a prefix of an unsuccessfully verified path.
        trajectory = zeros(maxSteps+1,9);
        trajectory(1,:) = qStart;
        stats.collisionChecks = stats.collisionChecks+1;
        if collision.checkRobotCollision(robot,qStart,obstacle,skipPairs)
            return;
        end
    end

    %% 1. Create planner for the current obstacle

    if recordStats
        setupTimer = tic;
    end
    planner = manipulatorRRT(robot, {obstacle});

    planner.SkippedSelfCollisions = skipPairs;
    planner.MaxIterations = opts.maxIterations;
    planner.MaxConnectionDistance = opts.maxConnectionDistance;
    planner.ValidationDistance = opts.validationDistance;
    if recordStats
        stats.setupSeconds = toc(setupTimer);
    end

    %% 2. Search for a collision-free path

    if recordStats
        planningTimer = tic;
    end
    [path, info] = plan(planner, qStart, qGoal);
    if recordStats
        stats.planningSeconds = toc(planningTimer);
    end

    if ~info.IsPathFound || size(path, 1) < 2
        return;
    end

    %% 3. Enforce fixed gripper positions
    % The Panda model has nine nonfixed joints, but the RL
    % policy controls only the first seven. Project the
    % path onto the fixed-gripper configuration space.
    % Every projected configuration is checked again.

    if recordStats
        verificationTimer = tic;
    end
    path(:, 8:9) = repmat(qStart(8:9), size(path, 1), 1);
    if captureTrajectory && (any(~isfinite(path(:))) || ...
            norm(path(1,:)-qStart,Inf)>1e-10 || norm(path(end,:)-qGoal,Inf)>1e-10)
        stats.verificationSeconds = toc(verificationTimer);
        return;
    end
    if captureTrajectory
        % Anchor subdivisions at the exact requested endpoints after checking
        % planner agreement, including possible floating-point differences.
        path(1,:) = qStart;
        path(end,:) = qGoal;
    end

    %% 4. Validate executable joint increments

    totalSteps = 0;

    for i = 2:size(path, 1)

        qFrom = path(i-1, :);
        qTo = path(i, :);

        dq = qTo(1:7) - qFrom(1:7);

        % Each joint increment must be <= maxIncrement.
        nSteps = max(1, ceil(max(abs(dq)) / maxIncrement));

        totalSteps = totalSteps + nSteps;

        if totalSteps > maxSteps
            if recordStats
                stats.verificationSeconds = toc(verificationTimer);
            end
            return;
        end

        % Recheck the whole arm with the gripper fixed.
        for k = 1:nSteps

            qTest = qFrom;
            qTest(1:7) = qFrom(1:7) + (k/nSteps)*dq;

            if recordStats
                stats.collisionChecks = stats.collisionChecks + 1;
            end
            if collision.checkRobotCollision( ...
                    robot, qTest, obstacle, skipPairs)
                if recordStats
                    stats.verificationSeconds = toc(verificationTimer);
                end
                return;
            end
            if captureTrajectory
                trajectory(totalSteps-nSteps+k+1,:) = qTest;
            end
        end
    end

    %% 5. Accept verified route

    if recordStats
        stats.verificationSeconds = toc(verificationTimer);
    end
    isFeasible = true;
    routeSteps = totalSteps;
    if captureTrajectory
        verifiedTrajectory = trajectory(1:totalSteps+1,:);
    end
end
