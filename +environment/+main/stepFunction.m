function [NextObs, Reward, IsDone, LoggedSignals] = ...
    stepFunction(Action, LoggedSignals)
%STEPFUNCTION Execute one kinematic RL environment step.
%
% Inputs:
%   Action        - 7x1 normalized actions when params.normalizedInterface=true;
%                   otherwise physical joint increments [rad] (legacy).
%   LoggedSignals - Robot state and simulation parameters
%
% Outputs:
%   NextObs       - 21x1 normalized observations for normalizedInterface;
%                   otherwise the unchanged raw 14x1 vector.
%   Reward        - Scalar reward
%   IsDone        - Episode termination flag
%   LoggedSignals - Updated environment state
%
% Invalid actions terminate the episode without changing
% the last valid robot configuration.

    p = LoggedSignals.params;
    w = p.reward;
    % Do not infer ownership from normalizeObservations/linkClearanceObservations:
    % historical SAC adapters set those fields but perform their own encoding,
    % action scaling and joint-limit penalty outside this physical core.
    normalizedInterface = isfield(p,'normalizedInterface') && ...
        isequal(p.normalizedInterface,true);
    action = Action(:).';

    assert(numel(action) == 7, ...
        "Expected seven joint increments.");

    LoggedSignals.stepCount = LoggedSignals.stepCount + 1;

    %% 1. Validate Action

    failureCode = 0;

    if normalizedInterface
        if any(~isfinite(action)) || any(abs(action)>1)
            failureCode = 1;
        else
            action = action .* p.maxIncrement(:).';
        end
    end
    if any(~isfinite(action)) || ...
       any(abs(action) > p.maxIncrement(:).')
        failureCode = 1;
    end

    %% 2. Calculate Candidate Configuration

    qCandidate = LoggedSignals.q;

    if failureCode == 0
        qCandidate(1:7) = qCandidate(1:7) + action;

        qArm = qCandidate(1:7);

        if any(qArm < p.jointLimits(:,1).') || ...
           any(qArm > p.jointLimits(:,2).')
            failureCode = 2;
        end
    end

    %% 3. Check Collisions

    obstacleRewardEnabled = isfield(w,'obstacleWeight') && w.obstacleWeight > 0;
    selfRewardEnabled = isfield(p,'selfClearance');
    linkObservations = isfield(p,'linkClearanceObservations') && p.linkClearanceObservations;
    if linkObservations
        assert(obstacleRewardEnabled && isfield(LoggedSignals,'obstacleClearances'), ...
            'SAC:ClearanceObservation','Link observations require C13 reward distances and an initialized cache.');
    end
    if failureCode == 0
        if selfRewardEnabled
            [isColliding,clearances,selfClearances] = collision.checkRobotCollision( ...
                LoggedSignals.robot, qCandidate, LoggedSignals.obstacle, p.skipPairs);
        elseif obstacleRewardEnabled
            [isColliding,clearances] = collision.checkRobotCollision( ...
                LoggedSignals.robot, qCandidate, ...
                LoggedSignals.obstacle, p.skipPairs);
        else
            isColliding = collision.checkRobotCollision( ...
                LoggedSignals.robot, qCandidate, ...
                LoggedSignals.obstacle, p.skipPairs);
        end
        if isColliding
            failureCode = 3;
        end
    end

    %% 4. Calculate Reward and Termination

    if failureCode ~= 0
        Reward = -w.failure;
        IsDone = true;
    else
        T = kinematics.forwardKinematics( ...
            LoggedSignals.robot, qCandidate, ...
            LoggedSignals.eeFrame);

        newPosition = T(1:3,4);

        dOld = norm(LoggedSignals.target - LoggedSignals.pEE);
        dNew = norm(LoggedSignals.target - newPosition);

        LoggedSignals.q = qCandidate;
        LoggedSignals.pEE = newPosition;
        if linkObservations
            % Reuse the SAME exhaustive distances used by collision/reward.
            % This assignment occurs only after acceptance. Every rejection
            % leaves the cache attached to the retained robot configuration.
            LoggedSignals.obstacleClearances = clearances;
        end

        success = dNew <= p.positionTolerance;
        timeout = LoggedSignals.stepCount >= p.maxSteps;

        Reward = w.progress * (dOld - dNew) - w.step;

        if success
            Reward = Reward + w.success;
        elseif timeout
            Reward = Reward - w.failure;
            failureCode = 4;
        end

        if obstacleRewardEnabled && failureCode == 0
            % Shen et al., Entropy 2022, Eq. (8), doi:10.3390/e24020279.
            % Sum all body-to-obstacle terms; Inf entries contribute zero.
            % Success remains eligible; terminal failure rewards stay intact.
            assert(~any(isnan(clearances)), ...
                'Cannot compute obstacle reward from NaN collision distances.');
            Reward = Reward + w.obstacleWeight * ...
                sum(min(clearances / w.obstacleSafetyDistance - 1, 0));
        end

        if normalizedInterface && failureCode == 0
            % Same term/order as the validated adapter, including on success.
            % Timeouts and rejected transitions receive no proximity shaping.
            q = LoggedSignals.q(1:7).';
            limits = p.jointLimits;
            nearest = min(q-limits(:,1),limits(:,2)-q);
            Reward = Reward - w.jointLimitWeight * ...
                sum(max(0,1-nearest/w.jointLimitMarginRad).^2);
        end

        if selfRewardEnabled && failureCode == 0
            profile = p.selfClearance;
            Reward = Reward - collision.selfClearanceCost(selfClearances(profile.indices),profile);
        end

        IsDone = success || timeout;
    end

    LoggedSignals.failureCode = failureCode;

    %% 5. Generate Next Observation

    obstaclePosition = LoggedSignals.obstacle.Pose(1:3,4);

    NextObs = [
        LoggedSignals.q(1:7).';
        LoggedSignals.target - LoggedSignals.pEE;
        obstaclePosition;
        LoggedSignals.obstacle.Radius
    ];
    if normalizedInterface
        % Keep this transform identical to resetFunction's standard encoding.
        limits = p.jointLimits;
        NextObs(1:7) = 2 * (NextObs(1:7)-limits(:,1)) ./ ...
            (limits(:,2)-limits(:,1)) - 1;
        NextObs(8:10) = NextObs(8:10) / 0.10;
        NextObs(11:13) = NextObs(11:13) / 3.0;
        NextObs(14) = NextObs(14) / 0.10;
        NextObs(15:21,1) = collision.normalizedPandaLinkClearances( ...
            LoggedSignals.obstacleClearances,p.linkClearanceMapping);
        assert(all(isfinite(NextObs)), ...
            'environment:ObservationFinite','Policy observations must be finite.');
    end
end
