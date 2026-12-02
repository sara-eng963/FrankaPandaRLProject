function [obs,state,info] = reverseCurriculumStart(feasibleState,distanceRange,requestedDistance)
%REVERSECURRICULUMSTART Configurable starts grown from a feasible IK goal.
% Inspired by Florensa et al. (2017), https://proceedings.mlr.press/v78/florensa17a.html
% Call ONLY after the original C12A active scenario has passed IK/collision/RRT
% validation. Target, sphere and fixed fingers never change during exploration.
% Random increments generate states only: no actions, paths or demonstrations
% are returned to SAC. The original 15 cm target filter is not used here.
% Exhaustion throws explicitly; never replace the physical scenario silently.
% distanceRange defaults to [0.03 0.06] m. Draw one requestedDistance uniformly
% across that range BEFORE exploration; keep it fixed across all restarts.
% The optional third argument supports stratified diagnostic-bank distances.
% A bounded joint-space bisection refines a validated increment crossing that
% distance. Every refinement and the final truncated increment are validated.
% No claim of uniformity over feasible joint configurations is made.
    state = feasibleState;
    p = state.params;
    if nargin < 2, distanceRange = [0.03 0.06]; end
    validateattributes(distanceRange,{'double'},{'size',[1 2],'real','finite'});
    assert(distanceRange(1)>p.positionTolerance && distanceRange(2)>distanceRange(1), ...
        'environment:reverseCurriculumStart:Configuration', ...
        'Distance range must be increasing and above the success tolerance.');
    if nargin < 3
        requestedDistance = distanceRange(1)+rand*diff(distanceRange);
    end
    validateattributes(requestedDistance,{'double'},{'scalar','real','finite', ...
        '>=',distanceRange(1),'<=',distanceRange(2)});
    distanceTolerance = min(1e-5,diff(distanceRange)/1000);
    assert(isfield(p,'fixedStart') && p.fixedStart && ...
        isfield(state,'sampledGoalQ') && isfield(state,'rrtRouteSteps'), ...
        'environment:reverseCurriculumStart:Configuration', ...
        'Generate a complete feasible C12A active scenario first.');
    qGoal = state.sampledGoalQ;
    validateattributes(qGoal,{'double'},{'size',[1 9],'real','finite'});
    assert(isequal(qGoal(8:9),state.q(8:9)), ...
        'Reverse exploration must preserve the fixed fingers.');
    maxWalks = 32;
    % Longer bands may need the full existing episode horizon. The reversed
    % walk still fits that horizon and uses the unchanged action-increment cap.
    maxWalkSteps = min(400,p.maxSteps);
    increment = p.maxIncrement(:).';
    if isscalar(increment), increment = repmat(increment,1,7); end
    validateattributes(increment,{'double'},{'size',[1 7],'finite','positive'});
    % Check the midpoint and endpoint of every increment. This is discrete
    % full-arm validation, consistent with the kinematic environment, not CCD.
    subdivisions = 2;
    info = struct('success',false,'distanceRange',distanceRange, ...
        'requestedTargetDistance',requestedDistance,'distanceTolerance',distanceTolerance, ...
        'samplerVersion',2,'maxRefinementIterations',24, ...
        'maxWalks',maxWalks,'maxWalkSteps',maxWalkSteps, ...
        'maxJointIncrement',increment,'subdivisions',subdivisions, ...
        'walks',0,'proposals',0,'configurationChecks',0, ...
        'jointLimitRejects',0,'workspaceRejects',0,'collisionRejects',0, ...
        'distanceRejects',0,'refinementRejects',0, ...
        'acceptedWalkSteps',NaN,'initialTargetDistance',NaN);
    [valid,~,reason] = validConfiguration(qGoal,state);
    info.configurationChecks = 1;
    assert(valid,'environment:reverseCurriculumStart:InvalidGoal', ...
        'Feasible goal witness failed reverse-start validation (%s).',char(reason));
    TGoal = kinematics.forwardKinematics(state.robot,qGoal,state.eeFrame);
    assert(norm(TGoal(1:3,4)-state.target) <= p.ikPositionTolerance, ...
        'Feasible goal witness does not reach the original target.');
    goalDistance = norm(TGoal(1:3,4)-state.target);
    assert(goalDistance < distanceRange(1), ...
        'Goal witness must lie below the requested start-distance range.');
    for walk = 1:maxWalks
        info.walks = walk;
        q = qGoal;
        previousDistance = goalDistance;
        for step = 1:maxWalkSteps
            info.proposals = info.proposals+1;
            % Symmetric bounded joint-space random walk; fingers stay fixed.
            dq = (2*rand(1,7)-1).*increment;
            valid = true;
            for substep = 1:subdivisions
                candidate = q;
                candidate(1:7) = q(1:7)+(substep/subdivisions)*dq;
                [valid,position,info] = checkedConfiguration(candidate,state,info);
                if ~valid
                    break;
                end
            end
            % Restart at the witness after an invalid transition. Every
            % accepted start has a valid reversed walk within the horizon.
            if ~valid, break; end
            distance = norm(position-state.target);
            if (previousDistance-requestedDistance)*(distance-requestedDistance) > 0
                info.distanceRejects = info.distanceRejects+1;
                q = candidate;
                previousDistance = distance;
                continue;
            end
            % Do not accept first entry into the broad band. Locate the
            % preselected radius along this small joint increment instead.
            [candidate,valid,info] = refineDistance( ...
                q,candidate,previousDistance,requestedDistance,state,info);
            if ~valid
                info.refinementRejects = info.refinementRejects+1;
                break; % Restart; never redraw or lower requestedDistance.
            end
            q = candidate;
            state.q = q;
            % Rebuild FK, raw observations and all episode counters with the
            % ordinary static reset. Remove sampling settings only for this
            % call; otherwise it would replace the original target/obstacle.
            resetParams = p;
            samplingFields = {'startJointRanges','ikSolver', ...
                'obstacleFractionRange','goalJointRanges'};
            for i = 1:numel(samplingFields)
                if isfield(resetParams,samplingFields{i})
                    resetParams = rmfield(resetParams,samplingFields{i});
                end
            end
            if isfield(resetParams,'rrt'), resetParams.rrt.enabled = false; end
            state.params = resetParams;
            [obs,state] = environment.main.resetFunction(state);
            state.params = p;
            info.success = true;
            info.acceptedWalkSteps = step;
            info.initialTargetDistance = norm(state.pEE-state.target);
            assert(isequal(state.target,feasibleState.target) && ...
                isequal(state.obstacle.Pose,feasibleState.obstacle.Pose) && ...
                state.obstacle.Radius == feasibleState.obstacle.Radius && ...
                info.initialTargetDistance >= distanceRange(1) && ...
                info.initialTargetDistance <= distanceRange(2) && ...
                abs(info.initialTargetDistance-requestedDistance) <= distanceTolerance && ...
                state.stepCount == 0 && state.failureCode == 0, ...
                'environment:reverseCurriculumStart:InvalidReset', ...
                'Static reset changed the scenario or invalidated the reverse start.');
            % Keep original RRT count explicitly labelled as the original
            % ready-to-goal witness, not a route from the new initial state.
            state.originalRRTRouteSteps = state.rrtRouteSteps;
            state = rmfield(state,'rrtRouteSteps');
            state.reverseCurriculumDiagnostics = info;
            return;
        end
    end
    error('environment:reverseCurriculumStart:Exhausted', ...
        ['No reverse start at requested distance %.6f m (tolerance %.3g m) ' ...
         'in [%.3f, %.3f] m after %d walks / %d proposals ' ...
         '(joint limits=%d, workspace=%d, collisions=%d, distance=%d, refinement=%d). ' ...
         'Original target and obstacle were retained; no episode returned.'], ...
        requestedDistance,distanceTolerance,distanceRange(1),distanceRange(2), ...
        info.walks,info.proposals,info.jointLimitRejects,info.workspaceRejects, ...
        info.collisionRejects,info.distanceRejects,info.refinementRejects);
end

function [qResult,accepted,info] = refineDistance(qFrom,qTo,fromDistance,requested,state,info)
% Bounded refinement of a crossing. All tested configurations and the final
% midpoint use exactly the same feasibility constraints as the random walk.
    lower = 0; upper = 1;
    accepted = false; qResult = [];
    for iteration = 1:info.maxRefinementIterations
        fraction = (lower+upper)/2;
        qTest = qFrom;
        qTest(1:7) = qFrom(1:7)+fraction*(qTo(1:7)-qFrom(1:7));
        [valid,position,info] = checkedConfiguration(qTest,state,info);
        if ~valid, return; end
        distance = norm(position-state.target);
        if abs(distance-requested) <= info.distanceTolerance && ...
                distance >= info.distanceRange(1) && distance <= info.distanceRange(2)
            qMid = qFrom;
            qMid(1:7) = (qFrom(1:7)+qTest(1:7))/2;
            [valid,~,info] = checkedConfiguration(qMid,state,info);
            if ~valid, return; end
            qResult = qTest; accepted = true;
            return;
        end
        if (distance-requested)*(fromDistance-requested) > 0
            lower = fraction;
        else
            upper = fraction;
        end
    end
end

function [valid,position,info] = checkedConfiguration(q,state,info)
    [valid,position,reason] = validConfiguration(q,state);
    info.configurationChecks = info.configurationChecks+1;
    switch reason
        case "jointLimit"
            info.jointLimitRejects = info.jointLimitRejects+1;
        case "workspace"
            info.workspaceRejects = info.workspaceRejects+1;
        case "collision"
            info.collisionRejects = info.collisionRejects+1;
    end
end

function [valid,position,reason] = validConfiguration(q,state)
    valid = false; position = []; reason = "jointLimit";
    p = state.params;
    if any(~isfinite(q)) || any(q(1:7)<p.jointLimits(:,1).' | ...
            q(1:7)>p.jointLimits(:,2).')
        return;
    end
    T = kinematics.forwardKinematics(state.robot,q,state.eeFrame);
    position = T(1:3,4);
    reason = "workspace";
    if any(position<p.workspaceBox(:,1) | position>p.workspaceBox(:,2))
        return;
    end
    reason = "collision";
    if collision.checkRobotCollision(state.robot,q,state.obstacle,p.skipPairs)
        return;
    end
    valid = true; reason = "";
end
