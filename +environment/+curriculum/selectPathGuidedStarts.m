function [selection,valid,reason] = selectPathGuidedStarts(state,trajectory,fractions)
%SELECTPATHGUIDEDSTARTS Shared numerical selection/validation for banks and resets.
% No sampling, reseeding, actions or demonstrations. Fractions count remaining
% executable subdivisions from the goal backwards, rounded up to whole steps.
    validateattributes(fractions,{'double'},{'vector','real','finite','>',0,'<=',1});
    fractions = fractions(:);
    p = state.params;
    totalSteps = state.rrtRouteSteps;
    assert(isequal(size(trajectory),[totalSteps+1 9]) && totalSteps>=1 && ...
        totalSteps<=p.maxSteps && all(isfinite(trajectory(:))) && ...
        isequal(trajectory(1,:),state.q) && ...
        norm(trajectory(end,:)-state.sampledGoalQ,Inf)<=1e-10 && ...
        isequal(trajectory(:,8:9),repmat(state.q(8:9),totalSteps+1,1)), ...
        'SAC:PathGuidedTrajectory','Missing or inconsistent verified RRT trajectory.');
    increments = abs(diff(trajectory(:,1:7),1,1));
    assert(all(all(increments <= p.maxIncrement(:).'+1e-12)), ...
        'SAC:PathGuidedTrajectory','RRT subdivisions exceed executable joint increments.');
    remainingSteps = ceil(fractions*totalSteps);
    indices = totalSteps-remainingSteps+1;
    initialQ = trajectory(indices,:);
    count = numel(fractions);
    selection = struct('InitialQ',initialQ,'InitialPositions',zeros(count,3), ...
        'InitialTargetDistances',zeros(count,1),'InitialObstacleClearances',zeros(count,1), ...
        'TotalRouteSteps',totalSteps,'RemainingRouteSteps',remainingSteps, ...
        'RouteIndices',indices,'ActualRemainingFractions',remainingSteps/totalSteps);
    valid = false;
    goalT = kinematics.forwardKinematics(state.robot,state.sampledGoalQ,state.eeFrame);
    assert(norm(goalT(1:3,4)-state.target)<=p.positionTolerance, ...
        'SAC:PathGuidedGoal','Verified RRT goal does not satisfy the reaching tolerance.');
    for level = 1:count
        q = initialQ(level,:);
        reason = "jointLimits";
        if any(~isfinite(q)) || any(q(1:7)<p.jointLimits(:,1).' | q(1:7)>p.jointLimits(:,2).')
            return;
        end
        assert(isequal(q(8:9),state.q(8:9)),'Fixed fingers changed during path selection.');
        T = kinematics.forwardKinematics(state.robot,q,state.eeFrame);
        xyz = T(1:3,4);
        reason = "workspace";
        if any(~isfinite(xyz)) || any(xyz<p.workspaceBox(:,1) | xyz>p.workspaceBox(:,2))
            return;
        end
        reason = "collisions";
        [colliding,separations] = collision.checkRobotCollision(state.robot,q,state.obstacle,p.skipPairs);
        if colliding, return; end
        reason = "reachingTolerance";
        distance = norm(xyz-state.target);
        if distance<=p.positionTolerance, return; end
        selection.InitialPositions(level,:) = xyz.';
        selection.InitialTargetDistances(level) = distance;
        selection.InitialObstacleClearances(level) = min(separations);
    end
    valid = true; reason = "";
end
