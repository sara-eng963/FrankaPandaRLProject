function [blocked, directTrajectory] = sphereBlocksDirectReach(state, qStart, qGoal, target, obstacle)
%SPHEREBLOCKSDIRECTREACH Test whether a sphere blocks a discretized reach.
%   The same joint interpolation must reach the target tolerance with the
%   sphere distant. A collision before or on that step counts as blocked.
%   The optional trajectory contains the start and the checked poses up to
%   the first successful distant-sphere step, or is empty if none exists.

    p = state.params;
    delta = qGoal - qStart;
    steps = ceil(max(abs(delta(1:7))) / (0.9 * p.maxIncrement));
    blocked = false;
    directTrajectory = [];
    if steps < 1 || steps > p.maxSteps
        return;
    end
    saveTrajectory = nargout >= 2;
    if saveTrajectory
        checked = zeros(steps + 1, numel(qStart), 'like', qStart);
        checked(1,:) = qStart;
    end
    distant = collisionSphere(obstacle.Radius);
    distant.Pose = trvec2tform([3 3 3]);
    hitSphere = false;
    for index = 1:steps
        pose = qStart + (index / steps) * delta;
        if collision.checkRobotCollision(state.robot, pose, distant, p.skipPairs)
            return;
        end
        if saveTrajectory
            checked(index+1,:) = pose;
        end
        if ~hitSphere
            hitSphere = collision.checkRobotCollision(state.robot, pose, obstacle, p.skipPairs);
        end
        transform = kinematics.forwardKinematics(state.robot, pose, state.eeFrame);
        if norm(transform(1:3,4) - target) <= p.positionTolerance
            blocked = hitSphere;
            if saveTrajectory
                directTrajectory = checked(1:index+1,:);
            end
            return;
        end
    end
end
