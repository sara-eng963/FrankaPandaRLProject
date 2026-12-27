function [isColliding, obstacleClearances, selfClearances] = checkRobotCollision(robot, q, obstacle, skipPairs)
%CHECKROBOTCOLLISION Check robot self-collision and obstacle collision.
%
% Inputs:
%   robot     - Franka Panda rigidBodyTree model
%   q         - 1x9 full joint configuration
%               Joint angles [rad], finger positions [m]
%   obstacle  - collisionSphere in the robot base frame
%   skipPairs - Nx2 cell array of excluded self-collision pairs
%
% Output:
%   isColliding - Logical true if any collision is detected
%   obstacleClearances - Optional body-to-world-sphere distances [m], in
%       BodyNames order followed by the base. Inf means absent geometry;
%       NaN indicates collision and is never converted to a safe clearance.
%   selfClearances - Optional square matrix of body-to-body distances [m]
%       in the same order. Skipped pairs have infinite clearance.
%
% Notes:
%   - Checks all robot bodies with collision geometry.
%   - Uses the predefined self-collision exclusion policy.
%   - Does not check joint limits.
%   - Does not perform visualization.

    if nargout < 2
        % Preserve the original early-exit collision query exactly.
        collisionFlags = checkCollision(robot, q, {obstacle}, ...
            "SkippedSelfCollisions", skipPairs, ...
            "Exhaustive", "off");
        isColliding = any(collisionFlags);
        return;
    end

    [collisionFlags, separationDist] = checkCollision(robot, q, {obstacle}, ...
        "SkippedSelfCollisions", skipPairs, ...
        "Exhaustive", "on");
    % Self distances occupy columns 1:m+1; the single world sphere is m+2.
    worldColumn = robot.NumBodies + 2;
    assert(isequal(size(separationDist),[robot.NumBodies+1 worldColumn]), ...
        'Unexpected robot/world separation-distance layout.');
    obstacleClearances = separationDist(:,worldColumn);
    if nargout >= 3
        selfClearances = separationDist(:,1:worldColumn-1);
    end
    assert(all(isnan(obstacleClearances) | obstacleClearances >= 0), ...
        'Invalid negative obstacle separation distance.');
    % Positive Inf contributes zero to the linear penalty. Keep NaNs and
    % classify them as collision even if collisionFlags is inconsistent.
    isColliding = any(collisionFlags) || any(isnan(obstacleClearances));
end
