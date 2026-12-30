function [minimum,collided] = td3DetourClearance(state,poses,substeps)
%TD3DETOURCLEARANCE Check sampled arm motion between accepted Panda poses.
%   Poses contain the initial configuration and all accepted configurations
%   in order. Substeps counts checks per command, including its endpoint.

    [collided,clearances] = collision.checkRobotCollision( ...
        state.robot,poses(1,:),state.obstacle,state.params.skipPairs);
    minimum = min(clearances);
    for index = 2:size(poses,1)
        start = poses(index-1,:);
        delta = poses(index,:)-start;
        for part = 1:substeps
            pose = start+(part/substeps)*delta;
            [hit,clearances] = collision.checkRobotCollision( ...
                state.robot,pose,state.obstacle,state.params.skipPairs);
            collided = collided || hit;
            minimum = min(minimum,min(clearances));
        end
    end
    if collided
        minimum = 0;
    end
end
