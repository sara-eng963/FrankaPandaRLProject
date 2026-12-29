function valid = validTD3RecoveryPose(state,scene,sphere,mode)
%VALIDTD3RECOVERYPOSE Check the distance, joint margin and collision geometry.

    arguments
        state (1,1) struct
        scene (1,1) struct
        sphere (1,1) collisionSphere
        mode (1,1) string {mustBeMember(mode,["goal" "obstacle" "blocked"])} = "goal"
    end

    p = state.params;
    limits = p.jointLimits;
    joints = scene.q(1:7).';
    if any(joints<limits(:,1)+0.14 | joints>limits(:,2)-0.14)
        valid = false;
        return;
    end

    transform = kinematics.forwardKinematics(state.robot,scene.q,state.eeFrame);
    position = transform(1:3,4);
    distance = norm(scene.target(:)-position);
    box = p.workspaceBox;
    positions = [position scene.target(:)];
    valid = distance>p.positionTolerance && all(positions>=box(:,1) & positions<=box(:,2),'all');
    if ~valid
        return;
    end
    if mode=="obstacle"
        [hit,clearances] = collision.checkRobotCollision(state.robot,scene.q,sphere,p.skipPairs);
        clearance = min(clearances);
        valid = ~hit && clearance>=0.008 && clearance<=0.020;
    else
        valid = (mode=="blocked" || distance<=0.040) && ...
            ~collision.checkRobotCollision(state.robot,scene.q,sphere,p.skipPairs);
    end
end
