function valid = validTD3RecoveryPose(state,scene,sphere)
%VALIDTD3RECOVERYPOSE Check the distance, joint margin and collision geometry.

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
    valid = distance>p.positionTolerance && distance<=0.040 && ...
        all(positions>=box(:,1) & positions<=box(:,2),'all') && ...
        ~collision.checkRobotCollision(state.robot,scene.q,sphere,p.skipPairs);
end
