function s = td3Features(s,state,enabled)
%TD3FEATURES Optionally append the sphere direction seen from three links.
%   Adds (sphere center - link origin)/0.20 for link4, link6 and the hand.
%   Forward kinematics of information already in the 21 observations; no IK,
%   no planning and nothing about the future or the scene's solution.
    s = single(s);
    if ~enabled, return; end
    c = state.obstacle.Pose(1:3,4);
    T4 = getTransform(state.robot,state.q,'panda_link4');
    T6 = getTransform(state.robot,state.q,'panda_link6');
    s = [s; single([c-T4(1:3,4); c-T6(1:3,4); c-state.pEE]/0.20)];
end
