function scene = sampleSphereScene(scene,template,mode)
%SAMPLESPHERESCENE Put a workspace sphere into a stored TRAINING reach scene.
%   "far"  : sphere well away from the arm and the start-target line
%   "near" : sphere beside or on that line, start clearance >= 0.03 m
%   Geometry and collision queries only: no IK and no planned route.
    p = template.params; box = p.workspaceBox;
    T = kinematics.forwardKinematics(template.robot,scene.q,template.eeFrame);
    a = T(1:3,4); d = scene.target-a;
    for attempt = 1:60
        r = 0.03+0.03*rand;
        if mode=="far"
            c = box(:,1)+r+rand(3,1).*(diff(box,1,2)-2*r); need = 0.08; lineGap = 0.08;
        else
            u = randn(3,1); u = u-d*(d.'*u)/(d.'*d); u = u/norm(u);
            c = a+(0.3+0.5*rand)*d+(0.12*rand)*u; need = 0.03; lineGap = -Inf;
        end
        if any(c-r<box(:,1) | c+r>box(:,2)), continue; end
        f = min(1,max(0,d.'*(c-a)/(d.'*d)));
        if norm(c-a-f*d)-r < lineGap || norm(c-scene.target)-r < 0.05, continue; end
        s = collisionSphere(r); s.Pose = trvec2tform(c.');
        [hit,clr] = collision.checkRobotCollision(template.robot,scene.q,s,p.skipPairs);
        if hit || min(clr)<need, continue; end
        scene.center = c; scene.radius = r; scene.startClearance = min(clr); return;
    end
    scene = [];                       % caller draws another reach scene
end
