function [obs,state] = resetScene(template,scene)
%RESETSCENE Start one stored scene through the shared resetFunction.
    state = template; state.q = scene.q; state.target = scene.target;
    state.obstacle = collisionSphere(scene.radius);
    state.obstacle.Pose = trvec2tform(scene.center.');
    [obs,state] = environment.main.resetFunction(state);
end
