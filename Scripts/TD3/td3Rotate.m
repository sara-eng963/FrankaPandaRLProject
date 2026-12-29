function [s,s2,used] = td3Rotate(s,s2,delta,lim,margin)
%TD3ROTATE Turn stored transitions about the vertical base axis.
%   Turning joint 1, the target and the sphere together leaves clearances,
%   actions and rewards unchanged, so one simulator step also teaches the same
%   move in other directions. Skipped where joint 1 is or would be close to its
%   limit, because the limit does not turn with the scene.
%   delta: 1xN angle [rad]; lim: joint 1 limit [rad]; columns are samples.
    k = delta/lim; edge = 1-margin/lim;
    q = max(abs([s(1,:);s2(1,:);s(1,:)+k;s2(1,:)+k]),[],1); used = q<=edge;
    delta(~used) = 0; k(~used) = 0; c = cos(delta); n = sin(delta);
    s = turn(s,k,c,n); s2 = turn(s2,k,c,n);
end
function s = turn(s,k,c,n)
    s(1,:) = s(1,:)+k; pairs = [8 11]; if size(s,1)==30, pairs = [pairs 22 25 28]; end
    for i = pairs                         % x,y parts of every direction vector
        x = s(i,:); y = s(i+1,:); s(i,:) = c.*x-n.*y; s(i+1,:) = n.*x+c.*y;
    end
end
