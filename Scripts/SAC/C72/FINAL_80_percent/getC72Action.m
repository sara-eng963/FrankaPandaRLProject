function action = getC72Action(policy,obs,state)
%GETC72ACTION Deterministic SAC inference.
% obs: native 21-dimensional environment observation.
% state: current shared environment state.
% action: 7x1 normalized joint commands in [-1,1].

assert(numel(obs)==21, ...
    'Expected native 21-dimensional observation.');

features = td3Features(obs(:),state,policy.features);

assert(numel(features)==30);

x = (single(features(:))-policy.mu)./policy.sg;

action = double(SAC72Learner.action(policy.L,x,true));
action = action(:);

assert(isequal(size(action),[7 1]));
assert(all(isfinite(action)));
assert(all(abs(action)<=1+1e-7));

end
