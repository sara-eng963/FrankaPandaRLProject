function policy = loadC72Policy()
%LOADC72POLICY Load the frozen C72 policy for inference only.

here = fileparts(mfilename('fullpath'));
c72 = fileparts(here);
root = fileparts(fileparts(fileparts(c72)));

addpath(root);
addpath(c72);
addpath(fullfile(root,'Scripts','TD3'));

P = load(fullfile(here,'frozen_policy.mat'), ...
    'nets','score');

assert(P.nets.steps == 240046);
assert(abs(P.score(1)-0.80)<1e-8);
assert(numel(P.nets.mu)==30);

policy = P.nets;

fprintf('C72 frozen policy loaded.\n');
fprintf('Checkpoint: %d interactions\n',policy.steps);
fprintf('Validation success: %.2f%%\n',100*P.score(1));

end
