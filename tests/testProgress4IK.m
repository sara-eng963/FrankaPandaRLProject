%% Fast checks for the IK action interface and the shared evaluation bank.
checkProgress4IK();

function checkProgress4IK()
    root = fileparts(fileparts(mfilename('fullpath')));
    savedPath = path;
    restorePath = onCleanup(@() path(savedPath));
    addpath(root);
    s.q = [0.25 -0.5 0 -1 0 1 0 0.04 0.04];
    s.params.normalizedInterface = true;
    s.params.maxIncrement = 0.01;
    delta = [0.03 -0.04 0.005 -0.0025 0 0.01 -0.01];
    action = kinematics.ikWaypointAction(s,s.q(1:7)+delta);
    expected = [1; -1; 0.5; -0.25; 0; 1; -1];
    assert(isequal(size(action),[7 1]) && max(abs(action-expected)) < 1e-12);
    assert(all(abs(action*s.params.maxIncrement) <= 0.01));
    bank = load(fullfile(root,'data','progress4-cases.mat'));
    assert(bank.evaluationSeed == 2027 && bank.plannerSeed == 314159);
    assert(numel(bank.scenarios) == 30);
    assert(isequal(sort(fieldnames(bank.scenarios)),{'center';'q';'radius';'target'}));
    for s = bank.scenarios(:).'
        assert(isequal(size(s.q),[1 9]) && all(s.q(8:9)==0.04));
        assert(numel(s.target)==3 && numel(s.center)==3 && s.radius>0);
        assert(all(isfinite([s.q(:); s.target(:); s.center(:); s.radius])));
    end
    disp('PASS: IK clipping and all 30 saved inputs.');
end
