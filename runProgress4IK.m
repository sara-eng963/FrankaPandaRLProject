function results = runProgress4IK(caseNumber)
%RUNPROGRESS4IK Evaluate all saved cases or animate one case in MATLAB.
%   results = runProgress4IK()   returns the full 30-row evaluation table.
%   trial = runProgress4IK(1)    animates the first case.
%   trial = runProgress4IK(16)   reproduces the report example.
    root = fileparts(mfilename('fullpath'));
    bank = load(fullfile(root,'data','progress4-cases.mat'));
    n = numel(bank.scenarios);
    if nargin
        validateattributes(caseNumber,{'numeric'}, ...
            {'scalar','real','integer','>=',1,'<=',n},mfilename,'caseNumber');
    end
    savedRng = rng;
    restoreRng = onCleanup(@() rng(savedRng));
    savedPath = path;
    restorePath = onCleanup(@() path(savedPath));
    rng(2026,'twister');
    [env,cfg] = buildEnvironment(root);
    assert(bank.evaluationSeed == cfg.evalSeed && n == cfg.numEvalCases, ...
        'The saved cases do not match the evaluation settings.');

    if nargin == 0
        fprintf('Evaluating IK + RRT on %d saved cases...\n',n);
        results = evaluation.evaluateIK(env,bank.scenarios,cfg.dt,bank.plannerSeed);
        fprintf('%d/%d reached | %d collisions | %d joint-limit violations | peak %.8f rad\n', ...
            nnz(results.Success),n,nnz(results.Collision), ...
            nnz(results.JointLimitViolation),max(results.MaxAbsIncrementRad));
        return
    end

    % The planner consumes a single random stream across the ordered bank.
    % Replay the prefix so a demo uses the same route as the full benchmark.
    fprintf('Replaying cases 1 to %d before displaying case %d...\n',caseNumber,caseNumber);
    [prefix,frames] = evaluation.evaluateIK(env,bank.scenarios(1:caseNumber), ...
        cfg.dt,bank.plannerSeed);
    results = prefix(end,:);
    fprintf('Case %d: %s | %d steps | final error %.2f cm\n', ...
        caseNumber,results.Outcome,results.Steps,100*results.FinalErrorM);
    if results.Steps == 0
        return
    end
    addpath(fullfile(root,'Scripts','Visualization'));
    for i = 2:size(frames,2)
        finished = i == size(frames,2) && (results.Success || frames(19,i) ~= 0);
        pandaEpisodeViewer(frames(:,i-1),frames(:,i),finished);
        pause(cfg.dt);
    end
    drawnow
end

function [env,cfg] = buildEnvironment(root)
    % This mode configures the planner and simulator. No agent is trained.
    environmentMode = "training";
    run(fullfile(root,'Scripts','create_rl_environment.m'));
end
