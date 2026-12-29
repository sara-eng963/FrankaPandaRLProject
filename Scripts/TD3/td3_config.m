function c = td3_config()
%TD3_CONFIG All TD3 settings in one place (a copy is saved with every run).
    % Course settings
    c.trainSeed = 2026;  c.budget = 300000;  c.hidden = 128;   % 2 x 128 networks
    % TD3
    c.gamma = 0.98;  c.tau = 0.005;  c.batch = 256;
    c.actorLR = 3e-4;  c.criticLR = 3e-4;  c.gradClip = 10;
    c.policyDelay = 2;  c.updatesPerStep = 1;
    c.targetNoise = 0.2;  c.targetNoiseClip = 0.5;
    c.preTanhPenalty = 1e-3;      % keeps the actor out of tanh saturation
    c.warmupSteps = 5000;         % random actions, each held for 10 steps
    c.noiseRange = [0.05 0.35];   % per-episode exploration std
    c.randomActionProb = 0.05;    % chance to start a 5-step random action
    % Hindsight goals: "future" strategy on the agent's OWN transitions.
    c.herFraction = 0.6;
    % Training episodes are truncated (not failed) here; time is unobserved.
    c.trainHorizon = 250;
    c.retryFailedFraction = 0.3;  % replay recently failed TRAINING scenes
    % Curriculum rows: [until step, P(far sphere), P(near sphere), min dist, max dist]
    % The remaining probability is the full shared task (start clearance >= 0.03 m).
    c.stages = [ 25000 1.00 0.00 0.05 0.30
                 45000 0.70 0.30 0.05 0.50
                120000 0.20 0.70 0.05 0.50
                300000 0.10 0.30 0.05 0.50 ];
    c.validateEvery = 20000;  c.validationCases = 60;
    c.minStartClearance = 0.03;
    % Used by trainTD3Paper only (literature-based replay ideas)
    c.resume = false; c.stopAt = inf; c.checkpointEvery = 5000;   % checkpointing (trainTD3Paper)
    c.reverseReplay = true;  c.moveSphere = true;  c.moveSphereSteps = 15;
    c.successFraction = 0.25;      % share of each batch drawn from solved episodes
    c.replayWindow = inf;          % learn only from the newest N stored transitions
    c.valMinClearance = 0.03;      % start clearance required of validation scenes
    c.schedule = [];               % rows: [from step, learning rate, max noise, retry share]
    c.emaRate = 0;                 % >0: validate and save a running average of the actor
    c.rotateMax = 0;               % >0: turn replayed moves about the base by up to this angle [rad]
    c.rotateFraction = 0.7;        % share of each batch that is turned
    c.features = false;             % true: append sphere direction (td3Features.m)
    c.rewardOverrides = struct();   % empty = shared reward, unchanged
end
