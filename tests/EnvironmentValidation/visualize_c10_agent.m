%% C10 - Trained Agent Visualization
clear;
clc;
close all;

%% 1. Project setup
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));

addpath(root, fullfile(root,"Scripts"), fullfile(root,"Scripts","SAC"), ...
    fullfile(root,"Scripts","Visualization"));

%% 2. Load trained agent and configuration
checkpointDir = fullfile(root,"Training_Results/SAC/C10");

C = load(fullfile(checkpointDir,"SAC_C10_Config.mat"),"cfg");
A = load(fullfile(checkpointDir,"SAC_C10_Agent.mat"),"agent");
T = load(fullfile(checkpointDir,"Run_001/IndependentTest.mat"));

cfg = C.cfg;
cfg.mode = "evaluate";

[~,base] = SAC_Environment("build",cfg);
policy = getGreedyPolicy(A.agent);

%% 3. Visualization interface
pack = @(s) [s.q(1:7).'; s.pEE(:); s.target(:); ...
    s.obstacle.Pose(1:3,4); s.obstacle.Radius; ...
    s.stepCount; s.failureCode];

%% 4. Demonstrate trained policy
for caseID = [1 2 3]

    state = base;
    state.target = T.targets(caseID,:).';

    [rawObs,state] = environment.main.resetFunction(state);
    obs = SAC_Environment("encode",rawObs,state);

    episodeReturn = 0;

    for k = 1:state.params.maxSteps

        before = pack(state);
        action = getAction(policy,{obs});

        [obs,reward,done,state] = ...
            SAC_Environment("step",action{1},state);

        episodeReturn = episodeReturn + reward;

        pandaEpisodeViewer(before,pack(state),done);

        drawnow;
        pause(0.05);

        if done
            break
        end
    end

    distance = norm(state.target-state.pEE);

    reached = state.failureCode==0 && ...
        distance<=state.params.positionTolerance;

    fprintf(['Case %d: Success=%d | Steps=%d | ' ...
        'Error=%.5f m | Return=%.3f\n'], ...
        caseID,reached,k,distance,episodeReturn);

    pause(1);
end