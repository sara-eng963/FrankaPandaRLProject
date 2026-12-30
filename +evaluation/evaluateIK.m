function [results, frames] = evaluateIK(sourceEnv, scenarios, dt, plannerSeed)
%EVALUATEIK Run the position-only IK + RRT controller on every frozen case.
%   Wall time includes IK, RRT and rollout. Simulated time counts steps only.
%   Smoothness uses realized joint increments and normalized action changes.
%   Optional output: viewer states for the last case, including its start.
    arguments
        sourceEnv (1,1) rl.env.rlFunctionEnv
        scenarios struct {mustBeNonempty}
        dt (1,1) double {mustBeFinite,mustBePositive}
        plannerSeed (1,1) double {mustBeInteger,mustBeInRange(plannerSeed,0,4294967295)}
    end
    parameters = sourceEnv.Info.params;
    env = evaluation.replayScenarios(sourceEnv,scenarios);
    callerRng = rng;
    restoreRng = onCleanup(@() rng(callerRng));
    rng(plannerSeed,'twister');
    n = numel(scenarios);
    results = table((1:n).',false(n,1),nan(n,1),false(n,1),false(n,1), ...
        zeros(n,1),zeros(n,1),nan(n,1),zeros(n,1),zeros(n,1),zeros(n,1), ...
        strings(n,1),'VariableNames',{'Case','Success','FinalErrorM', ...
        'JointLimitViolation','Collision','Steps','SimulatedSeconds','WallSeconds', ...
        'MeanAbsIncrementRad','MaxAbsIncrementRad','SquaredActionChanges','Outcome'});

    for k = 1:n
        capture = nargout > 1 && k == n;
        timer = tic;
        reset(env);
        start = env.Info;
        [trajectory,outcome] = kinematics.planIKTrajectory(start,parameters);
        actions = zeros(max(0,size(trajectory,1)-1),7);
        increments = actions;
        if capture
            frames = zeros(19,1+size(actions,1));
            frames(:,1) = viewerState(start);
        end
        steps = 0;
        for i = 2:size(trajectory,1)
            oldQ = env.Info.q(1:7);
            action = kinematics.ikWaypointAction(env.Info,trajectory(i,1:7));
            [~,~,done] = step(env,action);
            steps = steps+1;
            actions(steps,:) = action.';
            increments(steps,:) = env.Info.q(1:7)-oldQ;
            if capture
                frames(:,steps+1) = viewerState(env.Info);
            end
            if done
                break
            end
        end
        elapsed = toc(timer);
        if capture
            frames = frames(:,1:steps+1);
        end
        final = env.Info;
        errorM = norm(final.target-final.pEE);
        success = final.failureCode==0 && errorM<=final.params.positionTolerance;
        if success
            outcome = "success";
        elseif outcome=="planned"
            status = ["goal_tolerance_missed","invalid_action","joint_limit","collision","timeout"];
            outcome = status(final.failureCode+1);
        end
        usedIncrements = abs(increments(1:steps,:));
        meanIncrement = 0;
        maxIncrement = 0;
        if steps > 0
            meanIncrement = mean(usedIncrements,'all');
            maxIncrement = max(usedIncrements,[],'all');
        end
        actionChanges = sum(diff(actions(1:steps,:),1,1).^2,'all');
        results(k,2:end) = {success,errorM,final.failureCode==2, ...
            final.failureCode==3,steps,steps*dt,elapsed,meanIncrement, ...
            maxIncrement,actionChanges,outcome};
    end
end

function frame = viewerState(s)
    frame = [s.q(1:7).'; s.pEE(:); s.target(:); s.obstacle.Pose(1:3,4); ...
        s.obstacle.Radius; s.stepCount; s.failureCode];
end
