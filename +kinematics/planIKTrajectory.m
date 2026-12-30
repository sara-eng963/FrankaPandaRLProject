function [trajectory, outcome] = planIKTrajectory(state, parameters)
%PLANIKTRAJECTORY Solve position-only IK and verify a fixed-gripper RRT route.
%   Inputs are the measured start, task target and sphere. The controller
%   computes its own IK goal and does not read scenario feasibility witnesses.
    robot = state.robot;
    qStart = state.q;
    limits = parameters.jointLimits;
    p = state.params;
    targetPose = trvec2tform(state.target(:).');
    solver = inverseKinematics('RigidBodyTree',robot, ...
        'SolverAlgorithm',parameters.ikSolver.SolverAlgorithm);
    solver.SolverParameters = parameters.ikSolver.SolverParameters;
    trajectory = [];
    outcome = "no_ik_goal";
    guess = qStart;

    for attempt = 1:parameters.ikMaxInitialGuesses
        if attempt > 1
            guess(1:7) = limits(:,1).' + rand(1,7).*diff(limits,1,2).';
        end
        goal = solver(state.eeFrame,targetPose,[0 0 0 1 1 1],guess);
        goal(8:9) = qStart(8:9);
        arm = goal(1:7).';
        if any(~isfinite(arm) | arm < limits(:,1) | arm > limits(:,2))
            continue
        end
        pose = kinematics.forwardKinematics(robot,goal,state.eeFrame);
        if norm(pose(1:3,4)-state.target(:)) > parameters.ikPositionTolerance || ...
                collision.checkRobotCollision(robot,goal,state.obstacle,p.skipPairs)
            continue
        end
        outcome = "no_rrt_route";
        [found,~,~,trajectory] = environment.scenario.checkScenarioFeasibility( ...
            robot,qStart,goal,state.obstacle,p.skipPairs, ...
            p.maxIncrement,p.maxSteps,parameters.rrt);
        if found
            outcome = "planned";
            return
        end
    end
end
