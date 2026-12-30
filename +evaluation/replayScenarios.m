function env = replayScenarios(sourceEnv, scenarios)
%REPLAYSCENARIOS Run the shared environment on a fixed, ordered case bank.
%   Each call constructs a new replay environment starting at case one.
    arguments
        sourceEnv (1,1) rl.env.rlFunctionEnv
        scenarios struct {mustBeNonempty}
    end
    template = sourceEnv.Info;
    resetFields = {'startJointRanges','ikSolver','obstacleFractionRange','rrt'};
    template.params = rmfield(template.params, ...
        intersect(fieldnames(template.params),resetFields));
    witnessFields = {'sampledGoalQ','rrtRouteSteps','resetRetryDiagnostics'};
    template = rmfield(template,intersect(fieldnames(template),witnessFields));
    nextCase = 1;
    env = rlFunctionEnv(getObservationInfo(sourceEnv),getActionInfo(sourceEnv), ...
        sourceEnv.StepFcn,@resetCase);
    nextCase = 1; % The constructor validates by resetting and stepping.

    function [observation,state] = resetCase()
        scenario = scenarios(nextCase);
        state = template;
        state.q = scenario.q;
        state.target = scenario.target;
        state.obstacle = collisionSphere(scenario.radius);
        state.obstacle.Pose = trvec2tform(scenario.center(:).');
        [observation,state] = environment.main.resetFunction(state);
        nextCase = mod(nextCase,numel(scenarios))+1;
    end
end
