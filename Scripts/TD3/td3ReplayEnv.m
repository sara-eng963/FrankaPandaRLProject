function env = td3ReplayEnv(scenes,template,features)
%TD3REPLAYENV Toolbox environment that replays stored scenes in order.
%   Shared reset and step functions; only td3Features is appended if enabled.
    obsInfo = rlNumericSpec([21+9*features 1]);
    actInfo = rlNumericSpec([7 1],LowerLimit=-ones(7,1),UpperLimit=ones(7,1));
    next = 1;
    env = rlFunctionEnv(obsInfo,actInfo,@stepCase,@resetCase);
    next = 1;                          % construction may already call reset
    function [s,state] = resetCase()
        [s,state] = resetScene(template,scenes(next)); s = double(td3Features(s,state,features));
        next = mod(next,numel(scenes))+1;
    end
    function [s,r,done,state] = stepCase(a,state)
        [s,r,done,state] = environment.main.stepFunction(a,state);
        s = double(td3Features(s,state,features));
    end
end
