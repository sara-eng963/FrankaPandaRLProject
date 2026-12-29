function agent = exportTD3Agent(nets)
%EXPORTTD3AGENT Put the trained weights into a standard rlTD3Agent.
%   The fixed input scaling is folded into the first layer, so the agent
%   reads raw observations: the shared 21, or 30 with td3Features (2x128 nets).
    obsInfo = rlNumericSpec([numel(nets.mu) 1]);
    actInfo = rlNumericSpec([7 1],LowerLimit=-ones(7,1),UpperLimit=ones(7,1));
    agent = createTD3Agent(obsInfo,actInfo);
    agent = setActor(agent,setLearnableParameters(getActor(agent),fold(nets.actor,nets.mu,nets.sg)));
    critics = getCritic(agent); m = [nets.mu;zeros(7,1)]; g = [nets.sg;ones(7,1)];
    critics(1) = setLearnableParameters(critics(1),fold(nets.q1,m,g));
    critics(2) = setLearnableParameters(critics(2),fold(nets.q2,m,g));
    agent = setCritic(agent,critics);
end
function n = fold(n,mu,sg)
    n{2} = n{2}-n{1}*(mu./sg); n{1} = n{1}./sg.';
end
