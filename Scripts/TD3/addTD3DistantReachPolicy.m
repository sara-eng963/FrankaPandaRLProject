function report = addTD3DistantReachPolicy(agent, reachingAgent)
%ADDTD3DISTANTREACHPOLICY Attach a frozen reaching actor for distant-sphere cases.
%   This uses the curriculum's sphere at [3;3;3], represented by three ones
%   in the existing Panda observations. Both outputs are learned policies.
%   Local-sphere inputs keep the detour actor and its trainable parameters.

    arguments
        agent (1,1) rl.agent.rlTD3Agent
        reachingAgent (1,1) rl.agent.rlTD3Agent
    end

    detour = getActor(agent);
    reaching = getActor(reachingAgent);
    obsInfo = getObservationInfo(detour);
    actInfo = getActionInfo(detour);
    reachObsInfo = getObservationInfo(reaching);
    reachActInfo = getActionInfo(reaching);
    assert(isequal(obsInfo.Dimension, [21 1], reachObsInfo.Dimension) && ...
        isequal(actInfo.Dimension, [7 1], reachActInfo.Dimension), ...
        'TD3:DistantReachSpecs', 'Expected compatible normalized Panda actors.');
    detourNet = getModel(detour);
    reachNet = getModel(reaching);
    assert(numel(detourNet.InputNames) == 1 && numel(detourNet.OutputNames) == 1, ...
        'TD3:DistantReachNetwork', 'Supply a detour network with one input and one output.');
    inputName = string(detourNet.InputNames{1});
    outputName = string(detourNet.OutputNames{1});
    network = addLayers(detourNet, functionLayer(@(input) predict(reachNet,input), ...
        Name="frozenReach", Formattable=true));
    network = addLayers(network, functionLayer(@selectAction, Name="selectDistantReach", ...
        Formattable=true, NumInputs=3));
    network = connectLayers(network, inputName, "frozenReach");
    network = connectLayers(network, inputName, "selectDistantReach/in1");
    network = connectLayers(network, outputName, "selectDistantReach/in2");
    network = connectLayers(network, "frozenReach", "selectDistantReach/in3");
    network = initialize(network);

    probes = reshape(single(linspace(-1,1,21*6)),21,6);
    probes(11:13,1:3) = 0.15;
    probes(11:13,4:6) = 1;
    local = dlarray(probes(:,1:3),'CB');
    distant = dlarray(probes(:,4:6),'CB');
    localError = predictionError(network, detourNet, local);
    distantError = predictionError(network, reachNet, distant);
    assert(localError < 1e-6 && distantError < 1e-6 && ...
        height(network.Learnables) == height(detourNet.Learnables), ...
        'TD3:DistantReachInference', 'Policy selection altered one of the two actors.');

    actor = rlContinuousDeterministicActor(network, obsInfo, actInfo, ObservationInputNames=inputName);
    setActor(agent, actor);
    report = struct('LocalPredictionError',localError,'DistantPredictionError',distantError);
end

function action = selectAction(observation, detour, reaching)
    distant = sum(abs(observation(11:13,:) - 1),1) == 0;
    action = (1-distant).*detour + distant.*reaching;
end

function error = predictionError(candidate, original, observations)
    delta = extractdata(predict(candidate, observations) - predict(original, observations));
    error = max(abs(delta), [], 'all');
end
