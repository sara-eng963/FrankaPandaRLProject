function agent = createTD3Agent(obsInfo, actInfo)
%CREATETD3AGENT Create a fresh TD3 agent from the shared Panda specs.
%   agent = createTD3Agent(setup.obsInfo, setup.actInfo) builds a bounded
%   deterministic actor and two independently initialized Q-value critics.
%   Pass the specs returned by TD3_Experiment. Network initialization uses
%   the caller's active random stream.

    arguments
        obsInfo (1,1) rl.util.rlNumericSpec
        actInfo (1,1) rl.util.rlNumericSpec
    end

    obsSize = obsInfo.Dimension;
    actSize = actInfo.Dimension;
    assert(numel(obsSize) == 2 && obsSize(2) == 1 && ...
        numel(actSize) == 2 && actSize(2) == 1, ...
        'TD3:FeatureSpecs', 'Observation and action specs must describe column vectors.');
    assert(all(actInfo.LowerLimit(:) == -1) && all(actInfo.UpperLimit(:) == 1), ...
        'TD3:ActionBounds', 'The TD3 actor requires normalized action bounds of [-1,1].');

    hiddenUnits = 128;
    actorNetwork = dlnetwork([
        featureInputLayer(obsSize(1), Name="observation")
        fullyConnectedLayer(hiddenUnits)
        reluLayer
        fullyConnectedLayer(hiddenUnits)
        reluLayer
        fullyConnectedLayer(actSize(1))
        tanhLayer
    ]);
    actor = rlContinuousDeterministicActor(actorNetwork, obsInfo, actInfo, ...
        ObservationInputNames="observation");

    criticNetwork = dlnetwork();
    criticNetwork = addLayers(criticNetwork, featureInputLayer(obsSize(1), Name="observation"));
    criticNetwork = addLayers(criticNetwork, featureInputLayer(actSize(1), Name="action"));
    criticNetwork = addLayers(criticNetwork, [
        concatenationLayer(1, 2, Name="stateAction")
        fullyConnectedLayer(hiddenUnits)
        reluLayer
        fullyConnectedLayer(hiddenUnits)
        reluLayer
        fullyConnectedLayer(1)
    ]);
    criticNetwork = connectLayers(criticNetwork, "observation", "stateAction/in1");
    criticNetwork = connectLayers(criticNetwork, "action", "stateAction/in2");

    critic1 = rlQValueFunction(initialize(criticNetwork), obsInfo, actInfo, ...
        ObservationInputNames="observation", ActionInputNames="action");
    critic2 = rlQValueFunction(initialize(criticNetwork), obsInfo, actInfo, ...
        ObservationInputNames="observation", ActionInputNames="action");

    agent = rlTD3Agent(actor, [critic1, critic2], rlTD3AgentOptions());
end
