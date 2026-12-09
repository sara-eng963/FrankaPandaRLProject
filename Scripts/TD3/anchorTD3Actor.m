function report = anchorTD3Actor(agent, options)
%ANCHORTD3ACTOR Attach a bounded trainable residual to a fitted TD3 actor.
%   The agent is updated in place. The original feedforward actor is copied
%   into a frozen function layer. The trainable tanh residual is scaled by
%   ResidualScale and the action's remaining room to its nearer bound. The
%   zero residual initially reproduces the base action. Save the plain
%   actor checkpoint separately if a later stage needs a new anchor.

    arguments
        agent (1,1) rl.agent.rlTD3Agent
        options.ResidualScale (1,1) double {mustBeFinite, mustBePositive, mustBeLessThanOrEqual(options.ResidualScale, 1)} = 0.10
        options.Seed (1,1) double {mustBeInteger, mustBeInRange(options.Seed, 0, 4294967295)} = 2036
    end

    actor = getActor(agent);
    observationInfo = getObservationInfo(actor);
    actionInfo = getActionInfo(actor);
    assert(isscalar(observationInfo) && isscalar(actionInfo) && ...
        all(actionInfo.LowerLimit(:) == -1) && all(actionInfo.UpperLimit(:) == 1), ...
        'TD3:AnchorSpecs', 'Expected a single normalized observation and action specification.');
    observationSize = observationInfo.Dimension(1);
    actionSize = actionInfo.Dimension(1);

    baseNetwork = getModel(actor);
    [weights, biases] = baseParameters(baseNetwork);
    callerRng = rng;
    restoreRng = onCleanup(@() rng(callerRng));
    rng(options.Seed, 'twister');

    scale = options.ResidualScale;
    network = dlnetwork();
    network = addLayers(network, featureInputLayer(observationSize, Name="observation"));
    network = addLayers(network, functionLayer(@(input) frozenActor(input, weights, biases), ...
        Name="frozenBase", Formattable=true));
    network = addLayers(network, [
        fullyConnectedLayer(64, Name="residualHidden")
        reluLayer(Name="residualReLU")
        fullyConnectedLayer(actionSize, Name="residualOutput", ...
            WeightsInitializer="zeros", BiasInitializer="zeros")
        tanhLayer(Name="residualTanh")
    ]);
    network = addLayers(network, functionLayer(@(base, residual) mixActions(base, residual, scale), ...
        Name="anchoredAction", Formattable=true, NumInputs=2));
    network = connectLayers(network, "observation", "frozenBase");
    network = connectLayers(network, "observation", "residualHidden");
    network = connectLayers(network, "frozenBase", "anchoredAction/in1");
    network = connectLayers(network, "residualTanh", "anchoredAction/in2");
    network = initialize(network);

    learnableLayers = unique(string(network.Learnables.Layer));
    assert(isequal(sort(learnableLayers(:)), ["residualHidden"; "residualOutput"]), ...
        'TD3:AnchorParameters', 'The residual branch must contain all learnable parameters.');
    probes = dlarray(reshape(single(linspace(-2, 2, 5*observationSize)), observationSize, 5), 'CB');
    baseActions = extractdata(predict(baseNetwork, probes));
    initialActions = extractdata(predict(network, probes));
    initialError = double(max(abs(initialActions - baseActions), [], 'all'));
    assert(all(isfinite(initialActions), 'all') && all(abs(initialActions) <= 1, 'all') && initialError < 1e-5, ...
        'TD3:AnchorInference', 'The zero residual does not reproduce the base action.');

    anchoredActor = rlContinuousDeterministicActor(network, observationInfo, actionInfo, ...
        ObservationInputNames="observation");
    setActor(agent, anchoredActor);
    report = struct('ResidualScale', scale, 'InitialPredictionError', initialError, ...
        'MaximumActionChangeFromBase', scale, 'LearnableLayers', learnableLayers);
end

function [weights, biases] = baseParameters(network)
    layers = network.Layers;
    expected = ["FeatureInputLayer", "FullyConnectedLayer", "ReLULayer", ...
        "FullyConnectedLayer", "ReLULayer", "FullyConnectedLayer", "TanhLayer"];
    assert(numel(layers) == numel(expected), 'TD3:AnchorArchitecture', ...
        'Supply a plain actor built by createTD3Agent.');
    for index = 1:numel(layers)
        assert(isa(layers(index), "nnet.cnn.layer." + expected(index)), ...
            'TD3:AnchorArchitecture', 'Supply a plain actor built by createTD3Agent.');
    end
    assert(strcmp(layers(1).Normalization, 'none'), 'TD3:AnchorNormalization', ...
        'The base actor input must use the shared normalized observations directly.');
    indices = [2 4 6];
    weights = cell(1,3);
    biases = cell(1,3);
    for index = 1:3
        layer = layers(indices(index));
        weights{index} = layer.Weights;
        biases{index} = layer.Bias;
    end
end

function actions = frozenActor(observations, weights, biases)
    hidden = relu(fullyconnect(observations, weights{1}, biases{1}));
    hidden = relu(fullyconnect(hidden, weights{2}, biases{2}));
    actions = tanh(fullyconnect(hidden, weights{3}, biases{3}));
end

function actions = mixActions(base, residual, scale)
    actions = min(1,max(-1,base+scale*(1-abs(base)).*residual));
end
