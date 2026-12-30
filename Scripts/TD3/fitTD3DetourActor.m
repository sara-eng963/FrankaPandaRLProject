function report = fitTD3DetourActor(agent,detours,reaching,normalizationDistance,options)
%FITTD3DETOURACTOR Learn the actor's verified detours alongside ordinary reaches.
%   Ordinary banks share the reaching weight equally. Episodes share their
%   bank's weight equally, with detour commands near the sphere emphasized.

    arguments
        agent (1,1) rl.agent.rlTD3Agent
        detours (1,1) struct
        reaching (1,:) struct
        normalizationDistance (1,1) double {mustBeFinite,mustBePositive}
        options.Epochs (1,1) double {mustBeFinite,mustBeInteger,mustBePositive} = 4
        options.MiniBatchSize (1,1) double {mustBeFinite,mustBeInteger,mustBePositive} = 128
        options.LearnRate (1,1) double {mustBeFinite,mustBePositive} = 3e-5
        options.DetourFraction (1,1) double {mustBeGreaterThan(options.DetourFraction,0),mustBeLessThan(options.DetourFraction,1)} = 0.55
        options.FocusDistanceM (1,1) double {mustBeFinite,mustBePositive} = 0.055
        options.Seed (1,1) double {mustBeInteger,mustBeInRange(options.Seed,0,4294967295)} = 12151
    end

    assert(~isempty(reaching) && options.FocusDistanceM<=normalizationDistance, ...
        'TD3:DetourActorData','Supply ordinary reaching examples and an observable focus distance.');
    originalRng = rng;
    restoreRng = onCleanup(@() rng(originalRng));
    rng(options.Seed,'twister');
    groups = [detours reaching];
    weights = cell(size(groups));
    for index = 1:numel(groups)
        group = groups(index);
        count = size(group.observations,2);
        assert(count>0 && size(group.observations,1)==21 && ...
            isequal(size(group.actions),[7 count]) && isequal(size(group.episode),[1 count]) && ...
            all(isfinite(group.observations),'all') && all(isfinite(group.actions) & abs(group.actions)<=1,'all'), ...
            'TD3:DetourActorData','Each group must supply valid actor inputs, actions and episode IDs.');
        within = ones(1,count,'single');
        mass = (1-options.DetourFraction)/numel(reaching);
        if index==1
            distance = normalizationDistance*min(group.observations(15:21,:),[],1);
            within = 0.15+0.85*max(0,1-distance/options.FocusDistanceM);
            mass = options.DetourFraction;
        end
        weights{index} = balanceEpisodes(within,group.episode,mass);
    end
    observations = single([groups.observations]);
    actions = single([groups.actions]);
    exampleWeights = single([weights{:}]);
    starting = groupLosses(getActor(agent),groups,weights);
    report = fitTD3ActorActions(agent,observations,actions,exampleWeights, ...
        options.Epochs,options.MiniBatchSize,options.LearnRate);
    report.GroupLossBefore = starting;
    report.GroupLossAfter = groupLosses(getActor(agent),groups,weights);
    report.Episodes = arrayfun(@(group) numel(unique(group.episode)),groups);
    report.Samples = arrayfun(@(group) size(group.observations,2),groups);
    report.DetourFraction = options.DetourFraction;
    report.FocusDistanceM = options.FocusDistanceM;
    fprintf('DETOUR ACTOR FIT. %d epochs, rate %.4g. Detour MSE %.5f -> %.5f; reaching MSE %.5f -> %.5f.\n', ...
        options.Epochs,options.LearnRate,report.GroupLossBefore(1),report.GroupLossAfter(1), ...
        mean(report.GroupLossBefore(2:end)),mean(report.GroupLossAfter(2:end)));
end

function weights = balanceEpisodes(within,episode,mass)
    [~,~,ids] = unique(episode);
    sums = accumarray(ids(:),within(:));
    weights = within./reshape(sums(ids),1,[])*(mass/numel(sums));
end

function loss = groupLosses(actor,groups,weights)
    network = getModel(actor);
    loss = zeros(size(groups));
    for index = 1:numel(groups)
        predictions = predict(network,dlarray(single(groups(index).observations),'CB'));
        squared = (extractdata(predictions)-single(groups(index).actions)).^2;
        loss(index) = sum(mean(squared,1).*weights{index})/sum(weights{index});
    end
end
