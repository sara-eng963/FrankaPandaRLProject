function report = fitTD3ActorActions(agent,observations,actions,weights,epochs,batchSize,learnRate)
%FITTD3ACTORACTIONS Fit the TD3 actor to observation and action columns.

    actor = getActor(agent);
    network = getModel(actor);
    initialLoss = lossOnExamples(network,observations,actions,weights);
    firstMoment = [];
    secondMoment = [];
    iteration = 0;
    count = size(observations,2);
    epochLoss = zeros(epochs,1);
    totalWeight = count;
    if ~isempty(weights)
        totalWeight = sum(weights);
    end
    for epoch = 1:epochs
        order = randperm(count);
        totalLoss = 0;
        for first = 1:batchSize:count
            batch = order(first:min(first+batchSize-1,count));
            inputs = dlarray(observations(:,batch),'CB');
            targets = dlarray(actions(:,batch),'CB');
            batchWeights = [];
            batchWeight = numel(batch);
            if ~isempty(weights)
                batchWeights = weights(batch);
                batchWeight = sum(batchWeights);
            end
            [loss,gradients] = dlfeval(@actorGradients,network,inputs,targets,batchWeights);
            iteration = iteration+1;
            [network,firstMoment,secondMoment] = adamupdate(network,gradients, ...
                firstMoment,secondMoment,iteration,learnRate);
            totalLoss = totalLoss+batchWeight*double(extractdata(loss));
        end
        epochLoss(epoch) = totalLoss/totalWeight;
    end
    finalLoss = lossOnExamples(network,observations,actions,weights);
    assert(isfinite(finalLoss),'TD3:BootstrapLoss','Actor regression produced a nonfinite loss.');
    actor = setModel(actor,network);
    setActor(agent,actor);
    report = struct('InitialLoss',initialLoss,'FinalLoss',finalLoss,'EpochLoss',epochLoss);
end

function mse = lossOnExamples(network,observations,actions,weights)
    predictions = predict(network,dlarray(observations,'CB'));
    mse = double(actionLoss(extractdata(predictions)-actions,weights));
end

function [loss,gradients] = actorGradients(network,inputs,targets,weights)
    predictions = forward(network,inputs);
    loss = actionLoss(predictions-targets,weights);
    gradients = dlgradient(loss,network.Learnables);
end

function loss = actionLoss(difference,weights)
    squared = difference.^2;
    if isempty(weights)
        loss = mean(squared,'all');
    else
        loss = sum(mean(squared,1).*weights,'all')/sum(weights);
    end
end
