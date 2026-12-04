function [observation,state] = resetC16Episode(base,protocol)
%RESETC16EPISODE Fresh tasks only; RRT never supplies policy training actions.
% All observation, reward and collision operations remain in existing helpers.
    edges = cumsum(protocol.EpisodeProbabilities);
    edges(end) = 1;
    categoryIndex = find(rand<edges,1,'first');
    category = string(protocol.TrainingCategories{categoryIndex});
    active = categoryIndex<=4;
    fraction = protocol.RemainingFractions(categoryIndex);
    state = base;
    assert(~isfield(base,'expertCoordinator') && ~isfield(base,'pathTrainingEpisodeID'), ...
        'SAC:C16Autonomy','C16 does not accept expert coordination or replay episode states.');
    if categoryIndex<=8
        % The same generator/distribution supplies each active/inactive pair.
        % Only the accepted physical task and selected q enter the RL episode.
        [sample,selection] = environment.curriculum.samplePathGuidedScenario(base,fraction);
        state.q = selection.InitialQ;
        state.target = sample.target;
        state.obstacle = sample.obstacle;
        if ~active
            state.obstacle = collisionSphere(sample.obstacle.Radius);
            state.obstacle.Pose = base.obstacle.Pose;
        end
    else
        box = base.params.workspaceBox;
        state.target = box(:,1)+rand(3,1).*diff(box,1,2);
        if categoryIndex==10
            state.params.startJointRanges = base.startJointRanges;
            state.params.maxResetAttempts = base.maxResetAttempts;
        end
    end
    [raw,state] = environment.main.resetFunction(state);
    observation = SAC_Environment("encode",raw,state);
    assert(isequal(size(observation),[21 1]) && all(isfinite(observation)), ...
        'SAC:C16Observation','Expected the original finite normalized 21-input representation.');
    state.pathTrainingEpisodeID = base.pathTrainingTracker.startEpisode( ...
        active,fraction,norm(state.target-state.pEE),category);
end
