function [relabeled, trace] = relabelTD3ReachingEpisodes(experiences, state, options)
%RELABELTD3REACHINGEPISODES Use later achieved poses as alternative goals.
%   Input is chronological simulator replay for complete episodes. The
%   original transitions stay intact. Each accepted nonterminal transition
%   can supply one extra experience with the same action and physical state.

    arguments
        experiences (:,1) struct
        state (1,1) struct
        options.Seed (1,1) double {mustBeInteger,mustBeInRange(options.Seed,0,4294967295)} = 5801
    end

    count = numel(experiences);
    sourceIndex = zeros(count,1);
    goalIndex = zeros(count,1);
    relabeled = experiences;
    used = 0;
    terminals = find([experiences.IsDone]~=0);
    assert(count==0 || (~isempty(terminals) && terminals(end)==count), ...
        'TD3:HindsightEpisodes','Supply complete simulator episodes in chronological order.');
    stream = RandStream('mt19937ar','Seed',options.Seed);
    params = state.params;
    errorIndices = 8:10;
    distanceScale = 0.10;
    limit = params.positionTolerance/distanceScale;
    maxGoalDistance = 0.065/distanceScale;
    minimumMargin = 0.14;
    lookahead = 48;
    lower = params.jointLimits(:,1);
    jointSpan = params.jointLimits(:,2)-lower;
    start = 1;
    for last = terminals
        episode = start:last-1;
        start = last+1;
        if numel(episode)<2
            continue;
        end
        observations = [experiences(episode).Observation];
        nextObservations = [experiences(episode).NextObservation];
        current = double([observations{:}]);
        following = double([nextObservations{:}]);
        assert(size(current,1)==21 && ...
            all(abs(following(:,1:end-1)-current(:,2:end))<1e-6,'all'), ...
            'TD3:HindsightReplayOrder','Replay must contain consecutive standard Panda transitions.');
        goalOffsets = following(errorIndices,:);
        currentOffsets = current(errorIndices,:);
        joints = lower + 0.5*(following(1:7,:)+1).*jointSpan;
        margins = min(joints-lower,lower+jointSpan-joints);
        validDonors = all(margins>=minimumMargin,1);
        for donor = find(validDonors)
            pose = kinematics.forwardKinematics(state.robot,[joints(:,donor).' state.q(8:9)],state.eeFrame);
            point = pose(1:3,4);
            if any(point<params.workspaceBox(:,1) | point>params.workspaceBox(:,2))
                validDonors(donor) = false;
            end
        end
        donors = find(validDonors);
        for step = 1:numel(episode)-1
            candidates = donors(donors>step & donors<=step+lookahead);
            before = vecnorm(currentOffsets(:,step)-goalOffsets(:,candidates));
            valid = before>=limit+0.015 & before<=maxGoalDistance;
            candidates = candidates(valid);
            if isempty(candidates)
                continue;
            end
            after = vecnorm(goalOffsets(:,step)-goalOffsets(:,candidates));
            reaching = candidates(after<=limit);
            if ~isempty(reaching) && rand(stream)<0.5
                candidates = reaching;
            end
            donor = candidates(randi(stream,numel(candidates)));
            original = experiences(episode(step));
            newBefore = currentOffsets(:,step)-goalOffsets(:,donor);
            newAfter = goalOffsets(:,step)-goalOffsets(:,donor);
            oldProgress = norm(currentOffsets(:,step))-norm(goalOffsets(:,step));
            newProgress = norm(newBefore)-norm(newAfter);
            success = norm(newAfter)<=limit;

            used = used+1;
            relabeled(used) = original;
            relabeled(used).Observation{1}(errorIndices) = newBefore;
            relabeled(used).NextObservation{1}(errorIndices) = newAfter;
            relabeled(used).Reward = original.Reward + ...
                params.reward.progress*distanceScale*(newProgress-oldProgress) + params.reward.success*success;
            relabeled(used).IsDone = double(success);
            sourceIndex(used) = episode(step);
            goalIndex(used) = episode(donor);
        end
    end
    relabeled = relabeled(1:used);
    trace = table(sourceIndex(1:used),goalIndex(1:used), ...
        VariableNames={'SourceIndex','GoalIndex'});
end
