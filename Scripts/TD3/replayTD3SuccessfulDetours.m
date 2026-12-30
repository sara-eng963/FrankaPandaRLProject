function experiences = replayTD3SuccessfulDetours(training,detours,trainingScenes,seed)
%REPLAYTD3SUCCESSFULDETOURS Convert saved actor commands to native replay.
%   Replay exactly against the current training reward and check the
%   trajectory again. Each replay entry has the original goal and sphere.

    assert(~isempty(detours) && all(isfield(detours,{'scene','actions'})), ...
        'TD3:DetourReplay','Supply saved exploratory TD3 detours.');
    scenes = [detours.scene];
    for index = 1:numel(scenes)
        assert(any(arrayfun(@(scene) isequal(scene,scenes(index)),trainingScenes)), ...
            'TD3:DetourReplaySplit','Every detour must start in its original blocked training scene.');
        validateattributes(detours(index).actions,{'double','single'}, ...
            {'2d','nrows',7,'nonempty','finite','real','>=',-1,'<=',1});
    end
    env = createTD3EvaluationEnvironment(training,Scenarios=scenes,Seed=seed);
    count = sum(arrayfun(@(record) size(record.actions,2),detours));
    template = struct('Observation',{{[]}},'Action',{{[]}},'Reward',0,'NextObservation',{{[]}},'IsDone',0);
    experiences = repmat(template,count,1);
    nextIndex = 1;
    for index = 1:numel(detours)
        obs = reset(env);
        state = env.Info;
        assert(isequal(state.q,scenes(index).q) && isequal(state.target,scenes(index).target));
        actions = detours(index).actions;
        steps = size(actions,2);
        poses = zeros(steps+1,numel(state.q));
        poses(1,:) = state.q;
        for stepIndex = 1:steps
            action = actions(:,stepIndex);
            [next,reward,done] = step(env,action);
            state = env.Info;
            assert(state.failureCode==0 && done==(stepIndex==steps) && isfinite(reward), ...
                'TD3:DetourReplayOutcome','The recorded commands must complete a successful training episode.');
            experiences(nextIndex) = struct('Observation',{{obs}},'Action',{{action}}, ...
                'Reward',reward,'NextObservation',{{next}},'IsDone',double(done));
            obs = next;
            poses(stepIndex+1,:) = state.q;
            nextIndex = nextIndex+1;
        end
        [clearance,hit] = td3DetourClearance(state,poses,4);
        assert(~hit && clearance>=0.005, ...
            'TD3:DetourReplayClearance','Detours must retain 5 mm of sampled sphere clearance.');
    end
end
