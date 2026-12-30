function [observations,actions,episode] = collectTD3ReachingExamples(source,agent,scenes,seed)
%COLLECTTD3REACHINGEXAMPLES Record the greedy actor's ordinary reaches.
%   Uses only completed distant-sphere episodes from caller-supplied
%   training scenes. Episode identifies the scene for each action label.

    assert(~isempty(scenes) && all([scenes.center]==3,'all'), ...
        'TD3:ReachingExamples','Use distant-sphere training scenes for reaching examples.');
    env = createTD3EvaluationEnvironment(source,Scenarios=scenes,Seed=seed);
    policy = getGreedyPolicy(agent);
    capacity = numel(scenes)*source.Info.params.maxSteps;
    observations = zeros(21,capacity,'single');
    actions = zeros(7,capacity,'single');
    episode = zeros(1,capacity);
    used = 0;
    for index = 1:numel(scenes)
        obs = reset(env);
        reset(policy);
        state = env.Info;
        assert(isequal(state.q,scenes(index).q) && isequal(state.target,scenes(index).target), ...
            'TD3:ReachingExamplesOrder','The ordinary reaching examples must preserve scene order.');
        first = used+1;
        for count = 1:state.params.maxSteps
            position = first+count-1;
            command = getAction(policy,{obs});
            observations(:,position) = obs;
            actions(:,position) = command{1};
            [obs,~,done] = step(env,command{1});
            if done
                break;
            end
        end
        assert(done,'TD3:ReachingExamplesHorizon','The environment must terminate at the configured horizon.');
        if env.Info.failureCode==0
            used = first+count-1;
            episode(first:used) = index;
        end
    end
    observations = observations(:,1:used);
    actions = actions(:,1:used);
    episode = episode(1:used);
end
