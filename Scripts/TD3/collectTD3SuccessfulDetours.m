function [detours,evidence] = collectTD3SuccessfulDetours(source,agent,scenes,options)
%COLLECTTD3SUCCESSFULDETOURS Record successful exploratory TD3 commands.
%   Use active training-only scenes. Keep one path per scene per call, with
%   clearance verified between commands before it can enter replay.

    arguments
        source (1,1) rl.env.rlFunctionEnv
        agent (1,1) rl.agent.rlTD3Agent
        scenes (1,:) struct
        options.Seed (1,1) double {mustBeInteger,mustBeInRange(options.Seed,0,4294967295)} = 11501
        options.NoiseStd (1,:) double {mustBeFinite,mustBeNonnegative} = [0 0.22 0.36 0.50]
        options.NoiseCorrelation (1,1) double {mustBeInRange(options.NoiseCorrelation,0,1)} = 0.93
        options.MinimumClearanceM (1,1) double {mustBeFinite,mustBeNonnegative} = 0.005
        options.Substeps (1,1) double {mustBeInteger,mustBePositive,mustBeFinite} = 4
    end

    assert(~isempty(scenes) && all(any([scenes.center]~=3,1)) && ~isempty(options.NoiseStd), ...
        'TD3:DetourScenes','Supply active training scenes and at least one exploration setting.');
    env = createTD3EvaluationEnvironment(source,Scenarios=scenes,Seed=options.Seed);
    stream = RandStream('mt19937ar','Seed',options.Seed);
    policy = getGreedyPolicy(agent);
    count = numel(scenes);
    settings = options.NoiseStd;
    total = count*numel(settings);
    cases = repmat((1:count).',numel(settings),1);
    standardDeviations = reshape(repelem(settings(:),count),[],1);
    flags = zeros(total,1);
    steps = zeros(total,1);
    clearance = NaN(total,1);
    qualified = false(total,1);
    selected = false(total,1);
    detours = struct('scene',{},'actions',{},'clearanceM',{},'noiseStd',{},'seed',{});
    bestRow = zeros(1,count);
    best = cell(1,count);
    correlation = options.NoiseCorrelation;

    for profile = 1:numel(settings)
        sigma = settings(profile);
        for index = 1:count
            obs = reset(env);
            reset(policy);
            state = env.Info;
            scene = scenes(index);
            assert(isequal(state.q,scene.q) && isequal(state.target,scene.target), ...
                'TD3:DetourSceneOrder','Exploratory replay must preserve scene order and endpoints.');
            actions = zeros(7,state.params.maxSteps);
            poses = zeros(state.params.maxSteps+1,numel(state.q));
            poses(1,:) = state.q;
            noise = sigma*randn(stream,7,1);
            endpointClearance = min(state.obstacleClearances);
            for stepIndex = 1:state.params.maxSteps
                command = getAction(policy,{obs});
                noise = correlation*noise + sigma*sqrt(1-correlation^2)*randn(stream,7,1);
                action = max(-1,min(1,double(command{1}(:))+noise));
                actions(:,stepIndex) = action;
                [obs,~,done] = step(env,action);
                state = env.Info;
                poses(stepIndex+1,:) = state.q;
                endpointClearance = min(endpointClearance,min(state.obstacleClearances));
                if done
                    break;
                end
            end
            assert(done,'TD3:DetourHorizon','The simulator must terminate within its configured horizon.');
            row = (profile-1)*count+index;
            flags(row) = state.failureCode;
            steps(row) = stepIndex;
            if state.failureCode~=0 || endpointClearance<options.MinimumClearanceM
                continue;
            end
            [clearance(row),hit] = td3DetourClearance(state,poses(1:stepIndex+1,:),options.Substeps);
            if hit || clearance(row)<options.MinimumClearanceM
                continue;
            end
            qualified(row) = true;
            if bestRow(index)==0 || clearance(row)>clearance(bestRow(index))
                bestRow(index) = row;
                best{index} = struct('scene',scene,'actions',actions(:,1:stepIndex), ...
                    'clearanceM',clearance(row),'noiseStd',sigma,'seed',options.Seed);
            end
        end
        rows = (profile-1)*count+(1:count);
        fprintf('DETOUR EXPLORATION. Seed %d, noise %.2f: %d/%d goals, %d meet %.1f mm sampled clearance.\n', ...
            options.Seed,sigma,nnz(flags(rows)==0),count,nnz(qualified(rows)), ...
            1000*options.MinimumClearanceM);
    end
    accepted = bestRow>0;
    selected(bestRow(accepted)) = true;
    if any(accepted)
        detours = [best{accepted}];
    end
    evidence = table(cases,standardDeviations,flags,steps,clearance,qualified,selected, ...
        VariableNames={'Case','NoiseStd','FailureCode','Steps','ClearanceM','Qualified','Selected'});
end
