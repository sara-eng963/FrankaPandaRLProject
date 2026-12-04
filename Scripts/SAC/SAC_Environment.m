function varargout = SAC_Environment(operation, varargin)
%SAC_ENVIRONMENT SAC reaching adapter for the validated Panda environment.
%
%   [env, base] = SAC_Environment("build", cfg)
%       Create an RL environment with randomized nearby reaching targets.
%       C13 optionally appends seven cached physical link clearances (21 inputs).
%
%   [base, obsInfo, actInfo] = SAC_Environment("template", cfg)
%       Build a static diagnostic template without scenario-generating resets.
%
%   [obs, reward, done, state] = SAC_Environment("step", action, state)
%       Convert normalized SAC actions into joint increments, then apply
%       the existing reward and joint-limit proximity penalty.
%
%   [obs, state] = SAC_Environment("reset", base, cfg)
%       Sample a new reaching target around the ready end-effector pose.
%
%   This file adapts the original step/reset functions; it does not alter
%   the underlying robot model, collision checks or kinematics.

    %% 1. Dispatch requested operation
    switch string(operation)
        case {"build","template"}
            cfg = varargin{1};
            base = robotTemplate();
            if ~isfield(cfg,'c12Stage'), cfg.c12Stage = "full"; end
            if ~isfield(cfg,'c12ReverseCurriculum'), cfg.c12ReverseCurriculum = false; end
            if ~isfield(cfg,'c12PathGuidedTraining'), cfg.c12PathGuidedTraining = false; end
            if ~isfield(cfg,'c12PathGuardedResume'), cfg.c12PathGuardedResume = false; end
            if ~isfield(cfg,'c12ExpertDemonstrations'), cfg.c12ExpertDemonstrations = false; end
            if ~isfield(cfg,'c13LinkClearanceObservations'), cfg.c13LinkClearanceObservations = false; end
            if ~isfield(cfg,'c15Continuation'), cfg.c15Continuation = false; end
            validateattributes(cfg.c15Continuation,{'logical'},{'scalar'});
            assert(~cfg.c15Continuation || (cfg.curriculum==13 && ...
                cfg.c13LinkClearanceObservations && ~cfg.c12ExpertDemonstrations), ...
                'SAC:C15Configuration','C15 must retain the autonomous 21-input C13 environment.');
            validateattributes(cfg.c13LinkClearanceObservations,{'logical'},{'scalar'});
            assert(~cfg.c13LinkClearanceObservations || cfg.curriculum==13, ...
                'SAC:ClearanceObservation','Link-clearance observations are restricted to C13.');
            validateattributes(cfg.c12ExpertDemonstrations,{'logical'},{'scalar'});
            validateattributes(cfg.c12PathGuardedResume,{'logical'},{'scalar'});
            if ~isfield(cfg,'c12PathRemainingFraction'), cfg.c12PathRemainingFraction = 0.50; end
            validateattributes(cfg.c12PathGuidedTraining,{'logical'},{'scalar'});
            validateattributes(cfg.c12PathRemainingFraction,{'double'}, ...
                {'scalar','real','finite','>',0,'<=',1});
            assert(~cfg.c12PathGuidedTraining || (any(cfg.curriculum==[12 13]) && ...
                cfg.c12Stage=="A" && ~cfg.c12ReverseCurriculum), ...
                'Path-guided training requires C12A without random-walk reverse starts.');
            assert(~cfg.c12PathGuardedResume || (cfg.c12PathGuidedTraining && ...
                cfg.c12PathRemainingFraction==0.50), ...
                'Guarded continuation requires path-guided P50 training.');
            base.c12PathGuardedResume = cfg.c12PathGuardedResume;
            base.c13Autonomous = cfg.curriculum==13;
            if base.c13Autonomous
                assert(cfg.c12PathGuidedTraining && cfg.c12Stage=="A" && ...
                    cfg.c12PathRemainingFraction==0.25 && ~cfg.c12PathGuardedResume && ...
                    ~cfg.c12ExpertDemonstrations && ~cfg.c12ReverseCurriculum, ...
                    'SAC:C13Configuration','C13 requires autonomous fixed-P25 scenario generation.');
            end
            if ~isfield(cfg,'c12ReverseDistanceRange'), cfg.c12ReverseDistanceRange = [0.03 0.06]; end
            validateattributes(cfg.c12ReverseCurriculum,{'logical'},{'scalar'});
            validateattributes(cfg.c12ReverseDistanceRange,{'double'}, ...
                {'size',[1 2],'real','finite'});
            assert(cfg.c12ReverseDistanceRange(1)>base.params.positionTolerance && ...
                cfg.c12ReverseDistanceRange(2)>cfg.c12ReverseDistanceRange(1), ...
                'Reverse distance range must be increasing and above success tolerance.');
            assert(~cfg.c12ReverseCurriculum || ...
                (cfg.curriculum == 12 && cfg.c12Stage == "A"), ...
                'Reverse curriculum requires C12 stage A.');
            assert(isscalar(string(cfg.c12Stage)) && ...
                any(string(cfg.c12Stage) == ["full","A"]), 'Invalid C12 stage.');
            if cfg.c12Stage == "A"
                assert(any(cfg.curriculum == [12 13]) && cfg.familiarProbability == 0.5, ...
                    'C12A requires curriculum=12 and familiarProbability=0.5.');
            end

            % Optional Eq. (8) clearance shaping; old configurations stay off.
            base.params.reward.obstacleSafetyDistance = 0.05;
            base.params.reward.obstacleWeight = 0;
            if isfield(cfg,'obstacleSafetyDistance')
                base.params.reward.obstacleSafetyDistance = cfg.obstacleSafetyDistance;
            end
            if isfield(cfg,'obstacleWeight')
                base.params.reward.obstacleWeight = cfg.obstacleWeight;
            end
            validateattributes(base.params.reward.obstacleSafetyDistance, {'double'}, ...
                {'scalar','real','finite','positive'});
            validateattributes(base.params.reward.obstacleWeight, {'double'}, ...
                {'scalar','real','finite','nonnegative'});
            if cfg.c12Stage == "A"
                assert(base.params.reward.obstacleWeight == 0.10 && ...
                    base.params.reward.obstacleSafetyDistance == 0.05, ...
                    'C12A requires obstacleWeight=0.10 and obstacleSafetyDistance=0.05.');
            end

            base.params.normalizeObservations = ...
                any(cfg.curriculum == [9 10 11 12 13]);
            base.params.linkClearanceObservations = cfg.c13LinkClearanceObservations;
            if cfg.c13LinkClearanceObservations
                base.params.linkClearanceMapping = collision.pandaLinkClearanceMap( ...
                    base.robot,base.q,base.params.skipPairs);
            end
            %% C11/C12: Original scenario configuration
            
            if any(cfg.curriculum == [11 12 13])
            
                originalParams = ...
                    environment.scenario.configureScenarioParameters( ...
                        base.robot,base.q(1:7),base.params);
            
                base.startJointRanges = ...
                    originalParams.startJointRanges;
            
                base.maxResetAttempts = ...
                    originalParams.maxResetAttempts;

                if any(cfg.curriculum == [12 13])
                    base.c12Stage = cfg.c12Stage;
                    originalParams.obstacleSamplingMode = "ee_tube";
                    originalParams.maxScenarioAttempts = 10;
                    originalParams.recordScenarioDiagnostics = false;
                    originalParams.recordObstacleSamplingGeometry = false;
                    if cfg.c12Stage == "A"
                        % Keep global workspace/obstacle bounds and all IK/RRT limits.
                        originalParams = rmfield(originalParams,'startJointRanges');
                        originalParams.fixedStart = true;
                        originalParams.obstacleRadiusRange = [0.02 0.02];
                        originalParams.obstacleOffsetRange = [0.06 0.10];
                        originalParams.targetSamplingBox = base.pEE + ...
                            [0.12 0.20; -0.05 0.05; -0.12 -0.04];
                        box = originalParams.targetSamplingBox;
                        assert(all(box(:,1) >= base.params.workspaceBox(:,1)) && ...
                            all(box(:,2) <= base.params.workspaceBox(:,2)), ...
                            'C12A target region is outside the original workspace.');
                    end
                end
                base.scenarioParams = originalParams;
            
            end
            %% 1a. Validate the curriculum target region
            % Targets are offsets from the ready end-effector position [m].
            validateattributes(cfg.goalX, {'double'}, ...
                {'size', [1 2], 'finite'});
            validateattributes(cfg.goalY, {'double'}, ...
                {'size', [1 2], 'finite'});
            if ismember(cfg.curriculum,[8 9 10 11 12 13])
                validateattributes(cfg.goalZ,{'double'}, ...
                    {'size',[1 2],'real','finite'});
            
                assert(cfg.goalZ(1) <= cfg.goalZ(2), ...
                    "Invalid Z range.");
            else
                validateattributes(cfg.goalZ,{'double'}, ...
                    {'scalar','finite'});
            end
            assert(all([diff(cfg.goalX), diff(cfg.goalY)] >= 0), ...
                'Invalid goal ranges.');
            if ismember(cfg.curriculum,[8 9 10 11 12 13])
                validateattributes(cfg.familiarProbability, ...
                    {'double'}, ...
                    {'scalar','real','finite','>=',0,'<=',1});
            end

            % Missing mode preserves the original C05/C06 mixture.
            if isfield(cfg, 'goalSamplingMode')
                assert(isscalar(string(cfg.goalSamplingMode)) && ...
                    any(string(cfg.goalSamplingMode) == ["mixed", "balanced"]), ...
                    'Unknown goal sampling mode.');
                if string(cfg.goalSamplingMode) == "balanced"
                    validateattributes(cfg.familiarProbability, {'double'}, ...
                        {'scalar', 'real', 'finite', '>=', 0, '<=', 1});
                    assert(cfg.goalX(1) <= 0.03 && cfg.goalX(2) >= 0.04 && ...
                        cfg.goalY(1) <= -0.005 && cfg.goalY(2) >= 0.005 && ...
                        cfg.goalZ == 0, ...
                        'Balanced sampling requires both Y regions, familiar bounds and Z=0.');
                end
            end

            % Both bounding corners must remain inside the workspace.
           lo = base.pEE + [
                cfg.goalX(1);
                cfg.goalY(1);
                cfg.goalZ(1)
            ];
            
            hi = base.pEE + [
                cfg.goalX(2);
                cfg.goalY(2);
                cfg.goalZ(end)
            ];
            assert(all(lo >= base.params.workspaceBox(:, 1)) && ...
                all(hi <= base.params.workspaceBox(:, 2)), ...
                'Goals outside workspace.');

            base.target = base.pEE + [
                cfg.goalX(1);
                cfg.goalY(1);
                cfg.goalZ(1)
            ];
            %% 1b. Declare the observation and action interfaces
            % Existing 14 observations, plus seven opt-in C13 clearances;
            % seven normalized actions in the interval [-1, 1] in both cases.
            observationDimension = 14+7*double(cfg.c13LinkClearanceObservations);
            obsInfo = rlNumericSpec([observationDimension 1], Name="PandaObservations");
            actInfo = rlNumericSpec( ...
                [7 1], ...
                Name="NormalizedJointIncrements", ...
                LowerLimit=-ones(7, 1), ...
                UpperLimit=ones(7, 1));

            if cfg.c12PathGuidedTraining
                if cfg.c15Continuation
                    base.pathTrainingTracker = sac.training.PathGuidedTrainingTracker( ...
                        {'P25Active','P50Active','P25Inactive','P50Inactive', ...
                         'WorkspaceFixed','WorkspaceRandom'});
                else
                    base.pathTrainingTracker = sac.training.PathGuidedTrainingTracker();
                end
            end
            if cfg.c12ExpertDemonstrations && cfg.mode=="train"
                assert(cfg.c12PathGuardedResume,'Expert training requires the guarded P50 protocol.');
                base.expertCoordinator = sac.legacy.ExpertDemonstrationCoordinator();
            end
            resetCfg = cfg;
            if isfield(resetCfg,'c12PathValidationBank')
                resetCfg = rmfield(resetCfg,'c12PathValidationBank');
            end
            if string(operation)=="template"
                % Evaluation-only diagnostics use static resets and avoid the
                % scenario-generating constructor check (no IK/RRT rollouts).
                varargout = {base,obsInfo,actInfo};
                return;
            end
            env = rlFunctionEnv( ...
                obsInfo, actInfo, @normalizedStep, @() nearbyReset(base, resetCfg));
            varargout = {env, base};

        case "step"
            [varargout{1:nargout}] = normalizedStep(varargin{:});

        case "reset"
            [varargout{1:nargout}] = nearbyReset(varargin{:});
        case "encode"
            varargout{1} = encodeObservation( ...
                varargin{1},varargin{2});

        otherwise
            error('SAC:Operation', 'Unknown environment operation.');
    end
end


function base = robotTemplate()
%ROBOTTEMPLATE Build the fixed ready-state template for nearby reaching.
% The sphere is intentionally distant: obstacle avoidance is not yet trained.
    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    addpath(root,fullfile(root,'Scripts'),fullfile(root,'Scripts','SAC'));

    robotSetupVisualize = false; %#ok<NASGU> Used by robot_setup script.
    run(fullfile(root, 'Scripts', 'robot_setup.m'));

    % Core environment parameters are taken from the original setup.
    p = struct( ...
        'jointLimits', jointLimits, ...
        'skipPairs', {skipPairs}, ...
        'maxIncrement', cfg.maxIncrement, ...
        'maxSteps', cfg.maxSteps, ...
        'positionTolerance', cfg.posTol, ...
        'workspaceBox', cfg.box);

    % Current SAC reaching reward (unchanged across later curricula).
    p.reward = struct( ...
        'progress', 20, ...
        'step', 0.01, ...
        'success', 10, ...
        'failure', 10, ...
        'jointLimitMarginRad', 0.20, ...
        'jointLimitWeight', 0.02);

    obstacle = collisionSphere(0.03);
    obstacle.Pose = trvec2tform([3 3 3]);

    base = struct( ...
        'robot', robot, ...
        'q', qReference, ...
        'eeFrame', eeFrame, ...
        'pEE', pReady, ...
        'target', pReady + [0.04; 0; 0], ...
        'obstacle', obstacle, ...
        'params', p, ...
        'stepCount', 0, ...
        'failureCode', 0);
end


function [obs, state] = nearbyReset(base, cfg)
    % Reset the robot and sample a reaching target.
    % C05/C06 use the original mixture; balanced mode splits expanded Y.

    expert = isfield(base,'expertCoordinator') && isfield(cfg,'mode') && cfg.mode=="train";
    if expert, base.expertCoordinator.beforeTrainingReset(); end
    state = base;
    if isfield(state,'expertCoordinator'), state=rmfield(state,'expertCoordinator'); end
    expertScene = []; expertSuffix = [];
    %% C15 changes only the distribution of fresh autonomous training tasks.
    if isfield(cfg,'c15Continuation') && cfg.c15Continuation
        draw = rand;
        activeObstacle = draw<0.50;
        fraction = NaN;
        if draw<0.75
            if draw<0.25 || (draw>=0.50 && draw<0.625)
                fraction = 0.25; category = "P25Active";
                if ~activeObstacle, category="P25Inactive"; end
            else
                fraction = 0.50; category = "P50Active";
                if ~activeObstacle, category="P50Inactive"; end
            end
            % RRT provides the scenario/start only, never a training action.
            [sample,selection] = environment.curriculum.samplePathGuidedScenario(base,fraction);
            state.q = selection.InitialQ;
            state.target = sample.target;
            state.obstacle = sample.obstacle;
            if ~activeObstacle
                state.obstacle = collisionSphere(sample.obstacle.Radius);
                state.obstacle.Pose = base.obstacle.Pose;
            end
        else
            box = base.params.workspaceBox;
            state.target = box(:,1)+rand(3,1).*diff(box,1,2);
            category = "WorkspaceFixed";
            if draw>=0.875
                category = "WorkspaceRandom";
                state.params.startJointRanges = base.startJointRanges;
                state.params.maxResetAttempts = base.maxResetAttempts;
            end
        end
        [obs,state] = environment.main.resetFunction(state);
        obs = encodeObservation(obs,state);
        state.pathTrainingEpisodeID = base.pathTrainingTracker.startEpisode( ...
            activeObstacle,fraction,norm(state.target-state.pEE),category);
        return;
    end
    %% Curriculum 13: autonomous P25 and full-workspace joint learning
    if cfg.curriculum == 13
        draw = rand;
        activeObstacle = draw<0.50;
        fraction = NaN;
        if draw<0.75
            category = "P25Active";
            if ~activeObstacle, category="P25Inactive"; end
            % Same feasible P25 generator for active and matched inactive cases.
            % Request only task/start outputs; no trajectory or expert actions.
            [sample,selection] = environment.curriculum.samplePathGuidedScenario(base,0.25);
            state.q = selection.InitialQ;
            state.target = sample.target;
            state.obstacle = sample.obstacle;
            if ~activeObstacle
                % Match the sampled task and sphere radius, moving only its
                % center to the established inactive location, as in validation.
                state.obstacle = collisionSphere(sample.obstacle.Radius);
                state.obstacle.Pose = base.obstacle.Pose;
            end
            fraction = 0.25;
        else
            box = base.params.workspaceBox;
            state.target = box(:,1)+rand(3,1).*diff(box,1,2);
            category = "WorkspaceFixed";
            if draw>=0.875
                category = "WorkspaceRandom";
                state.params.startJointRanges = base.startJointRanges;
                state.params.maxResetAttempts = base.maxResetAttempts;
            end
        end
        [obs,state] = environment.main.resetFunction(state);
        obs = encodeObservation(obs,state);
        state.pathTrainingEpisodeID = base.pathTrainingTracker.startEpisode( ...
            activeObstacle,fraction,norm(state.target-state.pEE),category);
        return;
    end
    %% Curriculum 12: Active obstacle avoidance with familiar reaching

    if cfg.curriculum == 12
        pathTraining = isfield(cfg,'c12PathGuidedTraining') && cfg.c12PathGuidedTraining;
        guarded = isfield(cfg,'c12PathGuardedResume') && cfg.c12PathGuardedResume;
        activeObstacle = false;
        draw = rand;
        category = "WorkspaceInactive";
        workspaceRetention = draw<cfg.familiarProbability;
        if guarded
            workspaceRetention = draw>=0.75;
            if draw<0.50
                category = "P50Active";
            elseif draw<0.75
                category = "P50Inactive";
            end
        end
        if workspaceRetention
            % Keep the ready pose and distant inactive obstacle from base.
            box = base.params.workspaceBox;
            state.target = box(:,1) + ...
                rand(3,1).*diff(box,1,2);
            [obs,state] = environment.main.resetFunction(state);
        else
            activeObstacle = true;
            if ~guarded, category="PathActive"; end
            % Reuse the original feasible start/target/obstacle generator.
            if pathTraining
                sampleBase = base;
                if isfield(sampleBase,'expertCoordinator'), sampleBase=rmfield(sampleBase,'expertCoordinator'); end
                if expert && base.expertCoordinator.isEnabled() && category=="P50Active"
                    [sample,selection,~,expertSuffix] = environment.curriculum.samplePathGuidedScenario( ...
                        sampleBase,cfg.c12PathRemainingFraction);
                    expertScene = struct('InitialQ',selection.InitialQ,'Target',sample.target, ...
                        'ObstacleCenter',sample.obstacle.Pose(1:3,4).','ObstacleRadius',sample.obstacle.Radius);
                else
                    [sample,selection] = environment.curriculum.samplePathGuidedScenario( ...
                        sampleBase,cfg.c12PathRemainingFraction);
                end
                % Transfer only the selected initial state and physical task.
                % The goal witness and trajectory never enter the episode state.
                state.q = selection.InitialQ;
                state.target = sample.target;
                state.obstacle = sample.obstacle;
                if guarded && category=="P50Inactive"
                    % Keep the just-generated feasible P50 q and target exactly;
                    % replace only its physical sphere with the existing inactive one.
                    state.obstacle = base.obstacle;
                    activeObstacle = false;
                end
                state.params = base.params;
                [obs,state] = environment.main.resetFunction(state);
            else
                state.params = base.scenarioParams;
                [obs,state] = environment.main.resetEpisodeWithRetries(state);
            end
            if isfield(cfg,'c12ReverseCurriculum') && cfg.c12ReverseCurriculum
                distanceRange = [0.03 0.06];
                if isfield(cfg,'c12ReverseDistanceRange')
                    distanceRange = cfg.c12ReverseDistanceRange;
                end
                [obs,state] = sac.legacy.reverseCurriculumStart(state,distanceRange);
            end
        end

        obs = encodeObservation(obs,state);
        if pathTraining
            fraction = NaN;
            if category~="WorkspaceInactive", fraction=cfg.c12PathRemainingFraction; end
            state.pathTrainingEpisodeID = base.pathTrainingTracker.startEpisode( ...
                activeObstacle,fraction,norm(state.target-state.pEE),category);
            if ~isempty(expertScene)
                base.expertCoordinator.rememberEpisode( ...
                    expertScene,expertSuffix,state.pathTrainingEpisodeID,obs);
            end
        end
        return;
    end

    %% Curriculum 11: Randomized-start full-workspace reaching
    
    if cfg.curriculum == 11
    
        % Sample a target throughout the original workspace.
        box = base.params.workspaceBox;
    
        state.target = box(:,1) + ...
            rand(3,1).*diff(box,1,2);
    
        % Randomize the initial configuration in 80% of episodes.
        % Preserve the fixed ready configuration in the remaining 20%.
        if rand >= cfg.familiarProbability
    
            state.params.startJointRanges = ...
                base.startJointRanges;
    
            state.params.maxResetAttempts = ...
                base.maxResetAttempts;
    
        end
    
        % Original environment handles valid start sampling.
        [obs,state] = environment.main.resetFunction(state);
    
        % Preserve C09/C10 observation encoding.
        obs = encodeObservation(obs,state);
    
        return;
    
    end
    %% Curriculum 10: Full-workspace reaching
    
    if cfg.curriculum == 10
    
        if rand < cfg.familiarProbability
    
            % Familiar C09 region (offsets from ready pose)
            x = 0.03 + 0.09*rand;
            y = -0.06 + 0.12*rand;
            z = -0.08 + 0.08*rand;
    
            state.target = base.pEE + [x;y;z];
    
        else
    
            % Full original workspace (absolute coordinates)
            box = base.params.workspaceBox;
    
            state.target = box(:,1) + ...
                rand(3,1).*diff(box,1,2);
    
        end
    
        [obs,state] = environment.main.resetFunction(state);
        obs = encodeObservation(obs,state);
    
        return;
    end
    %% Curriculum 8: Generalized 3D reaching

    if ismember(cfg.curriculum,[8 9])
    
        if rand < cfg.familiarProbability
    
            % Familiar C07 XY workspace
            x = 0.03 + 0.05*rand;
            y = -0.015 + 0.03*rand;
            z = 0;
    
        else
    
            % Expanded 3D workspace
            x = cfg.goalX(1) + rand*diff(cfg.goalX);
            y = cfg.goalY(1) + rand*diff(cfg.goalY);
            z = cfg.goalZ(1) + rand*diff(cfg.goalZ);
    
        end
    
        state.target = base.pEE + [x;y;z];
    
        [obs,state] = environment.main.resetFunction(state);
        obs = encodeObservation(obs,state);
    
        return;
    end

    % Preserve compatibility with older configurations.
    familiarProbability = 0;

    if isfield(cfg, 'familiarProbability')
        familiarProbability = cfg.familiarProbability;
    end

    balanced = isfield(cfg, 'goalSamplingMode') && ...
        string(cfg.goalSamplingMode) == "balanced";

    % A single draw selects familiar or either half of the expanded region.
    % With familiarProbability=0.2, probabilities are 0.2/0.4/0.4.
    regionDraw = rand;
    if regionDraw < familiarProbability

        % Familiar targets: previously mastered region.
        xRange = [0.03 0.04];
        yRange = [-0.005 0.005];

    else

        % Preserve the original expanded region unless balanced is requested.
        xRange = cfg.goalX;
        yRange = cfg.goalY;
        if balanced
            if regionDraw < familiarProbability + (1 - familiarProbability) / 2
                yRange = [cfg.goalY(1) 0];
            else
                yRange = [0 cfg.goalY(2)];
            end
        end

    end

    % Sample uniformly within the selected region.
    x = xRange(1) + rand * diff(xRange);
    y = yRange(1) + rand * diff(yRange);

    state.target = base.pEE + [x; y; cfg.goalZ];

    [obs, state] = environment.main.resetFunction(state);
end


function [obs, reward, done, state] = normalizedStep(action, state)
%NORMALIZEDSTEP Map action [-1,1] to physical joint increments [rad].
% Adds a penalty near joint limits, leaving terminal failures unchanged.
    assert(numel(action) == 7, 'Expected seven normalized joint actions.');

    %% 2a. Scale the seven actions to physical joint increments
    scale = state.params.maxIncrement;
    if isscalar(scale)
        scale = repmat(scale, 7, 1);
    end
    assert(numel(scale) == 7, 'Expected scalar or seven-entry increment limit.');

    recordTraining = isfield(state,'pathTrainingEpisodeID') && state.pathTrainingEpisodeID>0;
    if recordTraining, state.pathTrainingTracker.assertCanStep(); end
    [obs, reward, done, state] = environment.main.stepFunction( ...
        action(:) .* scale(:), state);
    obs = encodeObservation(obs,state);

    if recordTraining
        budgetReached = state.pathTrainingTracker.recordInteraction();
        if budgetReached && ~done
            % Truncate at the exact last allowed interaction, with its original
            % reward/observation intact. The configured training stop criterion
            % then ends train normally, returning final statistics and results.
            done = true;
            state.pathTrainingBudgetTruncated = true;
        end
        if done
            state.pathTrainingTracker.finishEpisode(state.pathTrainingEpisodeID,state);
        end
    end

    %% 2b. Penalize proximity to joint limits on valid transitions
    % The original core step function already handles actual violations.
    % No proximity penalty is added when the step has a failure code.
    if state.failureCode ~= 0
        if recordTraining
            state.pathTrainingTracker.recordReward(state.pathTrainingEpisodeID,reward);
        end
        return;
    end

    q = state.q(1:7).';
    limits = state.params.jointLimits;
    nearest = min(q - limits(:, 1), limits(:, 2) - q);
    w = state.params.reward;

    % Penalty = weight * sum(max(0, 1 - distance/margin)^2).
    reward = reward - w.jointLimitWeight * ...
        sum(max(0, 1 - nearest / w.jointLimitMarginRad).^2);
    if recordTraining
        state.pathTrainingTracker.recordReward(state.pathTrainingEpisodeID,reward);
    end
end

function obs = encodeObservation(obs,state)

    if ~isfield(state.params,'normalizeObservations') || ...
            ~state.params.normalizeObservations
        return;
    end

    assert(isequal(size(obs),[14 1]),'SAC:ObservationDimension','Expected the unchanged raw 14-vector.');

    limits = state.params.jointLimits;

    % Joint positions
    obs(1:7) = 2 * ...
        (obs(1:7)-limits(:,1)) ./ ...
        (limits(:,2)-limits(:,1)) - 1;

    % Cartesian target error
    obs(8:10) = obs(8:10) / 0.10;

    % Obstacle center
    obs(11:13) = obs(11:13) / 3.0;

    % Obstacle radius
    obs(14) = obs(14) / 0.10;

    if isfield(state.params,'linkClearanceObservations') && state.params.linkClearanceObservations
        assert(isfield(state,'obstacleClearances'),'SAC:ClearanceObservation','Missing retained-pose clearance cache.');
        obs(15:21,1) = collision.normalizedPandaLinkClearances( ...
            state.obstacleClearances,state.params.linkClearanceMapping);
    end
    assert(all(isfinite(obs)),'SAC:ObservationFinite','Policy observations must be finite.');

end
