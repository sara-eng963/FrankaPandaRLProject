function result = SAC_Experiment(overrides)
%SAC_EXPERIMENT Evaluate or train a Franka Panda SAC reaching agent.
%
%   result = SAC_Experiment()
%       Evaluate the configured checkpoint without training or saving files.
%
%   result = SAC_Experiment(struct('mode', "train"))
%       Explicitly start SAC training using the configured curriculum.
%
%   result = SAC_Experiment(struct('extraGoals', [0.03 -0.0125 0]))
%       Evaluate additional target offsets (metres) before training.
%
%   C12A adaptive transfer preflight (no training or file writes):
%   result = SAC_Experiment(struct('curriculum',12,'c12Stage',"A", ...
%       'c12AdaptiveTransfer',true,'mode',"evaluate", ...
%       'startCheckpoint',"Training_Results/SAC/C10/SAC_C10_Agent.mat"));
%   Set mode="train" to train the reconstructed agent in a new run.
%
%   C12A first reverse-curriculum stage, protected C10 diagnostic only:
%   result = SAC_Experiment(struct('curriculum',12,'c12Stage',"A", ...
%       'c12ReverseCurriculum',true,'c12ADiagnostic',true,'mode',"evaluate", ...
%       'startCheckpoint',"Training_Results/SAC/C10/SAC_C10_Agent.mat"));
%   Replays 80 reverse active, 80 matched inactive and Run_005 original cases.
%   No training, independent preflight, regular benchmarks or file writes.
%   Select a fixed range with 'c12ReverseDistanceRange',[0.09 0.12].
%
%   Five-level protected C10 diagnostic (40 scenarios per level, no writes):
%   result = SAC_Experiment(struct('curriculum',12,'c12Stage',"A", ...
%       'c12ReverseCurriculum',true,'c12ReverseMultiLevelDiagnostic',true, ...
%       'mode',"evaluate", ...
%       'startCheckpoint',"Training_Results/SAC/C10/SAC_C10_Agent.mat"));
%   result.reverseLevels.Levels contains every active/matched inactive bank;
%   result.reverseLevels.Summary contains one row per level and condition.
%
%   Path-guided reverse diagnostic (40 shared scenarios, four remaining-step levels):
%   result = SAC_Experiment(struct('curriculum',12,'c12Stage',"A", ...
%       'c12PathGuidedReverseDiagnostic',true,'mode',"evaluate", ...
%       'startCheckpoint',"Training_Results/SAC/C10/SAC_C10_Agent.mat"));
%   result.pathGuidedReverse.Levels returns numerical active/inactive banks;
%   result.pathGuidedReverse.Summary reports the eight level/condition results.
%
%   Path-guided training reuses EXISTING numerical banks (never regenerates them):
%   pathBanks = vertcat(diagnostic.pathGuidedReverse.Levels.Bank);
%   result = SAC_Experiment(struct('curriculum',12,'c12Stage',"A", ...
%       'c12PathGuidedTraining',true,'c12PathRemainingFraction',0.50, ...
%       'c12PathValidationBank',pathBanks,'mode',"train", ...
%       'startCheckpoint',"Training_Results/SAC/C10/SAC_C10_Agent.mat"));
%   Or load pathBanks from an existing path-guided run's config.mat.
%
%   Guarded P50 continuation (exact Run_007 agent and bank; preflight is read-only):
%   cfg = struct('curriculum',12,'c12Stage',"A",'c12PathGuardedResume',true, ...
%       'mode',"evaluate",'maxTrainingSteps',300000,'evaluateEvery',50,'seed',2027);
%   preflight = SAC_Experiment(cfg);
%   cfg.mode = "train"; result = SAC_Experiment(cfg);
%   The new run's protected_best.mat is updated during training. Run_007 files
%   remain untouched. No progression to P75 is performed.
%
%   Expert-execution diagnostic: fresh P50 cases, no protected agent loaded:
%   result = SAC_Experiment(struct('curriculum',12,'c12Stage',"A", ...
%       'c12ExpertDemonstrations',true,'c12ExpertDemonstrationDiagnostic',true, ...
%       'mode',"evaluate"));
%   Expert training inherits Run_008 cfg/banks, starts from Run_007 Evaluation_000003,
%   and writes only under Training_Results/SAC/C12_ExpertDemonstrations/Run_###.
%   Use mode="train" and c12ExpertDemonstrationDiagnostic=false for assisted SAC.
%
%   C13: autonomous joint reaching/avoidance from a fresh SAC agent:
%   result = SAC_Experiment(struct('curriculum',13,'mode',"train"));
%   Reuses ONLY pathBanks from C12/Run_007/config.mat, never its agent.
%   Fixed P25, 200000 interactions, evaluation every 100 episodes.
%   Set 'c13LinkClearanceObservations',true for a fresh 21-input agent in
%   Training_Results/SAC/C13_LinkClearance/Run_### (default is 14 inputs).
%   Add 'c13UseC09Hyperparameters',true to use the actual C09 fresh-agent
%   settings with 21 inputs and the seed saved in C13_LinkClearance/Run_001.
%
%   C07 continuation overrides (pass to SAC_Experiment when ready):
%   c07 = struct( ...
%       'curriculum', 7, 'mode', "train", ...
%       'startCheckpoint', ...
%       "Training_Results/SAC/C06/Run_001/checkpoints/Evaluation_000007.mat", ...
%       'goalSamplingMode', "balanced", 'familiarProbability', 0.2, ...
%       'goalX', [0.03 0.08], 'goalY', [-0.015 0.015], 'goalZ', 0, ...
%       'balancedEvaluation', true, 'maxEpisodes', 50, ...
%       'evaluateEvery', 5, 'seed', 2026, ...
%       'actorLearnRate', [], 'fixedEntropyWeight', [], ...
%       'requireBaselineSuccess', true);
%   maxEpisodes counts new C07 episodes. C07 requires >=12/14 local
%   baseline success only when requireBaselineSuccess is true.
%
%   Design:
%   - This function owns experiment configuration and agent management.
%   - SAC_Environment owns the reaching reset and normalized action/reward step.
%   - The original robot environment functions remain unchanged.
%   - Experiment results are written only when training is explicitly requested.

    % C16 continues the selected C15 final agent with a fixed full-path mixture.
    % result = SAC_Experiment(struct('curriculum',16,'mode',"train"));
    if nargin>0 && isstruct(overrides) && isfield(overrides,'curriculum') && ...
            isequal(overrides.curriculum,16)
        result = runC16Continuation(overrides);
        return;
    end

    % C15 uses the native SAC continuation path and its saved C14 final agent.
    % result = SAC_Experiment(struct('curriculum',15,'mode',"train"));
    if nargin>0 && isstruct(overrides) && isfield(overrides,'curriculum') && ...
            isequal(overrides.curriculum,15)
        result = runC15Continuation(overrides);
        return;
    end

    % C14 has a separate complete-agent continuation path. It deliberately
    % bypasses all C13 fresh-agent construction and configuration-recovery code.
    % result = SAC_Experiment(struct('curriculum',14,'mode',"train"));
    if nargin>0 && isstruct(overrides) && isfield(overrides,'curriculum') && ...
            isequal(overrides.curriculum,14)
        result = runC14Continuation(overrides);
        return;
    end

    %% 1. Experiment configuration
    % These are the only settings normally changed between curricula.
    % Goal coordinates are offsets from the ready end-effector position [m].
    cfg = struct( ...
        'algorithm', "SAC", ...
        'curriculum', 5, ...
        'mode', "evaluate", ...
        'startCheckpoint', "Training_Results/SAC/C04/SAC_C04_Agent.mat", ...
        'goalX', [0.03 0.1], ...
        'goalY', [-0.05 0.005], ...
        'goalZ', 0, ...
        'maxEpisodes', 50, ...
        'evaluateEvery', 5, ...
        'seed', 2026, ...
        'extraGoals', zeros(0, 3), ...
        'familiarProbability', 0.5, ...
        'goalSamplingMode', "mixed", ...
        'balancedEvaluation', false, ...
        'actorLearnRate',[], ...
        'fixedEntropyWeight',[], ...
        'obstacleSafetyDistance',0.05, ...
        'obstacleWeight',0, ...
        'c12ValidationBankConfig',"", ...
        'c12Stage',"full", ...
        'c12ADiagnostic',false, ...
        'c12AdaptiveTransfer',false, ...
        'c12ReverseCurriculum',false, ...
        'c12ReverseDistanceRange',[0.03 0.06], ...
        'c12ReverseMultiLevelDiagnostic',false, ...
        'c12PathGuidedReverseDiagnostic',false, ...
        'c12PathGuidedTraining',false, ...
        'c12PathGuardedResume',false, ...
        'c12ExpertDemonstrations',false, ...
        'c12ExpertDemonstrationDiagnostic',false, ...
        'c12PathRemainingFraction',0.50, ...
        'c12PathValidationBank',[], ...
        'c13LinkClearanceObservations',false, ...
        'c13UseC09Hyperparameters',false, ...
        'maxTrainingSteps',100000, ...
        'requireBaselineSuccess', true);

    %% 2. Apply and validate user-provided configuration overrides
    % Reject unknown field names rather than silently ignoring a typo.
    if nargin < 1
        overrides = struct();
    end

    names = fieldnames(overrides);
    for i = 1:numel(names)
        assert(isfield(cfg, names{i}), 'SAC:Config', ...
            'Unknown configuration field: %s', names{i});
        cfg.(names{i}) = overrides.(names{i});
    end

    validateattributes(cfg.c13LinkClearanceObservations,{'logical'},{'scalar'});
    assert(~cfg.c13LinkClearanceObservations || cfg.curriculum==13, ...
        'SAC:C13Configuration','Link-clearance observations are restricted to C13.');
    validateattributes(cfg.c13UseC09Hyperparameters,{'logical'},{'scalar'});
    assert(~cfg.c13UseC09Hyperparameters || ...
        (cfg.curriculum==13 && cfg.c13LinkClearanceObservations), ...
        'SAC:C13Configuration','The C09 comparison configuration requires 21-input C13.');
    if cfg.curriculum == 13
        % Isolated from all continuation/expert branches. Reject conflicting
        % overrides before any checkpoint or expert configuration can be read.
        c13Defaults = struct('startCheckpoint',"",'c12Stage',"A", ...
            'c12PathGuidedTraining',true,'c12PathRemainingFraction',0.25, ...
            'c12PathGuardedResume',false,'c12ExpertDemonstrations',false, ...
            'c12ExpertDemonstrationDiagnostic',false,'c12AdaptiveTransfer',false, ...
            'c12ReverseCurriculum',false,'c12ReverseMultiLevelDiagnostic',false, ...
            'c12ADiagnostic',false,'c12PathGuidedReverseDiagnostic',false, ...
            'c12ValidationBankConfig',"",'actorLearnRate',[],'fixedEntropyWeight',[], ...
            'maxTrainingSteps',200000,'evaluateEvery',100,'requireBaselineSuccess',false, ...
            'goalX',[0.12 0.20],'goalY',[-0.05 0.05],'goalZ',[-0.12 -0.04], ...
            'familiarProbability',0.5,'goalSamplingMode',"mixed",'balancedEvaluation',false, ...
            'obstacleWeight',0.10,'obstacleSafetyDistance',0.05);
        c13Names = fieldnames(c13Defaults);
        for i = 1:numel(c13Names)
            name = c13Names{i};
            assert(~isfield(overrides,name) || isequaln(cfg.(name),c13Defaults.(name)), ...
                'SAC:C13Configuration','C13 requires its prescribed %s setting.',name);
            cfg.(name) = c13Defaults.(name);
        end
    end

    validateattributes(cfg.c12ExpertDemonstrations,{'logical'},{'scalar'});
    validateattributes(cfg.c12ExpertDemonstrationDiagnostic,{'logical'},{'scalar'});
    if cfg.c12ExpertDemonstrations
        % Reuse the actual guarded Run_008 protocol, rather than assuming its
        % seed/budget or replacing any learning options in the loaded agent.
        expertRoot = fileparts(fileparts(mfilename('fullpath')));
        expertConfigSource = fullfile(expertRoot,'Training_Results/SAC/C12/Run_008/config.mat');
        assert(isfile(expertConfigSource),'SAC:ExpertConfiguration','Missing guarded Run_008 config.mat.');
        expertSource = load(expertConfigSource,'cfg','pathBanks');
        assert(isfield(expertSource,'cfg') && isfield(expertSource,'pathBanks') && ...
            expertSource.cfg.c12PathGuardedResume && expertSource.cfg.c12PathGuidedTraining && ...
            expertSource.cfg.c12PathRemainingFraction==0.50 && expertSource.cfg.curriculum==12 && ...
            string(expertSource.cfg.c12Stage)=="A", ...
            'SAC:ExpertConfiguration','Run_008 must contain the complete guarded P50 configuration and bank.');
        inherited = fieldnames(expertSource.cfg);
        controls = {'mode','c12ExpertDemonstrations','c12ExpertDemonstrationDiagnostic'};
        for i = 1:numel(inherited)
            name = inherited{i};
            if ~isfield(cfg,name) || any(strcmp(name,controls)), continue; end
            value = expertSource.cfg.(name);
            if isfield(overrides,name)
                assert(isequaln(cfg.(name),value),'SAC:ExpertConfiguration', ...
                    'Expert mode must preserve Run_008 %s.',name);
            end
            cfg.(name) = value;
            overrides.(name) = value; % Preserve inherited choices through guarded defaults.
        end
        assert(isequaln(cfg.c12PathValidationBank(:),expertSource.pathBanks(:)), ...
            'SAC:ExpertConfiguration','Run_008 cfg and saved numerical bank disagree.');
    end
    if cfg.c12ExpertDemonstrationDiagnostic
        assert(cfg.c12ExpertDemonstrations && cfg.mode=="evaluate", ...
            'Expert diagnostic requires expert mode and evaluation-only mode.');
    end

    validateattributes(cfg.c12PathGuardedResume,{'logical'},{'scalar'});
    guardedCheckpoint = "Training_Results/SAC/C12/Run_007/checkpoints/Evaluation_000003.mat";
    if cfg.c12PathGuardedResume
        guardedDefaults = struct('c12PathGuidedTraining',true, ...
            'startCheckpoint',guardedCheckpoint,'c12PathRemainingFraction',0.50,'evaluateEvery',50);
        guardedNames = fieldnames(guardedDefaults);
        for i = 1:numel(guardedNames)
            name = guardedNames{i};
            if ~isfield(overrides,name), cfg.(name)=guardedDefaults.(name); end
            assert(isequal(cfg.(name),guardedDefaults.(name)), ...
                'Guarded continuation requires its prescribed %s setting.',name);
        end
        if ~isfield(overrides,'maxTrainingSteps'), cfg.maxTrainingSteps=300000; end
        assert(cfg.maxTrainingSteps<=300000,'Guarded continuation is limited to 300000 additional interactions.');
        if ~isfield(overrides,'seed'), cfg.seed=2027; end
    end

    assert(cfg.algorithm == "SAC" && any(cfg.mode == ["evaluate", "train"]), ...
        'Invalid algorithm/mode.');
    assert(isscalar(string(cfg.c12Stage)) && ...
        any(string(cfg.c12Stage) == ["full","A"]), 'Invalid C12 stage.');
    validateattributes(cfg.c12AdaptiveTransfer, {'logical'}, {'scalar'});
    validateattributes(cfg.c12ReverseCurriculum, {'logical'}, {'scalar'});
    validateattributes(cfg.c12ReverseMultiLevelDiagnostic,{'logical'},{'scalar'});
    validateattributes(cfg.c12PathGuidedReverseDiagnostic,{'logical'},{'scalar'});
    validateattributes(cfg.c12PathGuidedTraining,{'logical'},{'scalar'});
    validateattributes(cfg.c12PathRemainingFraction,{'double'}, ...
        {'scalar','real','finite','>',0,'<=',1});
    if cfg.c12PathGuidedTraining
        approvedPathStart = cfg.startCheckpoint=="Training_Results/SAC/C10/SAC_C10_Agent.mat";
        if cfg.curriculum==13, approvedPathStart=strlength(cfg.startCheckpoint)==0; end
        if cfg.c12PathGuardedResume, approvedPathStart=cfg.startCheckpoint==guardedCheckpoint; end
        assert(any(cfg.curriculum==[12 13]) && cfg.c12Stage=="A" && ...
            approvedPathStart && ...
            ~cfg.c12AdaptiveTransfer && ~cfg.c12ReverseCurriculum && ...
            ~cfg.c12ReverseMultiLevelDiagnostic && ~cfg.c12ADiagnostic && ...
            ~cfg.c12PathGuidedReverseDiagnostic, ...
            'Path-guided training requires its approved complete agent and C12A without other reverse modes.');
        assert(cfg.curriculum==13 || cfg.c12PathGuardedResume || ...
            (isstruct(cfg.c12PathValidationBank) && numel(cfg.c12PathValidationBank)==4), ...
            'SAC:PathValidationBank', ...
            ['Supply the exact existing four-level numerical bank in c12PathValidationBank ' ...
             '(vertcat(diagnostic.pathGuidedReverse.Levels.Bank) or saved config.mat pathBanks).']);
        assert(cfg.seed~=2061,'Training scenario seed must differ from validation seed 2061.');
    end
    if cfg.c12PathGuidedReverseDiagnostic
        assert(cfg.curriculum == 12 && cfg.c12Stage == "A" && cfg.mode == "evaluate" && ...
            cfg.startCheckpoint == "Training_Results/SAC/C10/SAC_C10_Agent.mat" && ...
            ~cfg.c12AdaptiveTransfer && ~cfg.c12ReverseCurriculum && ...
            ~cfg.c12ReverseMultiLevelDiagnostic && ~cfg.c12ADiagnostic && ~cfg.c12PathGuidedTraining, ...
            ['Path-guided diagnostic requires evaluation-only C12A with the complete protected C10 agent ' ...
             'and the other reverse/diagnostic flags disabled.']);
    end
    validateattributes(cfg.c12ReverseDistanceRange,{'double'}, ...
        {'size',[1 2],'real','finite','positive'});
    assert(cfg.c12ReverseDistanceRange(2)>cfg.c12ReverseDistanceRange(1), ...
        'Reverse distance range must be increasing.');
    if cfg.c12ReverseMultiLevelDiagnostic
        assert(cfg.c12ReverseCurriculum && cfg.mode == "evaluate", ...
            'Multi-level reverse diagnostic requires reverse curriculum and evaluation-only mode.');
    end
    if cfg.c12ReverseCurriculum
        assert(cfg.curriculum == 12 && cfg.c12Stage == "A" && ...
            ~cfg.c12AdaptiveTransfer && cfg.startCheckpoint == ...
                "Training_Results/SAC/C10/SAC_C10_Agent.mat", ...
            'Reverse curriculum requires C12A and the complete protected C10 agent, without adaptive transfer.');
        originalBankConfig = "Training_Results/SAC/C12/Run_005/config.mat";
        assert(isscalar(string(cfg.c12ValidationBankConfig)) && ...
            any(string(cfg.c12ValidationBankConfig) == ["",originalBankConfig]), ...
            'Reverse curriculum requires the exact original C12A Run_005 validation bank.');
        cfg.c12ValidationBankConfig = originalBankConfig;
    end
    if cfg.c12AdaptiveTransfer
        assert(cfg.curriculum == 12 && cfg.c12Stage == "A" && ...
            cfg.startCheckpoint == ...
                "Training_Results/SAC/C10/SAC_C10_Agent.mat", ...
            'Adaptive transfer requires C12 stage A and the protected C10 agent.');
        adaptiveBankConfig = "Training_Results/SAC/C12/Run_005/config.mat";
        assert(isscalar(string(cfg.c12ValidationBankConfig)) && ...
            any(string(cfg.c12ValidationBankConfig) == ["",adaptiveBankConfig]), ...
            'Adaptive transfer requires the exact C12A Run_005 validation bank.');
        cfg.c12ValidationBankConfig = adaptiveBankConfig;
    end
    if cfg.c12Stage == "A"
        assert(any(cfg.curriculum == [12 13]), 'Stage A requires curriculum=12 or 13.');
        % Stage-specific defaults; reject conflicting explicit overrides.
        stageDefaults = struct('goalX',[0.12 0.20],'goalY',[-0.05 0.05], ...
            'goalZ',[-0.12 -0.04],'familiarProbability',0.5, ...
            'obstacleWeight',0.10,'obstacleSafetyDistance',0.05);
        stageNames = fieldnames(stageDefaults);
        for i = 1:numel(stageNames)
            name = stageNames{i};
            if ~isfield(overrides,name)
                cfg.(name) = stageDefaults.(name);
            end
            assert(isequal(cfg.(name),stageDefaults.(name)), ...
                'C12A requires its prescribed %s setting.',name);
        end
        assert(cfg.c12AdaptiveTransfer || cfg.c12ReverseCurriculum || ...
            strlength(cfg.c12ValidationBankConfig) == 0, ...
            'C12A requires its own bank; leave c12ValidationBankConfig empty.');
    end
    validateattributes(cfg.c12ADiagnostic, {'logical'}, {'scalar'});
    if cfg.c12ADiagnostic
        assert(cfg.curriculum == 12 && cfg.c12Stage == "A" && ...
            cfg.mode == "evaluate" && cfg.startCheckpoint == ...
                "Training_Results/SAC/C10/SAC_C10_Agent.mat", ...
            'C12A diagnostic requires stage A, evaluation-only mode and the protected C10 agent.');
    end
    validateattributes(cfg.curriculum, {'double'}, ...
        {'scalar', 'integer', 'positive'});
    validateattributes(cfg.maxEpisodes, {'double'}, ...
        {'scalar', 'integer', 'positive'});
    validateattributes(cfg.evaluateEvery, {'double'}, ...
        {'scalar', 'integer', 'positive'});
    validateattributes(cfg.seed, {'double'}, ...
        {'scalar', 'integer', 'nonnegative', '<=', 2^32-1});
    validateattributes(cfg.maxTrainingSteps,{'double'}, ...
        {'scalar','integer','positive','finite'});
    validateattributes(cfg.extraGoals, {'double'}, {'ncols', 3, 'finite'});
    validateattributes(cfg.balancedEvaluation, {'logical'}, {'scalar'});
    validateattributes(cfg.obstacleSafetyDistance, {'double'}, ...
        {'scalar','real','finite','positive'});
    validateattributes(cfg.obstacleWeight, {'double'}, ...
        {'scalar','real','finite','nonnegative'});
    assert(cfg.c12AdaptiveTransfer || cfg.c12ReverseCurriculum || ...
        (isscalar(string(cfg.c12ValidationBankConfig)) && ...
        any(string(cfg.c12ValidationBankConfig) == ["", ...
            "Training_Results/SAC/C12/Run_001/config.mat"])), ...
        'C12 bank override must be empty or the original Run_001 config.mat.');
   if any(cfg.curriculum == [7 8])
    
        assert(strlength(cfg.startCheckpoint) > 0 && ...
            isempty(cfg.actorLearnRate) && ...
            isempty(cfg.fixedEntropyWeight), ...
            'C07/C08 require a full checkpoint and empty learning-rate/entropy overrides.');
    
    elseif cfg.curriculum == 9
    
        assert(strlength(cfg.startCheckpoint) == 0, ...
            'C09 requires a fresh agent.');
    
        assert(isempty(cfg.actorLearnRate) && ...
            isempty(cfg.fixedEntropyWeight), ...
            'C09 uses its own initialization settings.');
        elseif cfg.curriculum == 10
        
            assert(cfg.startCheckpoint == ...
                "Training_Results/SAC/C09/SAC_C09_Agent.mat", ...
                'C10 must start from the validated C09 agent.');
        
            assert(isempty(cfg.actorLearnRate) && ...
                   isempty(cfg.fixedEntropyWeight), ...
                'C10 must preserve the C09 learning state.');
            
    elseif any(cfg.curriculum == [11 12])

    allowedCheckpoints = "Training_Results/SAC/C10/SAC_C10_Agent.mat";
    if cfg.curriculum == 12
        allowedCheckpoints(end+1) = ...
            "Training_Results/SAC/C12/Run_001/checkpoints/Evaluation_000022.mat";
    end
    if cfg.c12PathGuardedResume, allowedCheckpoints(end+1)=guardedCheckpoint; end
    assert(any(cfg.startCheckpoint == allowedCheckpoints), ...
        'C11/C12 starting checkpoint is not an approved continuation source.');

    assert(isempty(cfg.actorLearnRate) && ...
           isempty(cfg.fixedEntropyWeight), ...
        'C11/C12 must preserve the loaded agent learning state.');
    end

    %% 3. Set project paths and reproducible random seed
    % Restore the caller's RNG state when this function exits.
    root = fileparts(fileparts(mfilename('fullpath')));
    addpath(root, fullfile(root, 'Scripts'));

    if cfg.c12PathGuardedResume
        guardedBankSource = fullfile(root,'Training_Results/SAC/C12/Run_007/config.mat');
        assert(isfile(guardedBankSource),'SAC:PathValidationBank','Missing exact Run_007 config.mat.');
        savedGuardBank = load(guardedBankSource,'pathBanks');
        assert(isfield(savedGuardBank,'pathBanks') && isstruct(savedGuardBank.pathBanks) && ...
            numel(savedGuardBank.pathBanks)==4,'SAC:PathValidationBank', ...
            'Run_007 config.mat must contain the original complete pathBanks. No regeneration is permitted.');
        if ~isempty(cfg.c12PathValidationBank)
            assert(isequaln(cfg.c12PathValidationBank(:),savedGuardBank.pathBanks(:)), ...
                'SAC:PathValidationBank','Supplied bank differs from the exact Run_007 bank.');
        end
        cfg.c12PathValidationBank = savedGuardBank.pathBanks;
    end

    if cfg.curriculum == 13
        c13BankSource = fullfile(root,'Training_Results/SAC/C12/Run_007/config.mat');
        assert(isfile(c13BankSource),'SAC:PathValidationBank','Missing exact Run_007 config.mat.');
        savedC13Bank = load(c13BankSource,'pathBanks'); % Numerical scenarios ONLY.
        assert(isfield(savedC13Bank,'pathBanks') && isstruct(savedC13Bank.pathBanks) && ...
            numel(savedC13Bank.pathBanks)==4,'SAC:PathValidationBank', ...
            'C13 requires the existing complete four-level bank; regeneration is forbidden.');
        if ~isempty(cfg.c12PathValidationBank)
            assert(isequaln(cfg.c12PathValidationBank(:),savedC13Bank.pathBanks(:)), ...
                'SAC:PathValidationBank','Supplied bank differs from the exact Run_007 bank.');
        end
        cfg.c12PathValidationBank = savedC13Bank.pathBanks;
    end

    if cfg.c13UseC09Hyperparameters
        % Read configuration only, never a saved agent/replay/optimizer state.
        comparisonConfigSource = fullfile(root, ...
            'Training_Results/SAC/C13_LinkClearance/Run_001/config.mat');
        assert(isfile(comparisonConfigSource),'SAC:C13Comparison','Missing original 21-input C13 config.mat.');
        comparison = load(comparisonConfigSource,'cfg');
        assert(isfield(comparison,'cfg') && comparison.cfg.curriculum==13 && ...
            comparison.cfg.c13LinkClearanceObservations && ...
            comparison.cfg.maxTrainingSteps==200000 && comparison.cfg.evaluateEvery==100 && ...
            strlength(comparison.cfg.startCheckpoint)==0, ...
            'SAC:C13Comparison','Expected the original fresh 21-input, 200000-step C13 configuration.');
        assert(~isfield(comparison.cfg,'c13UseC09Hyperparameters') || ...
            ~comparison.cfg.c13UseC09Hyperparameters,'SAC:C13Comparison', ...
            'The comparison source must be the original C13 hyperparameter configuration.');
        comparisonSeed = comparison.cfg.seed;
        validateattributes(comparisonSeed,{'double'}, ...
            {'scalar','integer','nonnegative','<=',2^32-1});
        assert(~isfield(overrides,'seed') || cfg.seed==comparisonSeed, ...
            'SAC:C13Comparison','Controlled comparison must preserve the original Run_001 seed.');
        assert(comparisonSeed~=2061,'SAC:C13Comparison','Training and validation seeds must differ.');
        cfg.seed = comparisonSeed;
        cfg.c13Comparison = struct('ConfigurationSource',string(comparisonConfigSource), ...
            'ConfigurationSHA256',fileHash(comparisonConfigSource),'Seed',comparisonSeed, ...
            'AgentLoaded',false);
    end

    before = rng;
    guard = onCleanup(@() rng(before));
    rng(cfg.seed, 'twister');
    initialRng = rng;

    %% 4. Construct the reaching environment and record provenance
    [env, base] = SAC_Environment("build", cfg);

    if cfg.c12ExpertDemonstrationDiagnostic
        % This exit precedes every load(...,'agent'), replay insertion and file
        % write. The diagnostic has no protected agent object to modify.
        result = struct('config',cfg,'trainingStarted',false,'runDirectory',"");
        result.expertDemonstrations = environment.diagnoseExpertDemonstrations(base,env);
        result.provenance = struct('configurationSource',string(expertConfigSource), ...
            'configurationSHA256',fileHash(expertConfigSource),'sourceHashes',sourceHashes(root), ...
            'rewardParameters',base.params.reward,'ProtectedAgentLoaded',false);
        return;
    end

    provenance = struct( ...
        'sourceCommit', "unknown", ...
        'checkpoint', cfg.startCheckpoint, ...
        'checkpointSHA256', "", ...
        'matlabVersion', string(version), ...
        'toolboxes', ver, ...
        'sourceHashes', sourceHashes(root));
    provenance.rewardParameters = base.params.reward;
    if cfg.c12ExpertDemonstrations
        provenance.expertDemonstrations = struct('ConfigurationSource',string(expertConfigSource), ...
            'ConfigurationSHA256',fileHash(expertConfigSource), ...
            'Method',"Successful RRT suffix rollouts only after failed active P50 attempts", ...
            'Integration',"EpisodeFinishedFcn queues; next ResetFcn/post-train appends via public replay APIs");
    end

    [status, revision] = system(sprintf('git -C "%s" rev-parse HEAD', root));
    if status == 0
        provenance.sourceCommit = string(strtrim(revision));
    end

    %% 5. Load the previous agent, or initialize a new SAC agent
    % Curriculum continuation loads the entire saved agent, including
    % replay, optimizer and target-network state. Adaptive transfer instead
    % constructs a new agent from the trained actor and both trained critics.
    if strlength(cfg.startCheckpoint) > 0
        path = fullfile(root, cfg.startCheckpoint);
        assert(isfile(path), 'SAC:Checkpoint', 'Missing checkpoint: %s', path);

        loaded = load(path, 'agent');
        assert(isfield(loaded, 'agent') && isa(loaded.agent, 'rl.agent.rlSACAgent'), ...
            'Checkpoint must contain an rlSACAgent variable named agent.');

        agent = loaded.agent;
        provenance.checkpointSHA256 = fileHash(path);
        verifyAgent(agent, env);
        if cfg.c12AdaptiveTransfer
            [agent, transfer] = reconstructC12AdaptiveAgent(agent);
            transfer.sourceCheckpoint = cfg.startCheckpoint;
            transfer.sourceCheckpointSHA256 = provenance.checkpointSHA256;
            provenance.adaptiveTransfer = transfer;
        end
    else
        % Both C09 and opt-in C13 use the SAME actual options implementation.
        [options,init] = freshSACSettings(cfg.curriculum,cfg.c13UseC09Hyperparameters);
        if cfg.c13UseC09Hyperparameters
            % Compare every public option, including nested optimizer settings
            % and unoverridden toolbox values, against the actual C09 builder.
            % Restore RNG even if an options constructor consumes randomness.
            referenceRng = rng;
            referenceRngGuard = onCleanup(@() rng(referenceRng));
            [c09Options,c09Init] = freshSACSettings(9,false);
            c09Snapshot = publicOptionSnapshot(c09Options);
            c09InitSnapshot = publicOptionSnapshot(c09Init);
            assert(isequaln(publicOptionSnapshot(options),c09Snapshot) && ...
                isequaln(publicOptionSnapshot(init),c09InitSnapshot), ...
                'SAC:C09Hyperparameters','C13 settings differ from the actual C09 fresh-agent implementation.');
            clear referenceRngGuard;
            cfg.c09HyperparameterReference = struct('Source',"SAC_Experiment/freshSACSettings(9,false)", ...
                'AgentOptions',c09Snapshot,'InitializationOptions',c09InitSnapshot, ...
                'AllPublicSettingsMatch',true);
        end
        agent = rlSACAgent(getObservationInfo(env), getActionInfo(env), ...
            init, options);
        if cfg.curriculum==13
            assert(agent.ExperienceBuffer.Length==0,'SAC:C13Replay','C13 must start with empty replay.');
            assert(isequal(getObservationInfo(agent).Dimension, ...
                [14+7*double(cfg.c13LinkClearanceObservations) 1]) && ...
                isequal(getActionInfo(agent).Dimension,[7 1]), ...
                'SAC:C13Interface','Fresh C13 agent has incorrect observation/action dimensions.');
            provenance.freshInitialization = struct('AgentLoaded',false,'ReplayLength',0, ...
                'OptimizerState',"Fresh constructor state",'DemonstrationsEnabled',false, ...
                'ExternalTrainingActions',false);
        end
    end

    % Optional fixed-entropy experiment.
% Rebuild the agent to initialize the specified entropy coefficient.
if ~isempty(cfg.fixedEntropyWeight)

    validateattributes(cfg.fixedEntropyWeight,{'double'}, ...
        {'scalar','real','finite','positive'});

    sourceAgent = agent;
    opts = sourceAgent.AgentOptions;

    opts.EntropyWeightOptions.EntropyWeight = cfg.fixedEntropyWeight;
    opts.EntropyWeightOptions.LearnRate = 1e-8;

    % Preserve C04 actor and critic network weights.
    agent = rlSACAgent( ...
        getActor(sourceAgent), ...
        getCritic(sourceAgent), ...
        opts);

    % Retain the existing replay experiences.
    agent.ExperienceBuffer = sourceAgent.ExperienceBuffer;

    assert(agent.ExperienceBuffer.Length == ...
        sourceAgent.ExperienceBuffer.Length, ...
        'Replay buffer was not preserved.');

    fprintf('\n=== FIXED ENTROPY EXPERIMENT ===\n');
    fprintf('Entropy coefficient: %.4f\n', ...
        agent.AgentOptions.EntropyWeightOptions.EntropyWeight);
    fprintf('Entropy learning rate: %.2e\n', ...
    agent.AgentOptions.EntropyWeightOptions.LearnRate);
    fprintf('Replay experiences: %d\n', ...
        agent.ExperienceBuffer.Length);
end

    if ~isempty(cfg.actorLearnRate)
    validateattributes(cfg.actorLearnRate,{'double'}, ...
        {'scalar','real','finite','positive'});

    agent.AgentOptions.ActorOptimizerOptions.LearnRate = ...
        cfg.actorLearnRate;
    end

    cfg.agentOptions = agent.AgentOptions;
    if cfg.curriculum==13
        cfg.agentInitializationOptions = init;
        cfg.effectiveSACHyperparameters = struct( ...
            'UseC09Hyperparameters',cfg.c13UseC09Hyperparameters, ...
            'Seed',cfg.seed,'ObservationDimension',getObservationInfo(agent).Dimension, ...
            'ActionDimension',getActionInfo(agent).Dimension, ...
            'AgentOptions',publicOptionSnapshot(agent.AgentOptions), ...
            'InitializationOptions',publicOptionSnapshot(init));
        entropyTarget = agent.AgentOptions.EntropyWeightOptions.TargetEntropy;
        if isempty(entropyTarget)
            % C09 leaves this automatic: documented continuous SAC target -A.
            % https://www.mathworks.com/help/releases/R2025b/reinforcement-learning/ref/rl.option.rlsacagentoptions.html
            entropyTarget = -prod(getActionInfo(agent).Dimension);
        end
        cfg.effectiveSACHyperparameters.EffectiveTargetEntropy = entropyTarget;
        if cfg.c13UseC09Hyperparameters
            effectiveOptions = agent.AgentOptions;
            assert(effectiveOptions.ActorOptimizerOptions.LearnRate==3e-6 && ...
                all([effectiveOptions.CriticOptimizerOptions.LearnRate]==3e-5) && ...
                effectiveOptions.EntropyWeightOptions.EntropyWeight==0.01 && ...
                effectiveOptions.EntropyWeightOptions.LearnRate==1e-8 && entropyTarget==-7, ...
                'SAC:C09Hyperparameters','Effective C13 settings do not match the requested C09 configuration.');
        end
        fprintf('\n=== EFFECTIVE C13 SAC SETTINGS (BEFORE BASELINE EVALUATION) ===\n');
        printOptionSnapshot(cfg.effectiveSACHyperparameters,"SAC");
        if cfg.c13UseC09Hyperparameters
            fprintf('All public SAC/initialization options match the actual C09 builder.\n');
            fprintf('Comparison seed %d from %s (configuration only; no agent loaded).\n', ...
                cfg.seed,cfg.c13Comparison.ConfigurationSource);
        end
    end
    if isfield(base,'expertCoordinator')
        base.expertCoordinator.configure(agent,base);
    end

    if cfg.c12PathGuidedTraining
        pathBanks = cfg.c12PathValidationBank(:);
        validatePathValidationBank(pathBanks,base);
        provenance.pathGuidedSampling = struct('ValidationBankSource',"Provided numerical bank", ...
            'ValidationSeed',2061,'TrainingSeed',cfg.seed,'MaxCandidatesPerEpisode',50, ...
            'RemainingFraction',cfg.c12PathRemainingFraction,'RetentionProbability',0.5);
        if cfg.curriculum==13
            provenance.pathGuidedSampling.ValidationBankSource = string(c13BankSource);
            provenance.pathGuidedSampling.RetentionProbability = 0.25;
            provenance.c13 = struct('ValidationBankSHA256',fileHash(c13BankSource), ...
                'Categories',["P25Active","P25Inactive","WorkspaceFixed","WorkspaceRandom"], ...
                'Probabilities',[0.50 0.25 0.125 0.125], ...
                'InteractionLimit',200000,'EvaluationFrequency',100, ...
                'ReachingEligibilityCounts',[114 108],'ReachingBenchmarkCounts',[120 120], ...
                'SelectionMetric',"P25ActiveRate",'AutomaticProgression',false, ...
                'RRTUse',"Scenario generation and initial-state selection only");
            provenance.c13.LinkClearanceObservations = cfg.c13LinkClearanceObservations;
            provenance.c13.UseC09Hyperparameters = cfg.c13UseC09Hyperparameters;
            provenance.c13.ObservationDimension = 14+7*double(cfg.c13LinkClearanceObservations);
            if cfg.c13LinkClearanceObservations
                provenance.c13.LinkClearanceMapping = base.params.linkClearanceMapping;
            end
        end
        if cfg.c12PathGuardedResume
            provenance.pathGuidedSampling.ValidationBankSource = string(guardedBankSource);
            provenance.pathGuidedSampling.RetentionProbability = 0.25;
            provenance.pathGuardedResume = struct('ValidationBankSHA256',fileHash(guardedBankSource), ...
                'Categories',["P50Active","P50Inactive","WorkspaceInactive"], ...
                'Probabilities',[0.50 0.25 0.25],'InteractionLimit',cfg.maxTrainingSteps, ...
                'EvaluationFrequency',50,'EligibilityCounts',[114 108 38], ...
                'SuccessTargetCount',38,'LowRetentionFraction',0.80,'ConsecutiveLowEvaluations',2, ...
                'ReportedSourceCounts',struct('P50Active',24,'Fixed',120,'Random',118,'P50Inactive',40));
        end
    end

    if cfg.c12PathGuidedReverseDiagnostic
        % No long random walks, original-bank benchmarks, training or writes.
        % RRT is used solely to generate scenarios and select initial states.
        result = struct('config',cfg,'provenance',provenance, ...
            'baseline',struct(),'trainingStarted',false,'runDirectory',"");
        result.pathGuidedReverse = evaluateC12PathGuidedReverse(agent,base);
        return;
    end

    if cfg.c12ReverseMultiLevelDiagnostic
        % Return before Run_005 loading, single-band evaluation, independent
        % benchmarks or any training/file-write branch. Agent remains C10.
        result = struct('config',cfg,'provenance',provenance, ...
            'baseline',struct(),'trainingStarted',false,'runDirectory',"");
        result.reverseLevels = evaluateC12ReverseLevels(agent,base);
        return;
    end

    % Adaptive/reverse C12A replay Run_005 verbatim; other banks are unchanged.
    if cfg.curriculum == 12 && ~cfg.c12PathGuidedTraining
        if cfg.c12Stage == "A" && ~cfg.c12AdaptiveTransfer && ~cfg.c12ReverseCurriculum
            c12Bank = buildC12ValidationBank(base);
        elseif strlength(cfg.c12ValidationBankConfig) > 0 || cfg.startCheckpoint == ...
                "Training_Results/SAC/C12/Run_001/checkpoints/Evaluation_000022.mat"
            if strlength(cfg.c12ValidationBankConfig) > 0
                bankConfig = fullfile(root,cfg.c12ValidationBankConfig);
            else
                sourceRun = fileparts(fileparts(fullfile(root,cfg.startCheckpoint)));
                bankConfig = fullfile(sourceRun,'config.mat');
            end
            assert(isfile(bankConfig), ...
                'Missing original C12 validation-bank configuration: %s',bankConfig);
            savedBank = load(bankConfig,'c12Bank');
            assert(isfield(savedBank,'c12Bank') && ...
                isstruct(savedBank.c12Bank) && isscalar(savedBank.c12Bank) && ...
                all(isfield(savedBank.c12Bank,{'InitialQ','InitialPositions', ...
                    'AbsoluteTargets','ObstacleCenters','ObstacleRadii','RRTRouteSteps'})), ...
                'Original C12 configuration must contain the complete c12Bank.');
            c12Bank = savedBank.c12Bank;
            assert(isequal(size(c12Bank.InitialQ),[80 numel(base.q)]) && ...
                isequal(size(c12Bank.InitialPositions),[80 3]) && ...
                isequal(size(c12Bank.AbsoluteTargets),[80 3]) && ...
                isequal(size(c12Bank.ObstacleCenters),[80 3]) && ...
                isequal(size(c12Bank.ObstacleRadii),[80 1]) && ...
                isequal(size(c12Bank.RRTRouteSteps),[80 1]), ...
                'Original C12 validation bank must contain all 80 scenarios.');
            provenance.validationBankSource = string(bankConfig);
            provenance.validationBankSHA256 = fileHash(bankConfig);
            if cfg.c12AdaptiveTransfer || cfg.c12ReverseCurriculum
                assert(isfield(c12Bank,'Stage') && ...
                    isscalar(string(c12Bank.Stage)) && string(c12Bank.Stage) == "A" && ...
                    all(c12Bank.ObstacleRadii == 0.02), ...
                    'Run_005 must contain the saved 80-scenario C12A bank.');
            end
        else
            c12Bank = buildC12ValidationBank(base);
        end
    end

    if cfg.c12ReverseCurriculum
        reverseBank = buildC12ValidationBank(base,true,cfg.c12ReverseDistanceRange);
        % Protected C10 is evaluated before any training or optimizer changes.
        reverseReport = evaluateC12ReverseCurriculum(agent,base,reverseBank,c12Bank);
        if cfg.c12ADiagnostic
            result = struct('config',cfg,'provenance',provenance, ...
                'baseline',struct(),'trainingStarted',false,'runDirectory',"");
            result.c12Bank = c12Bank;
            result.reverseBank = reverseBank;
            result.reverseCurriculum = reverseReport;
            return;
        end
    end

    % Diagnostic-only exit: no regular benchmarks, 300-case preflight or writes.
    if cfg.c12ADiagnostic
        result = struct('config',cfg,'provenance',provenance, ...
            'baseline',struct(),'trainingStarted',false,'runDirectory',"");
        result.c12Bank = c12Bank;
        result.diagnosticC12A = evaluateC12ADiagnostic(agent,base,c12Bank);
        return;
    end

    %% 6. Always evaluate the policy before deciding whether to train
    % The 14-target local benchmark is the historical regression set.
    % The 25-target workspace grid is reconstructed from saved results.
    % extraGoals allows measuring a proposed new curriculum boundary.
    [~, ~, local] = evaluateTargets(agent, base, benchmarkGoals("local"));
    [~, ~, workspace] = evaluateTargets(agent, base, benchmarkGoals("workspace"));
    [~, ~, extra] = evaluateTargets(agent, base, cfg.extraGoals);

    baseline = struct('local', local, 'workspace', workspace, 'extra', extra);
    % C07 requires balanced results for checkpoint selection.
    if cfg.curriculum == 7 || cfg.balancedEvaluation
        baseline.balanced = evaluateBalancedWorkspace(agent, base, workspace);
    end
   if any(cfg.curriculum == [8 9])
    
        baseline.c08 = evaluateC08(agent,base);
    
    elseif cfg.curriculum == 10

        baseline.c10 = evaluateC10(agent,base);
    
    elseif cfg.curriculum == 11
    
        baseline.c11 = evaluateC11(agent,base);

    elseif cfg.c12PathGuidedTraining
        baseline.pathTraining = evaluatePathGuidedTraining(agent,base,pathBanks);

    elseif cfg.curriculum == 12
        baseline.c12 = evaluateC12(agent,base,c12Bank);
        if cfg.c12Stage == "full"
            inactiveBank = c12Bank;
            inactiveBank.ObstacleCenters = repmat( ...
                base.obstacle.Pose(1:3,4).',80,1);
            [inactiveRate,~,inactiveData] = evaluateTargets( ...
                agent,base,c12Bank.AbsoluteTargets-base.pEE.',[],inactiveBank);
            baseline.c12.InactiveRate = inactiveRate;
            baseline.c12.Inactive = inactiveData;
            baseline.c12.InactiveSummary = summarizeC12Rollouts( ...
                inactiveData,"Starting policy matched starts/targets, inactive sphere");
        end
    
    end
    result = struct( ...
        'config', cfg, ...
        'provenance', provenance, ...
        'baseline', baseline, ...
        'trainingStarted', false, ...
        'runDirectory', "");
    if cfg.c12PathGuidedTraining, result.pathBanks = pathBanks; end
    if cfg.c12PathGuardedResume
        result.guardPreflight = environment.PathGuardedResumeControl.assess(baseline.pathTraining);
    end
    if cfg.c12ReverseCurriculum
        result.reverseBank = reverseBank;
        result.reverseCurriculum = reverseReport;
    end

    fprintf('Local: %d/14; reconstructed workspace: %d/25\n', ...
        sum(local.Success), sum(workspace.Success));

    % Evaluation mode is read-only: stop here without training or saving.
    if cfg.mode == "evaluate"
        if cfg.curriculum == 12 && ~cfg.c12PathGuidedTraining
            result.c12Bank = c12Bank;
            result.preflightC12 = evaluateC11(agent,base,300,2042,2043,true);
            result.preflightC12.TargetSeed = 2042;
            result.preflightC12.StartSeed = 2043;
            result.preflightC12.Summary = summarizeC12Rollouts( ...
                result.preflightC12.Random,"Starting policy independent randomized-start preflight");
        end
        return;
    end

    %% 7. Prepare a new, uniquely named training run
    if cfg.c12PathGuardedResume
        assert(environment.PathGuardedResumeControl.isEligible(baseline.pathTraining), ...
            'SAC:GuardPreflight','Starting checkpoint failed guarded retention requirements; training was not started.');
    end
    % requireBaselineSuccess=false bypasses historical starting-policy checks.
    % Guarded preflight and best-checkpoint eligibility cannot be bypassed.
   if cfg.curriculum == 11 && cfg.requireBaselineSuccess

        assert(sum(baseline.c11.Fixed.Success)>=114, ...
            'C11 starting agent failed C10 retention.');
    
    elseif cfg.curriculum == 10 && cfg.requireBaselineSuccess

        assert(sum(baseline.c10.Familiar.Success)>=72, ...
            'C10 starting agent failed C09 retention.');
    
    elseif cfg.curriculum == 7 && cfg.requireBaselineSuccess
        % Optionally enforce local retention for the C07 starting policy.
        assert(sum(local.Success) >= 12, 'SAC:Regression', ...
            'C07 starting policy must retain at least 12/14 local successes.');
    elseif strlength(cfg.startCheckpoint) > 0 && cfg.requireBaselineSuccess
        assert(all(local.Success), 'SAC:Regression', ...
            'Starting policy failed the 14-target regression.');
    end

    % Training begins only when mode="train" has been explicitly requested.
    parent = fullfile(root, 'Training_Results', 'SAC', ...
        sprintf('C%02d', cfg.curriculum));
    if cfg.c13LinkClearanceObservations
        parent = fullfile(root,'Training_Results','SAC','C13_LinkClearance');
    end
    if cfg.c12ExpertDemonstrations
        parent = fullfile(root,'Training_Results','SAC','C12_ExpertDemonstrations');
    end
    runDirectory = reserveRun(parent);
    mkdir(fullfile(runDirectory, 'checkpoints'));

    guardControl = [];
    if cfg.c12PathGuardedResume
        guardControl = environment.PathGuardedResumeControl( ...
            runDirectory,cfg.maxTrainingSteps,base.pathTrainingTracker);
        % R2025b supported constructor API: custom criteria receive trainingStats
        % and return a logical stop flag. No exceptions/UI manipulation to stop.
        trainingOptions = rlTrainingOptions( ...
            MaxEpisodes=cfg.maxTrainingSteps,MaxStepsPerEpisode=400, ...
            StopTrainingCriteria="Custom", ...
            StopTrainingValue=@(trainingStats) guardControl.shouldStop(trainingStats), ...
            SaveAgentCriteria="None",UseParallel=false,StopOnError="on", ...
            ScoreAveragingWindowLength=5,Plots="training-progress",Verbose=true);
    else
        trainingOptions = rlTrainingOptions( ...
        MaxEpisodes=cfg.maxEpisodes, ...
        MaxStepsPerEpisode=400, ...
        StopTrainingCriteria="None", ...
        SaveAgentCriteria="None", ...
        UseParallel=false, ...
        StopOnError="on", ...
        ScoreAveragingWindowLength=5, ...
        Plots="training-progress", ...
        Verbose=false);
    end

    % C08 uses an environment-interaction budget.
    if any(cfg.curriculum == [8 9 10 11 12 13]) && ~cfg.c12PathGuardedResume
    
        trainingOptions.MaxEpisodes = cfg.maxTrainingSteps;
    
        trainingOptions.StopTrainingCriteria = ...
            "GlobalStepCount";
    
        trainingOptions.StopTrainingValue = ...
            cfg.maxTrainingSteps;
    
    end

    if cfg.curriculum==13, trainingOptions.Verbose=true; end

    trainingRng = rng;
    save(fullfile(runDirectory, 'config.mat'), ...
        'cfg', 'provenance', 'initialRng', 'trainingRng', ...
        'trainingOptions', '-v7.3');
    if cfg.c12PathGuidedTraining
        % Preserve the supplied arrays exactly and reuse these values at all
        % checkpoints. They are never passed to the training reset callback.
        save(fullfile(runDirectory,'config.mat'),'pathBanks','-append');
    elseif cfg.curriculum == 12
        save(fullfile(runDirectory, 'config.mat'), 'c12Bank', '-append');
        if cfg.c12ReverseCurriculum
            save(fullfile(runDirectory,'config.mat'),'reverseBank','-append');
            save(fullfile(runDirectory,'reverse_baseline.mat'),'reverseReport','-v7.3');
        end
    end
    save(fullfile(runDirectory, 'starting.mat'), ...
        'agent', 'baseline', '-v7.3');
    if cfg.c12PathGuardedResume
        % Include and protect the complete starting checkpoint before any update.
        guardControl.observe(agent,baseline.pathTraining,"starting.mat",false);
    end
    expertLogger = [];
    if cfg.c12ExpertDemonstrations
        assert(~trainingOptions.UseParallel,'SAC:ExpertIntegrationUnsupported', ...
            'Expert replay insertion is supported only with serial single-agent training.');
        expertLogger = rlDataLogger();
        expertLogger.LoggingOptions.LoggingDirectory = fullfile(runDirectory,'expert_logs');
        expertLogger.LoggingOptions.Version = "-v7.3";
        expertLogger.EpisodeFinishedFcn = @(data) base.expertCoordinator.episodeFinished(data);
    end

    %% 8. Train SAC and periodically save full checkpoints
    % Path-guided training evaluates the supplied four-level banks plus reaching
    % retention. Other reverse modes retain their original-bank evaluator.
   if cfg.c12PathGuidedTraining
        evaluator = rlCustomEvaluator( ...
            @(a,e,info) periodicEvaluationPathGuided( ...
                a,e,info,base,runDirectory,pathBanks,guardControl), ...
            EvaluationFrequency=cfg.evaluateEvery);
    elseif cfg.curriculum == 12
        evaluator = rlCustomEvaluator( ...
            @(a,e,info) periodicEvaluationC12( ...
                a,e,info,base,runDirectory,c12Bank), ...
            EvaluationFrequency=cfg.evaluateEvery);

    elseif cfg.curriculum == 11

    evaluator = rlCustomEvaluator( ...
        @(a,e,info) periodicEvaluationC11( ...
            a,e,info,base,runDirectory), ...
        EvaluationFrequency=cfg.evaluateEvery);

    elseif cfg.curriculum == 10

        evaluator = rlCustomEvaluator( ...
            @(a,e,info) periodicEvaluationC10( ...
                a,e,info,base,runDirectory), ...
            EvaluationFrequency=cfg.evaluateEvery);
    
    elseif any(cfg.curriculum == [8 9])
    
        evaluator = rlCustomEvaluator( ...
            @(a,e,info) periodicEvaluationC08( ...
                a,e,info,base,runDirectory), ...
            EvaluationFrequency=cfg.evaluateEvery);
    
    else
    
        evaluator = rlCustomEvaluator( ...
            @(a,e,info) periodicEvaluation( ...
                a,e,info,base,runDirectory,cfg), ...
            EvaluationFrequency=cfg.evaluateEvery);
    
    end

    if cfg.c12PathGuidedTraining
        if cfg.c12PathGuardedResume || cfg.curriculum==13
            base.pathTrainingTracker.begin(cfg.maxTrainingSteps);
        else
            base.pathTrainingTracker.begin();
        end
    end
    if cfg.c12ExpertDemonstrations, base.expertCoordinator.enable(); end
    try
        if cfg.c12PathGuardedResume && guardControl.shouldStop(struct())
            trainingStatistics = struct('TrainingSkipped',true,'Reason',guardControl.snapshot());
        elseif cfg.c12ExpertDemonstrations
            trainingStatistics = train(agent,env,trainingOptions,Evaluator=evaluator,Logger=expertLogger);
        else
            trainingStatistics = train(agent, env, trainingOptions, Evaluator=evaluator);
        end
        if cfg.c12ExpertDemonstrations
            base.expertCoordinator.finishTraining(); % Flush only after the learner has returned.
        end
    catch cause
        if cfg.c12PathGuidedTraining
            trainingOutcomes = base.pathTrainingTracker.snapshot();
            interruptedRng = rng;
            failureReport = string(getReport(cause,'extended','hyperlinks','off'));
            save(fullfile(runDirectory,'interrupted.mat'), ...
                'agent','trainingOutcomes','interruptedRng','failureReport','-v7.3');
            if cfg.curriculum==13, saveC13TrainingStatistics(runDirectory,trainingOutcomes); end
            if cfg.c12PathGuardedResume
                guardState = guardControl.snapshot();
                save(fullfile(runDirectory,'interrupted.mat'),'guardState','-append');
            end
            if cfg.c12ExpertDemonstrations
                base.expertCoordinator.abort();
                expertDemonstrations = base.expertCoordinator.snapshot();
                save(fullfile(runDirectory,'interrupted.mat'),'expertDemonstrations','-append');
            end
        end
        rethrow(cause);
    end

    finalRng = rng;
    save(fullfile(runDirectory, 'final.mat'), ...
        'agent', 'trainingStatistics', 'finalRng', '-v7.3');
    if cfg.c12PathGuidedTraining
        trainingOutcomes = base.pathTrainingTracker.snapshot();
        save(fullfile(runDirectory,'final.mat'),'trainingOutcomes','-append');
        if cfg.curriculum==13, saveC13TrainingStatistics(runDirectory,trainingOutcomes); end
    end
    if cfg.c12ExpertDemonstrations
        expertDemonstrations = base.expertCoordinator.snapshot();
        save(fullfile(runDirectory,'final.mat'),'expertDemonstrations','-append');
    end
    if cfg.c12PathGuardedResume
        guardControl.shouldStop(struct()); % Record a budget stop even at an episode-limit boundary.
        guardState = guardControl.snapshot();
        save(fullfile(runDirectory,'final.mat'),'guardState','-append');
    end

    %% 9. Select and save the best checkpoint, retaining every snapshot
   if any(cfg.curriculum == [10 11 12 13])

        if cfg.c12PathGuardedResume
            result = selectWorkspaceCheckpoint(agent,base,baseline,runDirectory,result,[],guardControl);
        elseif cfg.c12PathGuidedTraining
            result = selectWorkspaceCheckpoint(agent,base,baseline,runDirectory,result);
        elseif cfg.curriculum == 12
            result = selectWorkspaceCheckpoint( ...
                agent,base,baseline,runDirectory,result,c12Bank);
        else
            result = selectWorkspaceCheckpoint( ...
                agent,base,baseline,runDirectory,result);
        end
    
        return;
    
    end
    % C08: maximize XYZ success, subject to >=28/35 XY retention.
    % C07: maximize mean negative/positive Y success, subject to >=12/14 local.
    % Other curricula retain the historical local-only selection rule.
    % Strict improvement retains the starting/earliest snapshot on ties.
    bestRate = mean(local.Success);
    selectionMetric = "local";
    improvementTolerance = 0;
    if cfg.curriculum == 7
        bestRate = baseline.balanced.BalancedRate;
        selectionMetric = "balanced";
        % Treat roundoff in equal side averages as a tie.
        improvementTolerance = 1e-12;
    end
    selected = "starting.mat";
    if any(cfg.curriculum == [8 9])
        selectionMetric = "XYZRate";
        bestRate = -Inf;
        selected = "";
        if sum(baseline.c08.XY.Success) >= 28
            bestRate = baseline.c08.XYZRate;
            selected = "starting.mat";
        end
    end

    checkpoints = dir(fullfile(runDirectory, 'checkpoints', 'Evaluation_*.mat'));
    for i = 1:numel(checkpoints)
        if any(cfg.curriculum == [8 9])
            candidate = load(fullfile(checkpoints(i).folder, checkpoints(i).name), ...
                'c08');
            eligible = sum(candidate.c08.XY.Success) >= 28;
            candidateRate = candidate.c08.XYZRate;
        elseif cfg.curriculum == 7
            candidate = load(fullfile(checkpoints(i).folder, checkpoints(i).name), ...
                'data', 'balancedReport');
            eligible = sum(candidate.data.Success) >= 12;
            candidateRate = candidate.balancedReport.BalancedRate;
        else
            candidate = load(fullfile(checkpoints(i).folder, checkpoints(i).name), ...
                'statistic');
            eligible = true;
            candidateRate = candidate.statistic;
        end
        if eligible && candidateRate > bestRate + improvementTolerance
            bestRate = candidateRate;
            selected = string(fullfile('checkpoints', checkpoints(i).name));
        end
    end

    [finalRate, ~, finalEvaluation] = evaluateTargets( ...
        agent, base, benchmarkGoals("local"));
    finalWorkspaceEvaluation = struct();
    finalBalancedReport = struct();
    finalC08 = struct();
    if any(cfg.curriculum == [8 9])
        finalC08 = evaluateC08(agent,base);
    end
    if cfg.curriculum == 7 || cfg.balancedEvaluation
        [~, ~, finalWorkspaceEvaluation] = evaluateTargets( ...
            agent, base, benchmarkGoals("workspace"));
    end
    if cfg.curriculum == 7 || cfg.balancedEvaluation
        finalBalancedReport = evaluateBalancedWorkspace( ...
            agent, base, finalWorkspaceEvaluation);
    end
    eligible = true;
    candidateRate = finalRate;
    if any(cfg.curriculum == [8 9])
        eligible = sum(finalC08.XY.Success) >= 28;
        candidateRate = finalC08.XYZRate;
    elseif cfg.curriculum == 7
        eligible = sum(finalEvaluation.Success) >= 12;
        candidateRate = finalBalancedReport.BalancedRate;
    end
    if eligible && candidateRate > bestRate + improvementTolerance
        bestRate = candidateRate;
        selected = "final.mat";
    end

    selectionFound = strlength(selected) > 0;
    if any(cfg.curriculum == [8 9]) && ~selectionFound
        bestRate = NaN;
        fprintf('C08: no agent achieved at least 28/35 XY successes; best.mat was not saved.\n');
    else
        chosen = load(fullfile(runDirectory, selected), 'agent');
        finalAgent = agent;
        agent = chosen.agent;
        save(fullfile(runDirectory, 'best.mat'), ...
            'agent', 'bestRate', 'selected', 'selectionMetric', '-v7.3');

        agent = finalAgent; %#ok<NASGU> Keep the final agent after selection.
    end
    save(fullfile(runDirectory, 'results.mat'), ...
        'baseline', 'finalEvaluation', 'selected', 'bestRate', ...
        'provenance', 'selectionMetric', 'finalWorkspaceEvaluation', ...
        'finalBalancedReport', '-v7.3');
    if any(cfg.curriculum == [8 9])
        save(fullfile(runDirectory, 'results.mat'), ...
            'finalC08', 'selectionFound', '-append');
        result.finalC08 = finalC08;
        result.selectionFound = selectionFound;
        result.selected = selected;
        result.bestRate = bestRate;
        result.selectionMetric = selectionMetric;
    end

    result.trainingStarted = true;
    result.runDirectory = string(runDirectory);
end


function result = runC16Continuation(overrides)
%RUNC16CONTINUATION Standard MATLAB SAC, complete C15 final agent, fixed P100 focus.
    controls = struct('curriculum',16,'mode',"evaluate",'seed',2028, ...
        'maxTrainingSteps',100000,'evaluateEvery',250, ...
        'startCheckpoint',"Training_Results/SAC/C15/Run_001/final.mat");
    names = fieldnames(overrides);
    for i = 1:numel(names)
        name = names{i};
        assert(isfield(controls,name),'SAC:C16Configuration','Unknown C16 control: %s',name);
        if strcmp(name,'mode')
            assert(isscalar(string(overrides.mode)) && any(string(overrides.mode)==["evaluate","train"]), ...
                'SAC:C16Configuration','C16 mode must be evaluate or train.');
            controls.mode = string(overrides.mode);
        else
            assert(isequal(overrides.(name),controls.(name)), ...
                'SAC:C16Configuration','C16 requires its prescribed %s.',name);
        end
    end
    root = fileparts(fileparts(mfilename('fullpath')));
    addpath(root,fullfile(root,'Scripts'));
    sourceDirectory = fullfile(root,'Training_Results/SAC/C15/Run_001');
    sourceCheckpoint = fullfile(root,controls.startCheckpoint);
    sourceConfig = fullfile(sourceDirectory,'config.mat');
    sourceFiles = string(fullfile(sourceDirectory, ...
        {'final.mat','config.mat','results.mat','best.mat','protected_best.mat'})).';
    assert(all(isfile(sourceFiles)),'SAC:C16Source', ...
        'C16 requires the exact C15 Run_001 final/config/results/best/protected_best files.');
    sourceFileHashes = strings(size(sourceFiles));
    for i = 1:numel(sourceFiles), sourceFileHashes(i)=fileHash(sourceFiles(i)); end
    inherited = load(sourceConfig,'cfg','envCfg','pathBanks','reachingBank');
    assert(all(isfield(inherited,{'cfg','envCfg','pathBanks','reachingBank'})) && ...
        inherited.cfg.curriculum==15 && inherited.envCfg.curriculum==13 && ...
        inherited.envCfg.c15Continuation && inherited.envCfg.c13LinkClearanceObservations && ...
        inherited.envCfg.c13UseC09Hyperparameters && inherited.envCfg.c12PathGuidedTraining && ...
        ~inherited.envCfg.c12ExpertDemonstrations && ~inherited.envCfg.c12PathGuardedResume && ...
        ~inherited.cfg.agentInitializationOptions.UseRNN, ...
        'SAC:C16Source','Expected the exact autonomous 21-input C15 continuation configuration.');
    pathBanks = inherited.pathBanks(:); reachingBank = inherited.reachingBank;
    assert(isequaln(pathBanks,inherited.envCfg.c12PathValidationBank(:)), ...
        'SAC:C16Source','Saved configuration and numerical validation banks disagree.');
    sourceProtocol = inherited.cfg.c15Continuation;
    assert(string(sourceProtocol.PrimaryPolicy)=="NativeStochastic" && ...
        sourceProtocol.ConfirmationRepetitions==5 && sourceProtocol.ScreeningRepetitions==1 && ...
        isequal(string(sourceProtocol.MonitoredReachingBenchmarks),["Fixed","Random","P25Inactive"]), ...
        'SAC:C16Source','Unexpected C15 policy, confirmation or reaching-monitor configuration.');
    categories = {'P25Active','P50Active','P75Active','P100Active', ...
        'P25Inactive','P50Inactive','P75Inactive','P100Inactive','WorkspaceFixed','WorkspaceRandom'};
    cfg = inherited.cfg;
    cfg.curriculum = 16; cfg.mode = controls.mode; cfg.startCheckpoint = controls.startCheckpoint;
    cfg.seed = controls.seed; cfg.maxTrainingSteps = controls.maxTrainingSteps;
    cfg.maxEpisodes = controls.maxTrainingSteps; cfg.evaluateEvery = controls.evaluateEvery;
    cfg.requireBaselineSuccess = true;
    cfg.c16Continuation = struct('CheckpointSource',string(sourceCheckpoint), ...
        'CheckpointSHA256',sourceFileHashes(1),'ConfigurationSource',string(sourceConfig), ...
        'ConfigurationSHA256',sourceFileHashes(2),'SourceFiles',sourceFiles, ...
        'SourceFileSHA256',sourceFileHashes,'SourceTrainingSeed',inherited.cfg.seed, ...
        'TrainingSeed',2028,'EnvironmentCurriculum',13,'AutomaticProgression',false, ...
        'DedicatedP75Stage',false,'TrainingCategories',{categories}, ...
        'EpisodeProbabilities',[0.05 0.10 0.10 0.25 0.025 0.05 0.05 0.125 0.125 0.125], ...
        'RemainingFractions',[0.25 0.50 0.75 1 0.25 0.50 0.75 1 NaN NaN], ...
        'ResetFunction',"environment.resetC16Episode",'EvaluationFrequency',250, ...
        'EvaluationFrequencyUnit',"Completed autonomous training episodes", ...
        'PrimaryPolicy',"NativeStochastic",'ComparisonPolicy',"NativeDeterministicAtConfirmation", ...
        'ScreeningRepetitions',1,'ConfirmationRepetitions',5, ...
        'EvaluationSeeds',sourceProtocol.EvaluationSeeds, ...
        'SelectionMetric',"NativeStochasticConfirmedP100ActiveRate", ...
        'EligibilityNames',["P25Active","P50Active","P75Active","Fixed","Random"], ...
        'EligibilityRates',[0.90 0.85 0.70 0.95 0.90],'SuccessTargetRate',0.90, ...
        'LowRetentionRate',0.80,'MonitoredReachingBenchmarks',sourceProtocol.MonitoredReachingBenchmarks, ...
        'ExpectedBaselineCounts',[194 174 141 43 600 600], ...
        'PromisingScreenRule',"All retention thresholds and P100 >= protected confirmed best; also confirm any P100 >=90% screen");
    % Only the C16 reset changes. Template and step retain the saved physical
    % environment; prior C13/C14/C15 reset/training implementations are untouched.
    envCfg = inherited.envCfg;
    envCfg.mode = cfg.mode; envCfg.seed = cfg.seed;
    envCfg.maxTrainingSteps = cfg.maxTrainingSteps; envCfg.evaluateEvery = cfg.evaluateEvery;
    previousRng = rng; rngGuard = onCleanup(@() rng(previousRng)); %#ok<NASGU>
    rng(cfg.seed,'twister'); initialRng = rng;
    runDirectory = "";
    if cfg.mode=="train"
        runDirectory = string(reserveRun(fullfile(root,'Training_Results','SAC','C16')));
        mkdir(fullfile(runDirectory,'checkpoints'));
        for name = ["protected_start.mat","starting.mat"]
            destination = fullfile(runDirectory,name);
            assert(~isfile(destination),'SAC:C16Protection','Refusing to overwrite a starting checkpoint.');
            [ok,message] = copyfile(sourceCheckpoint,destination);
            assert(ok,'SAC:C16Protection','Could not protect the complete starting agent: %s',message);
            assert(fileHash(destination)==sourceFileHashes(1),'SAC:C16Protection','Starting copy is not byte identical.');
        end
    end
    baseline = struct(); baselineVerification = struct(); preservation = struct(); sourceSelection = struct();
    provenance = struct('checkpoint',cfg.startCheckpoint,'checkpointSHA256',sourceFileHashes(1), ...
        'configurationSHA256',sourceFileHashes(2),'sourceFiles',sourceFiles,'sourceFileSHA256',sourceFileHashes, ...
        'matlabVersion',string(version),'toolboxes',ver,'sourceHashes',sourceHashes(root), ...
        'completeAgentContinuation',true,'reconstructedAgent',false, ...
        'expertDemonstrations',false,'replayInjection',false,'customActionSampling',false);
    newSources = {'+environment/resetC16Episode.m','+environment/evaluateC16Policies.m', ...
        '+environment/C16TrainingControl.m'};
    for i = 1:numel(newSources)
        provenance.sourceHashes(end+1) = struct('file',string(newSources{i}), ...
            'sha256',fileHash(fullfile(root,newSources{i})));
    end
    try
        loaded = load(sourceCheckpoint,'agent','trainingOutcomes','evaluation','pathTraining','guardState');
        assert(isfield(loaded,'agent') && isa(loaded.agent,'rl.agent.rlSACAgent'), ...
            'SAC:C16Source','C15 final.mat must contain the complete SAC agent.');
        sourceSelection = c16VerifyC15Selection(loaded,sourceDirectory,inherited,sourceFileHashes);
        agent = loaded.agent; % Load the complete object; never reconstruct/reset it.
        validateattributes(loaded.trainingOutcomes.Interactions,{'double'}, ...
            {'scalar','integer','finite','nonnegative'});
        expectedReplay = min(inherited.cfg.effectiveSACHyperparameters.InitialReplayLength+ ...
            loaded.trainingOutcomes.Interactions,inherited.cfg.agentOptions.ExperienceBufferLength);
        assert(expectedReplay>0 && agent.ExperienceBuffer.Length==expectedReplay, ...
            'SAC:C16Replay','Loaded replay length differs from the complete C15 continuation metadata.');
        stateBefore = captureC14LearningState(agent);
        assert(numel(stateBefore.Replay)==expectedReplay,'SAC:C16Replay','Incomplete loaded replay contents.');
        selectedBest = load(fullfile(sourceDirectory,'best.mat'),'agent');
        assert(isfield(selectedBest,'agent'),'SAC:C16Source','Selected C15 best lacks its complete agent.');
        preservation.SelectedBestMatchesFinal = verifyC14LearningState(stateBefore,selectedBest.agent);
        sourceSelection.CompleteLearningStateMatched = preservation.SelectedBestMatchesFinal.AllPreserved;
        clear selectedBest;
        [base,observationInfo,actionInfo] = SAC_Environment("template",envCfg);
        base.pathTrainingTracker = environment.PathGuidedTrainingTracker(categories);
        validatePathValidationBank(pathBanks,base);
        c16ValidateReachingBank(reachingBank,pathBanks,base);
        assert(isequal(observationInfo.Dimension,[21 1]) && isequal(actionInfo.Dimension,[7 1]) && ...
            base.params.positionTolerance==0.02 && base.params.maxSteps==400 && ...
            ~isfield(base,'expertCoordinator'),'SAC:C16Interface','C16 must preserve the 21/7 interface and 2 cm rule.');
        env = rlFunctionEnv(observationInfo,actionInfo, ...
            @(action,state) SAC_Environment("step",action,state), ...
            @() environment.resetC16Episode(base,cfg.c16Continuation));
        verifyAgent(agent,env);
        assert(isequaln(publicOptionSnapshot(agent.AgentOptions),publicOptionSnapshot(inherited.cfg.agentOptions)), ...
            'SAC:C16Options','Loaded SAC options differ from the exact saved C15 configuration.');
        o = agent.AgentOptions;
        saveFields = {'Optimizer','Target','PolicyState','ExperienceBuffer'};
        assert(all(isfield(o.InfoToSave,saveFields)) && ...
            all(cellfun(@(name) isequal(o.InfoToSave.(name),true),saveFields)) && ...
            ~o.ResetExperienceBufferBeforeTraining && isempty(o.BatchDataRegularizerOptions), ...
            'SAC:C16State','All complete-agent components must persist without imitation regularization.');
        assert(o.ActorOptimizerOptions.LearnRate==3e-6 && all([o.CriticOptimizerOptions.LearnRate]==3e-5) && ...
            o.EntropyWeightOptions.LearnRate==1e-8 && ...
            inherited.cfg.effectiveSACHyperparameters.EffectiveTargetEntropy==-7, ...
            'SAC:C16Options','Expected the unchanged successful C09 SAC hyperparameters.');
        cfg.agentOptions = agent.AgentOptions;
        cfg.effectiveSACHyperparameters = inherited.cfg.effectiveSACHyperparameters;
        cfg.effectiveSACHyperparameters.Seed = cfg.seed;
        cfg.effectiveSACHyperparameters.InitialReplayLength = expectedReplay;
        cfg.effectiveSACHyperparameters.AgentOptions = publicOptionSnapshot(agent.AgentOptions);
        cfg.effectiveSACHyperparameters.CompleteAgentContinuation = true;
        cfg.c16Continuation.SourceSelection = sourceSelection;
        provenance.rewardParameters = base.params.reward;
        fprintf('\n=== C16: SELECTED C15 FINAL AGENT, FULL-PATH P100 FOCUS ===\n');
        printOptionSnapshot(cfg.effectiveSACHyperparameters,"SAC");
        preservation.Preflight = verifyC14LearningState(stateBefore,agent);
        preservation.ExpectedReplayLength = expectedReplay;
        clear stateBefore loaded;
        baseline = evaluateC16Checkpoint(agent,base,pathBanks,reachingBank,cfg,[],true);
        baselineVerification = c16BaselineCounts(baseline.Primary);
        assert(baselineVerification.Matched,'SAC:C16Baseline', ...
            'C15 baseline mismatch: expected [194 174 141 43 600 600], received %s. Training aborted.', ...
            mat2str(baselineVerification.ActualCounts));
        preservation.BaselineEvaluation = baseline.StatePreservation;
        for i = 1:numel(sourceFiles)
            assert(fileHash(sourceFiles(i))==sourceFileHashes(i),'SAC:C16Protection','A C15 source file changed.');
        end
    catch cause
        if strlength(runDirectory)>0
            failureReport = string(getReport(cause,'extended','hyperlinks','off'));
            save(fullfile(runDirectory,'preflight_failed.mat'),'cfg','provenance','baseline', ...
                'baselineVerification','sourceSelection','preservation','failureReport','-v7.3');
        end
        rethrow(cause);
    end
    result = struct('config',cfg,'provenance',provenance,'baseline',baseline, ...
        'baselineVerification',baselineVerification,'sourceSelection',sourceSelection, ...
        'preservation',preservation,'pathBanks',pathBanks,'reachingBank',reachingBank, ...
        'trainingStarted',false,'runDirectory',runDirectory);
    if cfg.mode=="evaluate", return; end
    guardControl = environment.C16TrainingControl(runDirectory,cfg.maxTrainingSteps, ...
        base.pathTrainingTracker,cfg.c16Continuation);
    trainingOptions = rlTrainingOptions( ...
        MaxEpisodes=cfg.maxTrainingSteps,MaxStepsPerEpisode=base.params.maxSteps, ...
        StopTrainingCriteria="Custom",StopTrainingValue=@(stats) guardControl.shouldStop(stats), ...
        SaveAgentCriteria="None",UseParallel=false,StopOnError="on", ...
        ScoreAveragingWindowLength=5,Plots="training-progress",Verbose=true);
    trainingRng = rng;
    save(fullfile(runDirectory,'config.mat'),'cfg','envCfg','provenance','pathBanks','reachingBank', ...
        'initialRng','trainingRng','trainingOptions','baselineVerification','sourceSelection','preservation','-v7.3');
    evaluation = baseline; pathTraining = baseline.Primary; deterministicPathTraining = baseline.Deterministic;
    trainingOutcomes = base.pathTrainingTracker.snapshot();
    save(fullfile(runDirectory,'starting.mat'),'baseline','evaluation','pathTraining','deterministicPathTraining', ...
        'baselineVerification','sourceSelection','preservation','trainingOutcomes','-append');
    guardControl.observe(evaluation,"starting.mat",false);
    startingGuard = guardControl.snapshot();
    assert(startingGuard.SelectionFound && startingGuard.Selected=="starting.mat" && ...
        startingGuard.BestRate==43/200,'SAC:C16Protection','Verified eligible starting policy was not protected.');
    evaluator = rlCustomEvaluator( ...
        @(a,e,info) periodicEvaluationC16(a,e,info,base,runDirectory,pathBanks,reachingBank,cfg,guardControl), ...
        EvaluationFrequency=cfg.evaluateEvery);
    base.pathTrainingTracker.begin(cfg.maxTrainingSteps);
    trainingStatistics = struct();
    try
        if ~guardControl.shouldStop(struct())
            trainingStatistics = train(agent,env,trainingOptions,Evaluator=evaluator);
        end
    catch cause
        trainingOutcomes = base.pathTrainingTracker.snapshot();
        interruptedRng = rng; guardState = guardControl.snapshot();
        failureReport = string(getReport(cause,'extended','hyperlinks','off'));
        save(fullfile(runDirectory,'interrupted.mat'),'agent','trainingOutcomes', ...
            'interruptedRng','guardState','failureReport','-v7.3');
        saveC13TrainingStatistics(runDirectory,trainingOutcomes,categories);
        rethrow(cause);
    end
    finalRng = rng; trainingOutcomes = base.pathTrainingTracker.snapshot();
    guardControl.shouldStop(struct()); guardState = guardControl.snapshot();
    save(fullfile(runDirectory,'final.mat'),'agent','trainingStatistics','finalRng', ...
        'trainingOutcomes','guardState','-v7.3');
    saveC13TrainingStatistics(runDirectory,trainingOutcomes,categories);
    evaluation = evaluateC16Checkpoint(agent,base,pathBanks,reachingBank,cfg,guardControl,true);
    finalEvaluation = evaluation; finalPathTraining = evaluation.Primary;
    pathTraining = finalPathTraining; deterministicPathTraining = evaluation.Deterministic;
    save(fullfile(runDirectory,'final.mat'),'evaluation','pathTraining','deterministicPathTraining','-append');
    guardControl.observe(evaluation,"final.mat",false);
    guardState = guardControl.snapshot();
    save(fullfile(runDirectory,'final.mat'),'guardState','-append');
    selected = guardState.Selected; bestRate = guardState.BestRate;
    selectionMetric = guardState.SelectionMetric; selectionFound = guardState.SelectionFound;
    protectedBestFile = guardState.ProtectedBestFile;
    assert(selectionFound && bestRate>=43/200 && isfile(protectedBestFile), ...
        'SAC:C16Protection','Protection of the eligible starting checkpoint was lost.');
    [ok,message] = copyfile(protectedBestFile,fullfile(runDirectory,'best.mat'));
    assert(ok,'SAC:C16Protection','Could not save confirmed complete best: %s',message);
    fprintf('\nBest confirmed stochastic P100 active: %.1f%% (%s).\n',100*bestRate,selected);
    for i = 1:numel(sourceFiles)
        assert(fileHash(sourceFiles(i))==sourceFileHashes(i),'SAC:C16Protection','A C15 source file changed.');
    end
    assert(fileHash(fullfile(runDirectory,'protected_start.mat'))==sourceFileHashes(1), ...
        'SAC:C16Protection','The immutable protected starting checkpoint changed.');
    config = cfg;
    save(fullfile(runDirectory,'results.mat'),'config','cfg','provenance','baseline','baselineVerification', ...
        'sourceSelection','finalEvaluation','finalPathTraining','pathBanks','reachingBank','preservation', ...
        'trainingOutcomes','selected','bestRate','selectionMetric','selectionFound','guardState','protectedBestFile','-v7.3');
    fprintf('C16 stopped: %s. Additional interactions: %d; completed episodes: %d.\n', ...
        guardState.StopReason,trainingOutcomes.Interactions,trainingOutcomes.CompletedEpisodes);
    result.trainingStarted = trainingOutcomes.Interactions>0;
    result.finalEvaluation = finalEvaluation; result.finalPathTraining = finalPathTraining;
    result.trainingOutcomes = trainingOutcomes; result.selected = selected; result.bestRate = bestRate;
    result.selectionMetric = selectionMetric; result.selectionFound = selectionFound;
    result.guardState = guardState; result.protectedBestFile = protectedBestFile;
end

function selection = c16VerifyC15Selection(loaded,sourceDirectory,inherited,hashes)
% Verify the prescribed source was actually selected; never substitute best.mat.
    assert(all(isfield(loaded,{'trainingOutcomes','evaluation','pathTraining','guardState'})), ...
        'SAC:C16Selection','C15 final.mat lacks complete final evaluation/selection metadata.');
    saved = load(fullfile(sourceDirectory,'results.mat'), ...
        'selected','selectionFound','selectionMetric','bestRate','guardState','finalEvaluation','finalPathTraining');
    best = load(fullfile(sourceDirectory,'best.mat'),'selected','selectionMetric','bestRate','pathTraining');
    required = {'selected','selectionFound','selectionMetric','bestRate','guardState','finalEvaluation','finalPathTraining'};
    assert(all(isfield(saved,required)) && ...
        all(isfield(best,{'selected','selectionMetric','bestRate','pathTraining'})), ...
        'SAC:C16Selection','C15 results or selected best are missing required provenance.');
    metric = "NativeStochasticConfirmedP50ActiveRate";
    assert(saved.selectionFound && string(saved.selected)=="final.mat" && ...
        string(best.selected)=="final.mat" && string(loaded.guardState.Selected)=="final.mat" && ...
        string(saved.guardState.Selected)=="final.mat" && loaded.guardState.SelectionFound && ...
        saved.guardState.SelectionFound && string(saved.selectionMetric)==metric && ...
        string(best.selectionMetric)==metric && string(loaded.guardState.SelectionMetric)==metric && ...
        string(saved.guardState.SelectionMetric)==metric && hashes(4)==hashes(5), ...
        'SAC:C16Selection', ...
        'C15 final.mat must be the selected best eligible checkpoint; no fallback checkpoint is allowed.');
    evaluation = loaded.evaluation;
    assert(evaluation.HasConfirmation && evaluation.Primary.Repetitions==5 && ...
        isequaln(evaluation.Primary,evaluation.Confirmation.Stochastic) && ...
        isequaln(evaluation.Primary,loaded.pathTraining) && ...
        isequaln(loaded.pathTraining,best.pathTraining) && ...
        isequaln(evaluation,saved.finalEvaluation) && ...
        isequaln(loaded.pathTraining,saved.finalPathTraining) && ...
        isequaln(loaded.guardState,saved.guardState), ...
        'SAC:C16Selection','C15 final, best and results disagree about the confirmed selected evaluation.');
    assessment = environment.C15TrainingControl.assess(loaded.pathTraining);
    counts = c16BaselineCounts(loaded.pathTraining);
    assert(assessment.Eligible && counts.Matched && saved.bestRate==174/200 && ...
        best.bestRate==saved.bestRate && loaded.guardState.BestRate==saved.bestRate && ...
        saved.guardState.BestRate==saved.bestRate, ...
        'SAC:C16Selection','C15 selected checkpoint is ineligible or does not match the prescribed confirmed results.');
    history = loaded.guardState.History;
    assert(~isempty(history),'SAC:C16Selection','C15 selection history is missing.');
    eligible = [history.Eligible]; confirmed = [history.Confirmed];
    historySources = [history.Source];
    assert(any(eligible & confirmed) && ...
        max([history(eligible & confirmed).P50ActiveRate])==saved.bestRate && ...
        any(historySources=="final.mat" & eligible & confirmed & [history.Improved]), ...
        'SAC:C16Selection','C15 history does not identify final.mat as the best eligible P50 checkpoint.');
    assert(isequaln(loaded.pathTraining.EvaluationSeeds,inherited.cfg.c15Continuation.EvaluationSeeds) && ...
        isequaln(loaded.pathTraining.Retention.AbsoluteTargets,inherited.reachingBank.AbsoluteTargets) && ...
        isequaln(loaded.pathTraining.Retention.InitialQ,inherited.reachingBank.InitialQ) && ...
        isequaln(loaded.pathTraining.Retention.InitialPositions,inherited.reachingBank.InitialPositions), ...
        'SAC:C16Selection','C15 selected evaluation uses different reaching scenarios or evaluation seeds.');
    for level = 1:4
        assert(isequaln(loaded.pathTraining.Levels(level).Bank,inherited.pathBanks(level)), ...
            'SAC:C16Selection','C15 selected evaluation uses a different saved path-validation bank.');
    end
    selection = struct('Selected',"final.mat",'SelectionMetric',metric,'BestRate',saved.bestRate, ...
        'Eligible',true,'Confirmed',true,'Repetitions',5,'RecordedCounts',counts.ActualCounts, ...
        'BestCopiesByteIdentical',true,'CompleteLearningStateMatched',false);
    fprintf('Verified C15 final.mat was the selected eligible best: confirmed P50 %d/200.\n',174);
end

function c16ValidateReachingBank(bank,pathBanks,base)
    required = {'AbsoluteTargets','InitialQ','InitialPositions','Fixed','Random'};
    assert(all(isfield(bank,required)),'SAC:C16Scenarios','Missing exact saved reaching validation arrays.');
    validateattributes(bank.AbsoluteTargets,{'double'},{'size',[120 3],'real','finite'});
    validateattributes(bank.InitialQ,{'double'},{'size',[120 9],'real','finite'});
    validateattributes(bank.InitialPositions,{'double'},{'size',[120 3],'real','finite'});
    assert(isequal(pathBanks(4).OriginalInitialQ,repmat(base.q,40,1)) && ...
        isequal(bank.Fixed.Goals,bank.Random.Goals) && isequal(size(bank.Fixed.Goals),[120 3]) && ...
        max(abs(bank.AbsoluteTargets-bank.Fixed.Goals-base.pEE.'),[],'all')<1e-9, ...
        'SAC:C16Scenarios','Saved reaching starts or targets differ from the exact environment.');
end

function verification = c16BaselineCounts(report)
    assert(string(report.Policy)=="Stochastic" && report.Repetitions==5 && numel(report.Levels)==4 && ...
        numel(report.Fixed.Success)==600 && numel(report.Random.Success)==600, ...
        'SAC:C16Baseline','Baseline verification requires all five native stochastic repetitions.');
    active = zeros(1,4);
    for level = 1:4
        assert(numel(report.Levels(level).Active.Success)==200, ...
            'SAC:C16Baseline','Each active bank must contain 40 cases evaluated five times.');
        active(level) = sum(report.Levels(level).Active.Success);
    end
    actual = [active sum(report.Fixed.Success) sum(report.Random.Success)];
    expected = [194 174 141 43 600 600];
    names = ["P25Active","P50Active","P75Active","P100Active","Fixed","Random"];
    verification = struct('Names',names,'ExpectedCounts',expected,'ActualCounts',actual, ...
        'BenchmarkCounts',[200 200 200 200 600 600],'Matched',isequal(actual,expected));
    disp(table(names.',expected.',actual.','VariableNames',{'Benchmark','Expected','Actual'}));
end

function evaluation = evaluateC16Checkpoint(agent,base,pathBanks,reachingBank,cfg,guardControl,forceConfirmation)
    stateBefore = captureC14LearningState(agent);
    seeds = cfg.c16Continuation.EvaluationSeeds;
    evaluation = struct('Screening',struct(),'HasConfirmation',false,'Confirmation',struct(), ...
        'Primary',struct(),'Deterministic',struct(),'ConfirmationReason',"initial/final confirmation");
    confirm = forceConfirmation;
    if ~forceConfirmation
        screening = environment.evaluateC16Policies(agent,base,pathBanks,reachingBank,1,seeds);
        evaluation.Screening = screening; evaluation.Primary = screening.Stochastic;
        [confirm,reason] = guardControl.shouldConfirm(screening.Stochastic);
        evaluation.ConfirmationReason = reason;
    end
    if confirm
        confirmation = environment.evaluateC16Policies(agent,base,pathBanks,reachingBank,5,seeds);
        evaluation.Confirmation = confirmation; evaluation.HasConfirmation = true;
        evaluation.Primary = confirmation.Stochastic; evaluation.Deterministic = confirmation.Deterministic;
    end
    evaluation.StatePreservation = verifyC14LearningState(stateBefore,agent);
    outcomes = base.pathTrainingTracker.snapshot();
    for i = 1:numel(cfg.c16Continuation.TrainingCategories)
        name = cfg.c16Continuation.TrainingCategories{i}; category = outcomes.(name);
        fprintf('C16 training %s: %d/%d completed successes (%.1f%%), %d interactions.\n', ...
            name,category.Successes,category.Count,100*category.SuccessRate,category.TotalInteractions);
    end
end

function [statistic,scores,data] = periodicEvaluationC16(agent,~,info,base,runDirectory,pathBanks,reachingBank,cfg,guardControl)
    if ~guardControl.evaluationDue()
        % The last episode may be cut short by the interaction budget. Such an
        % episode is not a completed episode; final confirmation covers it.
        statistic = NaN; scores = zeros(0,1);
        outcomes = base.pathTrainingTracker.snapshot();
        data = struct('Skipped',true,'CompletedEpisodes',outcomes.CompletedEpisodes);
        return;
    end
    evaluation = evaluateC16Checkpoint(agent,base,pathBanks,reachingBank,cfg,guardControl,false);
    pathTraining = evaluation.Primary; deterministicPathTraining = evaluation.Deterministic;
    statistic = pathTraining.P100ActiveRate;
    scores = double(pathTraining.Levels(4).Active.Success); data = pathTraining.Levels(4).Active;
    files = dir(fullfile(runDirectory,'checkpoints','Evaluation_*.mat'));
    relative = string(fullfile('checkpoints',sprintf('Evaluation_%06d.mat',numel(files)+1)));
    destination = fullfile(runDirectory,relative);
    assert(~isfile(destination),'SAC:C16Protection','Refusing to overwrite a periodic checkpoint.');
    rngState = rng; trainingOutcomes = base.pathTrainingTracker.snapshot();
    save(destination,'agent','statistic','scores','data','pathTraining','deterministicPathTraining', ...
        'evaluation','trainingOutcomes','info','rngState','-v7.3');
    saveC13TrainingStatistics(runDirectory,trainingOutcomes,cfg.c16Continuation.TrainingCategories);
    guardControl.observe(evaluation,relative,true);
    guardState = guardControl.snapshot();
    save(destination,'guardState','-append');
end

function result = runC15Continuation(overrides)
%RUNC15CONTINUATION Native SAC continuation of the complete C14 final agent.
    controls = struct('curriculum',15,'mode',"evaluate",'seed',2027, ...
        'maxTrainingSteps',100000,'evaluateEvery',100, ...
        'startCheckpoint',"Training_Results/SAC/C14/Run_001/final.mat");
    names = fieldnames(overrides);
    for i = 1:numel(names)
        name = names{i};
        assert(isfield(controls,name),'SAC:C15Configuration','Unknown C15 control: %s',name);
        if strcmp(name,'mode')
            assert(isscalar(string(overrides.mode)) && any(string(overrides.mode)==["evaluate","train"]), ...
                'SAC:C15Configuration','C15 mode must be evaluate or train.');
            controls.mode = string(overrides.mode);
        else
            assert(isequal(overrides.(name),controls.(name)), ...
                'SAC:C15Configuration','C15 requires its prescribed %s.',name);
        end
    end
    root = fileparts(fileparts(mfilename('fullpath')));
    addpath(root,fullfile(root,'Scripts'));
    sourceDirectory = fullfile(root,'Training_Results/SAC/C14/Run_001');
    sourceCheckpoint = fullfile(root,controls.startCheckpoint);
    sourceConfig = fullfile(sourceDirectory,'config.mat');
    sourceStarting = fullfile(sourceDirectory,'starting.mat');
    sourceFiles = [string(sourceCheckpoint);string(sourceConfig);string(sourceStarting)];
    assert(all(isfile(sourceFiles)),'SAC:C15Source','Missing exact C14 final/config/starting files.');
    sourceHashesBefore = strings(3,1);
    for i = 1:3, sourceHashesBefore(i)=fileHash(sourceFiles(i)); end
    inherited = load(sourceConfig,'cfg','envCfg','pathBanks');
    assert(all(isfield(inherited,{'cfg','envCfg','pathBanks'})) && ...
        inherited.cfg.curriculum==14 && inherited.envCfg.curriculum==13 && ...
        inherited.envCfg.c13LinkClearanceObservations && inherited.envCfg.c13UseC09Hyperparameters && ...
        inherited.envCfg.c12PathGuidedTraining && inherited.envCfg.c12PathRemainingFraction==0.25 && ...
        ~inherited.envCfg.c12ExpertDemonstrations && ~inherited.envCfg.c12PathGuardedResume, ...
        'SAC:C15Source','Expected the saved autonomous 21-input C14 environment and SAC configuration.');
    assert(~inherited.cfg.agentInitializationOptions.UseRNN, ...
        'SAC:C15Source','Expected the original nonrecurrent C14 SAC agent.');
    pathBanks = inherited.pathBanks(:);
    assert(isequaln(pathBanks,inherited.envCfg.c12PathValidationBank(:)), ...
        'SAC:C15Source','Saved validation banks and environment configuration disagree.');
    categories = {'P25Active','P50Active','P25Inactive','P50Inactive','WorkspaceFixed','WorkspaceRandom'};
    cfg = inherited.cfg;
    cfg.curriculum = 15; cfg.mode = controls.mode;
    cfg.startCheckpoint = controls.startCheckpoint; cfg.seed = controls.seed;
    cfg.maxTrainingSteps = controls.maxTrainingSteps; cfg.maxEpisodes = controls.maxTrainingSteps;
    cfg.evaluateEvery = controls.evaluateEvery;
    cfg.requireBaselineSuccess = false;
    cfg.c15Continuation = struct('CheckpointSource',string(sourceCheckpoint), ...
        'CheckpointSHA256',sourceHashesBefore(1),'ConfigurationSource',string(sourceConfig), ...
        'ConfigurationSHA256',sourceHashesBefore(2),'ReachingBankSource',string(sourceStarting), ...
        'ReachingBankSHA256',sourceHashesBefore(3),'SourceTrainingSeed',inherited.cfg.seed, ...
        'TrainingSeed',cfg.seed,'EnvironmentCurriculum',13,'AutomaticProgression',false, ...
        'TrainingCategories',{categories},'EpisodeProbabilities',[0.25 0.25 0.125 0.125 0.125 0.125], ...
        'PrimaryPolicy',"NativeStochastic",'ComparisonPolicy',"NativeDeterministic", ...
        'ScreeningRepetitions',1,'ConfirmationRepetitions',5, ...
        'EvaluationSeeds',struct('Reaching',2089,'Obstacles',2099), ...
        'SelectionMetric',"NativeStochasticConfirmedP50ActiveRate", ...
        'EligibilityNames',["P25Active","Fixed","Random"],'EligibilityRates',[0.90 0.95 0.90], ...
        'SuccessTargetRate',0.95,'LowRetentionRate',0.80, ...
        'MonitoredReachingBenchmarks',["Fixed","Random","P25Inactive"]);
    % Preserve the saved C13 implementation/configuration; opt in only to the
    % C15 training-task distribution. Observations, reward and step are shared.
    envCfg = inherited.envCfg;
    envCfg.mode = cfg.mode; envCfg.seed = cfg.seed;
    envCfg.maxTrainingSteps = cfg.maxTrainingSteps; envCfg.evaluateEvery = cfg.evaluateEvery;
    envCfg.c15Continuation = true;
    beforeRng = rng;
    rngGuard = onCleanup(@() rng(beforeRng)); %#ok<NASGU>
    rng(cfg.seed,'twister'); initialRng = rng;
    runDirectory = "";
    if cfg.mode=="train"
        runDirectory = string(reserveRun(fullfile(root,'Training_Results','SAC','C15')));
        mkdir(fullfile(runDirectory,'checkpoints'));
        % Protect source bytes before loading the agent or any evaluation.
        for name = ["protected_start.mat","starting.mat"]
            destination = fullfile(runDirectory,name);
            assert(~isfile(destination),'SAC:C15Protection','Refusing to overwrite the starting agent.');
            [ok,message] = copyfile(sourceCheckpoint,destination);
            assert(ok,'SAC:C15Protection','Could not protect starting checkpoint: %s',message);
            assert(fileHash(destination)==sourceHashesBefore(1), ...
                'SAC:C15Protection','Protected starting checkpoint is not byte identical.');
        end
    end
    baseline = struct(); preservation = struct();
    provenance = struct('checkpoint',cfg.startCheckpoint,'checkpointSHA256',sourceHashesBefore(1), ...
        'configurationSHA256',sourceHashesBefore(2),'reachingBankSHA256',sourceHashesBefore(3), ...
        'matlabVersion',string(version),'toolboxes',ver,'sourceHashes',sourceHashes(root), ...
        'completeAgentContinuation',true,'reconstructedAgent',false, ...
        'expertDemonstrations',false,'replayInjection',false,'customActionSampling',false);
    try
        loaded = load(sourceCheckpoint,'agent','trainingOutcomes');
        assert(isfield(loaded,'agent') && isa(loaded.agent,'rl.agent.rlSACAgent') && ...
            isfield(loaded,'trainingOutcomes'),'SAC:C15Source','Source must contain a complete C14 final agent.');
        agent = loaded.agent; % Never reconstruct, reset, or assign agent options.
        validateattributes(loaded.trainingOutcomes.Interactions,{'double'}, ...
            {'scalar','integer','finite','nonnegative'});
        initialReplay = inherited.cfg.effectiveSACHyperparameters.InitialReplayLength;
        expectedReplay = min(initialReplay+loaded.trainingOutcomes.Interactions, ...
            inherited.cfg.agentOptions.ExperienceBufferLength);
        assert(expectedReplay>0 && agent.ExperienceBuffer.Length==expectedReplay, ...
            'SAC:C15Replay','Loaded replay length differs from the complete C14 continuation metadata.');
        stateBefore = captureC14LearningState(agent);
        assert(numel(stateBefore.Replay)==expectedReplay,'SAC:C15Replay','Incomplete saved replay contents.');
        [env,base] = SAC_Environment("build",envCfg);
        validatePathValidationBank(pathBanks,base);
        verifyAgent(agent,env);
        assert(isequal(getObservationInfo(agent).Dimension,[21 1]) && ...
            base.params.positionTolerance==0.02 && base.params.maxSteps==400 && ...
            ~isfield(base,'expertCoordinator'),'SAC:C15Interface','C15 must preserve the exact environment interface.');
        assert(isequaln(publicOptionSnapshot(agent.AgentOptions), ...
            publicOptionSnapshot(inherited.cfg.agentOptions)), ...
            'SAC:C15Options','Loaded SAC options differ from the exact saved C14 configuration.');
        o = agent.AgentOptions;
        saveFields = {'Optimizer','Target','PolicyState','ExperienceBuffer'};
        assert(all(isfield(o.InfoToSave,saveFields)) && ...
            all(cellfun(@(name) isequal(o.InfoToSave.(name),true),saveFields)) && ...
            ~o.ResetExperienceBufferBeforeTraining && isempty(o.BatchDataRegularizerOptions), ...
            'SAC:C15State','Every complete-agent component must be retained without imitation regularization.');
        assert(o.ActorOptimizerOptions.LearnRate==3e-6 && all([o.CriticOptimizerOptions.LearnRate]==3e-5) && ...
            o.EntropyWeightOptions.LearnRate==1e-8 && ...
            inherited.cfg.effectiveSACHyperparameters.EffectiveTargetEntropy==-7, ...
            'SAC:C15Options','Expected the unchanged successful C09 SAC hyperparameters.');
        reachingBank = c15SavedReachingBank(sourceStarting,pathBanks,base);
        cfg.agentOptions = agent.AgentOptions;
        cfg.effectiveSACHyperparameters = inherited.cfg.effectiveSACHyperparameters;
        cfg.effectiveSACHyperparameters.Seed = cfg.seed;
        cfg.effectiveSACHyperparameters.InitialReplayLength = expectedReplay;
        cfg.effectiveSACHyperparameters.AgentOptions = publicOptionSnapshot(agent.AgentOptions);
        cfg.effectiveSACHyperparameters.CompleteAgentContinuation = true;
        provenance.rewardParameters = base.params.reward;
        fprintf('\n=== C15: COMPLETE C14 FINAL AGENT, NATIVE SAC CONTINUATION ===\n');
        printOptionSnapshot(cfg.effectiveSACHyperparameters,"SAC");
        fprintf('Primary evaluation/selection: native stochastic. Deterministic: comparison only.\n');
        preservation = verifyC14LearningState(stateBefore,agent);
        preservation.ExpectedReplayLength = expectedReplay;
        clear stateBefore loaded;
        baseline = evaluateC15Checkpoint(agent,base,pathBanks,reachingBank,cfg,true);
        preservation.BaselineEvaluation = baseline.StatePreservation;
        for i = 1:3
            assert(fileHash(sourceFiles(i))==sourceHashesBefore(i),'SAC:C15Protection','A C14 source file changed.');
        end
    catch cause
        if strlength(runDirectory)>0
            failureReport = string(getReport(cause,'extended','hyperlinks','off'));
            save(fullfile(runDirectory,'preflight_failed.mat'), ...
                'cfg','provenance','baseline','preservation','failureReport','-v7.3');
        end
        rethrow(cause);
    end
    result = struct('config',cfg,'provenance',provenance,'baseline',baseline, ...
        'preservation',preservation,'pathBanks',pathBanks,'reachingBank',reachingBank, ...
        'trainingStarted',false,'runDirectory',runDirectory);
    if cfg.mode=="evaluate", return; end

    guardControl = environment.C15TrainingControl(runDirectory,cfg.maxTrainingSteps,base.pathTrainingTracker);
    trainingOptions = rlTrainingOptions( ...
        MaxEpisodes=cfg.maxTrainingSteps,MaxStepsPerEpisode=base.params.maxSteps, ...
        StopTrainingCriteria="Custom", ...
        StopTrainingValue=@(trainingStats) guardControl.shouldStop(trainingStats), ...
        SaveAgentCriteria="None",UseParallel=false,StopOnError="on", ...
        ScoreAveragingWindowLength=5,Plots="training-progress",Verbose=true);
    trainingRng = rng;
    save(fullfile(runDirectory,'config.mat'),'cfg','envCfg','provenance','pathBanks','reachingBank', ...
        'initialRng','trainingRng','trainingOptions','preservation','-v7.3');
    evaluation = baseline; pathTraining = baseline.Primary;
    deterministicPathTraining = baseline.Deterministic;
    trainingOutcomes = base.pathTrainingTracker.snapshot();
    save(fullfile(runDirectory,'starting.mat'),'baseline','evaluation','pathTraining', ...
        'deterministicPathTraining','preservation','trainingOutcomes','-append');
    guardControl.observe(evaluation,"starting.mat",false);
    evaluator = rlCustomEvaluator( ...
        @(a,e,info) periodicEvaluationC15(a,e,info,base,runDirectory,pathBanks,reachingBank,cfg,guardControl), ...
        EvaluationFrequency=cfg.evaluateEvery);
    base.pathTrainingTracker.begin(cfg.maxTrainingSteps);
    trainingStatistics = struct();
    try
        % A starting agent already satisfying the confirmed goal needs no
        % additional interaction. No low-baseline performance gate is applied.
        if ~guardControl.shouldStop(struct())
            trainingStatistics = train(agent,env,trainingOptions,Evaluator=evaluator);
        end
    catch cause
        trainingOutcomes = base.pathTrainingTracker.snapshot();
        interruptedRng = rng; guardState = guardControl.snapshot();
        failureReport = string(getReport(cause,'extended','hyperlinks','off'));
        save(fullfile(runDirectory,'interrupted.mat'),'agent','trainingOutcomes', ...
            'interruptedRng','guardState','failureReport','-v7.3');
        saveC13TrainingStatistics(runDirectory,trainingOutcomes,categories);
        rethrow(cause);
    end
    finalRng = rng;
    trainingOutcomes = base.pathTrainingTracker.snapshot();
    guardControl.shouldStop(struct()); guardState = guardControl.snapshot();
    % Save the complete terminal agent before expensive final confirmation.
    save(fullfile(runDirectory,'final.mat'),'agent','trainingStatistics','finalRng', ...
        'trainingOutcomes','guardState','-v7.3');
    saveC13TrainingStatistics(runDirectory,trainingOutcomes,categories);
    evaluation = evaluateC15Checkpoint(agent,base,pathBanks,reachingBank,cfg,true);
    finalEvaluation = evaluation; finalPathTraining = evaluation.Primary;
    pathTraining = finalPathTraining; deterministicPathTraining = evaluation.Deterministic;
    save(fullfile(runDirectory,'final.mat'),'evaluation','pathTraining','deterministicPathTraining','-append');
    guardControl.observe(evaluation,"final.mat",false);
    guardState = guardControl.snapshot();
    save(fullfile(runDirectory,'final.mat'),'guardState','-append');
    selected = guardState.Selected; bestRate = guardState.BestRate;
    selectionMetric = guardState.SelectionMetric; selectionFound = guardState.SelectionFound;
    protectedBestFile = guardState.ProtectedBestFile;
    if selectionFound
        [ok,message] = copyfile(protectedBestFile,fullfile(runDirectory,'best.mat'));
        assert(ok,'SAC:C15Protection','Could not save confirmed complete best: %s',message);
        fprintf('\nBest confirmed stochastic P50 active: %.1f%% (%s).\n',100*bestRate,selected);
    else
        fprintf('\nC15: no checkpoint met confirmed P25 >=90%%, fixed >=95%%, random >=90%%; best.mat was not saved.\n');
    end
    for i = 1:3
        assert(fileHash(sourceFiles(i))==sourceHashesBefore(i),'SAC:C15Protection','A C14 source file changed.');
    end
    assert(fileHash(fullfile(runDirectory,'protected_start.mat'))==sourceHashesBefore(1), ...
        'SAC:C15Protection','The immutable protected starting checkpoint changed.');
    config = cfg;
    save(fullfile(runDirectory,'results.mat'),'config','cfg','provenance','baseline','finalEvaluation', ...
        'finalPathTraining','pathBanks','reachingBank','preservation','trainingOutcomes','selected','bestRate', ...
        'selectionMetric','selectionFound','guardState','protectedBestFile','-v7.3');
    fprintf('C15 stopped: %s. Additional autonomous interactions: %d.\n', ...
        guardState.StopReason,trainingOutcomes.Interactions);
    result.trainingStarted = trainingOutcomes.Interactions>0;
    result.finalEvaluation = finalEvaluation; result.finalPathTraining = finalPathTraining;
    result.trainingOutcomes = trainingOutcomes; result.selected = selected; result.bestRate = bestRate;
    result.selectionMetric = selectionMetric; result.selectionFound = selectionFound;
    result.guardState = guardState; result.protectedBestFile = protectedBestFile;
end

function reachingBank = c15SavedReachingBank(sourceStarting,pathBanks,base)
% Read the original numerical reaching cases, never regenerate replacements.
    saved = load(sourceStarting,'baseline');
    assert(isfield(saved,'baseline') && isfield(saved.baseline,'pathTraining') && ...
        isfield(saved.baseline.pathTraining,'Retention'), ...
        'SAC:C15Scenarios','Missing exact C14 saved reaching validation scenarios.');
    reachingBank = saved.baseline.pathTraining.Retention;
    validateattributes(reachingBank.AbsoluteTargets,{'double'},{'size',[120 3],'real','finite'});
    validateattributes(reachingBank.InitialQ,{'double'},{'size',[120 9],'real','finite'});
    validateattributes(reachingBank.InitialPositions,{'double'},{'size',[120 3],'real','finite'});
    assert(isequal(pathBanks(4).OriginalInitialQ,repmat(base.q,40,1)) && ...
        isequal(reachingBank.Fixed.Goals,reachingBank.Random.Goals) && ...
        isequal(size(reachingBank.Fixed.Goals),[120 3]) && ...
        max(abs(reachingBank.AbsoluteTargets-reachingBank.Fixed.Goals-base.pEE.'),[],'all')<1e-9, ...
        'SAC:C15Scenarios','Saved fixed starts or targets differ from the exact environment.');
end

function evaluation = evaluateC15Checkpoint(agent,base,pathBanks,reachingBank,cfg,confirmAlways)
% Screen once. Only a complete five-repetition result can qualify a snapshot.
    stateBefore = captureC14LearningState(agent);
    seeds = cfg.c15Continuation.EvaluationSeeds;
    screening = environment.evaluateC15Policies(agent,base,pathBanks,reachingBank,1,seeds);
    assessment = environment.C15TrainingControl.assess(screening.Stochastic);
    evaluation = struct('Screening',screening,'HasConfirmation',false, ...
        'Confirmation',struct(),'Primary',screening.Stochastic,'Deterministic',screening.Deterministic);
    if confirmAlways || assessment.Eligible
        confirmation = environment.evaluateC15Policies(agent,base,pathBanks,reachingBank,5,seeds);
        evaluation.Confirmation = confirmation; evaluation.HasConfirmation = true;
        evaluation.Primary = confirmation.Stochastic;
        evaluation.Deterministic = confirmation.Deterministic;
    end
    evaluation.StatePreservation = verifyC14LearningState(stateBefore,agent);
    outcomes = base.pathTrainingTracker.snapshot();
    for i = 1:numel(cfg.c15Continuation.TrainingCategories)
        name = cfg.c15Continuation.TrainingCategories{i};
        category = outcomes.(name);
        fprintf('C15 training %s: %d/%d completed successes (%.1f%%), %d interactions.\n', ...
            name,category.Successes,category.Count,100*category.SuccessRate,category.TotalInteractions);
    end
end

function [statistic,scores,data] = periodicEvaluationC15(agent,~,info,base,runDirectory,pathBanks,reachingBank,cfg,guardControl)
    evaluation = evaluateC15Checkpoint(agent,base,pathBanks,reachingBank,cfg,false);
    pathTraining = evaluation.Primary; deterministicPathTraining = evaluation.Deterministic;
    statistic = pathTraining.P50ActiveRate;
    scores = double(pathTraining.Levels(2).Active.Success); data = pathTraining.Levels(2).Active;
    files = dir(fullfile(runDirectory,'checkpoints','Evaluation_*.mat'));
    relative = string(fullfile('checkpoints',sprintf('Evaluation_%06d.mat',numel(files)+1)));
    destination = fullfile(runDirectory,relative);
    assert(~isfile(destination),'SAC:C15Protection','Refusing to overwrite a checkpoint.');
    rngState = rng; trainingOutcomes = base.pathTrainingTracker.snapshot();
    save(destination,'agent','statistic','scores','data','pathTraining','deterministicPathTraining', ...
        'evaluation','trainingOutcomes','info','rngState','-v7.3');
    saveC13TrainingStatistics(runDirectory,trainingOutcomes,cfg.c15Continuation.TrainingCategories);
    guardControl.observe(evaluation,relative,true);
    guardState = guardControl.snapshot();
    save(destination,'guardState','-append');
end

function result = runC14Continuation(overrides)
%RUNC14CONTINUATION Continue the exact successful 21-input C13 complete agent.
    controls = struct('curriculum',14,'mode',"evaluate",'seed',2027, ...
        'maxTrainingSteps',100000,'evaluateEvery',100, ...
        'startCheckpoint',"Training_Results/SAC/C13_LinkClearance/Run_002/best.mat");
    names = fieldnames(overrides);
    for i = 1:numel(names)
        name = names{i};
        assert(isfield(controls,name),'SAC:C14Configuration','Unknown C14 control: %s',name);
        if strcmp(name,'mode')
            assert(isscalar(string(overrides.mode)) && any(string(overrides.mode)==["evaluate","train"]), ...
                'SAC:C14Configuration','C14 mode must be evaluate or train.');
            controls.mode = string(overrides.mode);
        else
            assert(isequal(overrides.(name),controls.(name)), ...
                'SAC:C14Configuration','C14 requires its prescribed %s.',name);
        end
    end
    root = fileparts(fileparts(mfilename('fullpath')));
    addpath(root,fullfile(root,'Scripts'));
    sourceDirectory = fullfile(root,'Training_Results/SAC/C13_LinkClearance/Run_002');
    sourceConfig = fullfile(sourceDirectory,'config.mat');
    sourceCheckpoint = fullfile(root,controls.startCheckpoint);
    assert(isfile(sourceConfig) && isfile(sourceCheckpoint),'SAC:C14Source', ...
        'C14 requires the exact C13_LinkClearance/Run_002 best.mat and config.mat.');
    inherited = load(sourceConfig,'cfg','pathBanks');
    assert(isfield(inherited,'cfg') && isfield(inherited,'pathBanks'), ...
        'SAC:C14Source','Source configuration is missing cfg or its exact pathBanks.');
    sourceCfg = inherited.cfg;
    required = {'curriculum','c13LinkClearanceObservations','c13UseC09Hyperparameters', ...
        'c12PathGuidedTraining','c12PathRemainingFraction','c12Stage','agentOptions', ...
        'c12PathValidationBank','agentInitializationOptions','effectiveSACHyperparameters'};
    assert(all(isfield(sourceCfg,required)) && sourceCfg.curriculum==13 && ...
        sourceCfg.c13LinkClearanceObservations && sourceCfg.c13UseC09Hyperparameters && ...
        sourceCfg.c12PathGuidedTraining && sourceCfg.c12PathRemainingFraction==0.25 && ...
        string(sourceCfg.c12Stage)=="A", ...
        'SAC:C14Source','Expected the successful C09-hyperparameter, 21-input P25 C13 configuration.');
    disabled = {'c12ExpertDemonstrations','c12ExpertDemonstrationDiagnostic', ...
        'c12PathGuardedResume','c12AdaptiveTransfer','c12ReverseCurriculum', ...
        'c12PathGuidedReverseDiagnostic','c12ReverseMultiLevelDiagnostic','c12ADiagnostic'};
    assert(all(isfield(sourceCfg,disabled)) && ...
        all(cellfun(@(name) isequal(sourceCfg.(name),false),disabled)) && ...
        strlength(sourceCfg.startCheckpoint)==0 && isempty(sourceCfg.actorLearnRate) && ...
        isempty(sourceCfg.fixedEntropyWeight), ...
        'SAC:C14Source','Source must be autonomous fresh C13 without expert or transfer modes.');
    pathBanks = inherited.pathBanks(:);
    assert(isequaln(pathBanks,sourceCfg.c12PathValidationBank(:)), ...
        'SAC:C14Source','Source configuration and saved validation banks disagree.');

    cfg = sourceCfg;
    cfg.curriculum = 14; cfg.mode = controls.mode;
    cfg.startCheckpoint = controls.startCheckpoint;
    cfg.seed = controls.seed; cfg.maxTrainingSteps = controls.maxTrainingSteps;
    cfg.maxEpisodes = controls.maxTrainingSteps; cfg.evaluateEvery = controls.evaluateEvery;
    cfg.requireBaselineSuccess = true;
    cfg.c14Continuation = struct('ConfigurationSource',string(sourceConfig), ...
        'ConfigurationSHA256',fileHash(sourceConfig),'CheckpointSource',string(sourceCheckpoint), ...
        'CheckpointSHA256',fileHash(sourceCheckpoint),'SourceTrainingSeed',sourceCfg.seed, ...
        'TrainingSeed',2027,'EnvironmentCurriculum',13,'AutomaticProgression',false, ...
        'ExpectedBaselineCounts',[25 40 17 11 4 115 110]);
    % Keep the saved C13 environment implementation/configuration verbatim;
    % only run controls change. The experiment and output namespace are C14.
    envCfg = sourceCfg;
    envCfg.mode = cfg.mode; envCfg.seed = cfg.seed;
    envCfg.maxTrainingSteps = cfg.maxTrainingSteps; envCfg.evaluateEvery = cfg.evaluateEvery;
    before = rng;
    rngGuard = onCleanup(@() rng(before)); %#ok<NASGU>
    rng(cfg.seed,'twister'); initialRng = rng;
    runDirectory = "";
    if cfg.mode=="train"
        runDirectory = string(reserveRun(fullfile(root,'Training_Results','SAC','C14')));
        mkdir(fullfile(runDirectory,'checkpoints'));
        % Protect the source bytes BEFORE loading/evaluating/training the agent.
        % protected_start.mat is immutable; protected_best.mat starts here too.
        destinations = {'protected_start.mat','starting.mat','protected_best.mat'};
        for i = 1:numel(destinations)
            destination = fullfile(runDirectory,destinations{i});
            assert(~isfile(destination),'SAC:C14Protection','Refusing to overwrite a starting snapshot.');
            [ok,message] = copyfile(sourceCheckpoint,destination);
            assert(ok,'SAC:C14Protection','Could not protect source checkpoint: %s',message);
            assert(fileHash(destination)==cfg.c14Continuation.CheckpointSHA256, ...
                'SAC:C14Protection','Protected starting checkpoint is not an exact copy.');
        end
    end
    baseline = struct(); preservation = struct(); baselineVerification = struct();
    provenance = struct('checkpoint',cfg.startCheckpoint, ...
        'checkpointSHA256',cfg.c14Continuation.CheckpointSHA256, ...
        'configurationSHA256',cfg.c14Continuation.ConfigurationSHA256, ...
        'matlabVersion',string(version),'toolboxes',ver,'sourceHashes',sourceHashes(root), ...
        'completeAgentContinuation',true,'reconstructedAgent',false, ...
        'expertDemonstrations',false,'replayInjection',false);
    try
        loaded = load(sourceCheckpoint,'agent','selected','bestRate','selectionMetric');
        assert(isfield(loaded,'agent') && isa(loaded.agent,'rl.agent.rlSACAgent'), ...
            'SAC:C14Source','Starting checkpoint must contain the complete SAC agent.');
        agent = loaded.agent; % No constructor, setActor/setCritic, reset, or option assignments.
        assert(isfield(loaded,'bestRate') && loaded.bestRate==25/40 && ...
            isfield(loaded,'selectionMetric') && string(loaded.selectionMetric)=="P25ActiveRate", ...
            'SAC:C14Source','Source best metadata does not identify the selected 25/40 P25 policy.');
        [expectedReplay,sourceSelection] = c14SourceReplayMetadata(loaded,sourceDirectory,sourceCfg);
        assert(agent.ExperienceBuffer.Length==expectedReplay && expectedReplay>0, ...
            'SAC:C14Replay','Loaded replay length does not match the selected C13 checkpoint.');
        stateBefore = captureC14LearningState(agent);
        assert(numel(stateBefore.Replay)==expectedReplay,'SAC:C14Replay','Incomplete loaded replay contents.');
        [env,base] = SAC_Environment("build",envCfg);
        validatePathValidationBank(pathBanks,base);
        verifyAgent(agent,env);
        assert(isequal(getObservationInfo(agent).Dimension,[21 1]),'SAC:C14Interface','C14 requires 21 inputs.');
        assert(isequaln(publicOptionSnapshot(agent.AgentOptions),publicOptionSnapshot(sourceCfg.agentOptions)), ...
            'SAC:C14Options','Loaded agent options differ from the exact source configuration.');
        o = agent.AgentOptions;
        saveFields = {'Optimizer','Target','PolicyState','ExperienceBuffer'};
        assert(all(isfield(o.InfoToSave,saveFields)) && ...
            all(cellfun(@(name) isequal(o.InfoToSave.(name),true),saveFields)), ...
            'SAC:C14State','Source options must preserve every complete-agent serialization component.');
        assert(o.ActorOptimizerOptions.LearnRate==3e-6 && ...
            all([o.CriticOptimizerOptions.LearnRate]==3e-5) && ...
            o.EntropyWeightOptions.LearnRate==1e-8 && ...
            sourceCfg.agentOptions.EntropyWeightOptions.EntropyWeight==0.01 && ...
            sourceCfg.effectiveSACHyperparameters.EffectiveTargetEntropy==-7 && ...
            isempty(o.BatchDataRegularizerOptions), ...
            'SAC:C14Options','C14 requires the original C09 SAC options without imitation regularization.');
        assert(~isfield(base,'expertCoordinator'),'SAC:C14Autonomy','Expert coordination is prohibited.');
        cfg.agentOptions = agent.AgentOptions;
        cfg.effectiveSACHyperparameters = sourceCfg.effectiveSACHyperparameters;
        cfg.effectiveSACHyperparameters.Seed = cfg.seed;
        cfg.effectiveSACHyperparameters.AgentOptions = publicOptionSnapshot(agent.AgentOptions);
        cfg.effectiveSACHyperparameters.InitialReplayLength = expectedReplay;
        cfg.effectiveSACHyperparameters.CompleteAgentContinuation = true;
        cfg.c14Continuation.SourceSelection = sourceSelection;
        provenance.rewardParameters = base.params.reward;
        fprintf('\n=== C14 COMPLETE-AGENT CONTINUATION: BEFORE BASELINE ===\n');
        printOptionSnapshot(cfg.effectiveSACHyperparameters,"SAC");
        if cfg.mode=="train", fprintf('Starting checkpoint protected in %s.\n',runDirectory); end
        fprintf('Required baseline counts: 25 40 17 11 4 115 110.\n');
        [~,~,baseline.local] = evaluateTargets(agent,base,benchmarkGoals("local"));
        [~,~,baseline.workspace] = evaluateTargets(agent,base,benchmarkGoals("workspace"));
        [~,~,baseline.extra] = evaluateTargets(agent,base,cfg.extraGoals);
        baseline.pathTraining = evaluatePathGuidedTraining(agent,base,pathBanks);
        baselineVerification = c14BaselineCounts(baseline.pathTraining);
        preservation = verifyC14LearningState(stateBefore,agent);
        preservation.ExpectedReplayLength = expectedReplay;
        preservation.SourceSelection = sourceSelection;
        clear stateBefore loaded;
        assert(baselineVerification.Matched,'SAC:C14Baseline', ...
            'C14 baseline mismatch: expected [25 40 17 11 4 115 110], received %s. Training aborted.', ...
            mat2str(baselineVerification.ActualCounts));
        assert(environment.C14TrainingControl.isEligible(baseline.pathTraining), ...
            'SAC:C14Baseline','Verified source failed C14 checkpoint eligibility.');
    catch cause
        if strlength(runDirectory)>0
            failureReport = string(getReport(cause,'extended','hyperlinks','off'));
            save(fullfile(runDirectory,'preflight_failed.mat'), ...
                'cfg','provenance','baseline','baselineVerification','preservation','failureReport','-v7.3');
        end
        rethrow(cause);
    end
    result = struct('config',cfg,'provenance',provenance,'baseline',baseline, ...
        'baselineVerification',baselineVerification,'preservation',preservation, ...
        'pathBanks',pathBanks,'trainingStarted',false,'runDirectory',runDirectory);
    if cfg.mode=="evaluate", return; end

    guardControl = environment.C14TrainingControl(runDirectory,cfg.maxTrainingSteps,base.pathTrainingTracker);
    trainingOptions = rlTrainingOptions( ...
        MaxEpisodes=cfg.maxTrainingSteps,MaxStepsPerEpisode=400, ...
        StopTrainingCriteria="Custom", ...
        StopTrainingValue=@(trainingStats) guardControl.shouldStop(trainingStats), ...
        SaveAgentCriteria="None",UseParallel=false,StopOnError="on", ...
        ScoreAveragingWindowLength=5,Plots="training-progress",Verbose=true);
    trainingRng = rng;
    save(fullfile(runDirectory,'config.mat'),'cfg','envCfg','provenance','pathBanks', ...
        'initialRng','trainingRng','trainingOptions','baselineVerification','preservation','-v7.3');
    pathTraining = baseline.pathTraining;
    save(fullfile(runDirectory,'starting.mat'),'baseline','pathTraining', ...
        'baselineVerification','preservation','-append');
    guardControl.observe(agent,pathTraining,"starting.mat",false);
    evaluator = rlCustomEvaluator( ...
        @(a,e,info) periodicEvaluationPathGuided(a,e,info,base,runDirectory,pathBanks,guardControl), ...
        EvaluationFrequency=cfg.evaluateEvery);
    base.pathTrainingTracker.begin(cfg.maxTrainingSteps);
    try
        trainingStatistics = train(agent,env,trainingOptions,Evaluator=evaluator);
    catch cause
        trainingOutcomes = base.pathTrainingTracker.snapshot();
        interruptedRng = rng; guardState = guardControl.snapshot();
        failureReport = string(getReport(cause,'extended','hyperlinks','off'));
        save(fullfile(runDirectory,'interrupted.mat'),'agent','trainingOutcomes', ...
            'interruptedRng','guardState','failureReport','-v7.3');
        saveC13TrainingStatistics(runDirectory,trainingOutcomes);
        rethrow(cause);
    end
    finalRng = rng;
    trainingOutcomes = base.pathTrainingTracker.snapshot();
    guardControl.shouldStop(struct());
    guardState = guardControl.snapshot();
    save(fullfile(runDirectory,'final.mat'),'agent','trainingStatistics','finalRng', ...
        'trainingOutcomes','guardState','-v7.3');
    saveC13TrainingStatistics(runDirectory,trainingOutcomes);
    finalPathTraining = evaluatePathGuidedTraining(agent,base,pathBanks);
    pathTraining = finalPathTraining;
    save(fullfile(runDirectory,'final.mat'),'pathTraining','-append');
    guardControl.observe(agent,pathTraining,"final.mat",false);
    guardState = guardControl.snapshot();
    save(fullfile(runDirectory,'final.mat'),'guardState','-append');
    selected = guardState.Selected; bestRate = guardState.BestRate;
    selectionMetric = "P25ActiveRate"; selectionFound = strlength(selected)>0;
    assert(selectionFound && bestRate>=25/40,'SAC:C14Protection','Starting policy protection was lost.');
    [ok,message] = copyfile(guardState.ProtectedBestFile,fullfile(runDirectory,'best.mat'));
    assert(ok,'SAC:C14Protection','Could not save the complete protected best: %s',message);
    config = cfg;
    protectedBestFile = guardState.ProtectedBestFile;
    save(fullfile(runDirectory,'results.mat'),'config','cfg','provenance','baseline','finalPathTraining', ...
        'pathBanks','baselineVerification','preservation','trainingOutcomes','selected','bestRate', ...
        'selectionMetric','selectionFound','guardState','protectedBestFile','-v7.3');
    fprintf('\nC14 stopped: %s\nBest P25 active: %.1f%% (%s)\n', ...
        guardState.StopReason,100*bestRate,selected);
    result.trainingStarted = trainingOutcomes.Interactions>0;
    result.finalPathTraining = finalPathTraining; result.trainingOutcomes = trainingOutcomes;
    result.selected = selected; result.bestRate = bestRate; result.selectionMetric = selectionMetric;
    result.selectionFound = selectionFound; result.guardState = guardState;
    result.protectedBestFile = guardState.ProtectedBestFile;
end

function report = c14BaselineCounts(pathTraining)
    assert(numel(pathTraining.Levels)==4 && numel(pathTraining.Fixed.Success)==120 && ...
        numel(pathTraining.Random.Success)==120,'SAC:C14Baseline','Incomplete C14 benchmarks.');
    for i = 1:4
        assert(numel(pathTraining.Levels(i).Active.Success)==40 && ...
            numel(pathTraining.Levels(i).Inactive.Success)==40, ...
            'SAC:C14Baseline','Each path validation condition must contain forty cases.');
    end
    actual = [sum(pathTraining.Levels(1).Active.Success),sum(pathTraining.Levels(1).Inactive.Success), ...
        sum(pathTraining.Levels(2).Active.Success),sum(pathTraining.Levels(3).Active.Success), ...
        sum(pathTraining.Levels(4).Active.Success),sum(pathTraining.Fixed.Success),sum(pathTraining.Random.Success)];
    expected = [25 40 17 11 4 115 110];
    labels = ["P25Active","P25Inactive","P50Active","P75Active","P100Active","Fixed","Random"];
    report = struct('Names',labels,'ExpectedCounts',expected,'ActualCounts',actual, ...
        'BenchmarkCounts',[40 40 40 40 40 120 120],'Matched',isequal(actual,expected));
    disp(table(labels.',expected.',actual.','VariableNames',{'Benchmark','Expected','Actual'}));
end

function [expectedReplay,selection] = c14SourceReplayMetadata(loaded,sourceDirectory,sourceCfg)
% Derive the expected replay length from the selected immutable C13 snapshot.
    assert(isfield(loaded,'selected'),'SAC:C14Replay','Source best is missing its selected-checkpoint provenance.');
    selection = replace(string(loaded.selected),"\","/");
    assert(isscalar(selection) && (any(selection==["starting.mat","final.mat"]) || ...
        ~isempty(regexp(char(selection),'^checkpoints/Evaluation_[0-9]{6}\.mat$','once'))), ...
        'SAC:C14Replay','Unexpected source selection path.');
    selectedFile = fullfile(sourceDirectory,selection);
    assert(isfile(selectedFile),'SAC:C14Replay','Missing selected C13 snapshot metadata.');
    metadata = load(selectedFile,'pathTraining','trainingOutcomes','baseline'); % Never another agent.
    if isfield(metadata,'pathTraining')
        selectedReport = metadata.pathTraining;
    else
        assert(isfield(metadata,'baseline') && isfield(metadata.baseline,'pathTraining'), ...
            'SAC:C14Replay','Missing source path-training report.');
        selectedReport = metadata.baseline.pathTraining;
    end
    sourceCounts = c14BaselineCounts(selectedReport);
    assert(sourceCounts.Matched,'SAC:C14Source','Selected source metadata differs from the prescribed C13 results.');
    if isfield(metadata,'trainingOutcomes')
        interactions = metadata.trainingOutcomes.Interactions;
    else
        interactions = selectedReport.TrainingOutcomes.Interactions;
    end
    validateattributes(interactions,{'double'},{'scalar','integer','nonnegative','finite'});
    expectedReplay = min(interactions,sourceCfg.agentOptions.ExperienceBufferLength);
end

function state = captureC14LearningState(agent)
% Read-only R2025b state inspection, matching the existing SAC regression checks.
    saved = saveobj(agent);
    required = {'Actor','Critic','TargetCritic','ActorOptimizer','CriticOptimizer', ...
        'EntropyOptimizer','PolicyState'};
    assert(all(isfield(saved,required)),'SAC:C14State','Incomplete serialized SAC learning state.');
    state = struct();
    state.Actor = getLearnableParameters(saved.Actor); state.ActorState = saved.Actor.State;
    assert(numel(saved.Critic)==2 && numel(saved.TargetCritic)==2, ...
        'SAC:C14State','C14 requires both critics and target critics.');
    for i = 1:2
        state.Critics{i} = getLearnableParameters(saved.Critic(i));
        state.CriticStates{i} = saved.Critic(i).State;
        state.Targets{i} = getLearnableParameters(saved.TargetCritic(i));
        state.TargetStates{i} = saved.TargetCritic(i).State;
    end
    previousWarning = warning('off','MATLAB:structOnObject');
    warningGuard = onCleanup(@() warning(previousWarning)); %#ok<NASGU>
    state.ActorOptimizer = struct(saved.ActorOptimizer);
    state.CriticOptimizer = cell(1,numel(saved.CriticOptimizer));
    for i = 1:numel(saved.CriticOptimizer)
        state.CriticOptimizer{i} = struct(saved.CriticOptimizer(i));
    end
    state.EntropyOptimizer = struct(saved.EntropyOptimizer);
    state.PolicyState = saved.PolicyState;
    state.Options = publicOptionSnapshot(agent.AgentOptions);
    state.ReplayLength = agent.ExperienceBuffer.Length;
    state.Replay = allExperiences(agent.ExperienceBuffer);
    % Compare other serialized value fields too, including learned entropy and
    % scheduling values when exposed. Do not compare opaque helper handles by
    % identity: serialization may create new helper objects without state changes.
    excluded = [required {'AgentOptions','ExperienceBuffer'}];
    extraNames = setdiff(fieldnames(saved),excluded);
    state.OtherSerializedValueState = struct();
    for i = 1:numel(extraNames)
        value = saved.(extraNames{i});
        if isnumeric(value) || islogical(value) || ischar(value) || isstring(value) || isa(value,'dlarray')
            state.OtherSerializedValueState.(extraNames{i}) = value;
        end
    end
end

function report = verifyC14LearningState(before,agent)
    after = captureC14LearningState(agent);
    names = fieldnames(before);
    report = struct();
    for i = 1:numel(names)
        report.(names{i}) = isequaln(before.(names{i}),after.(names{i}));
        assert(report.(names{i}),'SAC:C14State','Baseline evaluation changed SAC state: %s.',names{i});
    end
    report.ReplayCount = after.ReplayLength;
    report.AllPreserved = true;
    fprintf('Complete learning state preserved: actor, both critics/targets, all optimizers, policy state and %d replay experiences.\n', ...
        report.ReplayCount);
end

function [options,init] = freshSACSettings(curriculum,c13UseC09Hyperparameters)
%FRESHSACSETTINGS Actual shared fresh-agent implementation, including C09.
% Moved intact from the original fresh-agent branch. The opt-in C13 profile
% enters the C09 branch instead of applying the original C13 overrides.
    options = rlSACAgentOptions( ...
        SampleTime=0.05,DiscountFactor=0.995,ExperienceBufferLength=100000, ...
        MiniBatchSize=128,TargetSmoothFactor=1e-3);
    options.ActorOptimizerOptions.LearnRate = 3e-5;
    co = options.CriticOptimizerOptions;
    for i = 1:numel(co), co(i).LearnRate=3e-5; end
    options.CriticOptimizerOptions = co;
    options.EntropyWeightOptions.LearnRate = 3e-5;
    useC09 = curriculum==9 || (curriculum==13 && c13UseC09Hyperparameters);
    if useC09
        options.ActorOptimizerOptions.LearnRate = 3e-6;
        options.EntropyWeightOptions.EntropyWeight = 0.01;
        options.EntropyWeightOptions.LearnRate = 1e-8;
        options.ResetExperienceBufferBeforeTraining = false;
        % Preserve C09's automatic TargetEntropy rather than the C13 override.
    end
    if curriculum==13 && ~c13UseC09Hyperparameters
        options.ActorOptimizerOptions.LearnRate = 3e-4;
        co = options.CriticOptimizerOptions;
        for i = 1:numel(co), co(i).LearnRate=3e-4; end
        options.CriticOptimizerOptions = co;
        options.EntropyWeightOptions.EntropyWeight = 1;
        options.EntropyWeightOptions.LearnRate = 3e-4;
        options.EntropyWeightOptions.TargetEntropy = -7;
        options.ResetExperienceBufferBeforeTraining = false;
    end
    options.NumWarmStartSteps = 512;
    options.LearningFrequency = 1;
    options.NumEpoch = 1;
    options.MaxMiniBatchPerEpoch = 1;
    options.PolicyUpdateFrequency = 5;
    options.InfoToSave = struct('Optimizer',true,'Target',true, ...
        'PolicyState',true,'ExperienceBuffer',true);
    init = rlAgentInitializationOptions( ...
        NumHiddenUnit=128,UseRNN=false,Normalization="none");
end

function snapshot = publicOptionSnapshot(value)
%PUBLICOPTIONSNAPSHOT Save every public option, including nested optimizers.
% Reads supported properties; no hidden optimizer states or trained networks.
    if isempty(value) || isstring(value) || isnumeric(value) || islogical(value) || ischar(value)
        snapshot = value;
    elseif iscell(value)
        snapshot = cell(size(value));
        for i = 1:numel(value), snapshot{i}=publicOptionSnapshot(value{i}); end
    elseif isstruct(value) || isobject(value)
        entries = cell(size(value));
        for i = 1:numel(value)
            if isstruct(value), names=fieldnames(value(i)); else, names=properties(value(i)); end
            names = sort(names);
            entry = struct();
            for j = 1:numel(names)
                entry.(names{j}) = publicOptionSnapshot(value(i).(names{j}));
            end
            entries{i} = entry;
        end
        if isscalar(value), snapshot=entries{1}; else, snapshot=entries; end
    else
        snapshot = value;
    end
end

function printOptionSnapshot(value,prefix)
%PRINTOPTIONSNAPSHOT Include nested optimizer algorithms/parameters in output.
    if isstruct(value) && isscalar(value)
        names = fieldnames(value);
        for i = 1:numel(names)
            printOptionSnapshot(value.(names{i}),prefix+"."+string(names{i}));
        end
    elseif iscell(value) && ~isempty(value)
        for i = 1:numel(value)
            printOptionSnapshot(value{i},prefix+"["+string(i)+"]");
        end
    else
        fprintf('%s = ',char(prefix));
        disp(value);
    end
end

function [agent, transfer] = reconstructC12AdaptiveAgent(sourceAgent)
%RECONSTRUCTC12ADAPTIVEAGENT Transfer trained networks using public APIs.
% The constructor owns fresh optimizer/target state and an empty replay buffer.
% Never assign the source agent's ExperienceBuffer or hidden learning state.
    actor = getActor(sourceAgent);
    critics = getCritic(sourceAgent);
    assert(numel(critics) == 2, ...
        'Adaptive transfer requires both trained C10 critics.');

    % Snapshot each network separately: getLearnableParameters on an array
    % must not accidentally verify only the first critic.
    actorParameters = getLearnableParameters(actor);
    criticParameters = cell(1,2);
    for i = 1:2
        criticParameters{i} = getLearnableParameters(critics(i));
    end

    options = sourceAgent.AgentOptions;
    inheritedOptions = options;
    assert(options.NumWarmStartSteps == 512, ...
        'Adaptive transfer must inherit the 512-step warm-up.');
    saveFields = {'Optimizer','Target','PolicyState','ExperienceBuffer'};
    assert(all(isfield(options.InfoToSave,saveFields)) && ...
        all(cellfun(@(name) isequal(options.InfoToSave.(name),true),saveFields)), ...
        'Adaptive transfer requires full agent checkpoint serialization.');

    options.ActorOptimizerOptions.LearnRate = 3e-4;
    co = options.CriticOptimizerOptions;
    for i = 1:numel(co)
        co(i).LearnRate = 3e-4;
    end
    options.CriticOptimizerOptions = co;
    options.EntropyWeightOptions.EntropyWeight = 1;
    options.EntropyWeightOptions.LearnRate = 3e-4;
    options.EntropyWeightOptions.TargetEntropy = -7;
    options.PolicyUpdateFrequency = 1;

    agent = rlSACAgent(actor,critics,options);
    assert(isequaln(agent.AgentOptions,options), ...
        'The reconstructed SAC options differ from the requested options.');
    assert(isequaln(getLearnableParameters(getActor(agent)),actorParameters), ...
        'Adaptive transfer changed trained actor parameters.');
    transferredCritics = getCritic(agent);
    assert(numel(transferredCritics) == 2, ...
        'The reconstructed SAC agent must retain both critics.');
    for i = 1:2
        assert(isequaln(getLearnableParameters(transferredCritics(i)), ...
            criticParameters{i}), ...
            'Adaptive transfer changed trained critic %d parameters.',i);
    end
    assert(agent.ExperienceBuffer.Length == 0, ...
        'Adaptive transfer must start with an empty replay buffer.');

    transfer = struct('enabled',true, ...
        'initialization',"rlSACAgent(actor,critics,options)", ...
        'inheritedAgentOptions',inheritedOptions, ...
        'effectiveAgentOptions',agent.AgentOptions, ...
        'actorParametersIdentical',true, ...
        'criticParametersIdentical',[true true], ...
        'initialReplayLength',agent.ExperienceBuffer.Length, ...
        'historicalReplayCopied',false, ...
        'optimizerInitialization',"fresh constructor state", ...
        'targetCriticInitialization',"constructor from transferred critics");

    fprintf('\n=== C12A ADAPTIVE TRANSFER ===\n');
    fprintf('Actor learning rate: %.2e\n',options.ActorOptimizerOptions.LearnRate);
    fprintf('Critic learning rates:');
    fprintf(' %.2e',[options.CriticOptimizerOptions.LearnRate]);
    fprintf('\nInitial entropy weight: %g | Entropy learning rate: %.2e | Target entropy: %g\n', ...
        options.EntropyWeightOptions.EntropyWeight, ...
        options.EntropyWeightOptions.LearnRate, ...
        options.EntropyWeightOptions.TargetEntropy);
    fprintf('Policy update frequency: %d | Warm-up: %d | Replay experiences: %d\n', ...
        options.PolicyUpdateFrequency,options.NumWarmStartSteps, ...
        agent.ExperienceBuffer.Length);
    fprintf('Actor and both critics: exact parameter equality verified.\n');
    disp(agent.AgentOptions);
end


function verifyAgent(agent, env)
%VERIFYAGENT Confirm checkpoint compatibility with the intended SAC setup.
% A mismatch here could silently alter continuation training.
    oi = getObservationInfo(agent);
    ai = getActionInfo(agent);
    o = agent.AgentOptions;

    expectedObservation = getObservationInfo(env);
    assert(any(oi.Dimension(1)==[14 21]) && ...
        isequal(oi.Dimension,expectedObservation.Dimension) && isequal(ai.Dimension,[7 1]));
    assert(isequal(ai.LowerLimit, -ones(7, 1)) && ...
        isequal(ai.UpperLimit, ones(7, 1)));
    assert(isequal(getActionInfo(env).Dimension, ai.Dimension));

    assert(o.PolicyUpdateFrequency == 5 && o.CriticUpdateFrequency == 1);
    assert(o.ActorOptimizerOptions.LearnRate>0 && ...
        all([o.CriticOptimizerOptions.LearnRate]==3e-5));
    assert(ismember(o.EntropyWeightOptions.LearnRate, [0 1e-8 3e-5]) && ...
     o.SampleTime == 0.05 && o.DiscountFactor == 0.995);
    assert(o.MiniBatchSize == 128 && o.ExperienceBufferLength == 100000 && ...
        o.NumWarmStartSteps == 512);
    assert(o.LearningFrequency == 1 && o.NumEpoch == 1 && ...
        o.MaxMiniBatchPerEpoch == 1);
    assert(o.TargetSmoothFactor == 1e-3 && o.TargetUpdateFrequency == 1 && ...
        ~o.ResetExperienceBufferBeforeTraining);
    assert(all(structfun(@(x) logical(x), o.InfoToSave)), ...
        'Continuation state must be retained.');
end


function goals = benchmarkGoals(name)
%BENCHMARKGOALS Return fixed offsets [m] used for policy comparison.
% The original 14-target set must remain unchanged across curricula.
    if name == "local"
        [x, y] = ndgrid([0.03 0.035 0.04], [-0.005 0 0.005]);
        goals = [ ...
            x(:), y(:), zeros(9, 1); ...
            0.045, -0.005, 0; ...
            0.045,  0.005, 0; ...
            0.050,  0,     0; ...
            0.040, -0.010, 0; ...
            0.040,  0.010, 0];
    else
        [x, y] = ndgrid( ...
            [0.03 0.04 0.05 0.06 0.08], ...
            [-0.015 -0.01 -0.005 0 0.01]);
        goals = [x(:), y(:), zeros(25, 1)];
    end
end


function [statistic, scores, data] = ...
    evaluateTargets(agent,base,goals,initialQ,obstacleScenarios,policyObstacleEncoding,recordClearance)

    if nargin < 4
        initialQ = [];
    end
    if nargin < 5
        obstacleScenarios = [];
    end
    if nargin < 6
        policyObstacleEncoding = [];
    end
    if nargin < 7, recordClearance = false; end
    if ~isempty(policyObstacleEncoding)
        validateattributes(policyObstacleEncoding, {'double'}, ...
            {'size',[4 1],'real','finite'});
    end
%EVALUATETARGETS Deterministic rollout from the same ready state for each goal.
% Success requires final error <= 2 cm and failure code zero.
    policy = getGreedyPolicy(agent);
    expectedDimension = 14;
    if isfield(base.params,'linkClearanceObservations') && base.params.linkClearanceObservations
        expectedDimension = 21;
    end
    assert(isequal(getObservationInfo(agent).Dimension,[expectedDimension 1]) && ...
        isequal(getActionInfo(agent).Dimension,[7 1]), ...
        'SAC:EvaluationInterface','Agent and selected observation representation do not match.');
    n = size(goals, 1);
    scores = zeros(n, 1);

    data = struct( ...
        'Goals', goals, ...
        'Success', false(n, 1), ...
        'FinalErrors', zeros(n, 1), ...
        'FailureCodes', zeros(n, 1), ...
        'Steps', zeros(n, 1));
    if recordClearance
        data.InitialTargetDistances = zeros(n,1);
        data.InitialObstacleClearances = zeros(n,1);
        data.MinimumObstacleClearances = zeros(n,1);
        data.ObstacleContacts = false(n,1);
    end

    for i = 1:n

    state = base;
    if isfield(state,'expertCoordinator'), state=rmfield(state,'expertCoordinator'); end

    if ~isempty(initialQ)
        state.q = initialQ(i,:);
    end

    state.target = base.pEE + goals(i,:).';
    if ~isempty(obstacleScenarios)
        % Numerical replay only: base.params has no scenario sampling/IK/RRT.
        state.params = base.params;
        state.q = obstacleScenarios.InitialQ(i,:);
        state.pEE = obstacleScenarios.InitialPositions(i,:).';
        state.target = obstacleScenarios.AbsoluteTargets(i,:).';
        state.obstacle = collisionSphere(obstacleScenarios.ObstacleRadii(i));
        state.obstacle.Pose = trvec2tform(obstacleScenarios.ObstacleCenters(i,:));
    end
        [obs, state] = environment.resetFunction(state);
        obs = SAC_Environment("encode",obs,state);
        if recordClearance
            data.InitialTargetDistances(i) = norm(state.target-state.pEE);
            [clearance,contact] = diagnosticObstacleClearance(state.q,state);
            data.InitialObstacleClearances(i) = clearance;
            data.MinimumObstacleClearances(i) = clearance;
            data.ObstacleContacts(i) = contact;
        end
        policyObs = obs;
        if ~isempty(policyObstacleEncoding)
            policyObs(11:14) = policyObstacleEncoding;
        end

        for k = 1:400
            action = getAction(policy, {policyObs});
            if recordClearance
                attemptedQ = state.q;
                attemptedQ(1:7) = attemptedQ(1:7) + ...
                    action{1}(:).'.*state.params.maxIncrement(:).';
            end
            [obs, ~, done, state] = SAC_Environment("step", action{1}, state);
            if recordClearance
                clearanceQ = state.q;
                % Colliding actions leave state.q at the previous valid pose.
                if state.failureCode == 3, clearanceQ = attemptedQ; end
                [clearance,contact] = diagnosticObstacleClearance(clearanceQ,state);
                data.MinimumObstacleClearances(i) = ...
                    min(data.MinimumObstacleClearances(i),clearance);
                data.ObstacleContacts(i) = data.ObstacleContacts(i) || contact;
            end
            policyObs = obs;
            if ~isempty(policyObstacleEncoding)
                policyObs(11:14) = policyObstacleEncoding;
            end
            if done
                break;
            end
        end

        data.FinalErrors(i) = norm(state.target - state.pEE);
        data.FailureCodes(i) = state.failureCode;
        data.Steps(i) = k;
        scores(i) = data.FinalErrors(i) <= 0.02 && state.failureCode == 0;
    end

    data.Success = logical(scores);
    statistic = mean(scores);
    data.OverallSuccessRate = statistic;
end


function [clearance,contact] = diagnosticObstacleClearance(q,state)
% Surface separation of the whole arm from the physical sphere, not EE-center
% distance. Robotics Toolbox reports NaN for overlap; report it as zero surface
% separation with an explicit contact flag. No penetration depth is inferred.
    [~,distances] = collision.checkRobotCollision( ...
        state.robot,q,state.obstacle,state.params.skipPairs);
    contact = any(isnan(distances) | distances == 0);
    distances(isnan(distances)) = 0;
    clearance = min(distances);
end

function report = evaluateBalancedWorkspace(agent, base, workspaceData)
%EVALUATEBALANCEDWORKSPACE Compare mirrored Y regions without changing the grid.
% Reuse all existing workspace rollouts; evaluate only missing positive goals.
% Y=0 is reported separately and excluded from the equal-weight side average.
    negative = workspaceData.Goals(:, 2) < 0;
    positiveGoals = workspaceData.Goals(negative, :);
    positiveGoals(:, 2) = -positiveGoals(:, 2);
    missing = ~ismember(positiveGoals, workspaceData.Goals, 'rows');
    [~, ~, additionalData] = evaluateTargets(agent, base, positiveGoals(missing, :));

    goals = [workspaceData.Goals; additionalData.Goals];
    success = [workspaceData.Success; additionalData.Success];
    negative = goals(:, 2) < 0;
    positive = goals(:, 2) > 0;
    center = goals(:, 2) == 0;
    report = struct( ...
        'NegativeSuccesses', sum(success(negative)), ...
        'NegativeCount', sum(negative), ...
        'NegativeRate', mean(success(negative)), ...
        'PositiveSuccesses', sum(success(positive)), ...
        'PositiveCount', sum(positive), ...
        'PositiveRate', mean(success(positive)), ...
        'CenterSuccesses', sum(success(center)), ...
        'CenterCount', sum(center), ...
        'AdditionalData', additionalData);
    report.BalancedRate = (report.NegativeRate + report.PositiveRate) / 2;
    fprintf('Balanced Y: negative %d/%d | positive %d/%d | mean %.1f%%\n', ...
        report.NegativeSuccesses, report.NegativeCount, ...
        report.PositiveSuccesses, report.PositiveCount, 100 * report.BalancedRate);
end


function [statistic, scores, data] = periodicEvaluation(agent, ~, info, base, runDirectory, cfg)
%PERIODICEVALUATION Evaluate current policy and save its full agent state.
    [statistic, scores, data] = evaluateTargets( ...
        agent, base, benchmarkGoals("local"));
    [workspaceRate, ~, workspaceData] = evaluateTargets( ...
        agent, base, benchmarkGoals("workspace"));

    fprintf("Local: %d/14 | Workspace: %d/25\n", ...
        sum(data.Success),sum(workspaceData.Success));
    if cfg.curriculum == 7 || cfg.balancedEvaluation
        balancedReport = evaluateBalancedWorkspace(agent, base, workspaceData);
    end

    files = dir(fullfile(runDirectory, 'checkpoints', 'Evaluation_*.mat'));
    destination = fullfile(runDirectory, 'checkpoints', ...
        sprintf('Evaluation_%06d.mat', numel(files) + 1));
    assert(~isfile(destination), 'Refusing to overwrite checkpoint.');

    rngState = rng;
    save(destination, ...
        'agent', 'statistic', 'scores', 'data', 'info', 'rngState', ...
        'workspaceRate', 'workspaceData', '-v7.3');
    if cfg.curriculum == 7 || cfg.balancedEvaluation
        save(destination, 'balancedReport', '-append');
    end
end


function folder = reserveRun(parent)
%RESERVERUN Create a new run directory without overwriting an existing run.
    if ~isfolder(parent)
        mkdir(parent);
    end

    % Java mkdir returns false when the directory already exists.
    for i = 1:999999
        folder = fullfile(parent, sprintf('Run_%03d', i));
        directory = java.io.File(folder);
        if directory.mkdir()
            return;
        end
        assert(isfolder(folder), 'Cannot create run directory.');
    end

    error('SAC:RunDirectory', 'No free run directory.');
end


function hashes = sourceHashes(root)
%SOURCEHASHES Record source-file checksums for experiment provenance.
    files = [ ...
        dir(fullfile(root, 'Scripts', 'SAC_*.m')); ...
        dir(fullfile(root, 'Scripts', 'diagnoseC13LinkClearanceObservations.m')); ...
        dir(fullfile(root, 'Scripts', 'robot_setup.m')); ...
        dir(fullfile(root, '+environment', 'stepFunction.m')); ...
        dir(fullfile(root, '+environment', 'resetFunction.m')); ...
        dir(fullfile(root, '+environment', 'reverseCurriculumStart.m')); ...
        dir(fullfile(root, '+environment', 'checkScenarioFeasibility.m')); ...
        dir(fullfile(root, '+environment', 'resetEpisodeWithRetries.m')); ...
        dir(fullfile(root, '+environment', 'buildPathGuidedReverseBank.m')); ...
        dir(fullfile(root, '+environment', 'selectPathGuidedStarts.m')); ...
        dir(fullfile(root, '+environment', 'samplePathGuidedScenario.m')); ...
        dir(fullfile(root, '+environment', 'PathGuidedTrainingTracker.m')); ...
        dir(fullfile(root, '+environment', 'PathGuardedResumeControl.m')); ...
        dir(fullfile(root, '+environment', 'C14TrainingControl.m')); ...
        dir(fullfile(root, '+environment', 'C15TrainingControl.m')); ...
        dir(fullfile(root, '+environment', 'evaluateC15Policies.m')); ...
        dir(fullfile(root, '+environment', 'ExpertDemonstrationCoordinator.m')); ...
        dir(fullfile(root, '+environment', 'executeExpertDemonstration.m')); ...
        dir(fullfile(root, '+environment', 'diagnoseExpertDemonstrations.m')); ...
        dir(fullfile(root, '+kinematics', '*.m')); ...
        dir(fullfile(root, '+collision', '*.m'))];

    hashes = struct('file', {}, 'sha256', {});
    for i = 1:numel(files)
        path = fullfile(files(i).folder, files(i).name);
        hashes(i) = struct( ...
            'file', string(erase(path, [root filesep])), ...
            'sha256', fileHash(path));
    end
end


function hash = fileHash(path)
%FILEHASH Compute the SHA-256 checksum of a file in one-megabyte chunks.
    fid = fopen(path, 'rb');
    assert(fid >= 0, 'Cannot read file.');
    guard = onCleanup(@() fclose(fid));

    digest = java.security.MessageDigest.getInstance('SHA-256');
    while ~feof(fid)
        digest.update(fread(fid, 1048576, '*uint8'));
    end

    hash = string(lower(reshape(dec2hex( ...
        typecast(digest.digest(), 'uint8'), 2).', 1, [])));
end
function goals = benchmark3D()

    % Recreate identical validation targets without consuming training RNG.
    validationStream = RandStream('mt19937ar','Seed',2032);
    goals = [0.03 -0.06 -0.08] + ...
        rand(validationStream,80,3) .* [0.09 0.12 0.08];

end

function report = evaluateC08(agent,base)

    % Evaluate retention of the complete C07 XY region
    [X,Y] = ndgrid( ...
        [0.03 0.04 0.05 0.06 0.08], ...
        [-0.015 -0.01 -0.005 0 0.005 0.01 0.015]);

    xyGoals = [X(:),Y(:),zeros(numel(X),1)];

    [xyRate,~,xyData] = ...
        evaluateTargets(agent,base,xyGoals);

    % Evaluate expanded 3D reaching
    goals = benchmark3D();

    [xyzRate,~,xyzData] = ...
        evaluateTargets(agent,base,goals);

    % Store complete evaluation results
    report = struct( ...
        'XYRate',xyRate, ...
        'XYZRate',xyzRate, ...
        'XY',xyData, ...
        'XYZ',xyzData);

    fprintf("\n=== C08 EVALUATION ===\n");

    fprintf("XY retention: %d/35\n", ...
        sum(xyData.Success));

    fprintf("3D reaching: %d/80\n", ...
        sum(xyzData.Success));

    fprintf("Mean error: %.2f cm\n", ...
        100*mean(xyzData.FinalErrors));

    fprintf("Median error: %.2f cm\n", ...
        100*median(xyzData.FinalErrors));

    fprintf("Joint failures: %d\n", ...
        sum(xyzData.FailureCodes==2));

    fprintf("Collisions: %d\n", ...
        sum(xyzData.FailureCodes==3));

    fprintf("Timeouts: %d\n", ...
        sum(xyzData.FailureCodes==4));

    fprintf("Mean successful steps: %.1f\n", ...
        mean(xyzData.Steps(xyzData.Success)));

    % Directional performance
    for direction = [-1 1]

        mask = direction*goals(:,2) > 0;

        fprintf("Y direction %+d: %d/%d\n", ...
            direction, ...
            sum(xyzData.Success & mask), ...
            sum(mask));

    end

    % Four disjoint depth intervals; include Z=0 in the final interval.
    edges = [-0.08 -0.06 -0.04 -0.02 0];
    for i = 1:numel(edges)-1

        mask = goals(:,3) >= edges(i) & goals(:,3) < edges(i+1);
        closing = ')';
        if i == numel(edges)-1
            mask = mask | goals(:,3) == edges(i+1);
            closing = ']';
        end

        fprintf("Z [%.1f, %.1f%s cm: %d/%d\n", ...
            100*edges(i),100*edges(i+1),closing, ...
            sum(xyzData.Success & mask), ...
            sum(mask));

    end
end
function [statistic,scores,data] = ...
    periodicEvaluationC08(agent,~,info,base,runDirectory)

    c08 = evaluateC08(agent,base);

    statistic = c08.XYZRate;
    scores = double(c08.XYZ.Success);
    data = c08.XYZ;

    files = dir(fullfile(runDirectory, ...
        "checkpoints","Evaluation_*.mat"));

    destination = fullfile(runDirectory, ...
        "checkpoints", ...
        sprintf("Evaluation_%06d.mat",numel(files)+1));

    assert(~isfile(destination), ...
        "Refusing to overwrite checkpoint.");

    rngState = rng;

    save(destination, ...
        'agent','statistic','scores','data', ...
        'c08','info','rngState','-v7.3');

end

function report = evaluateC10(agent,base)

    %% Familiar C09 region
    familiarGoals = benchmark3D();

    [familiarRate,~,familiarData] = ...
        evaluateTargets(agent,base,familiarGoals);

    %% Original full workspace
    box = base.params.workspaceBox;

    stream = RandStream('mt19937ar','Seed',2037);

    N = 120;

    targets = box(:,1).' + ...
        rand(stream,N,3).*diff(box,1,2).';

    % evaluateTargets expects offsets, not absolute coordinates
    goals = targets - base.pEE.';

    [fullRate,~,fullData] = ...
        evaluateTargets(agent,base,goals);

    %% Store evaluation results
    report = struct( ...
        'FamiliarRate',familiarRate, ...
        'FullRate',fullRate, ...
        'Familiar',familiarData, ...
        'Full',fullData, ...
        'AbsoluteTargets',targets);

    %% Print results
    fprintf("\n=== C10 EVALUATION ===\n");

    fprintf("C09 retention: %d/80\n", ...
        sum(familiarData.Success));

    fprintf("Full workspace: %d/%d (%.1f%%)\n", ...
        sum(fullData.Success),N,100*fullRate);

    fprintf("Mean error: %.3f cm\n", ...
        100*mean(fullData.FinalErrors));

    fprintf("Joint failures: %d\n", ...
        sum(fullData.FailureCodes==2));

    fprintf("Collisions: %d\n", ...
        sum(fullData.FailureCodes==3));

    fprintf("Timeouts: %d\n", ...
        sum(fullData.FailureCodes==4));

    fprintf("Mean successful steps: %.1f\n", ...
        mean(fullData.Steps(fullData.Success)));

end
function [statistic,scores,data] = ...
    periodicEvaluationC10(agent,~,info,base,runDirectory)

    c10 = evaluateC10(agent,base);

    statistic = c10.FullRate;
    scores = double(c10.Full.Success);
    data = c10.Full;

    files = dir(fullfile(runDirectory, ...
        "checkpoints","Evaluation_*.mat"));

    destination = fullfile(runDirectory, ...
        "checkpoints", ...
        sprintf("Evaluation_%06d.mat",numel(files)+1));

    assert(~isfile(destination), ...
        "Refusing to overwrite checkpoint.");

    rngState = rng;

    save(destination, ...
        'agent','statistic','scores','data', ...
        'c10','info','rngState','-v7.3');

end
function result = selectWorkspaceCheckpoint( ...
    agent,base,baseline,runDirectory,result,c12Bank,guardControl)

    %% 1. Curriculum-specific selection criteria

    if result.config.c12PathGuidedTraining
        key = "pathTraining";
        finalKey = "finalPathTraining";
        selectionMetric = "P50ActiveRate";
        eligible = @(r) sum(r.Fixed.Success)>=114 && sum(r.Random.Success)>=108;
        if result.config.c12PathGuardedResume
            eligible = @(r) environment.PathGuardedResumeControl.isEligible(r);
        end
        metric = @(r) r.P50ActiveRate;
        if result.config.curriculum==13
            selectionMetric = "P25ActiveRate";
            metric = @(r) r.P25ActiveRate;
        end
        evaluate = @(a,b) evaluatePathGuidedTraining(a,b,result.pathBanks);
    elseif result.config.curriculum == 10

        key = "c10";
        finalKey = "finalC10";
        selectionMetric = "FullRate";

        eligible = @(r) sum(r.Familiar.Success)>=72;
        metric = @(r) r.FullRate;
        evaluate = @evaluateC10;

    elseif result.config.curriculum == 12
        key = "c12";
        finalKey = "finalC12";
        selectionMetric = "ActiveRate";
        eligible = @(r) sum(r.Fixed.Success)>=114 && ...
            sum(r.Random.Success)>=108;
        metric = @(r) r.ActiveRate;
        evaluate = @(a,b) evaluateC12(a,b,c12Bank);

    else

        key = "c11";
        finalKey = "finalC11";
        selectionMetric = "RandomRate";

        eligible = @(r) sum(r.Fixed.Success)>=114;
        metric = @(r) r.RandomRate;
        evaluate = @evaluateC11;

    end

    %% 2. Starting agent

    bestRate = -Inf;
    selected = "";

    initialReport = baseline.(key);

    if eligible(initialReport)

        bestRate = metric(initialReport);
        selected = "starting.mat";

    end

    %% 3. Periodic checkpoints

    checkpoints = dir(fullfile(runDirectory, ...
        "checkpoints","Evaluation_*.mat"));

    [~,order] = sort({checkpoints.name});
    checkpoints = checkpoints(order);

    for i = 1:numel(checkpoints)

        candidate = load(fullfile( ...
            checkpoints(i).folder, ...
            checkpoints(i).name),key);

        report = candidate.(key);

        candidateRate = metric(report);

        if eligible(report) && candidateRate>bestRate

            bestRate = candidateRate;

            selected = string(fullfile( ...
                "checkpoints",checkpoints(i).name));

        end

    end

    %% 4. Final trained agent

    finalReport = evaluate(agent,base);
    if result.config.curriculum==13
        pathTraining = finalReport;
        save(fullfile(runDirectory,'final.mat'),'pathTraining','-append');
    end
    if result.config.c12PathGuardedResume
        % Final evaluation can improve the best; it is NOT another periodic
        % evaluation for the consecutive-retention-failure stopping rule.
        guardControl.observe(agent,finalReport,"final.mat",false);
        pathTraining = finalReport;
        guardState = guardControl.snapshot();
        save(fullfile(runDirectory,'final.mat'),'pathTraining','guardState','-append');
    end

    if eligible(finalReport) && ...
            metric(finalReport)>bestRate

        bestRate = metric(finalReport);
        selected = "final.mat";

    end

    %% 5. Save the selected agent

    selectionFound = strlength(selected)>0;

    if selectionFound

        chosen = load(fullfile(runDirectory,selected), ...
            "agent");

        agent = chosen.agent;

        save(fullfile(runDirectory,"best.mat"), ...
            "agent","bestRate","selected", ...
            "selectionMetric","-v7.3");

        fprintf("\nBest %s: %.1f%%\n", ...
            selectionMetric,100*bestRate);

        fprintf("Selected checkpoint: %s\n",selected);

    else

        bestRate = NaN;

        fprintf("\nNo eligible checkpoint found.\n");
        if result.config.curriculum==13
            fprintf('C13: none met fixed-start >=114/120 and randomized-start >=108/120; best.mat was not saved.\n');
        end

    end

    %% 6. Save experiment results

    saved = struct( ...
        'baseline',baseline, ...
        'selected',selected, ...
        'bestRate',bestRate, ...
        'selectionFound',selectionFound, ...
        'selectionMetric',selectionMetric, ...
        'provenance',result.provenance);

    saved.(finalKey) = finalReport;
    if result.config.c12PathGuidedTraining
        saved.config = result.config;
        saved.pathBanks = result.pathBanks;
        saved.trainingOutcomes = base.pathTrainingTracker.snapshot();
        result.trainingOutcomes = saved.trainingOutcomes;
    end
    if result.config.c12PathGuardedResume
        saved.guardState = guardControl.snapshot();
        saved.protectedBestFile = saved.guardState.ProtectedBestFile;
        assert(saved.guardState.BestRate==bestRate && saved.guardState.Selected==selected, ...
            'SAC:GuardSelection','Protected best and final checkpoint selection disagree.');
        result.guardState = saved.guardState;
        result.protectedBestFile = saved.protectedBestFile;
    end
    if result.config.c12ExpertDemonstrations
        saved.expertDemonstrations = base.expertCoordinator.snapshot();
        result.expertDemonstrations = saved.expertDemonstrations;
    end

    save(fullfile(runDirectory,"results.mat"), ...
        '-struct','saved','-v7.3');

    result.(finalKey) = finalReport;
    result.selected = selected;
    result.bestRate = bestRate;
    result.selectionFound = selectionFound;
    result.selectionMetric = selectionMetric;
    result.trainingStarted = true;
    if result.config.c12PathGuardedResume
        result.trainingStarted = base.pathTrainingTracker.interactionCount()>0;
    end
    result.runDirectory = string(runDirectory);

end

function report = evaluateC11(agent,base,N,targetSeed,startSeed,randomOnly)

    % Optional independent preflight; defaults preserve the C11 benchmark.
    if nargin < 3, N = 120; end
    if nargin < 4, targetSeed = 2037; end
    if nargin < 5, startSeed = 2040; end
    if nargin < 6, randomOnly = false; end

    %% 1. Reproduce the original C10 validation targets

    box = base.params.workspaceBox;

    stream = RandStream('mt19937ar','Seed',targetSeed);

    targets = box(:,1).' + ...
        rand(stream,N,3).*diff(box,1,2).';

    goals = targets - base.pEE.';

    %% 2. Generate reproducible randomized starts

    previousRng = rng;
    guard = onCleanup(@() rng(previousRng));

    rng(startSeed,'twister');

    initialQ = zeros(N,numel(base.q));
    initialPositions = zeros(N,3);

    for i = 1:N

        state = base;

        state.target = targets(i,:).';

        state.params.startJointRanges = ...
            base.startJointRanges;

        state.params.maxResetAttempts = ...
            base.maxResetAttempts;

        [~,state] = environment.resetFunction(state);

        initialQ(i,:) = state.q;
        initialPositions(i,:) = state.pEE.';

    end

    % Restore training RNG before policy evaluation
    clear guard

    %% 3. Fixed-start retention

    if randomOnly
        fixedRate = NaN;
        fixedData = struct();
    else
        [fixedRate,~,fixedData] = evaluateTargets(agent,base,goals);
    end

    %% 4. Randomized-start reaching

    [randomRate,~,randomData] = ...
        evaluateTargets(agent,base,goals,initialQ);

    %% 5. Store evaluation results

    report = struct( ...
        'FixedRate',fixedRate, ...
        'RandomRate',randomRate, ...
        'Fixed',fixedData, ...
        'Random',randomData, ...
        'InitialQ',initialQ, ...
        'InitialPositions',initialPositions, ...
        'AbsoluteTargets',targets);

    %% 6. Print results

    fprintf("\n=== C11 EVALUATION ===\n");

    if ~randomOnly
        fprintf("Fixed-start retention: %d/%d (%.1f%%)\n", ...
            sum(fixedData.Success),N,100*fixedRate);
    end

    fprintf("Randomized-start reaching: %d/%d (%.1f%%)\n", ...
        sum(randomData.Success),N,100*randomRate);

    fprintf("Mean randomized-start error: %.3f cm\n", ...
        100*mean(randomData.FinalErrors));

    fprintf("Joint failures: %d\n", ...
        sum(randomData.FailureCodes==2));

    fprintf("Collisions: %d\n", ...
        sum(randomData.FailureCodes==3));

    fprintf("Timeouts: %d\n", ...
        sum(randomData.FailureCodes==4));

    fprintf("Mean successful steps: %.1f\n", ...
        mean(randomData.Steps(randomData.Success)));

end

function [statistic,scores,data] = ...
    periodicEvaluationC11(agent,~,info,base,runDirectory)

    c11 = evaluateC11(agent,base);

    statistic = c11.RandomRate;
    scores = double(c11.Random.Success);
    data = c11.Random;

    files = dir(fullfile(runDirectory, ...
        "checkpoints","Evaluation_*.mat"));

    destination = fullfile(runDirectory, ...
        "checkpoints", ...
        sprintf("Evaluation_%06d.mat",numel(files)+1));

    assert(~isfile(destination), ...
        "Refusing to overwrite checkpoint.");

    rngState = rng;

    save(destination, ...
        'agent','statistic','scores','data', ...
        'c11','info','rngState','-v7.3');

end

function bank = buildC12ValidationBank(base,reverseCurriculum,distanceRange,N,bankSeed)
%BUILDC12VALIDATIONBANK Generate once; retain numerical replay data only.
% Exhausted retries propagate to the caller, never discard/replace scenarios.
    if nargin < 2, reverseCurriculum = false; end
    if nargin < 3, distanceRange = [0.03 0.06]; end
    if nargin < 4, N = 80; end
    validateattributes(N,{'double'},{'scalar','integer','positive','finite'});
    previousRng = rng;
    guard = onCleanup(@() rng(previousRng));
    seed = 2044;
    stageA = isfield(base,'c12Stage') && base.c12Stage == "A";
    if stageA, seed = 2045; end
    if reverseCurriculum
        assert(stageA,'Reverse validation bank requires C12A.');
        seed = 2046; % Separate from Run_005, regular C12A and training RNG.
        validateattributes(distanceRange,{'double'},{'size',[1 2],'real','finite'});
        assert(distanceRange(1)>base.params.positionTolerance && ...
            distanceRange(2)>distanceRange(1),'Invalid reverse distance range.');
    end
    if nargin >= 5
        validateattributes(bankSeed,{'double'},{'scalar','integer','finite','nonnegative','<=',2^32-1});
        seed = bankSeed;
    end
    rng(seed,'twister');
    bank = struct('Seed',seed, ...
        'InitialQ',zeros(N,numel(base.q)), ...
        'InitialPositions',zeros(N,3), ...
        'AbsoluteTargets',zeros(N,3), ...
        'ObstacleCenters',zeros(N,3), ...
        'ObstacleRadii',zeros(N,1), ...
        'RRTRouteSteps',zeros(N,1));
    if stageA, bank.Stage = "A"; end
    if reverseCurriculum
        bank.ReverseCurriculum = true;
        bank.DistanceRange = distanceRange;
        bank.SamplerVersion = 2;
        bank.DistanceSampling = "Shuffled equal-width stratum midpoints";
        % Predetermine coverage before any solver/walk attempts. Never redraw
        % a difficult distance or substitute another physical scenario on failure.
        requestedDistances = distanceRange(1)+diff(distanceRange)*((0:N-1).'+0.5)/N;
        bank.RequestedTargetDistances = requestedDistances(randperm(N));
        bank.InitialTargetDistances = zeros(N,1);
        bank.OriginalInitialQ = zeros(N,numel(base.q));
        bank.GoalQ = zeros(N,numel(base.q));
        bank.OriginalRRTRouteSteps = zeros(N,1);
        bank.ReverseWalkSteps = zeros(N,1);
        bank.GenerationDiagnostics = cell(N,1);
        % An original RRT count cannot describe a reverse-generated start.
        bank = rmfield(bank,'RRTRouteSteps');
    end
    assert(isfield(base.scenarioParams,'rrt') && ...
        base.scenarioParams.rrt.enabled, ...
        'C12 validation bank requires RRT feasibility validation.');
    for i = 1:N
        state = base;
        state.params = base.scenarioParams;
        if reverseCurriculum
            try
                [~,state] = environment.resetEpisodeWithRetries(state);
                bank.OriginalInitialQ(i,:) = state.q;
                bank.GoalQ(i,:) = state.sampledGoalQ;
                bank.OriginalRRTRouteSteps(i) = state.rrtRouteSteps;
                [~,state,info] = environment.reverseCurriculumStart( ...
                    state,distanceRange,bank.RequestedTargetDistances(i));
            catch cause
                failure = MException('SAC:ReverseBankGeneration', ...
                    ['Reverse bank seed %d failed at scenario %d/%d, range [%.3f %.3f] m, ' ...
                     'requested %.6f m; bank is incomplete. No constraints were relaxed.'], ...
                    seed,i,N,distanceRange(1),distanceRange(2),bank.RequestedTargetDistances(i));
                throw(addCause(failure,cause));
            end
            bank.ReverseWalkSteps(i) = info.acceptedWalkSteps;
            bank.InitialTargetDistances(i) = info.initialTargetDistance;
            bank.GenerationDiagnostics{i} = info;
        else
            [~,state] = environment.resetEpisodeWithRetries(state);
        end
        bank.InitialQ(i,:) = state.q;
        bank.InitialPositions(i,:) = state.pEE.';
        bank.AbsoluteTargets(i,:) = state.target.';
        bank.ObstacleCenters(i,:) = state.obstacle.Pose(1:3,4).';
        bank.ObstacleRadii(i) = state.obstacle.Radius;
        if ~reverseCurriculum, bank.RRTRouteSteps(i) = state.rrtRouteSteps; end
    end
end

function report = evaluateC12ReversePair(agent,base,bank,label,policyName)
% One numerical bank, two matched physical-obstacle conditions; no resampling.
    if nargin<5, policyName="protected C10"; end
    N = size(bank.InitialQ,1);
    assert(N > 0 && bank.ReverseCurriculum && ...
        all(bank.ObstacleRadii == 0.02),'Expected a reverse C12A scenario bank.');
    goals = bank.AbsoluteTargets-base.pEE.';
    [report.ActiveRate,~,report.Active] = evaluateTargets( ...
        agent,base,goals,[],bank,[],true);
    report.ActiveSummary = summarizeReverseRollouts(report.Active, ...
        label+": active obstacle ("+policyName+")");
    inactiveBank = bank;
    inactiveBank.ObstacleCenters = repmat(base.obstacle.Pose(1:3,4).',N,1);
    [report.InactiveRate,~,report.Inactive] = evaluateTargets( ...
        agent,base,goals,[],inactiveBank,[],true);
    report.InactiveSummary = summarizeReverseRollouts(report.Inactive, ...
        label+": matched inactive obstacle ("+policyName+")");
    assert(isequal(report.Active.InitialTargetDistances,report.Inactive.InitialTargetDistances), ...
        'Active/inactive diagnostic starts and targets must match exactly.');
    report.BankSeed = bank.Seed;
    if isfield(bank,'DistanceRange'), report.DistanceRange = bank.DistanceRange; end
    report.ClearanceDefinition = ...
        "Minimum full-arm surface separation at initial/visited states and rejected collision candidates; overlap=0 m.";
end

function report = evaluateC12ReverseCurriculum(agent,base,bank,originalBank)
% Fixed configured-band comparison plus the original Run_005 benchmark.
    report = evaluateC12ReversePair(agent,base,bank,"Reverse C12A");
    [report.OriginalRate,~,report.Original] = evaluateTargets( ...
        agent,base,originalBank.AbsoluteTargets-base.pEE.',[],originalBank,[],true);
    report.OriginalSummary = summarizeReverseRollouts(report.Original, ...
        "Original C12A Run_005 bank (protected C10)");
    report.Stage = 1; % Retain the single fixed-stage report interface.
    report.AutomaticProgression = false;
end

function report = evaluateC12ReverseLevels(agent,base)
% Independent, isolated deterministic banks. R1-R5 are comparisons only;
% neither evaluation performance nor level order changes training settings.
    labels = ["R1";"R2";"R3";"R4";"R5"];
    ranges = [0.03 0.06;0.06 0.09;0.09 0.12;0.12 0.15;0.15 0.18];
    seeds = [2051;2052;2053;2054;2055];
    levels = cell(5,1);
    rows = cell(10,1);
    for level = 1:5
        fprintf('\n=== %s reverse diagnostic: [%.2f %.2f] m, 40 scenarios, seed %d ===\n', ...
            char(labels(level)),ranges(level,1),ranges(level,2),seeds(level));
        try
            bank = buildC12ValidationBank(base,true,ranges(level,:),40,seeds(level));
        catch cause
            failure = MException('SAC:ReverseLevelGeneration', ...
                '%s diagnostic bank generation failed (seed %d). No incomplete level was evaluated.', ...
                char(labels(level)),seeds(level));
            throw(addCause(failure,cause));
        end
        levelReport = evaluateC12ReversePair(agent,base,bank,labels(level));
        levelReport.Name = labels(level);
        levelReport.Bank = bank;
        % Return both numerical banks so either condition can be replayed
        % without regenerating IK, RRT or random walks.
        inactiveBank = bank;
        inactiveBank.ObstacleCenters = repmat(base.obstacle.Pose(1:3,4).',40,1);
        levelReport.InactiveBank = inactiveBank;
        levels{level} = levelReport;
        rows{2*level-1} = reverseSummaryRow(labels(level),"active",levelReport.ActiveSummary);
        rows{2*level} = reverseSummaryRow(labels(level),"inactive",levelReport.InactiveSummary);
    end
    report = struct();
    report.Levels = vertcat(levels{:});
    report.Summary = struct2table(vertcat(rows{:}));
    report.ScenariosPerLevel = 40;
    report.AutomaticProgression = false;
    disp(report.Summary);
end

function report = evaluateC12PathGuidedReverse(agent,base,banks,generation,policyName)
% All levels share the same forty targets/obstacles and original verified paths.
% Only the selected initial configuration changes. Replay never loads a path
% into policy observations, episode state, replay memory or learning APIs.
    if nargin<3
        [banks,generation] = environment.buildPathGuidedReverseBank(base);
    elseif nargin<4
        generation = struct('Seed',2061,'Source',"Provided numerical bank");
    end
    if nargin<5, policyName="protected C10"; end
    labels = ["P25";"P50";"P75";"P100"];
    levels = cell(4,1); rows = cell(8,1);
    fprintf('\n=== PATH-GUIDED REVERSE EVALUATION: seed %d, 40 shared scenarios ===\n', ...
        generation.Seed);
    if isfield(generation,'TotalCandidates')
        fprintf('Scenario candidates: %d | Bounded scenario-generation exhaustions: %d\n', ...
            generation.TotalCandidates,generation.ScenarioGenerationExhaustions);
        disp(generation.SelectionRejects);
    end
    for level = 1:4
        bank = banks(level);
        label = sprintf('%d%% remaining executable RRT steps',round(100*bank.RemainingFraction));
        levelReport = evaluateC12ReversePair(agent,base,bank,string(label),policyName);
        levelReport.Name = labels(level);
        levelReport.RemainingFraction = bank.RemainingFraction;
        levelReport.Bank = bank;
        inactiveBank = bank;
        inactiveBank.ObstacleCenters = repmat(base.obstacle.Pose(1:3,4).',40,1);
        % Clearance metadata must describe the inactive sphere, not the active
        % parent scenario. Both arrays come from the ordinary replay reset.
        inactiveBank.InitialObstacleClearances = levelReport.Inactive.InitialObstacleClearances;
        levelReport.InactiveBank = inactiveBank;
        levels{level} = levelReport;
        rows{2*level-1} = reverseSummaryRow(labels(level),"active",levelReport.ActiveSummary);
        rows{2*level} = reverseSummaryRow(labels(level),"inactive",levelReport.InactiveSummary);
        for condition = 1:2
            index = 2*(level-1)+condition;
            rows{index}.RequestedRemainingFraction = bank.RemainingFraction;
            rows{index}.ActualRemainingFractionMin = min(bank.ActualRemainingFractions);
            rows{index}.ActualRemainingFractionMean = mean(bank.ActualRemainingFractions);
            rows{index}.ActualRemainingFractionMax = max(bank.ActualRemainingFractions);
            rows{index}.RemainingStepsMin = min(bank.RemainingRouteSteps);
            rows{index}.RemainingStepsMean = mean(bank.RemainingRouteSteps);
            rows{index}.RemainingStepsMax = max(bank.RemainingRouteSteps);
        end
    end
    report = struct();
    report.Levels = vertcat(levels{:});
    report.Summary = struct2table(vertcat(rows{:}));
    report.Generation = generation;
    report.SharedScenarioCount = 40;
    report.AutomaticProgression = false;
    report.SelectionDefinition = ...
        "remainingSteps=ceil(fraction*totalSteps); row=totalSteps-remainingSteps+1; no Cartesian-distance monotonicity assumed.";
    disp(report.Summary);
end

function validatePathValidationBank(banks,base)
% Validate provenance, dimensions and shared-scenario/step metadata only.
% Numerical values are never regenerated, repaired, re-sorted or resampled.
% The ordinary replay reset revalidates every initial pose before training.
    required = {'Seed','Stage','PathGuided','ReverseCurriculum','RemainingFraction', ...
        'InitialQ','InitialPositions','AbsoluteTargets','ObstacleCenters','ObstacleRadii', ...
        'OriginalInitialQ','GoalQ','TotalRouteSteps','RemainingRouteSteps','RouteIndices', ...
        'ActualRemainingFractions','InitialTargetDistances','InitialObstacleClearances'};
    assert(numel(banks)==4 && all(isfield(banks,required)), ...
        'SAC:PathValidationBank','Expected the complete existing four-level path-guided bank.');
    fractions = [0.25;0.50;0.75;1.00];
    matrices = {'InitialQ','InitialPositions','AbsoluteTargets','ObstacleCenters','OriginalInitialQ','GoalQ'};
    widths = [9 3 3 3 9 9];
    for level = 1:4
        bank = banks(level);
        assert(isequal(bank.Seed,2061) && isequal(string(bank.Stage),"A") && ...
            isequal(bank.PathGuided,true) && isequal(bank.ReverseCurriculum,true) && ...
            isequal(bank.RemainingFraction,fractions(level)), ...
            'SAC:PathValidationBank','Banks must be seed-2061 C12A in P25/P50/P75/P100 order.');
        for field = 1:numel(matrices)
            validateattributes(bank.(matrices{field}),{'double'}, ...
                {'size',[40 widths(field)],'real','finite'});
        end
        validateattributes(bank.ObstacleRadii,{'double'},{'size',[40 1],'real','finite','positive'});
        assert(all(bank.ObstacleRadii==0.02),'C12A validation spheres must retain radius 0.02 m.');
        validateattributes(bank.TotalRouteSteps,{'double'}, ...
            {'size',[40 1],'integer','positive','<=',base.params.maxSteps});
        validateattributes(bank.RemainingRouteSteps,{'double'},{'size',[40 1],'integer','positive','finite'});
        validateattributes(bank.RouteIndices,{'double'},{'size',[40 1],'integer','positive','finite'});
        validateattributes(bank.ActualRemainingFractions,{'double'},{'size',[40 1],'real','finite'});
        validateattributes(bank.InitialTargetDistances,{'double'}, ...
            {'size',[40 1],'real','finite','>',base.params.positionTolerance});
        validateattributes(bank.InitialObstacleClearances,{'double'},{'size',[40 1],'real','nonnegative','nonnan'});
        assert(isequal(bank.RemainingRouteSteps,ceil(fractions(level)*bank.TotalRouteSteps)) && ...
            isequal(bank.RouteIndices,bank.TotalRouteSteps-bank.RemainingRouteSteps+1) && ...
            isequal(bank.ActualRemainingFractions,bank.RemainingRouteSteps./bank.TotalRouteSteps), ...
            'SAC:PathValidationBank','Recorded route fractions/indices are inconsistent.');
        shared = {'AbsoluteTargets','ObstacleCenters','ObstacleRadii','OriginalInitialQ','GoalQ','TotalRouteSteps'};
        for field = 1:numel(shared)
            assert(isequal(bank.(shared{field}),banks(1).(shared{field})), ...
                'SAC:PathValidationBank','All levels must retain identical parent scenarios.');
        end
    end
    assert(isequal(banks(4).InitialQ,banks(4).OriginalInitialQ), ...
        'SAC:PathValidationBank','P100 must retain the original scenario starts.');
end

function report = evaluatePathGuidedTraining(agent,base,pathBanks)
% Evaluate exact saved banks plus the established two 120-case reaching sets.
% Restore the full caller RNG, including anything consumed by greedy rollouts.
    previousRng = rng;
    guard = onCleanup(@() rng(previousRng));
    generation = struct('Seed',2061,'Source',"Exact supplied numerical validation bank");
    report = evaluateC12PathGuidedReverse(agent,base,pathBanks,generation,"current SAC policy");
    retention = evaluateC11(agent,base);
    report.Retention = retention;
    report.Fixed = retention.Fixed;
    report.Random = retention.Random;
    report.FixedRate = retention.FixedRate;
    report.RandomRate = retention.RandomRate;
    report.P50ActiveRate = report.Levels(2).ActiveRate;
    report.P25ActiveRate = report.Levels(1).ActiveRate;
    report.TrainingOutcomes = base.pathTrainingTracker.snapshot();
    if isfield(base,'expertCoordinator')
        report.ExpertDemonstrations = base.expertCoordinator.snapshot();
        demos = report.ExpertDemonstrations;
        fprintf(['EXPERT data (separate from autonomous outcomes): %d executed, %d successful, ' ...
            '%d injected episodes / %d experiences\n'], ...
            demos.ExecutedDemonstrations,demos.SuccessfulDemonstrations, ...
            demos.InjectedDemonstrations,demos.InjectedExperiences);
    end
    active = report.TrainingOutcomes.Active;
    inactive = report.TrainingOutcomes.Inactive;
    fprintf('\nCumulative completed TRAINING episodes: active %d/%d (%.1f%%), inactive %d/%d (%.1f%%)\n', ...
        active.Successes,active.Count,100*active.SuccessRate, ...
        inactive.Successes,inactive.Count,100*inactive.SuccessRate);
    fprintf('Unfinished training episodes excluded from rates: %d\n', ...
        report.TrainingOutcomes.IncompleteEpisodes);
    if base.c12PathGuardedResume
        categories = {'P50Active','P50Inactive','WorkspaceInactive'};
        for categoryIndex = 1:numel(categories)
            name = categories{categoryIndex};
            outcomes = report.TrainingOutcomes.(name);
            fprintf('Training category %s: %d/%d completed successes (%.1f%%)\n', ...
                name,outcomes.Successes,outcomes.Count,100*outcomes.SuccessRate);
        end
        report.GuardAssessment = environment.PathGuardedResumeControl.assess(report);
    end
    if isfield(base,'c13Autonomous') && base.c13Autonomous
        categories = {'P25Active','P25Inactive','WorkspaceFixed','WorkspaceRandom'};
        for categoryIndex = 1:numel(categories)
            name = categories{categoryIndex};
            outcomes = report.TrainingOutcomes.(name);
            fprintf('Training category %s: %d/%d completed successes (%.1f%%)\n', ...
                name,outcomes.Successes,outcomes.Count,100*outcomes.SuccessRate);
        end
    end
end

function [statistic,scores,data] = periodicEvaluationPathGuided(agent,~,info,base,runDirectory,pathBanks,guardControl)
    if nargin<7, guardControl=[]; end
    pathTraining = evaluatePathGuidedTraining(agent,base,pathBanks);
    statistic = pathTraining.P50ActiveRate;
    scores = double(pathTraining.Levels(2).Active.Success);
    data = pathTraining.Levels(2).Active;
    if isfield(base,'c13Autonomous') && base.c13Autonomous
        statistic = pathTraining.P25ActiveRate;
        scores = double(pathTraining.Levels(1).Active.Success);
        data = pathTraining.Levels(1).Active;
    end
    files = dir(fullfile(runDirectory,'checkpoints','Evaluation_*.mat'));
    destination = fullfile(runDirectory,'checkpoints', ...
        sprintf('Evaluation_%06d.mat',numel(files)+1));
    assert(~isfile(destination),'Refusing to overwrite checkpoint.');
    rngState = rng;
    trainingOutcomes = pathTraining.TrainingOutcomes;
    save(destination,'agent','statistic','scores','data','pathTraining', ...
        'trainingOutcomes','info','rngState','-v7.3');
    if isfield(base,'c13Autonomous') && base.c13Autonomous
        saveC13TrainingStatistics(runDirectory,trainingOutcomes);
    end
    if ~isempty(guardControl)
        [~,name,extension] = fileparts(destination);
        guardControl.observe(agent,pathTraining, ...
            string(fullfile('checkpoints',[name extension])),true);
        guardState = guardControl.snapshot();
        save(destination,'guardState','-append');
    end
end

function saveC13TrainingStatistics(runDirectory,trainingOutcomes,categories)
% Numeric episode returns/outcomes, separate from agent/training-result objects.
% Complete cumulative snapshots are also embedded in every immutable checkpoint.
    episodeStatistics = struct2table(trainingOutcomes.Episodes);
    if nargin<3
        categories = {'P25Active','P25Inactive','WorkspaceFixed','WorkspaceRandom'};
    end
    summaries = cell(numel(categories),1);
    for i = 1:numel(categories)
        summary = trainingOutcomes.(categories{i});
        summary.Category = string(categories{i});
        summaries{i} = summary;
    end
    categoryStatistics = struct2table(vertcat(summaries{:}));
    interactions = trainingOutcomes.Interactions;
    interactionLimit = trainingOutcomes.InteractionLimit;
    save(fullfile(runDirectory,'training_statistics.mat'), ...
        'episodeStatistics','categoryStatistics','interactions','interactionLimit','-v7.3');
    writetable(episodeStatistics,fullfile(runDirectory,'training_episodes.csv'));
    writetable(categoryStatistics,fullfile(runDirectory,'training_categories.csv'));
end

function row = reverseSummaryRow(level,condition,summary)
    row = struct('Level',level,'Condition',condition,'Count',summary.Count, ...
        'SuccessRate',summary.SuccessRate, ...
        'InitialDistanceMin',summary.InitialTargetDistanceRange(1), ...
        'InitialDistanceMean',summary.MeanInitialTargetDistance, ...
        'InitialDistanceMax',summary.InitialTargetDistanceRange(2), ...
        'InitialClearanceMin',summary.InitialObstacleClearanceRange(1), ...
        'InitialClearanceMean',summary.MeanInitialObstacleClearance, ...
        'InitialClearanceMax',summary.InitialObstacleClearanceRange(2), ...
        'Collisions',summary.Collisions,'JointLimitFailures',summary.JointLimitFailures, ...
        'Timeouts',summary.Timeouts,'MeanSuccessfulSteps',summary.MeanSuccessfulSteps, ...
        'MinimumObstacleClearance',summary.MinimumObstacleClearance);
end

function summary = summarizeReverseRollouts(data,label)
    summary = summarizeC12Rollouts(data,label);
    summary.SuccessRate = data.OverallSuccessRate;
    summary.InitialTargetDistanceRange = ...
        [min(data.InitialTargetDistances) max(data.InitialTargetDistances)];
    summary.MeanInitialTargetDistance = mean(data.InitialTargetDistances);
    summary.InitialObstacleClearanceRange = ...
        [min(data.InitialObstacleClearances) max(data.InitialObstacleClearances)];
    summary.MeanInitialObstacleClearance = mean(data.InitialObstacleClearances);
    summary.MinimumObstacleClearance = min(data.MinimumObstacleClearances);
    summary.MeanMinimumObstacleClearance = mean(data.MinimumObstacleClearances);
    summary.ObstacleContactEpisodes = sum(data.ObstacleContacts);
    summary.InvalidActions = sum(data.FailureCodes==1);
    fprintf('Success: %.1f%% | Initial target distance min/mean/max: %.4f / %.4f / %.4f m\n', ...
        100*summary.SuccessRate,summary.InitialTargetDistanceRange(1), ...
        summary.MeanInitialTargetDistance,summary.InitialTargetDistanceRange(2));
    fprintf('Initial clearance min/mean/max: %.4f / %.4f / %.4f m | Episode minimum clearance min/mean: %.4f / %.4f m\n', ...
        summary.InitialObstacleClearanceRange(1),summary.MeanInitialObstacleClearance, ...
        summary.InitialObstacleClearanceRange(2), ...
        summary.MinimumObstacleClearance,summary.MeanMinimumObstacleClearance);
    fprintf('Obstacle-contact episodes: %d | Invalid actions: %d\n', ...
        summary.ObstacleContactEpisodes,summary.InvalidActions);
end

function report = evaluateC12(agent,base,bank)
%EVALUATEC12 Greedy policy replay of the same saved obstacle scenarios.
    goals = bank.AbsoluteTargets-base.pEE.';
    [activeRate,~,activeData] = evaluateTargets(agent,base,goals,[],bank);
    % Reuse both established 120-target retention benchmarks (no IK/RRT).
    retention = evaluateC11(agent,base);
    report = struct('ActiveRate',activeRate,'Active',activeData, ...
        'FixedRate',retention.FixedRate,'Fixed',retention.Fixed, ...
        'RandomRate',retention.RandomRate,'Random',retention.Random, ...
        'Retention',retention);
    stageA = isfield(bank,'Stage') && bank.Stage == "A";
    activeLabel = "C12 active-obstacle reaching";
    if stageA, activeLabel = "C12A active-obstacle reaching"; end
    report.ActiveSummary = summarizeC12Rollouts(activeData,activeLabel);
    if stageA
        % Matched C12A comparison at baseline, periodic and final evaluation.
        inactiveBank = bank;
        inactiveBank.ObstacleCenters = repmat(base.obstacle.Pose(1:3,4).',80,1);
        [report.InactiveRate,~,report.Inactive] = evaluateTargets( ...
            agent,base,goals,[],inactiveBank);
        report.Stage = "A";
        report.InactiveSummary = summarizeC12Rollouts( ...
            report.Inactive,"C12A matched starts/targets, inactive sphere");
    end
end

function report = evaluateC12ADiagnostic(agent,base,bank)
%EVALUATEC12ADIAGNOSTIC Isolate physical-obstacle and policy-observation effects.
    assert(isfield(bank,'Stage') && bank.Stage == "A" && ...
        size(bank.InitialQ,1) == 80 && all(bank.ObstacleRadii == 0.02), ...
        'Diagnostic requires the deterministic 80-scenario C12A bank.');
    goals = bank.AbsoluteTargets-base.pEE.';
    inactiveBank = bank;
    inactiveBank.ObstacleCenters = repmat(base.obstacle.Pose(1:3,4).',80,1);

    [report.InactiveRate,~,report.Inactive] = evaluateTargets( ...
        agent,base,goals,[],inactiveBank);
    report.InactiveSummary = summarizeC12Rollouts(report.Inactive, ...
        "1: inactive physical sphere, inactive observations");

    [report.ActiveRate,~,report.Active] = evaluateTargets(agent,base,goals,[],bank);
    report.ActiveSummary = summarizeC12Rollouts(report.Active, ...
        "2: active physical sphere, actual observations");

    % Match condition 1 exactly: distant center, same bank sphere radius.
    % Delegate encoding to the environment rather than duplicating its formula.
    inactiveRaw = [zeros(10,1);base.obstacle.Pose(1:3,4);bank.ObstacleRadii(1)];
    inactiveEncoded = SAC_Environment("encode",inactiveRaw,base);
    report.InactiveObstacleEncoding = inactiveEncoded(11:14);
    [report.MaskedRate,~,report.Masked] = evaluateTargets( ...
        agent,base,goals,[],bank,report.InactiveObstacleEncoding);
    report.MaskedSummary = summarizeC12Rollouts(report.Masked, ...
        "3: active physical sphere, inactive policy observations");
end

function summary = summarizeC12Rollouts(data,label)
    summary = struct('Successes',sum(data.Success), ...
        'Count',numel(data.Success), ...
        'MeanFinalError',mean(data.FinalErrors), ...
        'MeanSuccessfulSteps',mean(data.Steps(data.Success)), ...
        'JointLimitFailures',sum(data.FailureCodes==2), ...
        'Collisions',sum(data.FailureCodes==3), ...
        'Timeouts',sum(data.FailureCodes==4));
    fprintf('\n%s: %d/%d\n',label,summary.Successes,summary.Count);
    fprintf('Mean error: %.3f cm | Mean successful steps: %.1f\n', ...
        100*summary.MeanFinalError,summary.MeanSuccessfulSteps);
    fprintf('Joint-limit failures: %d | Collisions (self or obstacle): %d | Timeouts: %d\n', ...
        summary.JointLimitFailures,summary.Collisions,summary.Timeouts);
end

function [statistic,scores,data] = ...
    periodicEvaluationC12(agent,~,info,base,runDirectory,bank)
    c12 = evaluateC12(agent,base,bank);
    statistic = c12.ActiveRate;
    scores = double(c12.Active.Success);
    data = c12.Active;
    files = dir(fullfile(runDirectory,'checkpoints','Evaluation_*.mat'));
    destination = fullfile(runDirectory,'checkpoints', ...
        sprintf('Evaluation_%06d.mat',numel(files)+1));
    assert(~isfile(destination),'Refusing to overwrite checkpoint.');
    rngState = rng;
    save(destination,'agent','statistic','scores','data', ...
        'c12','info','rngState','-v7.3');
end
