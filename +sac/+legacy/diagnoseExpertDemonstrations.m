function report = diagnoseExpertDemonstrations(base,env)
%DIAGNOSEEXPERTDEMONSTRATIONS Forty fresh P50 rollouts; no agent input/load/mutation.
    previous = rng;
    guard = onCleanup(@() rng(previous));
    seed = 2071;
    rng(seed,'twister');
    N = 40;
    results = cell(N,1); scenes = cell(N,1); batches = cell(N,1);
    scratch = rlReplayMemory(getObservationInfo(env),getActionInfo(env),base.params.maxSteps);
    for scenario = 1:N
        try
            [sample,selection,attempts,suffix] = environment.curriculum.samplePathGuidedScenario(base,0.50);
        catch cause
            failure = MException('SAC:ExpertDiagnosticGeneration', ...
                'Expert diagnostic seed %d failed at scenario %d/%d; no constraints relaxed.',seed,scenario,N);
            throw(addCause(failure,cause));
        end
        scene = struct('InitialQ',selection.InitialQ,'Target',sample.target, ...
            'ObstacleCenter',sample.obstacle.Pose(1:3,4).','ObstacleRadius',sample.obstacle.Radius);
        [batch,statistics] = sac.legacy.executeExpertDemonstration(base,scene,suffix);
        validateExperience(scratch,batch); % Public API; never append to an agent.
        statistics.Scenario = scenario;
        statistics.CandidateAttempts = attempts.CandidateAttempts;
        results{scenario} = statistics;
        scenes{scenario} = scene;
        batches{scenario} = batch;
    end
    episodes = vertcat(results{:});
    report = struct('Seed',seed,'ScenarioCount',N,'SuccessfulDemonstrations',sum([episodes.Success]), ...
        'Collisions',sum([episodes.Collision]),'JointLimitFailures',sum([episodes.JointLimitFailure]), ...
        'Timeouts',sum([episodes.Timeout]),'MaxNormalizedAction',max([episodes.MaxNormalizedAction]), ...
        'GeneratedExperiences',sum([episodes.ExperienceCount]),'InjectedExperiences',0, ...
        'EpisodeReturns',[episodes.EpisodeReturn].','FinalTargetErrors',[episodes.FinalTargetError].');
    report.Episodes = struct2table(episodes);
    report.Scenarios = vertcat(scenes{:});
    report.Experiences = batches;
    fprintf('\nExpert diagnostic: %d/%d successful | collisions=%d | joint limits=%d | timeouts=%d\n', ...
        report.SuccessfulDemonstrations,N,report.Collisions,report.JointLimitFailures,report.Timeouts);
    fprintf('Maximum normalized action: %.17g | generated experiences: %d | injected: 0\n', ...
        report.MaxNormalizedAction,report.GeneratedExperiences);
    disp(report.Episodes);
end
