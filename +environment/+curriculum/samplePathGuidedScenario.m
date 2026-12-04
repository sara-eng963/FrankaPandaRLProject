function [state,selection,attempts,verifiedSuffix] = samplePathGuidedScenario(base,fractions,maxCandidates)
%SAMPLEPATHGUIDEDSCENARIO Shared bounded generator; uses caller RNG, never seeds.
% Optional fourth output retains the verified suffix for a SINGLE selected
% start, exclusively for opt-in expert execution outside the policy episode.
% Existing callers discard trajectories; no validation-bank sampling is used.
    if nargin<3, maxCandidates=50; end
    verifiedSuffix = [];
    if nargout>=4
        assert(isscalar(fractions),'Expert suffix output requires a single start fraction.');
    end
    validateattributes(maxCandidates,{'double'},{'scalar','integer','positive','finite'});
    attempts = struct('CandidateAttempts',0,'ScenarioGenerationExhaustions',0, ...
        'SelectionRejects',struct('jointLimits',0,'workspace',0,'collisions',0,'reachingTolerance',0));
    lastFailure = [];
    for attempt = 1:maxCandidates
        attempts.CandidateAttempts = attempt;
        state = base;
        state.params = base.scenarioParams;
        try
            [~,state,~,trajectory] = environment.main.resetEpisodeWithRetries(state);
        catch cause
            if ~strcmp(cause.identifier,'environment:resetEpisodeWithRetries:Exhausted')
                rethrow(cause);
            end
            attempts.ScenarioGenerationExhaustions = attempts.ScenarioGenerationExhaustions+1;
            lastFailure = cause;
            continue;
        end
        [selection,valid,reason] = environment.curriculum.selectPathGuidedStarts(state,trajectory,fractions);
        if valid
            if nargout>=4, verifiedSuffix=trajectory(selection.RouteIndices(1):end,:); end
            return;
        end
        key = char(reason);
        attempts.SelectionRejects.(key) = attempts.SelectionRejects.(key)+1;
        lastFailure = MException('SAC:PathGuidedSelectionRejected', ...
            'Candidate %d rejected at the requested fixed step fractions: %s.',attempt,key);
    end
    rejects = attempts.SelectionRejects;
    failure = MException('SAC:PathGuidedScenarioExhausted', ...
        ['Exhausted %d path-guided candidates (generator=%d, workspace=%d, collisions=%d, ' ...
         'joint limits=%d, reaching tolerance=%d). Fractions and constraints were retained.'], ...
        maxCandidates,attempts.ScenarioGenerationExhaustions,rejects.workspace, ...
        rejects.collisions,rejects.jointLimits,rejects.reachingTolerance);
    if ~isempty(lastFailure), failure=addCause(failure,lastFailure); end
    throw(failure);
end
