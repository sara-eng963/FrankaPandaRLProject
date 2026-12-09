function scenario = sampleTD3PathDetourScenario(template, options)
%SAMPLETD3PATHDETOURSCENARIO Keep a short blocked suffix of a verified RRT route.
%   Candidate generation uses the existing P100 scenario distribution. The
%   first valid fraction with a sphere-blocked direct reach is retained.

    arguments
        template (1,1) struct
        options.MaxRouteSteps (1,1) double {mustBeInteger, mustBePositive} = 240
        options.MaxInitialDistance (1,1) double {mustBePositive} = Inf
    end

    maxCandidates = 30;
    maxRouteSteps = min(options.MaxRouteSteps, template.scenarioParams.maxSteps);
    generationExhaustions = 0;
    for draw = 1:maxCandidates
        try
            [state, ~, ~, fullRoute] = ...
                environment.curriculum.samplePathGuidedScenario(template, 1, 1);
        catch cause
            if ~strcmp(cause.identifier, 'SAC:PathGuidedScenarioExhausted')
                rethrow(cause);
            end
            generationExhaustions = generationExhaustions + 1;
            continue;
        end

        selection = shortestBlockedSuffix(state, fullRoute, maxRouteSteps);
        if isempty(selection) || selection.InitialTargetDistances > options.MaxInitialDistance
            continue;
        end
        trajectory = fullRoute(selection.RouteIndices:end,:);
        scenario = struct('q', selection.InitialQ, 'target', state.target, ...
            'center', state.obstacle.Pose(1:3,4), 'radius', state.obstacle.Radius, ...
            'trajectory', trajectory, 'initialDistance', selection.InitialTargetDistances, ...
            'routeSteps', selection.RemainingRouteSteps, ...
            'fullRouteSteps', selection.TotalRouteSteps, 'candidateDraws', draw);
        return;
    end
    error('TD3:PathDetourExhausted', ['No verified sphere-blocked suffix of at most %d steps ' ...
        'and %.3g m initial distance in %d candidate draws (%d scenario generation exhaustions).'], ...
        maxRouteSteps, options.MaxInitialDistance, maxCandidates, generationExhaustions);
end

function selection = shortestBlockedSuffix(state, trajectory, maxRouteSteps)
    selection = [];
    fractions = [0.25, 0.375, 0.50, 0.625, 0.75, 0.875, 1];
    for fraction = fractions
        if ceil(fraction * state.rrtRouteSteps) > maxRouteSteps
            return;
        end
        [candidate, valid] = environment.curriculum.selectPathGuidedStarts(state, trajectory, fraction);
        if valid && environment.scenario.sphereBlocksDirectReach( ...
                state, candidate.InitialQ, trajectory(end,:), state.target, state.obstacle)
            selection = candidate;
            return;
        end
    end
end
