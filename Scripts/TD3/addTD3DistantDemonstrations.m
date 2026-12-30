function [bank, directPairs] = addTD3DistantDemonstrations(bank, state, options)
%ADDTD3DISTANTDEMONSTRATIONS Append distant-sphere copies for actor training.
%   Pair the first NumPairs cases from the bank in order. Use their checked
%   direct reaches when available and keep the original routes otherwise.

    arguments
        bank struct
        state (1,1) struct
        options.NumPairs (1,1) double {mustBeFinite, mustBeInteger, mustBeNonnegative} = 0
    end

    directPairs = 0;
    if options.NumPairs == 0
        return;
    end
    assert(isvector(bank) && options.NumPairs <= numel(bank), 'TD3:DistantDemonstrationCount', ...
        'NumPairs must fit within the supplied scenario bank.');

    pairs = bank(1:options.NumPairs);can 
    for index = 1:numel(pairs)okay go
        scenario = pairs(index);
        sphere = collisionSphere(scenario.radius);
        sphere.Pose = trvec2tform(scenario.center(:).');
        [~, trajectory] = environment.scenario.sphereBlocksDirectReach( ...
            state, scenario.q, scenario.trajectory(end,:), scenario.target, sphere);

        scenario.center(:) = 3;
        if ~isempty(trajectory)
            scenario.trajectory = trajectory;
            scenario.routeSteps(:) = size(trajectory,1) - 1;
            directPairs = directPairs + 1;
        end
        pairs(index) = scenario;
    end

    if isrow(bank)
        bank = [bank, pairs];
    else
        bank = [bank; pairs];
    end
end
