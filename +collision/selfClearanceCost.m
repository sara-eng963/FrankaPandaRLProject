function cost = selfClearanceCost(distances,profile)
%SELFCLEARANCECOST Quadratic penalty for the selected body pairs, in metres.
%   Each row is a pair and each column is a robot configuration.

    cost = profile.weight*sum(max(0,1-distances./profile.marginM).^2,1);
end
