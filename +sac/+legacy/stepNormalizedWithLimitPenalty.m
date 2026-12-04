
function [NextObs, Reward, IsDone, LoggedSignals] = ...
    stepNormalizedWithLimitPenalty(Action, LoggedSignals)
%STEPNORMALIZEDWITHLIMITPENALTY
% Experiment E: Smooth joint-limit proximity penalty.
%
% SAC outputs seven normalized actions in [-1,1].
% The existing adapter converts these to physical radians.
%
% Original reward and robot dynamics remain unchanged.
% An additional penalty is applied near joint limits.
%
% Joint-limit violations still terminate the episode
% using the original failure penalty.

    %% 1. Execute the original normalized robot step

    [NextObs, Reward, IsDone, LoggedSignals] = ...
        sac.legacy.stepNormalizedAction(Action, LoggedSignals);

    %% 2. Preserve original failure handling

    if LoggedSignals.failureCode ~= 0
        return;
    end

    %% 3. Read penalty settings

    w = LoggedSignals.params.reward;

    margin = w.jointLimitMarginRad;
    weight = w.jointLimitWeight;

    %% 4. Calculate distance to nearest joint limit

    q = LoggedSignals.q(1:7).';

    limits = LoggedSignals.params.jointLimits;

    distanceToLower = q - limits(:,1);
    distanceToUpper = limits(:,2) - q;

    nearestLimit = min(distanceToLower, distanceToUpper);

    %% 5. Calculate smooth proximity penalty
    %
    % Outside safety margin: penalty = 0
    % At mechanical limit:   penalty = weight per joint

    proximity = max(0, 1 - nearestLimit/margin);

    limitPenalty = weight * sum(proximity.^2);

    %% 6. Apply penalty to original reward

    Reward = Reward - limitPenalty;

end
