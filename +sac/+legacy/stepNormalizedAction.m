function [NextObs, Reward, IsDone, LoggedSignals] = stepNormalizedAction(Action, LoggedSignals)
%STEPNORMALIZEDACTION Map SAC normalized joint actions to physical radians.
% Experimental adapter; do not modify the verified robot stepFunction.
%
% Input to SAC:          a in [-1,1]^7
% Robot joint increment: delta_q = maxIncrement .* a  [rad]
%
% No clipping: invalid input is detected by the original stepFunction,
% which preserves the project's failure codes and collision checking.

    assert(numel(Action)==7, 'Expected 7 normalized joint actions.');

    maxIncrement = LoggedSignals.params.maxIncrement;
    if isscalar(maxIncrement)
        scale = repmat(maxIncrement,7,1);
    else
        assert(numel(maxIncrement)==7, ...
            'maxIncrement must be scalar or have seven entries.');
        scale = maxIncrement(:);
    end

    deltaQ = Action(:) .* scale;
    [NextObs, Reward, IsDone, LoggedSignals] = ...
        environment.main.stepFunction(deltaQ, LoggedSignals);
end
