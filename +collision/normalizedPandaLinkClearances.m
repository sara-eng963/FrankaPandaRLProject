function [normalized,distances] = normalizedPandaLinkClearances(bodyDistances,mapping)
%NORMALIZEDPANDALINKCLEARANCES Reduce cached physical surface distances only.
% No collision queries. Missing geometry (+Inf) saturates to one, never NaN.
    assert(mapping.Verified && isequal(size(bodyDistances),[numel(mapping.DistanceRowNames) 1]), ...
        'SAC:ClearanceMapping','Expected distances in the verified robot/body layout.');
    assert(all(~isnan(bodyDistances) & bodyDistances>=0), ...
        'SAC:ClearanceObservation','Retained robot state must have valid surface distances.');
    distances = zeros(7,1);
    for group = 1:7
        distances(group) = min(bodyDistances(mapping.Rows{group}));
    end
    normalized = min(distances/mapping.NormalizationDistance,1);
    assert(all(isfinite(normalized)) && all(normalized>=0 & normalized<=1), ...
        'SAC:ClearanceObservation','Clearance observations must be finite and normalized.');
end
