function reward = td3SphereClearanceProgress(beforeM,afterM,weight,marginM)
%TD3SPHERECLEARANCEPROGRESS Score signed gains in minimum moving-link clearance.
%   Gains and losses are measured only inside marginM. Inputs may be vectors
%   of matched transitions. The weight is in reward units per meter.
    reward = weight*(min(afterM,marginM)-min(beforeM,marginM));
end
