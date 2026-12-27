function cost = td3Joint5ProximityCost(normalizedJoint, limits, weight, marginRad)
%TD3JOINT5PROXIMITYCOST Extra training cost for a small joint-5 margin.

    cost = td3JointProximityCost(normalizedJoint,limits(:).',weight,marginRad);
end
