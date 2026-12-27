function cost = td3JointProximityCost(normalizedJoints, limits, weights, marginsRad)
%TD3JOINTPROXIMITYCOST Sum the quadratic clearance costs for selected joints.

    clearanceRad = (0.5*diff(limits,1,2)).*(1-abs(normalizedJoints));
    cost = sum(weights.*max(0,1-clearanceRad./marginsRad).^2,1);
end
