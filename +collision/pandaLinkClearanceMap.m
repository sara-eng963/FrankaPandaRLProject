function mapping = pandaLinkClearanceMap(robot,q,skipPairs)
%PANDALINKCLEARANCEMAP Resolve explicit Panda groups and verify distance rows.
% checkCollision contract: BodyNames rows, then BaseName; world column m+2.
% https://www.mathworks.com/help/robotics/ref/rigidbodytree.checkcollision.html
% Do not infer kinematic groups from row numbers, especially at the gripper.
    groups = {{'panda_link1'}; {'panda_link2'}; {'panda_link3'}; ...
        {'panda_link4'}; {'panda_link5'}; {'panda_link6'}; ...
        {'panda_link7','panda_link8','panda_hand','panda_leftfinger','panda_rightfinger'}};
    names = [robot.BodyNames(:); {robot.BaseName}];
    assert(numel(unique(names))==numel(names),'SAC:ClearanceMapping','Body names must be unique.');
    rows = cell(7,1);
    covered = {};
    for group = 1:7
        [present,indices] = ismember(groups{group},names);
        assert(all(present) && all(indices<=robot.NumBodies), ...
            'SAC:ClearanceMapping','The actual model does not contain the expected Panda links.');
        geometryCount = 0;
        for member = 1:numel(indices)
            body = getBody(robot,groups{group}{member});
            assert(strcmp(body.Name,names{indices(member)}),'SAC:ClearanceMapping','Body lookup mismatch.');
            geometryCount = geometryCount+numel(body.Collisions);
        end
        assert(geometryCount>0,'SAC:ClearanceMapping','A clearance group has no collision geometry.');
        rows{group} = indices;
        covered = [covered groups{group}]; %#ok<AGROW>
    end
    assert(isequal(sort(covered(:)),sort(robot.BodyNames(:))), ...
        'SAC:ClearanceMapping','Unexpected or omitted Panda body; update explicit groups.');
    mapping = struct();
    mapping.Groups = groups;
    mapping.Rows = rows;
    mapping.DistanceRowNames = names;
    mapping.WorldColumn = robot.NumBodies+2;
    mapping.NormalizationDistance = 0.20;
    mapping.BaseExcluded = robot.BaseName; % Fixed base is not an arm-link group.

    % Verify production rows against world-only rigidBodyTree queries and
    % independent one-body-geometry copies at asymmetric probes, once per build.
    centers = [3 3 3; 0.45 0.13 0.39; 0.25 -0.21 0.57];
    maximumError = 0;
    for probe = 1:size(centers,1)
        obstacle = collisionSphere(0.02);
        obstacle.Pose = trvec2tform(centers(probe,:));
        [~,actual] = collision.checkRobotCollision(robot,q,obstacle,skipPairs);
        [physical,reference,physicalNames] = collision.physicalBodyObstacleClearances(robot,q,obstacle);
        assert(isequal(physicalNames,names) && isequal(size(physical),size(actual)), ...
            'SAC:ClearanceMapping','Physical query does not have the expected named-body layout.');
        assert(isequal(isnan(actual),isnan(physical)) && ...
            isequal(isinf(actual),isinf(physical)), ...
            'SAC:ClearanceMapping','Production and world-only separation layouts disagree.');
        physicalFinite = isfinite(actual) & isfinite(physical);
        assert(all(abs(actual(physicalFinite)-physical(physicalFinite))<1e-7), ...
            'SAC:ClearanceMapping','Production distances differ from the world-only physical query.');
        assert(isequal(isnan(actual),isnan(reference)) && ...
            isequal(isinf(actual),isinf(reference)), ...
            'SAC:ClearanceMapping','Collision-distance rows disagree with named-body geometry.');
        finite = isfinite(actual) & isfinite(reference);
        if any(finite)
            error = max(abs(actual(finite)-reference(finite)));
            assert(error<1e-7,'SAC:ClearanceMapping','Body-to-distance mapping failed physical verification.');
            maximumError = max(maximumError,error);
        end
    end
    mapping.Verified = true;
    mapping.VerificationProbes = centers;
    mapping.MaximumVerificationError = maximumError;
    mapping.VerificationMethod = "World-only rigidBodyTree queries and isolated-geometry deep copies";
end
