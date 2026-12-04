function [distances,independent,rowNames] = physicalBodyObstacleClearances(robot,q,obstacle)
%PHYSICALBODYOBSTACLECLEARANCES World-only R2025b rigidBodyTree separations.
% Rows are BodyNames followed by BaseName; one obstacle means one column when
% IgnoreSelfCollision is on. Collisions contains descriptions, not objects.
% Optional independent output uses deep copies with only one named body's
% original geometry retained. Neither path reads the training clearance cache.
% This helper is used only for startup verification/evaluation, never steps.
% https://www.mathworks.com/help/releases/R2025b/robotics/ref/rigidbodytree.checkcollision.html
% https://www.mathworks.com/help/releases/R2025b/robotics/ref/rigidbodytree.copy.html
    assert(isa(obstacle,'collisionSphere'),'Expected the physical sphere obstacle.');
    rowNames = [robot.BodyNames(:); {robot.BaseName}];
    assert(numel(rowNames)==robot.NumBodies+1 && numel(unique(rowNames))==numel(rowNames), ...
        'SAC:ClearanceMapping','Expected unique named-body rows followed by the base.');
    distances = worldSeparations(robot,q,obstacle);
    independent = [];
    if nargout<2, return; end

    originalGeometry = geometryDescriptions(robot,rowNames);
    independent = Inf(numel(rowNames),1);
    for testedRow = 1:numel(rowNames)
        % copy(robot) is a deep copy. Clear only handles owned by this copy;
        % keep every joint/body so q and the tested body's kinematics survive.
        isolated = copy(robot);
        isolatedNames = [isolated.BodyNames(:); {isolated.BaseName}];
        assert(isequal(isolatedNames,rowNames) && strcmp(isolated.DataFormat,robot.DataFormat), ...
            'SAC:ClearanceMapping','Copied robot changed body/configuration ordering.');
        for otherRow = 1:numel(rowNames)
            if otherRow~=testedRow
                otherBody = namedBody(isolated,rowNames{otherRow});
                clearCollision(otherBody);
                assert(isempty(otherBody.Collisions),'SAC:ClearanceMapping', ...
                    'An untested body still has collision geometry in the isolated copy.');
            end
        end
        testedBody = namedBody(isolated,rowNames{testedRow});
        assert(isequaln(testedBody.Collisions,originalGeometry{testedRow}), ...
            'SAC:ClearanceMapping','Isolated copy changed the tested body geometry.');
        if ~strcmp(rowNames{testedRow},robot.BaseName)
            originalTransform = getTransform(robot,q,rowNames{testedRow});
            isolatedTransform = getTransform(isolated,q,rowNames{testedRow});
            assert(max(abs(originalTransform(:)-isolatedTransform(:)))<1e-12, ...
                'SAC:ClearanceMapping','Isolated copy changed the tested body kinematics.');
        end % The base is the common reference frame in both trees.

        isolatedDistances = worldSeparations(isolated,q,obstacle);
        otherRows = true(numel(rowNames),1); otherRows(testedRow)=false;
        assert(all(isinf(isolatedDistances(otherRows))), ...
            'SAC:ClearanceMapping','World-distance rows do not match the isolated named body.');
        % Reduce over ALL rows instead of assuming the tested row's index.
        % Only the retained body can contribute a finite distance or contact.
        if any(isnan(isolatedDistances))
            independent(testedRow) = NaN;
        else
            independent(testedRow) = min(isolatedDistances);
        end
        if isempty(originalGeometry{testedRow})
            assert(isinf(independent(testedRow)),'SAC:ClearanceMapping', ...
                'A body without collision geometry contributed a separation.');
        else
            assert(~isinf(independent(testedRow)),'SAC:ClearanceMapping', ...
                'Exhaustive query omitted the retained body geometry.');
        end
    end
    assert(isequaln(geometryDescriptions(robot,rowNames),originalGeometry), ...
        'SAC:ClearanceMapping','Original robot collision geometry changed during verification.');
    assert(isequal(isnan(distances),isnan(independent)) && ...
        isequal(isinf(distances),isinf(independent)), ...
        'SAC:ClearanceMapping','Full and isolated robot distance layouts disagree.');
    finite = isfinite(distances) & isfinite(independent);
    assert(all(abs(distances(finite)-independent(finite))<1e-7), ...
        'SAC:ClearanceMapping','Named-body rows disagree with isolated physical separations.');
end

function distances = worldSeparations(robot,q,obstacle)
    [~,separationDist] = checkCollision(robot,q,{obstacle}, ...
        'IgnoreSelfCollision','on','Exhaustive','on');
    % Unlike the production query (self + world), this matrix has no self
    % columns. Never use NumBodies+2 as its world-column index.
    assert(isequal(size(separationDist),[robot.NumBodies+1 1]), ...
        'SAC:PhysicalClearance','Unexpected R2025b world-only separation matrix dimensions.');
    assert(all(isnan(separationDist(:)) | separationDist(:)>=0), ...
        'SAC:PhysicalClearance','Invalid negative physical obstacle separation.');
    distances = separationDist(:,1);
end

function descriptions = geometryDescriptions(robot,names)
    descriptions = cell(numel(names),1);
    for row = 1:numel(names)
        body = namedBody(robot,names{row});
        descriptions{row} = body.Collisions; % Descriptions used for equality only.
    end
end

function body = namedBody(robot,name)
    if strcmp(name,robot.BaseName)
        body = robot.Base;
    else
        body = getBody(robot,name);
    end
    assert(strcmp(body.Name,name),'SAC:ClearanceMapping','Named-body lookup mismatch.');
end
