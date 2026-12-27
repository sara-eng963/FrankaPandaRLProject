function profile = selfClearanceProfile(robot,skipPairs,pairs,weight,marginM)
%SELFCLEARANCEPROFILE Resolve selected pairs in the native distance matrix.

    profile = struct('indices',zeros(0,1),'weight',weight,'marginM',marginM);
    if weight == 0
        return;
    end
    names = [string(robot.BodyNames(:)); string(robot.BaseName)];
    [known,indices] = ismember(pairs,names);
    assert(~isempty(indices) && all(known,'all') && all(indices(:,1)~=indices(:,2)), ...
        'TD3:SelfClearancePairs','Specify distinct body names for every clearance pair.');
    indices = unique(sort(indices,2),'rows');
    [~,skipped] = ismember(string(skipPairs),names);
    assert(~any(ismember(indices,sort(skipped,2),'rows')), ...
        'TD3:SelfClearancePairs','Select pairs included in the robot self-collision policy.');
    profile.indices = sub2ind([numel(names) numel(names)],indices(:,1),indices(:,2));
end
