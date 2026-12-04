function [experiences,statistics] = executeExpertDemonstration(base,scene,suffix)
%EXECUTEEXPERTDEMONSTRATION Actual unchanged SAC environment, isolated state.
% Never calls reset/step on the live RL environment, never receives an agent,
% and never copies a tracker, episode ID or coordinator into the local state.
% Ha et al., Sec. 4.4/Fig. 3: execute expert actions, keep successful episodes.
% https://proceedings.mlr.press/v155/ha21a/ha21a.pdf
    validateattributes(suffix,{'double'},{'2d','ncols',9,'real','finite'});
    assert(size(suffix,1)>=2 && isequal(suffix(1,:),scene.InitialQ), ...
        'SAC:ExpertScene','Expert suffix must begin at the original autonomous start.');
    assert(isequal(suffix(:,8:9),repmat(scene.InitialQ(8:9),size(suffix,1),1)), ...
        'SAC:ExpertScene','Expert suffix changed the fixed fingers.');
    obstacle = collisionSphere(scene.ObstacleRadius);
    obstacle.Pose = trvec2tform(scene.ObstacleCenter);
    state = struct('robot',base.robot,'eeFrame',base.eeFrame, ...
        'q',scene.InitialQ,'pEE',zeros(3,1),'target',scene.Target, ...
        'obstacle',obstacle,'params',base.params,'stepCount',0,'failureCode',0);
    [obs,state] = environment.main.resetFunction(state);
    obs = SAC_Environment("encode",obs,state);
    assert(numel(obs)==14 && norm(state.target-state.pEE)>state.params.positionTolerance, ...
        'SAC:ExpertScene','Expert must attempt a nontrivial original reaching episode.');
    scale = state.params.maxIncrement(:);
    if isscalar(scale), scale=repmat(scale,7,1); end
    validateattributes(scale,{'double'},{'size',[7 1],'positive','finite'});
    assert(size(suffix,1)-1<=state.params.maxSteps && ...
        all(all(abs(diff(suffix(:,1:7),1,1))<=scale.'+1e-12)), ...
        'SAC:ExpertScene','Expected a bounded executable verified suffix, not arbitrary waypoints.');
    empty = struct('Observation',{},'Action',{},'Reward',{},'NextObservation',{},'IsDone',{});
    experiences = empty;
    statistics = struct('Success',false,'FailureCode',0,'Collision',false, ...
        'JointLimitFailure',false,'Timeout',false,'MaxNormalizedAction',0, ...
        'ExperienceCount',0,'EpisodeReturn',0,'FinalTargetError',norm(state.target-state.pEE), ...
        'ActionSubdivisions',0,'RouteEndedWithoutSuccess',false);
    done = false;
    for waypoint = 2:size(suffix,1)
        % Use actual local q when computing each next increment. Numerical
        % roundoff can make a nominal increment exceed the cap by a few ulps;
        % subdivide it rather than relaxing limits or clipping an action.
        dq = (suffix(waypoint,1:7)-state.q(1:7)).';
        subdivisions = max(1,ceil(max(abs(dq)./scale)));
        action = (dq./scale)/subdivisions;
        assert(all(isfinite(action)) && all(abs(action)<=1), ...
            'SAC:ExpertAction','Expert produced an out-of-spec normalized action.');
        statistics.ActionSubdivisions = statistics.ActionSubdivisions+subdivisions-1;
        for substep = 1:subdivisions
            previousObs = obs;
            [obs,reward,done,state] = SAC_Environment("step",action,state);
            experience = struct('Observation',{{previousObs}},'Action',{{action}}, ...
                'Reward',reward,'NextObservation',{{obs}},'IsDone',double(done));
            experiences(end+1,1) = experience; %#ok<AGROW> Bounded by the existing episode horizon.
            statistics.MaxNormalizedAction = max(statistics.MaxNormalizedAction,max(abs(action)));
            statistics.EpisodeReturn = statistics.EpisodeReturn+reward;
            if done, break; end
        end
        if done, break; end
    end
    statistics.ExperienceCount = numel(experiences);
    statistics.FailureCode = state.failureCode;
    statistics.FinalTargetError = norm(state.target-state.pEE);
    statistics.Collision = state.failureCode==3;
    statistics.JointLimitFailure = state.failureCode==2;
    statistics.Timeout = state.failureCode==4;
    statistics.Success = done && state.failureCode==0 && ...
        statistics.FinalTargetError<=state.params.positionTolerance;
    statistics.RouteEndedWithoutSuccess = ~done;
    assert(state.stepCount<=state.params.maxSteps,'Expert exceeded the original episode horizon.');
    % Failed prefixes are returned for diagnostics only; callers must gate
    % append on Success and append the whole successful sequence in one batch.
end
