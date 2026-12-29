function branchTD3Checkpoint(sourceRun,newRuns)
%BRANCHTD3CHECKPOINT Start new runs from another run's best policy.
%   Weights come from best.mat. The append-only replay memory of the later
%   checkpoint is cut back to what existed at that step, so the step budget
%   stays honest. Only the Adam moments come from the later checkpoint.
    here = fileparts(mfilename('fullpath')); src = fullfile(here,'results',sourceRun);
    b = load(fullfile(src,'best.mat')); S = load(fullfile(src,'checkpoint.mat')); x = S.x; L = x{18};
    code = L(:,7); k = L(:,5); moved = diff([0;L(:,2)])-k;
    rows = cumsum(k + max(0,k-1-(code>=1 & code<=3)) + moved);
    fprintf('row count check: reconstructed %d, stored %d\n',rows(end),x{21}); assert(rows(end)==x{21});
    e = find(L(:,2)==b.nets.steps); assert(isscalar(e)); w = rows(e); n = b.nets;
    failed = [];
    for r = find(L(1:e,3)==3).'
        failed(failed==L(r,4)) = []; if code(r)~=0, failed(end+1) = L(r,4); end %#ok<AGROW>
        failed = failed(max(1,end-199):end);
    end
    good = x{22}(x{22}<=w); V = x{20}; v = [V{:,1}]<=n.steps;
    x(1:6) = {n.actor,n.q1,n.q2,n.actorT,n.q1T,n.q2T};
    x{12} = n.steps; x{13} = L(e,1); x{14} = n.steps-b.c.warmupSteps-sum(moved(1:e)); x{15} = failed;
    x{16} = b.score; x{17} = 20000*(floor(n.steps/20000)+1); x{18} = L(1:e,:); x{20} = V(v,:);
    x{21} = w; x{22} = good; x{23} = numel(good); x{24} = sum(moved(1:e));
    S.x = x; for f = fieldnames(S.B).', S.B.(f{1}) = S.B.(f{1})(:,1:w); end
    S.past = 117.3;                                     % logged minutes at that step
    fprintf('branch at step %d, episode %d, %d replay rows (%d from solved episodes), %d failed scenes\n', ...
        n.steps,x{13},w,numel(good),numel(failed));
    assert(max(S.B.last)<=w);
    for r = string(newRuns)
        d = fullfile(here,'results',r); assert(~isfolder(d)); mkdir(d);
        save(fullfile(d,'checkpoint.mat'),'-struct','S','-v7.3','-nocompression');
        copyfile(fullfile(src,'best.mat'),fullfile(d,'best.mat'));
    end
end
