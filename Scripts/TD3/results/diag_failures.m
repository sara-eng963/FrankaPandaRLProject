function diag_failures(runName,first,last)
%DIAG_FAILURES Where does a policy fail? TRAINING scenes only (seed 2026).
    here = fileparts(mfilename('fullpath')); addpath(fileparts(here));
    template = td3FixedTemplate(struct());
    d = load(fullfile(here,runName,'best.mat')); nets = d.nets; w = nets.actor;
    b = load(fullfile(here,'banks','train_full_2.mat')); assert(b.seed==2026);
    s0 = b.bank([b.bank.startClearance]>=0.03); s0 = s0(first:min(end,last));
    M = zeros(numel(s0),6);
    for k = 1:numel(s0)
        [s,st] = resetScene(template,s0(k)); done = false; n = 0; d0 = norm(st.target-st.pEE);
        while ~done
            a = double(tanh(w{5}*max(w{3}*max(w{1}*((td3Features(s,st,nets.features)-nets.mu)./nets.sg)+w{2},0)+w{4},0)+w{6}));
            [s,~,done,st] = environment.main.stepFunction(a,st); n = n+1;
        end
        [~,link] = min(st.obstacleClearances);
        M(k,:) = [st.failureCode link norm(st.target-st.pEE)/d0 n norm(st.target-s0(k).center(:))-s0(k).radius d0];
    end
    c = M(:,1); fprintf('SCENES %d | success %d collision %d limit %d timeout %d\n',numel(c),nnz(c==0),nnz(c==3),nnz(c==2|c==1),nnz(c==4));
    q = c==3; fprintf('collisions by nearest body 1-7: %s\n',mat2str(histcounts(M(q,2),0.5:1:7.5)));
    fprintf('distance left at collision (fraction of start): %s\n',mat2str(sort(round(M(q,3).',2))));
    fprintf('distance left at timeout: %s\n',mat2str(sort(round(M(c==4,3).',2))));
    fprintf('median steps: success %.0f, collision %.0f\n',median(M(c==0,4)),median(M(q,4)));
    fprintf('median target-to-sphere gap: success %.3f, collision %.3f m\n',median(M(c==0,5)),median(M(q,5)));
end
