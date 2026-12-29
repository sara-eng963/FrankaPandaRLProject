function runDir = trainTD3HER(name, overrides)
%TRAINTD3HER TD3 with hindsight replay in the shared Panda simulator.
%   Every step uses the shared environment.main.stepFunction. The networks
%   are plain 2x128 MLPs whose weights are exported to an rlTD3Agent.
%   Only train/validation banks are read; the test seed is never used here.
    arguments
        name (1,1) string
        overrides struct = struct()
    end
    c = td3_config();
    for f = fieldnames(overrides).', c.(f{1}) = overrides.(f{1}); end
    here = fileparts(mfilename('fullpath'));
    runDir = fullfile(here,'results',name);
    assert(~isfolder(runDir),'Run folder already exists.'); mkdir(runDir);
    template = td3FixedTemplate(c.rewardOverrides);
    bankDir = fullfile(here,'results','banks');
    fullBank  = loadBanks(bankDir,'train_full_*.mat','train');
    reachBank = loadBanks(bankDir,'train_reach_*.mat','train');
    valFull   = loadBanks(bankDir,'val_full_*.mat','validation');
    valReach  = loadBanks(bankDir,'val_reach_*.mat','validation');
    valFull = valFull([valFull.startClearance]>=c.minStartClearance);
    valFull = valFull(1:min(end,c.validationCases));
    valReach = valReach(1:min(end,30));
    rng(2028,"twister"); vR0 = [];
    for k = 1:numel(valReach)
        q = sampleSphereScene(valReach(k),template,"far"); if ~isempty(q), vR0 = [vR0 q]; end %#ok<AGROW>
    end
    valReach = vR0;
    assertDisjoint([fullBank reachBank],[valFull valReach]);
    save(fullfile(runDir,'config.mat'),'c');
    fid = fopen(fullfile(runDir,'progress.txt'),'a'); guard = onCleanup(@() fclose(fid));
    say(fid,'%s: %d full + %d reach training scenes, %d + %d validation scenes', ...
        name,numel(fullBank),numel(reachBank),numel(valFull),numel(valReach));
    rng(c.trainSeed,'twister');

    [mu,sg] = inputScaling(fullBank,template,c.features); no = numel(mu);
    H = c.hidden; actor = initNet([no H H 7]); actor{5} = actor{5}*0.01;
    q1 = initNet([no+7 H H 1]); q2 = initNet([no+7 H H 1]);
    actorT = actor; q1T = q1; q2T = q2;
    oa = adamInit(actor); o1 = adamInit(q1); o2 = adamInit(q2);
    N = c.budget; z = @(n) zeros(n,N,'single');
    B = struct('s',z(no),'a',z(7),'r',z(1),'s2',z(no),'d',z(1),'p',z(3),'p2',z(3), ...
        'shape',z(1),'fail',z(1),'last',zeros(1,N));
    wp = template.params.reward.progress; ws = template.params.reward.step;
    wsucc = template.params.reward.success; wf = template.params.reward.failure;
    tol = template.params.positionTolerance;
    t = 0; ep = 0; nup = 0; failed = zeros(1,0); best = [-1 -inf]; nextVal = c.validateEvery;
    log = zeros(0,8); qMean = 0; clock = tic; validation = {};
    while t < N
        st = c.stages(find(t < c.stages(:,1),1),:);
        draw = rand;
        if draw < st(2)+st(3)
            mode = "near"; if draw < st(2), mode = "far"; end
            ok = find([reachBank.distance]>=st(4) & [reachBank.distance]<=st(5));
            isFull = false; scene = [];
            while isempty(scene)
                idx = ok(randi(numel(ok))); scene = sampleSphereScene(reachBank(idx),template,mode);
            end
            kind = 1+(mode=="near");
        else
            isFull = true; kind = 3;
            if ~isempty(failed) && rand < c.retryFailedFraction
                idx = failed(randi(numel(failed)));
            else
                ok = find([fullBank.startClearance]>=c.minStartClearance); idx = ok(randi(numel(ok)));
            end
            scene = fullBank(idx);
        end
        [s,state] = resetScene(template,scene);
        s = td3Features(s,state,c.features); first = t+1; ep = ep+1; ret = 0;
        std0 = c.noiseRange(1)+diff(c.noiseRange)*rand; hold = 0; held = zeros(7,1,'single');
        for k = 1:c.trainHorizon
            if t < c.warmupSteps
                if hold==0, held = single(2*rand(7,1)-1); hold = 10; end
                a = held; hold = hold-1;
            else
                if hold==0 && rand < c.randomActionProb, held = single(2*rand(7,1)-1); hold = 5; end
                if hold>0, a = held; hold = hold-1;
                else, a = act(actor,(s-mu)./sg) + std0*randn(7,1,'single'); end
            end
            a = max(-1,min(1,a));
            p = state.pEE;
            [s2,r,done,state] = environment.main.stepFunction(double(a),state);
            s2 = td3Features(s2,state,c.features); t = t+1; code = state.failureCode;
            hardFail = code>=1 && code<=3;
            if code==4, r = r+wf; done = false; end       % timeout = truncation
            succ = done && ~hardFail;
            B.s(:,t)=s; B.a(:,t)=a; B.r(t)=r; B.s2(:,t)=s2; B.d(t)=done;
            B.p(:,t)=p; B.p2(:,t)=state.pEE; B.fail(t)=hardFail;
            if ~hardFail
                B.shape(t) = r - (wp*(norm(state.target-p)-norm(state.target-state.pEE))-ws+wsucc*succ);
            end
            B.last(t) = t; ret = ret+r; s = s2;
            if t > c.warmupSteps
                for u = 1:c.updatesPerStep, update(first); end
            end
            if done || code==4 || t>=N, break; end
        end
        B.last(first:t) = t;
        outcome = 4; if done, outcome = code; end
        log(end+1,:) = [ep t kind idx k ret outcome norm(state.target-state.pEE)]; %#ok<AGROW>
        if isFull
            failed(failed==idx) = [];
            if outcome~=0, failed(end+1) = idx; end %#ok<AGROW>
            failed = failed(max(1,end-199):end);
        end
        if t >= nextVal || t >= N
            nextVal = nextVal + c.validateEvery;
            nets = struct('actor',{actor},'q1',{q1},'q2',{q2},'actorT',{actorT}, ...
                'q1T',{q1T},'q2T',{q2T},'mu',mu,'sg',sg,'steps',t,'features',c.features);
            vR = rolloutTD3(nets,valReach,template); vF = rolloutTD3(nets,valFull,template);
            validation(end+1,:) = {t,vR,vF}; %#ok<AGROW>
            recent = log(max(1,end-299):end,:);
            rate = @(q) 100*mean(recent(recent(:,3)==q,7)==0);
            score = [mean(vF.Code==0) -mean(vF.Code>=1&vF.Code<=3)];
            say(fid,['%6d steps %5d ep | train far %.0f near %.0f task %.0f%% | VAL reach %2d/%d | VAL full %2d/%d ' ...
                '(coll %d, limit %d, timeout %d, med err %.3f) | Q %.2f | %.0f min'],t,ep, ...
                rate(1),rate(2),rate(3),nnz(vR.Code==0),height(vR),nnz(vF.Code==0),height(vF), ...
                nnz(vF.Code==3),nnz(vF.Code==2),nnz(vF.Code==4),median(vF.Error),qMean,toc(clock)/60);
            save(fullfile(runDir,'latest.mat'),'nets','c','log','validation');
            if score(1)>best(1) || (score(1)==best(1) && score(2)>best(2))
                best = score; save(fullfile(runDir,'best.mat'),'nets','c','score');
            end
        end
    end
    trainingMinutes = toc(clock)/60; optim = {oa,o1,o2}; %#ok<NASGU>
    save(fullfile(runDir,'final.mat'),'nets','c','log','validation','trainingMinutes','optim','nup');
    say(fid,'TRAINING COMPLETE: %d env steps, %d updates, %.1f min, best validation %.0f%%', ...
        t,nup,trainingMinutes,100*best(1));

    function update(first)
        nup = nup+1; m = c.batch; i = randi(t,1,m);
        s_ = B.s(:,i); s2_ = B.s2(:,i); r_ = B.r(i); d_ = B.d(i);
        j = find(rand(1,m)<c.herFraction);
        ij = i(j); e = B.last(ij); e(ij>=first) = t;       % current episode is open
        g = B.p2(:,ij+floor(rand(1,numel(j)).*(e-ij+1)));
        dOld = vecnorm(g-B.p(:,ij)); dNew = vecnorm(g-B.p2(:,ij));
        fl = B.fail(ij)>0; sc = dNew<=tol & ~fl;
        rr = wp*(dOld-dNew)-ws+wsucc*sc+B.shape(ij); rr(fl) = -wf;
        s_(8:10,j) = (g-B.p(:,ij))/0.10; s2_(8:10,j) = (g-B.p2(:,ij))/0.10;
        r_(j) = rr; d_(j) = fl|sc;
        x = (s_-mu)./sg; x2 = (s2_-mu)./sg;
        a2 = act(actorT,x2) + max(-c.targetNoiseClip,min(c.targetNoiseClip, ...
            c.targetNoise*randn(7,m,'single')));
        a2 = max(-1,min(1,a2));
        y = r_ + c.gamma*(1-d_).*min(fwd(q1T,[x2;a2]),fwd(q2T,[x2;a2]));
        xa = [x;B.a(:,i)];
        [v,h] = fwd(q1,xa); [q1,o1] = adam(q1,back(q1,h,2*(v-y)/m),o1,c.criticLR,c.gradClip);
        qMean = 0.999*qMean+0.001*mean(v);
        [v,h] = fwd(q2,xa); [q2,o2] = adam(q2,back(q2,h,2*(v-y)/m),o2,c.criticLR,c.gradClip);
        if mod(nup,c.policyDelay)==0
            [u_,ha] = fwd(actor,x); a_ = tanh(u_);
            [~,h] = fwd(q1,[x;a_]); [~,gx] = back(q1,h,-ones(1,m,'single')/m);
            gu = gx(no+1:no+7,:).*(1-a_.^2) + 2*c.preTanhPenalty*u_/m;
            [actor,oa] = adam(actor,back(actor,ha,gu),oa,c.actorLR,c.gradClip);
            actorT = soft(actorT,actor,c.tau); q1T = soft(q1T,q1,c.tau); q2T = soft(q2T,q2,c.tau);
        end
    end
end

function bank = loadBanks(folder,pattern,split)
    files = dir(fullfile(folder,pattern)); bank = [];
    for f = files.'
        d = load(fullfile(folder,f.name)); assert(d.split==split && d.seed~=2027);
        bank = [bank d.bank(1:d.n)]; %#ok<AGROW>
    end
    assert(~isempty(bank),'No scenes match %s.',pattern);
end
function assertDisjoint(a,b)
    A = [cat(1,a.q) [a.target].']; V = [cat(1,b.q) [b.target].'];
    assert(~any(ismember(A,V,'rows')),'TD3:Leakage','A validation scene is in the training bank.');
end
function [mu,sg] = inputScaling(bank,template,fx)
    n = min(numel(bank),300); O = [];
    for k = 1:n, [s,state] = resetScene(template,bank(k)); O = [O td3Features(s,state,fx)]; end %#ok<AGROW>
    mu = single(mean(O,2)); sg = single(max(std(O,0,2),0.02)); mu(8:10) = 0; sg(1:7) = 1.3*sg(1:7);
end
function n = initNet(z)
    n = cell(1,6);
    for l = 1:3
        lim = 1/sqrt(z(l));                      % PyTorch-style fan-in uniform
        n{2*l-1} = single(lim*(2*rand(z(l+1),z(l))-1)); n{2*l} = single(lim*(2*rand(z(l+1),1)-1));
    end
end
function [y,h] = fwd(n,x)
    h1 = max(n{1}*x+n{2},0); h2 = max(n{3}*h1+n{4},0); y = n{5}*h2+n{6}; h = {x,h1,h2};
end
function a = act(n,x), a = tanh(fwd(n,x)); end
function [g,gx] = back(n,h,d3)
    d2 = (n{5}.'*d3).*(h{3}>0); d1 = (n{3}.'*d2).*(h{2}>0);
    g = {d1*h{1}.',sum(d1,2),d2*h{2}.',sum(d2,2),d3*h{3}.',sum(d3,2)};
    if nargout>1, gx = n{1}.'*d1; end
end
function o = adamInit(n), o.m = cellfun(@(x) 0*x,n,'uni',0); o.v = o.m; o.t = 0; end
function [n,o] = adam(n,g,o,lr,clip)
    nrm = 0; for k = 1:6, nrm = nrm+sum(g{k}.^2,'all'); end
    sc = min(1,clip/(sqrt(nrm)+1e-8)); o.t = o.t+1; st = lr*sqrt(1-0.999^o.t)/(1-0.9^o.t);
    for k = 1:6
        gk = sc*g{k}; o.m{k} = 0.9*o.m{k}+0.1*gk; o.v{k} = 0.999*o.v{k}+0.001*gk.^2;
        n{k} = n{k}-st*o.m{k}./(sqrt(o.v{k})+1e-8);
    end
end
function a = soft(a,b,tau), for k = 1:6, a{k} = (1-tau)*a{k}+tau*b{k}; end, end
function say(fid,varargin)
    s = sprintf(varargin{:}); fprintf('%s\n',s);
    fprintf(fid,'[%s] %s\n',char(datetime('now','Format','HH:mm:ss')),s);
end
