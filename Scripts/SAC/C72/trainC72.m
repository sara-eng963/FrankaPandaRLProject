function runDir = trainC72(name, overrides)
%TRAINC72 Soft Actor-Critic with TD3-matched curriculum and replay augmentation.
%   Every step uses the shared environment.main.stepFunction. The networks
%   are 2x128 MLPs trained using analytical SAC gradients.
%   Only train/validation banks are read; the test seed is never used here.
    arguments
        name (1,1) string
        overrides struct = struct()
    end
    c = td3_config();
    sac = SAC72Learner.config();
    for f = fieldnames(sac).', c.(f{1}) = sac.(f{1}); end
    c.features = true;
    c.budget = 300000;
    c.trainSeed = 2026;
    c.warmupSteps = 5000;
    c.trainHorizon = 250;
    c.minStartClearance = 0.03;
    c.valMinClearance = 0.03;
    c.validationCases = 60;
    c.validateEvery = 20000;
    c.checkpointEvery = 5000;
    c.herFraction = 0.60;
    c.successFraction = 0.25;
    c.reverseReplay = true;
    c.moveSphere = true;
    c.moveSphereSteps = 15;
    c.randomActionProb = 0.05;
    c.retryFailedFraction = 0.30;
    c.replayWindow = inf;
    c.rotateMax = 0;
    c.emaRate = 0;
    c.schedule = [];
    c.updatesPerStep = 1;
    c.rewardOverrides = struct( ...
        'obstacleWeight',0.30, ...
        'obstacleSafetyDistance',0.10);
    c.stages = [25000 1 0 .05 .30;
                45000 .7 .3 .05 .50;
                120000 .2 .7 .05 .50;
                300000 .1 .3 .05 .50];
    for f = fieldnames(overrides).', c.(f{1}) = overrides.(f{1}); end
    here = fileparts(mfilename('fullpath'));
    root = fileparts(fileparts(fileparts(here)));
    runDir = fullfile(root,'Training_Results','SAC','C72',name);
    ckpt = fullfile(runDir,'checkpoint.mat'); resuming = c.resume && isfile(ckpt);
    if ~resuming, assert(~isfolder(runDir),'Run folder already exists.'); mkdir(runDir); end
    template = td3FixedTemplate(c.rewardOverrides);
    bankDir = fullfile(root,'Scripts','TD3','results','banks');
    fullBank  = loadBanks(bankDir,'train_full_*.mat','train');
    reachBank = loadBanks(bankDir,'train_reach_*.mat','train');
    valFull   = loadBanks(bankDir,'val_full_*.mat','validation');
    valReach  = loadBanks(bankDir,'val_reach_*.mat','validation');
    valFull = valFull([valFull.startClearance]>=c.valMinClearance);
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
    learner72 = SAC72Learner.initialize(c);
    N = c.budget; cap = 3*N; w = 0; good = zeros(1,cap); ng = 0; extraSteps = 0; revErr = [0 0]; revN = 0;
    z = @(n) zeros(n,cap,'single');
    B = struct('s',z(no),'a',z(7),'r',z(1),'s2',z(no),'d',z(1),'p',z(3),'p2',z(3), ...
        'shape',z(1),'fail',z(1),'last',zeros(1,cap));
    wp = template.params.reward.progress; ws = template.params.reward.step;
    wsucc = template.params.reward.success; wf = template.params.reward.failure;
    tol = template.params.positionTolerance;
    t = 0; ep = 0; nup = 0; failed = zeros(1,0); best = [-1 -inf]; nextVal = c.validateEvery;
    log = zeros(0,8); qMean = 0; clock = tic; validation = {};
    past = 0;                                    % minutes from earlier sessions
    activePhase = 0; if resuming, restore(); say(fid,'RESUMED at %d steps after %.0f min',t,past); end
    lastSave = t; gl = 1;

    while t < N

        if t < 100000
            phase = 1;
            lr = 3e-4;
            retry = 0.30;
            window = inf;
        elseif t < 240000
            phase = 2;
            lr = 1e-4;
            retry = 0.30;
            window = inf;
        else
            phase = 3;
            lr = 1e-4;
            retry = 0.60;
            window = 200000;
        end

        if phase ~= activePhase

            if activePhase>0 && phase>activePhase

                P = load(fullfile(runDir,'best.mat'), ...
                    'nets','score');

                % Restore the best validated networks
                % and their corresponding optimizer states.
                previousUpdates = learner72.updates;
                previousActorUpdates = learner72.actorUpdates;

                learner72 = P.nets.L;

                learner72.updates = previousUpdates;
                learner72.actorUpdates = previousActorUpdates;

                say(fid,['PHASE TRANSFER: best policy at %d ' ...
                    'steps, validation %.1f%%'], ...
                    P.nets.steps,100*P.score(1));

                clear P
            end

            c.actorLR = lr;
            c.criticLR = lr;
            c.retryFailedFraction = retry;
            c.replayWindow = window;

            if phase==3
                c.stages = [300000 0 .15 .05 .50];
            end

            activePhase = phase;

            say(fid,['PHASE %d | step %d | LR %.1e ' ...
                '| retry %.2f | window %.0f'], ...
                phase,t,lr,retry,window);
        end
        st = c.stages(find(t < c.stages(:,1),1),:);
        if ~isempty(c.schedule)                  % [from step, learning rate, max noise, retry share]
            sched = c.schedule(find(t>=c.schedule(:,1),1,'last'),:);
            c.actorLR = sched(2); c.criticLR = sched(2); c.noiseRange(2) = sched(3); c.retryFailedFraction = sched(4);
        end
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
        s = td3Features(s,state,c.features); first = w+1; ep = ep+1; ret = 0;
        hold = 0; held = zeros(7,1,'single');
        Qh = zeros(c.trainHorizon,numel(state.q));
        for k = 1:c.trainHorizon
            if t < c.warmupSteps
                if hold==0, held = single(2*rand(7,1)-1); hold = 10; end
                a = held; hold = hold-1;
            else
                if hold==0 && rand < c.randomActionProb, held = single(2*rand(7,1)-1); hold = 5; end
                if hold>0, a = held; hold = hold-1;
                else, a = SAC72Learner.action(learner72,(s-mu)./sg,false); end
            end
            a = max(-1,min(1,a));
            p = state.pEE; qBefore = state.q;
            [s2,r,done,state] = environment.main.stepFunction(double(a),state);
            s2 = td3Features(s2,state,c.features); t = t+1; w = w+1; code = state.failureCode;
            hardFail = code>=1 && code<=3;
            if code==4, r = r+wf; done = false; end       % timeout = truncation
            succ = done && ~hardFail;
            B.s(:,w)=s; B.a(:,w)=a; B.r(w)=r; B.s2(:,w)=s2; B.d(w)=done;
            B.p(:,w)=p; B.p2(:,w)=state.pEE; B.fail(w)=hardFail; Qh(k,:)=qBefore;
            if ~hardFail
                B.shape(w) = r - (wp*(norm(state.target-p)-norm(state.target-state.pEE))-ws+wsucc*succ);
            end
            B.last(w) = w; ret = ret+r; s = s2;
            if t > c.warmupSteps
                for u = 1:c.updatesPerStep, update(first); end
            end
            if done || code==4 || t>=N, break; end
        end
        B.last(first:w) = w; lastReal = w; n = lastReal-first+1;
        if done && code==0, good(ng+(1:n)) = first:lastReal; ng = ng+n; end
        if c.reverseReplay, addReversed(first,lastReal); end
        if c.moveSphere && code==3 && t<N, addMovedSphere(first,lastReal,Qh(1:k,:),state); end
        outcome = 4; if done, outcome = code; end
        log(end+1,:) = [ep t kind idx k ret outcome norm(state.target-state.pEE)]; %#ok<AGROW>
        if isFull
            failed(failed==idx) = [];
            if outcome~=0, failed(end+1) = idx; end %#ok<AGROW>
            failed = failed(max(1,end-199):end);
        end
        if t >= nextVal || t >= N
            nextVal = nextVal + c.validateEvery;
            nets = struct('L',learner72,'mu',mu,'sg',sg, ...
                'steps',t,'features',c.features);
            vR = rolloutC72(nets,valReach,template); vF = rolloutC72(nets,valFull,template);
            validation(end+1,:) = {t,vR,vF}; %#ok<AGROW>
            recent = log(max(1,end-299):end,:);
            rate = @(q) 100*mean(recent(recent(:,3)==q,7)==0);
            score = [mean(vF.Code==0) -mean(vF.Code>=1&vF.Code<=3)];
            say(fid,['%6d steps %5d ep | train far %.0f near %.0f task %.0f%% | VAL reach %2d/%d | VAL full %2d/%d ' ...
                '(coll %d, limit %d, timeout %d, med err %.3f) | Q %.2f | %.0f min'],t,ep, ...
                rate(1),rate(2),rate(3),nnz(vR.Code==0),height(vR),nnz(vF.Code==0),height(vF), ...
                nnz(vF.Code==3),nnz(vF.Code==2),nnz(vF.Code==4),median(vF.Error),qMean,past+toc(clock)/60);
            save(fullfile(runDir,'latest.mat'),'nets','c','log','validation');
            if score(1)>best(1) || (score(1)==best(1) && score(2)>best(2))
                best = score; save(fullfile(runDir,'best.mat'),'nets','c','score');
            end
            checkpoint(); lastSave = t;
            if t >= c.stopAt && t < N, say(fid,'STOPPED at %d steps (resumable)',t); return; end
        end
        if t < N && t-lastSave >= c.checkpointEvery, checkpoint(); lastSave = t; end
    end
    trainingMinutes = past+toc(clock)/60; optim = {learner72.oa,learner72.o1,learner72.o2,learner72.ot}; %#ok<NASGU>
    save(fullfile(runDir,'final.mat'),'nets','c','log','validation','trainingMinutes','optim','nup');
    if revN>0, say(fid,"REVERSAL CHECK: %d moves, max observation error %.2g, max reward error %.2g",revN,revErr); end
    say(fid,'TRAINING COMPLETE: %d env steps (%d of them moved-sphere replays), %d updates, %.1f min, best validation %.0f%%', ...
        t,extraSteps,nup,trainingMinutes,100*best(1));

    function checkpoint()

        S = struct('x',{{learner72,mu,sg,t,ep,nup,failed,best, ...
            nextVal,log,qMean,validation,w, ...
            good(1:ng),ng,extraSteps}});

        S.activePhase = activePhase;
        S.config = c;
        S.rng = rng;
        S.past = past+toc(clock)/60;
        S.B = B;

        for f1 = fieldnames(B).'
            S.B.(f1{1}) = B.(f1{1})(:,1:w);
        end

        save(ckpt+".tmp",'-struct','S', ...
            '-v7.3','-nocompression');

        movefile(ckpt+".tmp",ckpt,'f');
    end

    function restore()

        S = load(ckpt);

        [learner72,mu,sg,t,ep,nup,failed,best,nextVal, ...
            log,qMean,validation,w,g1,ng,extraSteps] = S.x{:};

        good(1:ng) = g1;
        past = S.past;

        for f1 = fieldnames(B).'
            B.(f1{1})(:,1:w) = S.B.(f1{1});
        end

        activePhase = S.activePhase;

        c.actorLR = S.config.actorLR;
        c.criticLR = S.config.criticLR;
        c.retryFailedFraction = S.config.retryFailedFraction;
        c.replayWindow = S.config.replayWindow;
        c.stages = S.config.stages;

        rng(S.rng);
    end
    function addReversed(a,b)
        % CLAMGen-style: joint moves are exactly reversible in this kinematic
        % simulator. No simulator call: reward terms are recomputed from data.
        rev_j = b:-1:a+1; rev_j = rev_j(B.fail(rev_j)==0); rev_m = numel(rev_j); if rev_m==0, return; end
        rev_o = w+(1:rev_m); rev_g = B.p2(:,rev_j)+0.10*B.s2(8:10,rev_j);
        rev_dO = vecnorm(rev_g-B.p2(:,rev_j)); rev_dN = vecnorm(rev_g-B.p(:,rev_j)); rev_ok = rev_dN<=tol;
        B.s(:,rev_o)=B.s2(:,rev_j); B.s2(:,rev_o)=B.s(:,rev_j); B.a(:,rev_o)=-B.a(:,rev_j);
        B.p(:,rev_o)=B.p2(:,rev_j); B.p2(:,rev_o)=B.p(:,rev_j); B.fail(rev_o)=0;
        B.shape(rev_o)=B.shape(rev_j-1); B.d(rev_o)=rev_ok;           % shaping of the pose returned to
        B.r(rev_o)=wp*(rev_dO-rev_dN)-ws+wsucc*rev_ok+B.shape(rev_o); w = w+rev_m; B.last(rev_o) = w;
        if isfield(c,"selfTest") && c.selfTest      % compare with the real simulator
            for z1 = 1:min(rev_m,25)
                kk = rev_j(z1)-a+1; tst = state; tst.failureCode = 0; tst.stepCount = 0;
                if kk==size(Qh,1) || rev_j(z1)==b, tst.q = state.q; else, tst.q = Qh(kk+1,:); end
                tst.pEE = double(B.p2(:,rev_j(z1)));
                [y2,ry,~,tst] = environment.main.stepFunction(double(B.a(:,rev_o(z1))),tst);
                y2 = td3Features(y2,tst,c.features);
                revErr = max(revErr,[max(abs(y2-B.s2(:,rev_o(z1)))) abs(ry-B.r(rev_o(z1)))]); revN = revN+1;
            end
        end
    end

    function addMovedSphere(a,b,Q,crash)
        % HER-CA-style: replay the last moves before a crash with the sphere
        % elsewhere. These ARE simulator steps, so they are charged to the budget.
        move_L = min([c.moveSphereSteps b-a+1 N-t]); move_from = b-move_L+1;
        move_sc = struct("q",Q(move_from-a+1,:),"target",crash.target,"center",[],"radius",[], ...
            "startClearance",[],"distance",[]);
        move_pf = double(B.p(:,move_from)); move_bx = template.params.workspaceBox;
        if any(move_pf<move_bx(:,1)+1e-6 | move_pf>move_bx(:,2)-1e-6), return; end   % shared reset requires this
        if norm(B.p(:,move_from)-crash.target) < 0.03, return; end
        move_sc = sampleSphereScene(move_sc,template,"near"); if isempty(move_sc), return; end
        [move_x,move_st] = resetScene(template,move_sc); move_x = td3Features(move_x,move_st,c.features); move_o0 = w+1;
        for move_q = move_from:b
            move_p0 = move_st.pEE; move_act0 = double(B.a(:,move_q));
            [move_x2,move_r1,move_dn,move_st] = environment.main.stepFunction(move_act0,move_st);
            move_x2 = td3Features(move_x2,move_st,c.features); t = t+1; extraSteps = extraSteps+1; w = w+1;
            move_hf = move_st.failureCode>=1 && move_st.failureCode<=3; move_okk = move_dn && ~move_hf;
            B.s(:,w)=move_x; B.a(:,w)=B.a(:,move_q); B.r(w)=move_r1; B.s2(:,w)=move_x2; B.d(w)=move_dn;
            B.p(:,w)=move_p0; B.p2(:,w)=move_st.pEE; B.fail(w)=move_hf;
            if ~move_hf, B.shape(w)=move_r1-(wp*(norm(move_st.target-move_p0)-norm(move_st.target-move_st.pEE))-ws+wsucc*move_okk); end
            move_x = move_x2; if move_dn || t>=N, break; end
        end
        B.last(move_o0:w) = w;
    end

    function update(first)
        nup = nup+1; m = c.batch; lo = max(1,w-c.replayWindow+1); i = lo-1+randi(w-lo+1,1,m);
        while gl<=ng && good(gl)<lo, gl = gl+1; end       % solved episodes inside the window
        if ng-gl+1>c.batch, b = rand(1,m)<c.successFraction; i(b) = good(gl-1+randi(ng-gl+1,1,nnz(b))); end
        s_ = B.s(:,i); s2_ = B.s2(:,i); r_ = B.r(i); d_ = B.d(i);
        j = find(rand(1,m)<c.herFraction);
        ij = i(j); e = B.last(ij); e(e==ij & ij>=first) = w;       % current episode is open
        g = B.p2(:,ij+floor(rand(1,numel(j)).*(e-ij+1)));
        dOld = vecnorm(g-B.p(:,ij)); dNew = vecnorm(g-B.p2(:,ij));
        fl = B.fail(ij)>0; sc = dNew<=tol & ~fl;
        rr = wp*(dOld-dNew)-ws+wsucc*sc+B.shape(ij); rr(fl) = -wf;
        s_(8:10,j) = (g-B.p(:,ij))/0.10; s2_(8:10,j) = (g-B.p2(:,ij))/0.10;
        r_(j) = rr; d_(j) = fl|sc;
        if c.rotateMax > 0
            dl = c.rotateMax*(2*rand(1,m,'single')-1).*(rand(1,m)<c.rotateFraction);
            [s_,s2_] = td3Rotate(s_,s2_,dl,template.params.jointLimits(1,2),template.params.reward.jointLimitMarginRad);
        end
        x = (s_-mu)./sg; x2 = (s2_-mu)./sg;
        [learner72,M] = SAC72Learner.update( ...
            learner72,x,B.a(:,i),r_,x2,d_,c);

        qMean = 0.999*qMean+0.001*M.meanQ;

        if mod(nup,1000)==0
            assert(SAC72.norm(learner72.actor)>1e-4);
            assert(SAC72.norm(learner72.q1)>1e-4);
            assert(SAC72.norm(learner72.q2)>1e-4);

            say(fid,['HEALTH %d | Q1 %.5f | Q2 %.5f ' ...
                '| alpha %.7f | actor %.4f | task %.6f'], ...
                nup,M.criticLoss1,M.criticLoss2,M.alpha, ...
                M.actorGradient,M.taskGradient);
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
function say(fid,varargin)
    s = sprintf(varargin{:}); fprintf('%s\n',s);
    fprintf(fid,'[%s] %s\n',char(datetime('now','Format','HH:mm:ss')),s);
    fseek(fid,0,'cof');
end




