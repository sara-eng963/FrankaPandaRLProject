function watchC72(model)

if nargin<1
    model = "best";
end

model = string(model);
assert(any(model==["best","latest","final"]));

here = fileparts(mfilename('fullpath'));
root = fileparts(fileparts(fileparts(here)));

addpath(root);
addpath(fullfile(root,'Scripts','TD3'));

runFolder = fullfile(root,'Training_Results', ...
    'SAC','C72','C72_Production');

P = load(fullfile(runFolder,model+".mat"),'nets','c');
nets = P.nets;

template = td3FixedTemplate(P.c.rewardOverrides);

bankFolder = fullfile(root,'Scripts','TD3','results','banks');
files = dir(fullfile(bankFolder,'val_full_*.mat'));

bank = [];

for file = files.'
    S = load(fullfile(bankFolder,file.name));
    assert(S.split=="validation" && S.seed==2028);
    bank = [bank S.bank(1:S.n)];
end

bank = bank([bank.startClearance]>=P.c.valMinClearance);
bank = bank(1:min(end,P.c.validationCases));

N = numel(bank);
records = cell(N,1);
labels = strings(N,1);

fprintf('\n=== C72 POLICY REPLAY ===\n');
fprintf('Checkpoint: %d interactions\n',nets.steps);

for k = 1:N

    [obs,state] = resetScene(template,bank(k));
    obs = td3Features(obs,state,nets.features);

    D = struct();
    D.Target = state.target(:)';
    D.Center = state.obstacle.Pose(1:3,4)';
    D.Radius = state.obstacle.Radius;

    D.Q = nan(401,numel(state.q));
    D.EE = nan(401,3);
    D.Error = nan(401,1);
    D.Clearance = nan(401,1);
    D.Action = nan(400,7);

    D.Q(1,:) = state.q(:)';
    D.EE(1,:) = state.pEE(:)';
    D.Error(1) = 1000*norm(state.target-state.pEE);
    D.Clearance(1) = 1000*min(state.obstacleClearances(:));

    done = false;

    for t = 1:400

        x = (obs-nets.mu)./nets.sg;

        action = double(SAC72Learner.action( ...
            nets.L,x,true));

        D.Action(t,:) = action(:)';

        [obs,~,done,state] = ...
            environment.main.stepFunction(action,state);

        obs = td3Features(obs,state,nets.features);

        D.Q(t+1,:) = state.q(:)';
        D.EE(t+1,:) = state.pEE(:)';
        D.Error(t+1) = 1000*norm(state.target-state.pEE);
        D.Clearance(t+1) = 1000*min(state.obstacleClearances(:));

        if done
            break
        end
    end

    D.Q = D.Q(1:t+1,:);
    D.EE = D.EE(1:t+1,:);
    D.Error = D.Error(1:t+1);
    D.Clearance = D.Clearance(1:t+1);
    D.Action = D.Action(1:t,:);

    D.Steps = t;
    D.FailureCode = state.failureCode;

    D.Success = done && state.failureCode==0 && ...
        D.Error(end)<=1000*state.params.positionTolerance;

    D.PathLength_mm = 1000*sum(vecnorm(diff(D.EE),2,2));

    if D.Success
        D.Status = 'SUCCESS';
    elseif D.FailureCode==3
        D.Status = 'COLLISION';
    elseif D.FailureCode==2
        D.Status = 'JOINT LIMIT';
    elseif D.FailureCode==4 || ~done
        D.Status = 'TIMEOUT';
    else
        D.Status = 'FAILED';
    end

    records{k} = D;
    labels(k) = sprintf('Case %02d - %s',k,D.Status);

    fprintf('Case %02d/%02d | %s | Steps %d | Error %.2f mm\n', ...
        k,N,D.Status,t,D.Error(end));
end

successCount = nnz(cellfun(@(r) r.Success,records));

fprintf('\nSuccess: %d/%d (%.2f%%)\n', ...
    successCount,N,100*successCount/N);

folder = fullfile(runFolder,'VisualReplay');

if ~isfolder(folder)
    mkdir(folder);
end

save(fullfile(folder,model+"_Trajectories.mat"), ...
    'records','model','-v7.3');

model = "C72 "+model+" @ "+string(nets.steps)+" steps";

%% Interactive replay window

robot = copy(template.robot);
robot.DataFormat = 'row';

fig = figure('Name',char(model+' - Trajectory Replay'), ...
    'NumberTitle','off','Color','w', ...
    'Position',[150 100 1250 780]);

ax = axes('Parent',fig,'Units','normalized', ...
    'Position',[0.06 0.19 0.88 0.72]);

caseId = 1;
frame = 1;
allMode = false;
endWait = 0;

[sx,sy,sz] = sphere(36);

selection = uicontrol(fig,'Style','popupmenu', ...
    'Units','normalized','Position',[0.03 0.10 0.23 0.05], ...
    'String',cellstr(labels),'FontSize',11, ...
    'Callback',@selectCase);

uicontrol(fig,'Style','pushbutton','String','Play case', ...
    'Units','normalized','Position',[0.28 0.10 0.12 0.05], ...
    'Callback',@(~,~)playCase());

uicontrol(fig,'Style','pushbutton','String','Play all cases', ...
    'Units','normalized','Position',[0.41 0.10 0.14 0.05], ...
    'Callback',@(~,~)playAll());

uicontrol(fig,'Style','pushbutton','String','Pause', ...
    'Units','normalized','Position',[0.56 0.10 0.10 0.05], ...
    'Callback',@(~,~)pausePlayback());

uicontrol(fig,'Style','pushbutton','String','Restart case', ...
    'Units','normalized','Position',[0.67 0.10 0.14 0.05], ...
    'Callback',@(~,~)restartCase());

speed = uicontrol(fig,'Style','popupmenu', ...
    'String',{'1x','2x','4x','8x'},'Value',3, ...
    'Units','normalized','Position',[0.83 0.10 0.13 0.05]);

timeline = uicontrol(fig,'Style','slider', ...
    'Units','normalized','Position',[0.04 0.035 0.92 0.035], ...
    'Min',1,'Max',2,'Value',1,'Callback',@seekFrame);

status = uicontrol(fig,'Style','text', ...
    'Units','normalized','Position',[0.03 0.925 0.94 0.065], ...
    'BackgroundColor','w','FontSize',12, ...
    'FontWeight','bold','HorizontalAlignment','left');

clock = timer('ExecutionMode','fixedSpacing', ...
    'Period',0.05,'TimerFcn',@tick);

fig.CloseRequestFcn = @closeViewer;

view(ax,135,25);
loadCase(1);
playAll();

%% Nested callbacks

    function loadCase(i)
        caseId = i;
        frame = 1;
        endWait = 0;
        selection.Value = i;
        nf = size(records{i}.Q,1);
        timeline.Max = max(2,nf);
        timeline.Value = 1;
        timeline.SliderStep = [1/max(1,nf-1), ...
            min(1,10/max(1,nf-1))];
        render();
    end

    function render()

        R = records{caseId};
        f = frame;

        [az,el] = view(ax);
        cla(ax);

        show(robot,R.Q(f,:), ...
            'Parent',ax,'PreservePlot',false, ...
            'Frames','off','Visuals','on','Collisions','off');

        hold(ax,'on');

        c = R.Center;
        r = R.Radius;

        surf(ax,c(1)+r*sx,c(2)+r*sy,c(3)+r*sz, ...
            'FaceColor',[0.9 0.15 0.15], ...
            'FaceAlpha',0.45,'EdgeColor','none');

        plot3(ax,R.Target(1),R.Target(2),R.Target(3), ...
            'p','MarkerSize',17,'MarkerFaceColor',[0.1 0.8 0.3], ...
            'MarkerEdgeColor',[0.1 0.4 0.1]);

        plot3(ax,R.EE(:,1),R.EE(:,2),R.EE(:,3), ...
            '--','Color',[0.55 0.55 0.55],'LineWidth',1.5);

        plot3(ax,R.EE(1:f,1),R.EE(1:f,2),R.EE(1:f,3), ...
            'b-','LineWidth',2.8);

        plot3(ax,R.EE(1,1),R.EE(1,2),R.EE(1,3), ...
            'ko','MarkerFaceColor','k','MarkerSize',6);

        plot3(ax,R.EE(f,1),R.EE(f,2),R.EE(f,3), ...
            'bo','MarkerFaceColor','b','MarkerSize',7);

        grid(ax,'on');
        axis(ax,'equal');
        xlim(ax,[-0.65 0.95]);
        ylim(ax,[-0.75 0.75]);
        zlim(ax,[-0.05 1.15]);
        view(ax,az,el);
        xlabel(ax,'X (m)');
        ylabel(ax,'Y (m)');
        zlabel(ax,'Z (m)');

        title(ax,sprintf('Case %02d | %s | Obstacle radius %.1f mm', ...
            caseId,R.Status,1000*R.Radius));

        status.String = sprintf( ...
            ['Step %d/%d | Sim time %.2f s | Error %.2f mm | ' ...
             'Clearance %.2f mm | Total path %.1f mm'], ...
            f-1,R.Steps,(f-1)*0.05,R.Error(f), ...
            R.Clearance(f),R.PathLength_mm);

        timeline.Value = f;
        drawnow limitrate nocallbacks
    end

    function tick(~,~)

        nf = size(records{caseId}.Q,1);
        speeds = [1 2 4 8];

        if frame<nf
            frame = min(nf,frame+speeds(speed.Value));
            render();
            return
        end

        if allMode && caseId<N
            endWait = endWait+1;
            if endWait>=12
                loadCase(caseId+1);
            end
        else
            pausePlayback();
        end
    end

    function pausePlayback()
        if strcmp(clock.Running,'on')
            stop(clock);
        end
    end

    function selectCase(src,~)
        pausePlayback();
        allMode = false;
        loadCase(src.Value);
    end

    function seekFrame(src,~)
        pausePlayback();
        allMode = false;
        frame = min(size(records{caseId}.Q,1),round(src.Value));
        render();
    end

    function playCase()
        pausePlayback();
        allMode = false;
        if frame>=size(records{caseId}.Q,1)
            frame = 1;
        end
        start(clock);
    end

    function playAll()
        pausePlayback();
        allMode = true;
        loadCase(1);
        start(clock);
    end

    function restartCase()
        pausePlayback();
        allMode = false;
        loadCase(caseId);
        start(clock);
    end

    function closeViewer(~,~)
        pausePlayback();
        delete(clock);
        delete(fig);
    end

end

