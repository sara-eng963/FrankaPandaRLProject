function watchTD3(which,cases,speed)
%WATCHTD3 Watch a trained TD3 agent move the robot in 3D. Only plays; changes nothing.
%   watchTD3                      new agent on its 100 test scenes, cases 1 to 5
%   watchTD3("old")               the 83% agent on its 30 test scenes
%   watchTD3("new",12)            one scene      watchTD3("new",[3 8 20])   chosen scenes
%   watchTD3("new","failed")      only the scenes it failed
%   watchTD3("new",1:10,3)        3 times faster
%   Close the window to stop.
    arguments
        which (1,1) string {mustBeMember(which,["new","old"])} = "new"
        cases = 1:5
        speed (1,1) double {mustBePositive} = 1
    end
    here = fileparts(mfilename('fullpath')); root = fileparts(fileparts(here)); addpath(root,here);
    if which=="new"
        folder = fullfile(here,'results','test_2029'); t = load(fullfile(folder,'second_test.mat')); saved = t.results;
    else
        folder = fullfile(here,'FINAL_83_percent'); t = load(fullfile(folder,'final_test.mat')); saved = t.resultsA;
    end
    p = load(fullfile(folder,'frozen_policy.mat')); nets = p.nets; w = nets.actor;
    if isstring(cases) || ischar(cases)
        assert(string(cases)=="failed",'Use scene numbers or "failed".'); cases = find(saved.Code~=0).';
    end
    assert(all(ismember(cases,1:numel(t.A))),'Scene numbers go from 1 to %d.',numel(t.A));
    template = td3FixedTemplate(struct()); fx = isfield(nets,"features") && nets.features;
    names = ["SUCCESS","INVALID ACTION","JOINT LIMIT","COLLISION","TIMEOUT"];
    fig = figure('Name','TD3 agent','Color','w','Position',[100 80 900 700]); solved = 0; played = 0;
    if exist('theme','file') || exist('theme','builtin'), theme(fig,'light'); end
    for k = cases
        if ~isvalid(fig), break; end
        [s,st] = resetScene(template,t.A(k)); clf(fig); ax = axes(fig);
        show(st.robot,st.q,'Parent',ax,'Frames','off','PreservePlot',false,'FastUpdate',true); hold(ax,'on');
        [X,Y,Z] = sphere(30); r = st.obstacle.Radius; c = st.obstacle.Pose(1:3,4); g = st.target;
        surf(ax,c(1)+r*X,c(2)+r*Y,c(3)+r*Z,'FaceColor',[.85 .2 .2],'EdgeColor','none');
        surf(ax,g(1)+.02*X,g(2)+.02*Y,g(3)+.02*Z,'FaceColor',[.1 .7 .2],'EdgeColor','none');
        trail = plot3(ax,st.pEE(1),st.pEE(2),st.pEE(3),'b-','LineWidth',2);
        m = (c+g)/2; axis(ax,[-.4 .9 -.7 .7 0 1.1]); view(ax,atan2d(m(2),m(1))+130,22); camlight(ax);
        plot3(ax,g(1),g(2),g(3),'o','Color',[0 .6 .1],'MarkerSize',22,'LineWidth',2);           % ring: target
        text(ax,g(1),g(2),g(3)+.07,'target','Color',[0 .5 .1],'FontWeight','bold');
        text(ax,c(1),c(2),c(3)+r+.04,'obstacle','Color',[.7 0 0],'FontWeight','bold');
        done = false; n = 0;
        while ~done && isvalid(fig)
            x = (td3Features(s,st,fx)-nets.mu)./nets.sg;
            a = double(tanh(w{5}*max(w{3}*max(w{1}*x+w{2},0)+w{4},0)+w{6}));
            [s,~,done,st] = environment.main.stepFunction(a,st); n = n+1;
            if ~isvalid(fig), break; end
            set(trail,'XData',[trail.XData st.pEE(1)],'YData',[trail.YData st.pEE(2)],'ZData',[trail.ZData st.pEE(3)]);
            if mod(n,max(1,round(2*speed)))==0 || done
                show(st.robot,st.q,'Parent',ax,'Frames','off','PreservePlot',false,'FastUpdate',true);
                title(ax,sprintf('Scene %d   step %d   distance to target %.1f cm',k,n,100*norm(st.target-st.pEE)));
                drawnow; pause(0.05/speed);
            end
        end
        if ~isvalid(fig), break; end
        played = played+1; solved = solved+(st.failureCode==0); txt = names(st.failureCode+1);
        title(ax,sprintf('Scene %d: %s after %d steps',k,txt,n)); drawnow;
        fprintf('Scene %3d: %-12s %3d steps, %.1f cm from the target\n',k,txt,n,100*norm(st.target-st.pEE));
        assert(st.failureCode==saved.Code(k) && n==saved.Steps(k),'This replay differs from the saved test.');
        pause(1.5/speed);
    end
    fprintf('Solved %d of the %d scenes shown.\n',solved,played);
end
