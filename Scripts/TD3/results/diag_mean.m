function diag_mean(first,last)
%DIAG_MEAN Averaged actors on the second VALIDATION set (seed 2028): 4 agents, then 6 agents.
    here = fileparts(mfilename('fullpath')); addpath(fileparts(here)); template = td3FixedTemplate(struct()); scenes = [];
    for k = 1:2
        b = load(fullfile(here,'banks',"holdout2_full_"+k+".mat")); assert(b.seed==2028); scenes = [scenes b.bank(1:b.n)]; %#ok<AGROW>
    end
    names = ["rot_1/best" "rot_1/final" "rot_2/best" "full_focus_buf/final" "new_all/best" "new_clear/best"];
    for k = 1:6, d = load(fullfile(here,names(k)+".mat")); N{k} = d.nets; end %#ok<AGROW>
    M = [];
    for i = first:last
        for m = [1 4 6]
            [s,st] = resetScene(template,scenes(i)); done = false; n = 0;
            while ~done
                f = td3Features(s,st,true); a = zeros(7,1);
                for k = 1:m, w = N{k}.actor; x = (f-N{k}.mu)./N{k}.sg;
                    a = a+double(tanh(w{5}*max(w{3}*max(w{1}*x+w{2},0)+w{4},0)+w{6}))/m; end
                [s,~,done,st] = environment.main.stepFunction(a,st); n = n+1;
            end
            M = [M; i m st.failureCode n min(st.obstacleClearances)]; %#ok<AGROW>
        end
    end
    save(fullfile(here,"diag_mean_"+first+".mat"),'M'); disp("DONE "+first);
end
