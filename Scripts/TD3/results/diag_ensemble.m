function diag_ensemble(first,last)
%DIAG_ENSEMBLE Failure causes and policy combinations on VALIDATION scenes (seed 2028).
    here = fileparts(mfilename('fullpath')); addpath(fileparts(here)); template = td3FixedTemplate(struct());
    scenes = [];
    for k = 1:2
        b = load(fullfile(here,'banks',"holdout_full_"+k+".mat")); assert(b.seed==2028); scenes = [scenes b.bank(1:b.n)]; %#ok<AGROW>
    end
    scenes = scenes(first:last); L = template.params.jointLimits;
    names = ["rot_1/best" "rot_1/final" "rot_2/best" "full_focus_buf/final"]; N = cell(1,4);
    for k = 1:4, d = load(fullfile(here,names(k)+".mat")); N{k} = d.nets; end
    modes = ["rot1" "rot1fin" "rot2" "ffb" "mean" "critic" "rot1+limit" "critic+limit"];
    M = [];
    for i = 1:numel(scenes)
        for m = 1:numel(modes)
            [s,st] = resetScene(template,scenes(i)); done = false; n = 0;
            while ~done
                f = td3Features(s,st,true); q0 = st.q(1:7).';
                if m<=4, a = act(N{m},f);
                elseif m==7, a = act(N{1},f);
                else
                    P = cell2mat(cellfun(@(x) act(x,f),N,'UniformOutput',false)); P = [P mean(P,2)]; %#ok<AGROW>
                    if m==5, a = P(:,end); else
                        v = 0; for k = 1:4, v = v+value(N{k},f,P); end
                        [~,j] = max(v); a = P(:,j);
                    end
                end
                if m>=7, a = max(min(a,(L(:,2)-1e-4-q0)/0.01),(L(:,1)+1e-4-q0)/0.01); a = max(min(a,1),-1); end
                qn = q0+0.01*a; [~,jl] = max(max(L(:,1)-qn,qn-L(:,2)));
                [s,~,done,st] = environment.main.stepFunction(double(a),st); n = n+1;
            end
            [c,body] = min(st.obstacleClearances);
            M = [M; first+i-1 m st.failureCode n jl body c norm(st.target-st.pEE) scenes(i).startClearance]; %#ok<AGROW>
        end
    end
    save(fullfile(here,"diag_ensemble_"+first+".mat"),'M','modes'); disp("DONE "+first);
end
function a = act(n,f)
    w = n.actor; x = (f-n.mu)./n.sg; a = double(tanh(w{5}*max(w{3}*max(w{1}*x+w{2},0)+w{4},0)+w{6}));
end
function v = value(n,f,P)
    X = [repmat((f-n.mu)./n.sg,1,size(P,2)); single(P)]; v = min(q(n.q1,X),q(n.q2,X));
end
function v = q(w,X), v = double(w{5}*max(w{3}*max(w{1}*X+w{2},0)+w{4},0)+w{6}); end
