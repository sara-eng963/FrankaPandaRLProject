function T = rolloutTD3(nets,bank,template)
%ROLLOUTTD3 Frozen, noise-free policy on a scene bank (full 400-step horizon).
    fx = isfield(nets,"features") && nets.features;   % extra inputs, if trained with them
    n = numel(bank); M = zeros(n,8); w = nets.actor;
    for k = 1:n
        [s,state] = resetScene(template,bank(k)); done = false; R = 0; prev = []; jerk = 0;
        clr = min(state.obstacleClearances); sumInc = 0; maxInc = 0; steps = 0;
        while ~done
            x = (td3Features(s,state,fx)-nets.mu)./nets.sg;
            a = double(tanh(w{5}*max(w{3}*max(w{1}*x+w{2},0)+w{4},0)+w{6}));
            [s,r,done,state] = environment.main.stepFunction(a,state);
            steps = steps+1; R = R+r; clr = min(clr,min(state.obstacleClearances));
            inc = 0.01*abs(a); sumInc = sumInc+mean(inc); maxInc = max(maxInc,max(inc));
            if ~isempty(prev), jerk = jerk+sum((a-prev).^2); end, prev = a;
        end
        M(k,:) = [state.failureCode norm(state.target-state.pEE) steps R clr sumInc/steps maxInc jerk];
    end
    T = array2table(M,'VariableNames',{'Code','Error','Steps','Return','MinClearance', ...
        'MeanIncrement','MaxIncrement','ActionChange'});
end
