function results = rolloutC72(nets,bank,template)

    n = numel(bank);

    Code = zeros(n,1);
    Error = zeros(n,1);
    Steps = zeros(n,1);
    Return = zeros(n,1);

    for i = 1:n

        [s,state] = resetScene(template,bank(i));
        s = td3Features(s,state,nets.features);

        ret = 0;
        done = false;

        for k = 1:400

            x = (s-nets.mu)./nets.sg;

            a = SAC72Learner.action(nets.L,x,true);

            [s,r,done,state] = ...
                environment.main.stepFunction(double(a),state);

            s = td3Features(s,state,nets.features);

            ret = ret+r;

            if done
                break
            end
        end

        Code(i) = state.failureCode;

        if ~done
            Code(i) = 4;
        end

        Error(i) = norm(state.target-state.pEE);
        Steps(i) = k;
        Return(i) = ret;
    end

    results = table(Code,Error,Steps,Return);
end
