classdef SAC72Learner
    methods (Static)

        function L = initialize(c)

            L.actor = SAC72.init([30 c.hidden c.hidden 14]);

            L.actor{5} = 0.01*L.actor{5};
            L.actor{6}(1:7) = 0;
            L.actor{6}(8:14) = log(c.initialStd);

            L.q1 = SAC72.init([37 c.hidden c.hidden 1]);
            L.q2 = SAC72.init([37 c.hidden c.hidden 1]);

            L.q1T = L.q1;
            L.q2T = L.q2;

            L.oa = SAC72.adamInit(L.actor);
            L.o1 = SAC72.adamInit(L.q1);
            L.o2 = SAC72.adamInit(L.q2);

            L.logAlpha = {single(log(c.initialAlpha))};
            L.ot = SAC72.adamInit(L.logAlpha);

            L.updates = 0;
            L.actorUpdates = 0;
        end

        function [L,M] = update(L,x,a,r,x2,d,c)

            L.updates = L.updates+1;

            alpha = exp(L.logAlpha{1});

            % Bellman target: no gradient through target networks
            y = SAC72.target(L.actor,L.q1T,L.q2T, ...
                x2,r,d,c.gamma,alpha);

            % Independent critic optimization
            [loss1,g1] = SAC72.criticGradient(L.q1,x,a,y);
            [loss2,g2] = SAC72.criticGradient(L.q2,x,a,y);

            [L.q1,L.o1,gn1] = SAC72.adam( ...
                L.q1,g1,L.o1,c.criticLR,c.gradClip);

            [L.q2,L.o2,gn2] = SAC72.adam( ...
                L.q2,g2,L.o2,c.criticLR,c.gradClip);

            M = struct( ...
                'criticLoss1',loss1, ...
                'criticLoss2',loss2, ...
                'criticGradient1',gn1, ...
                'criticGradient2',gn2, ...
                'meanQ',mean(SAC72.forward(L.q1,[x;a])), ...
                'targetMean',mean(y), ...
                'alpha',alpha, ...
                'actorLoss',NaN, ...
                'actorGradient',NaN, ...
                'taskGradient',NaN, ...
                'entropy',NaN, ...
                'alphaGradient',NaN);

            % Delayed policy optimization
            if mod(L.updates,c.policyDelay)==0

                [lossA,gA,stats] = SAC72.actorGradient( ...
                    L.actor,L.q1,L.q2,x,alpha);

                [L.actor,L.oa,gnA] = SAC72.adam( ...
                    L.actor,gA,L.oa,c.actorLR,c.gradClip);

                L.actorUpdates = L.actorUpdates+1;

                % Automatic temperature optimization
                [~,lp] = SAC72.sample(L.actor,x);

                gAlpha = -mean(lp+c.targetEntropy);

                [L.logAlpha,L.ot] = SAC72.adam( ...
                    L.logAlpha,{gAlpha},L.ot, ...
                    c.alphaLR,c.gradClip);

                M.actorLoss = lossA;
                M.actorGradient = gnA;
                M.taskGradient = stats.taskGradient;
                M.entropy = -mean(lp);
                M.alphaGradient = gAlpha;
                M.alpha = exp(L.logAlpha{1});
            end

            % Polyak averaging
            if mod(L.updates,c.targetUpdateFrequency)==0

                L.q1T = SAC72.soft(L.q1T,L.q1,c.tau);
                L.q2T = SAC72.soft(L.q2T,L.q2,c.tau);
            end

            assert(isfinite(M.alpha) && M.alpha>0, ...
                'C72: Invalid entropy temperature');

            assert(isfinite(loss1) && isfinite(loss2), ...
                'C72: Invalid critic loss');
        end

        function a = action(L,x,deterministic)

            if deterministic
                a = SAC72.greedy(L.actor,x);
            else
                a = SAC72.sample(L.actor,x);
            end
        end

        function c = config()

            c.hidden = 128;
            c.gamma = 0.95;
            c.tau = 0.005;

            c.batch = 256;

            c.actorLR = 3e-4;
            c.criticLR = 3e-4;
            c.alphaLR = 3e-4;

            c.gradClip = 10;

            c.policyDelay = 2;
            c.targetUpdateFrequency = 2;

            c.initialAlpha = 0.01;
            c.initialStd = 0.2;
            c.targetEntropy = -7;
        end

    end
end
