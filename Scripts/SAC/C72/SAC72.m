classdef SAC72
    methods (Static)

        function n = init(z)
            n = cell(1,6);
            for l = 1:3
                lim = 1/sqrt(z(l));
                n{2*l-1} = single(lim*(2*rand(z(l+1),z(l))-1));
                n{2*l} = single(lim*(2*rand(z(l+1),1)-1));
            end
        end

        function [y,h] = forward(n,x)
            h1 = max(n{1}*x+n{2},0);
            h2 = max(n{3}*h1+n{4},0);
            y = n{5}*h2+n{6};
            h = {x,h1,h2};
        end

        function [g,gx] = backward(n,h,d3)
            d2 = (n{5}.'*d3).*(h{3}>0);
            d1 = (n{3}.'*d2).*(h{2}>0);

            g = {d1*h{1}.',sum(d1,2), ...
                 d2*h{2}.',sum(d2,2), ...
                 d3*h{3}.',sum(d3,2)};

            if nargout>1
                gx = n{1}.'*d1;
            end
        end

        function [a,lp,P] = sample(actor,x,eps0)

            [y,h] = SAC72.forward(actor,x);

            mu = y(1:7,:);
            raw = y(8:14,:);

            ls = max(-5,min(2,raw));
            sd = exp(ls);

            if nargin<3
                eps0 = randn(size(mu),'single');
            end

            u = mu+sd.*eps0;
            a = tanh(u);

            % Numerically stable log-Jacobian
            correction = 2*(log(2)-u ...
                -max(-2*u,0)-log1p(exp(-abs(2*u))));

            lp = sum(-0.5*eps0.^2-ls ...
                -0.5*log(2*pi)-correction,1);

            P = struct('h',{h},'mu',mu, ...
                'raw',raw,'ls',ls,'sd',sd, ...
                'eps',eps0,'u',u,'a',a);
        end

        function a = greedy(actor,x)
            y = SAC72.forward(actor,x);
            a = tanh(y(1:7,:));
        end

        function [loss,g] = criticGradient(q,x,a,y)

            [v,h] = SAC72.forward(q,[x;a]);

            e = v-y;
            loss = mean(e.^2,'all');

            g = SAC72.backward(q,h, ...
                2*e/size(x,2));
        end

        function [loss,g,stats] = actorGradient( ...
                actor,q1,q2,x,alpha,eps0)

            if nargin<6
                eps0 = randn(7,size(x,2),'single');
            end

            [a,lp,P] = SAC72.sample(actor,x,eps0);

            [v1,h1] = SAC72.forward(q1,[x;a]);
            [v2,h2] = SAC72.forward(q2,[x;a]);

            m = size(x,2);
            no = size(x,1);

            use1 = v1<=v2;

            [~,gx1] = SAC72.backward(q1,h1, ...
                -single(use1)/m);

            [~,gx2] = SAC72.backward(q2,h2, ...
                -single(~use1)/m);

            ga = gx1(no+1:end,:)+gx2(no+1:end,:);

            guTask = ga.*(1-a.^2);
            guEntropy = 2*alpha*a/m;

            gu = guTask+guEntropy;

            gmu = gu;

            gls = gu.*P.sd.*P.eps-alpha/m;

            mask = P.raw>-5 & P.raw<2;
            gls = gls.*mask;

            g = SAC72.backward(actor,P.h,[gmu;gls]);

            loss = mean(alpha*lp-min(v1,v2));

            stats = struct( ...
                'entropy',-mean(lp), ...
                'meanQ',mean(min(v1,v2)), ...
                'taskGradient',norm(guTask(:)), ...
                'entropyGradient',norm(guEntropy(:)));
        end

        function o = adamInit(n)
            o.m = cellfun(@(x) 0*x,n,'uni',0);
            o.v = o.m;
            o.t = 0;
        end

        function [n,o,gn] = adam(n,g,o,lr,clip)

            gn = SAC72.norm(g);

            assert(isfinite(gn), ...
                'C72: Nonfinite gradient');

            sc = min(1,clip/(gn+1e-8));

            o.t = o.t+1;

            st = lr*sqrt(1-0.999^o.t) ...
                /(1-0.9^o.t);

            for k = 1:numel(n)

                gk = sc*g{k};

                o.m{k} = 0.9*o.m{k}+0.1*gk;
                o.v{k} = 0.999*o.v{k}+0.001*gk.^2;

                n{k} = n{k}-st*o.m{k} ...
                    ./(sqrt(o.v{k})+1e-8);

                assert(all(isfinite(n{k}),'all'), ...
                    'C72: Nonfinite parameters');
            end
        end

        function a = soft(a,b,tau)
            for k = 1:numel(a)
                a{k} = (1-tau)*a{k}+tau*b{k};
            end
        end

        function v = norm(g)
            v = 0;
            for k = 1:numel(g)
                v = v+sum(double(g{k}).^2,'all');
            end
            v = sqrt(v);
        end

        function y = target(actor,q1T,q2T, ...
                x2,r,d,gamma,alpha)

            [a2,lp2] = SAC72.sample(actor,x2);

            v1 = SAC72.forward(q1T,[x2;a2]);
            v2 = SAC72.forward(q2T,[x2;a2]);

            y = r+gamma*(1-d) ...
                .*(min(v1,v2)-alpha*lp2);

            assert(all(isfinite(y),'all'), ...
                'C72: Nonfinite critic target');
        end

    end
end
