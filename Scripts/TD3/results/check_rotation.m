function check_rotation()
%CHECK_ROTATION Rotated scenes in the simulator versus td3Rotate (training scenes).
    here = fileparts(mfilename('fullpath')); addpath(fileparts(here)); rng(7);
    t = td3FixedTemplate(struct('obstacleWeight',0.3,'obstacleSafetyDistance',0.10));
    b = load(fullfile(here,'banks','train_full_1.mat')); L = t.params.jointLimits(1,:); m = t.params.reward.jointLimitMarginRad;
    fprintf('joint 1 limits %.4f %.4f, margin %.3f\n',L,m);
    Q = cat(1,b.bank.q); G = [b.bank.target]; az = atan2(G(2,:),G(1,:));
    fprintf('start joint 1 range %.2f to %.2f, target direction %.2f to %.2f rad\n',min(Q(:,1)),max(Q(:,1)),min(az),max(az));
    eo = 0; er = 0; n = 0; skip = 0; bad = 0; codes = zeros(1,5);
    for k = 1:60
        sc = b.bank(k); d = 1.2*rand-0.6; R = axang2rotm([0 0 1 d]); s2c = sc;
        s2c.q(1) = sc.q(1)+d; s2c.target = reshape(R*sc.target(:),size(sc.target)); s2c.center = reshape(R*sc.center(:),size(sc.center));
        [o,st] = resetScene(t,sc); try, [~,sr] = resetScene(t,s2c); catch, skip = skip+1; continue; end
        s = td3Features(o,st,true); u = 2*rand(7,1)-1;
        for i = 1:80
            if mod(i,10)==0, u = 2*rand(7,1)-1; end
            [o,r,dn,st] = environment.main.stepFunction(u,st); x = td3Features(o,st,true);
            [o2,r2,dn2,sr] = environment.main.stepFunction(u,sr); y = td3Features(o2,sr,true);
            [~,p,used] = td3Rotate(s,x,single(d),L(2),m);
            if used, n = n+1; eo = max(eo,max(abs(p-y))); er = max(er,abs(r-r2)); bad = bad+(dn~=dn2||st.failureCode~=sr.failureCode); codes(st.failureCode+1) = codes(st.failureCode+1)+dn; end
            s = x; if dn||dn2, break; end
        end
    end
    fprintf('%d moves checked, %d scenes skipped: max observation gap %.2g, max reward gap %.2g, different endings %d, endings by code 0-4 %s\n',n,skip,eo,er,bad,mat2str(codes));
end
