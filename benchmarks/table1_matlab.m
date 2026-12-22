function table1_matlab(output)
%TABLE1_MATLAB Evaluate Eq. (19) for seeds 1 through 1000.
if nargin < 1, output = 'table1_matlab.csv'; end
if isfile(output), error('Output already exists.'); end
objective = @(X) sum((X-pi).^2 + 500*(1-cos(2*(2/25)*pi*(X-pi))), 2);
opts = struct('particles',100,'max_iters',50,'dt',3.6,'vectorized',true);
data = zeros(1000,7);
for seed = 1:1000
    opts.seed = seed;
    r = cpso.minimize(objective,[-100 -100],[100 100],opts);
    err = max(abs(r.x-pi));
    data(seed,:) = [seed r.x r.fun err err<1e-6 r.nfev];
end
writetable(array2table(data,'VariableNames', ...
    {'seed','x1','x2','fun','max_error','success','nfev'}),output);
fprintf('%d/1000 successes\n',sum(data(:,6)));
end
