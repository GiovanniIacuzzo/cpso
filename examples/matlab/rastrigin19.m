% Modified Rastrigin from Eq. (19), first CPSO configuration of Table 1.
objective = @(X) sum((X-pi).^2 + 500*(1-cos(2*(2/25)*pi*(X-pi))), 2);
options = struct('particles',100,'max_iters',50,'seed',42, ...
    'dt',3.6,'vectorized',true);
result = cpso.minimize(objective, [-100 -100], [100 100], options);
fprintf('Maximum coordinate error %.6g, success %d\n', ...
    max(abs(result.x-pi)), all(abs(result.x-pi)<1e-6));
