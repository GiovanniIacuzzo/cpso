% Run with the directory containing +cpso on the MATLAB path.
options = struct('particles',100,'max_iters',100,'seed',42);
result = cpso.minimize(@(x) sum((x-pi).^2), [-10 -10], [10 10], options);
fprintf('x = [%.12g %.12g], f = %.4g, evaluations = %d\n', ...
    result.x(1), result.x(2), result.fun, result.nfev);
