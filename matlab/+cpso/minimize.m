function result = minimize(objective, lower, upper, options)
%MINIMIZE Serial continuous particle swarm minimization on a finite box.
%   R = cpso.minimize(F, LOWER, UPPER, OPTIONS) passes a row to F and
%   expects a finite real scalar. With OPTIONS.vectorized = true, F maps
%   N-by-D positions to N-by-1 costs. LOWER and UPPER have D entries.
%   Options (defaults): particles (100), max_iters (100), dt (3.6),
%   c_c (2.05), c_s (2.05), mu_max (0.9), mu_min (0.4), seed (42).
%   R contains x, fun, nit, nfev, history (initial best included) and seed.
%
%   r = cpso.minimize(@(x) sum((x-pi).^2), [-10 -10], [10 10]);
%   disp(r.x)
%
%   Method: Orlando and Ricciardello, doi:10.1007/s11590-020-01671-3.

if nargin < 4
    options = struct();
end
if ~isa(objective, 'function_handle') || ~isstruct(options) || ~isscalar(options)
    error('cpso:Input', 'Supply a function handle and a scalar options struct.');
end
cfg = struct('particles',100, 'max_iters',100, 'dt',3.6, 'c_c',2.05, ...
    'c_s',2.05, 'mu_max',0.9, 'mu_min',0.4, 'seed',42, 'vectorized',false);
names = fieldnames(options);
for j = 1:numel(names)
    key = names{j};
    if ~isfield(cfg, key)
        error('cpso:Option', 'Unknown option %s.', key);
    end
    val = options.(key);
    if strcmp(key,'vectorized')
        validateattributes(val, {'logical'}, {'scalar'});
        cfg.(key) = val;
    else
        validateattributes(val, {'numeric'}, {'real','finite','scalar'});
        cfg.(key) = double(val);
    end
end
validateattributes(cfg.particles, {'double'}, {'integer','positive'});
validateattributes(cfg.max_iters, {'double'}, {'integer','nonnegative'});
validateattributes(cfg.seed, {'double'}, {'integer','nonnegative','<=',2^32-1});
if cfg.dt <= 0 || min(cfg.c_c,cfg.c_s) < 0 || ~isfinite(cfg.c_c + cfg.c_s) ...
        || cfg.mu_min < 0 || cfg.mu_max > 1 || cfg.mu_min > cfg.mu_max
    error('cpso:Option', 'Invalid duration, attraction coefficients or inertia limits.');
end
validateattributes(lower, {'numeric'}, {'real','vector','nonempty','finite'});
validateattributes(upper, {'numeric'}, {'real','vector','numel',numel(lower),'finite'});
lo = double(lower(:).');
hi = double(upper(:).');
width = hi - lo;
if any(width <= 0 | ~isfinite(width))
    error('cpso:Bounds', 'All widths must be positive and finite.');
end

N_p = cfg.particles;
n = numel(lo);
N = cfg.max_iters;
streamSeed = cfg.seed;
if streamSeed == 0, streamSeed = 5489; end
stream = RandStream('mt19937ar', 'Seed', streamSeed);
% Transpose after drawing so that coordinates are consumed particle by particle.
p_k = lo + width .* rand(stream, n, N_p).';
p_dot_k = (0.2 * rand(stream, n, N_p).' - 0.1) .* width;
cost = evaluate(objective, p_k, cfg.vectorized);
p_ib = p_k;
[bestCost, j] = min(cost);
p_gb = p_k(j,:);
trace = zeros(N+1, 1);
trace(1) = bestCost;
for k = 0:N-1
    mu_k = cfg.mu_max - (cfg.mu_max - cfg.mu_min) * (k / max(1,N-1));
    r_1 = rand(stream, N_p, 1);
    r_2 = rand(stream, N_p, 1);
    [p_k,p_dot_k] = cpso.internal.advance(p_k,p_dot_k,p_ib,p_gb, ...
        cfg.c_c,cfg.c_s,r_1,r_2,mu_k,cfg.dt);
    if any(~isfinite(p_k(:))) || any(~isfinite(p_dot_k(:)))
        error('cpso:Numeric', 'Nonfinite CPSO state.');
    end
    p_k = min(max(p_k, lo), hi);
    current = evaluate(objective, p_k, cfg.vectorized);
    better = current < cost;
    p_ib(better,:) = p_k(better,:);
    cost(better) = current(better);
    [candidate, j] = min(cost);
    if candidate < bestCost
        bestCost = candidate;
        p_gb = p_ib(j,:);
    end
    trace(k+2) = bestCost;
end
result = struct('x',p_gb, 'fun',bestCost, 'nit',N, ...
    'nfev',N_p*(N+1), 'history',trace, 'seed',cfg.seed);
end

function values = evaluate(objective, x, batch)
n = size(x,1);
if batch
    values = objective(x);
    if ~isnumeric(values) || ~isreal(values) || ~isequal(size(values),[n,1])
        error('cpso:Objective','Expected an N-by-1 real numeric column.');
    end
    values = double(values);
else
    values = zeros(n,1);
    for i = 1:n
        f = objective(x(i,:));
        if ~isnumeric(f) || ~isreal(f) || ~isscalar(f)
            error('cpso:Objective','Expected a real numeric scalar.');
        end
        values(i) = f;
    end
end
if any(~isfinite(values))
    error('cpso:Objective','Objective returned a nonfinite value.');
end
end
