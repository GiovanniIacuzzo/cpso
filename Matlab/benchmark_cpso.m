function benchmark_cpso()
    % --- Parametri ---
    dim = 100;
    particles = 1000;
    max_iters = 1000;
    sync_interval = 100;
    n_jobs_list = [1, 2, 4, 8];
    n_repeats = 1;

    % --- Benchmark functions ---
    % benchmarks = {@sphere_fn, @rastrigin_fn, @ackley_fn};
    benchmarks = {@rastrigin_fn};
    % names = {'Sphere', 'Rastrigin', 'Ackley'};
    names = {'Rastrigin'};

    all_results = struct();
    pool = gcp('nocreate');

    for b = 1:numel(benchmarks)
        fn = benchmarks{b};
        name = names{b};
        fprintf('\n=== Benchmark: %s ===\n', name);

        results = struct();
        for nj = n_jobs_list
            % Controllo pool
            if isempty(pool) || pool.NumWorkers ~= nj
                if ~isempty(pool)
                    delete(pool);
                end
                parpool(nj);
                pool = gcp('nocreate');
            end

            best_costs = zeros(1, n_repeats);
            times = zeros(1, n_repeats);
            histories = cell(1, n_repeats);

            for r = 1:n_repeats
                opts = struct('particles', particles, ...
                              'mu_max', 0.9, 'mu_min', 0.4, ...
                              'verbose', 0, ...
                              'seed', r);

                cpso = ParallelCPSO(fn, dim, -5.12, 5.12, opts, nj, sync_interval, 'best');

                t_start = tic;
                [best_cost, best_pos, global_history] = cpso.run(max_iters);
                elapsed = toc(t_start);

                best_costs(r) = best_cost;
                times(r) = elapsed;
                histories{r} = global_history;

                fprintf('[%s] Jobs=%d, Run=%d -> Best=%.6f, Time=%.2fs\n', ...
                    name, nj, r, best_cost, elapsed);
            end

            results.(sprintf('jobs_%d', nj)) = struct( ...
                'best_costs', best_costs, ...
                'times', times, ...
                'histories', {histories}, ...
                'best_cost_mean', mean(best_costs), ...
                'best_cost_std', std(best_costs), ...
                'time_mean', mean(times), ...
                'time_std', std(times));
        end
        all_results.(name) = results;

        % --- Calcola speedup ed efficiency ---
        T1 = results.(sprintf('jobs_%d', 1)).time_mean;
        speedup = zeros(1, numel(n_jobs_list));
        efficiency = zeros(1, numel(n_jobs_list));

        for k = 1:numel(n_jobs_list)
            p = n_jobs_list(k);
            Tp = results.(sprintf('jobs_%d', p)).time_mean;
            speedup(k) = T1 / Tp;
            efficiency(k) = speedup(k) / p;
        end

        % --- Plot speedup ---
        figure;
        subplot(2,1,1);
        plot(n_jobs_list, speedup, '-o','LineWidth',2);
        xlabel('Number of workers'); ylabel('Speedup');
        title(['Speedup - ', name]); grid on;

        % --- Plot efficiency ---
        subplot(2,1,2);
        plot(n_jobs_list, efficiency, '-o','LineWidth',2);
        xlabel('Number of workers'); ylabel('Efficiency');
        title(['Efficiency - ', name]); grid on;
    end
end

% --- Benchmark functions ---
function y = sphere_fn(x)
    y = sum(x.^2, 2);
end

function y = rastrigin_fn(x)
    A = 10;
    [n, d] = size(x);
    y = A*d + sum(x.^2 - A*cos(2*pi*x), 2);
end

function y = ackley_fn(x)
    a = 20; b = 0.2; c = 2*pi;
    [n, d] = size(x);
    sum_sq = sum(x.^2, 2);
    sum_cos = sum(c*x, 2);
    y = -a*exp(-b*sqrt(sum_sq/d)) - exp(sum_cos/d) + a + exp(1);
end
