function test()
    % -------------------- Funzione di test --------------------
    rastrigin = @(X) 10*size(X,2) + sum(X.^2 - 10*cos(2*pi*X), 2);

    % -------------------- Parametri esperimento --------------------
    dim = 3;
    lb = -100;
    ub = 100;
    particle_sizes = 10:10:100;
    n_runs = 500;
    max_iters = 200;
    tol = 1e-4;

    success_rates.CPSO = zeros(size(particle_sizes));
    success_rates.PSO  = zeros(size(particle_sizes));
    success_rates.GA   = zeros(size(particle_sizes));

    avg_times.CPSO = zeros(size(particle_sizes));
    avg_times.PSO  = zeros(size(particle_sizes));
    avg_times.GA   = zeros(size(particle_sizes));

    % -------------------- CPSO --------------------
    for idx = 1:length(particle_sizes)
        particles = particle_sizes(idx);
        successes = 0;
        times = zeros(n_runs,1);

        for run = 1:n_runs
            tic;
            opts = struct('particles', particles, ...
                          'mu_max', 0.9, ...
                          'mu_min', 0.4, ...
                          'dt', 3.6, ...
                          'Cognitive_constant', 2.05, ...
                          'Social_constant', 2.05, ...
                          'epsilon', 1e-3, ...
                          'verbose', 0);
            optimizer = CPSO(@rastrigin, dim, lb, ub, opts);
            [best_cost, best_pos, history] = optimizer.run(max_iters);
            times(run) = toc;

            if best_cost <= tol
                successes = successes + 1;
            end
        end

        success_rates.CPSO(idx) = successes / n_runs;
        avg_times.CPSO(idx) = mean(times);
        fprintf("CPSO con %d particelle: success=%.2f, time=%.3fs\n", ...
                 particles, success_rates.CPSO(idx), avg_times.CPSO(idx));
    end

    % -------------------- PSO --------------------
    for idx = 1:length(particle_sizes)
        particles = particle_sizes(idx);
        successes = 0;
        times = zeros(n_runs,1);

        for run = 1:n_runs
            tic;
            options = optimoptions('particleswarm', ...
                                   'SwarmSize', particles, ...
                                   'MaxIterations', max_iters, ...
                                   'Display','off');
            [~, best_cost] = particleswarm(rastrigin, dim, lb*ones(1,dim), ub*ones(1,dim), options);
            times(run) = toc;

            if best_cost <= tol
                successes = successes + 1;
            end
        end

        success_rates.PSO(idx) = successes / n_runs;
        avg_times.PSO(idx) = mean(times);
        fprintf("PSO con %d particelle: success=%.2f, time=%.3fs\n", ...
                 particles, success_rates.PSO(idx), avg_times.PSO(idx));
    end

    % -------------------- GA --------------------
    for idx = 1:length(particle_sizes)
        individuals = particle_sizes(idx);
        successes = 0;
        times = zeros(n_runs,1);

        for run = 1:n_runs
            tic;
            options = optimoptions('ga', ...
                                   'PopulationSize', individuals, ...
                                   'MaxGenerations', max_iters, ...
                                   'Display','off');
            [~, best_cost] = ga(rastrigin, dim, [], [], [], [], ...
                                lb*ones(1,dim), ub*ones(1,dim), [], options);
            times(run) = toc;

            if best_cost <= tol
                successes = successes + 1;
            end
        end

        success_rates.GA(idx) = successes / n_runs;
        avg_times.GA(idx) = mean(times);
        fprintf("GA con %d individui: success=%.2f, time=%.3fs\n", ...
                 individuals, success_rates.GA(idx), avg_times.GA(idx));
    end

    % -------------------- Grafico probabilità di successo --------------------
    figure;
    hold on; grid on;
    plot(particle_sizes, success_rates.CPSO, '-o', 'LineWidth',2, 'MarkerSize',7);
    plot(particle_sizes, success_rates.PSO,  '-o', 'LineWidth',2, 'MarkerSize',7);
    plot(particle_sizes, success_rates.GA,   '-o', 'LineWidth',2, 'MarkerSize',7);
    xlabel("Numero di particelle / individui", "FontSize",12);
    ylabel("\hat{p}", "FontSize",14, "Interpreter","latex");
    title("Probabilità di trovare il minimo globale (Rastrigin 3D)", "FontSize",13);
    ylim([0 1.05]);
    legend("CPSO","PSO","GA","Location","southwest");
    hold off;

    % -------------------- Grafico tempi computazionali --------------------
    figure;
    hold on; grid on;
    plot(particle_sizes, avg_times.CPSO, '-s', 'LineWidth',2, 'MarkerSize',7);
    plot(particle_sizes, avg_times.PSO,  '-s', 'LineWidth',2, 'MarkerSize',7);
    plot(particle_sizes, avg_times.GA,   '-s', 'LineWidth',2, 'MarkerSize',7);
    xlabel("Numero di particelle / individui", "FontSize",12);
    ylabel("Tempo medio per run (s)", "FontSize",14);
    title("Tempo computazionale medio (Rastrigin 3D)", "FontSize",13);
    legend("CPSO","PSO","GA","Location","northwest");
    hold off;
end

function y = rastrigin(x)
    A = 10;
    [n, d] = size(x);
    y = A*d + sum(x.^2 - A*cos(2*pi*x), 2);
end
