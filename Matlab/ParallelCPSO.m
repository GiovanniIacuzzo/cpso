classdef ParallelCPSO < handle
    % Parallel Continuous Particle Swarm Optimization (CPSO)
    % Versione stabile per macOS / MATLAB

    properties
        objective_fn
        dim
        lb
        ub
        options
        n_jobs
        sync_interval
        migration_strategy
    end

    methods
        function self = ParallelCPSO(objective_fn, dim, lb, ub, options, n_jobs, sync_interval, migration_strategy)
            self.objective_fn = objective_fn;
            self.dim = dim;
            self.lb = lb;
            self.ub = ub;
            self.options = options;
            self.n_jobs = n_jobs;
            self.sync_interval = sync_interval;
            if nargin < 8
                self.migration_strategy = 'best';
            else
                self.migration_strategy = migration_strategy;
            end
        end

        function [best_cost, best_pos, global_history] = run(self, max_iters)
            % --- Assumiamo che il pool sia già aperto ---
            global_history = [];

            spmd(self.n_jobs)
                % --- CPSO locale ---
                opts = self.options;
                opts.n_jobs = self.n_jobs;
                isl = CPSO(self.objective_fn, self.dim, self.lb, self.ub, opts);

                local_best_cost = isl.global_best_cost;
                local_best_pos  = isl.global_best_position(:)'; % vettore riga

                for iter = 1:max_iters
                    isl.update(iter-1, max_iters);

                    % Aggiorna locale
                    if isl.global_best_cost < local_best_cost
                        local_best_cost = isl.global_best_cost;
                        local_best_pos  = isl.global_best_position(:)';
                    end

                    % --- Sincronizzazione ogni sync_interval ---
                    if mod(iter, self.sync_interval) == 0
                        % Master raccoglie i migliori da tutti
                        all_costs = gcat(local_best_cost, 1, 1); % [n_jobs x 1]
                        all_pos   = gcat(local_best_pos, 1, 1);  % [n_jobs x dim]

                        if labindex == 1
                            % Seleziona migrante
                            switch self.migration_strategy
                                case 'best'
                                    [~, idx] = min(all_costs);
                                otherwise
                                    idx = randi(self.n_jobs);
                            end
                            migrant_cost = all_costs(idx);
                            migrant_pos  = all_pos(idx,:);
                        else
                            migrant_cost = 0;
                            migrant_pos  = zeros(1,self.dim);
                        end

                        % Broadcast dal master a tutti i worker
                        migrant = {migrant_cost, migrant_pos};
                        migrant = labBroadcast(1, migrant);
                        migrant_cost = migrant{1};
                        migrant_pos  = migrant{2};

                        % Aggiorna locale se il migrante è migliore
                        if migrant_cost < isl.global_best_cost
                            isl.global_best_cost = migrant_cost;
                            isl.global_best_position = migrant_pos;
                        end

                        % Aggiorna storico globale solo dal master
                        if labindex == 1
                            global_history(end+1) = migrant_cost;
                        end
                    end
                end

                % Output locale finale
                best_cost = isl.global_best_cost;
                best_pos  = isl.global_best_position(:)';
            end

            % --- Estrai risultati dal master ---
            global_history = global_history{1};
            best_costs = cell2mat(best_cost(:));
            [best_cost, idx] = min(best_costs);
            best_pos = best_pos{idx};
        end
    end
end
