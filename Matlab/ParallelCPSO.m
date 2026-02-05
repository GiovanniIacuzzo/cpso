classdef ParallelCPSO < handle
    % PARALLELCPSO - Framework di Ottimizzazione Sciame Distribuito
    %
    % ARCHITETTURA:
    %   Modello "Master-Slave" (Star Topology) con riduzione ottimizzata.
    %   - I worker evolvono indipendentemente.
    %   - Periodicamente calcolano il minimo globale tramite 'gop' (Global Reduction).
    %   - Il vincitore trasmette la posizione migliore a tutti gli altri.
    %
    % USO:
    %   optimizer = ParallelCPSO(obj_fn, dim, lb, ub, cpso_opts, n_workers, sync_int);
    %   [cost, pos, hist] = optimizer.run(max_iters);

    properties (SetAccess = private)
        objective_fn    % Handle alla funzione costo
        dim             % Dimensioni del problema
        lb, ub          % Bounds (Lower/Upper)
        options         % Opzioni CPSO (struct)
        n_jobs          % Numero di worker paralleli
        sync_interval   % Intervallo di comunicazione (iterazioni)
    end

    methods
        function self = ParallelCPSO(obj_fn, dim, lb, ub, options, n_jobs, sync_interval)
            % COSTRUTTORE
            self.objective_fn = obj_fn;
            self.dim = dim;
            self.lb = lb;
            self.ub = ub;
            self.options = options;
            self.n_jobs = n_jobs;
            
            if nargin < 7, sync_interval = 20; end
            self.sync_interval = sync_interval;
            
            % Gestione Automatica Parallel Pool
            % Se il pool non esiste o ha dimensione errata, lo riconfigura.
            pool = gcp('nocreate');
            if isempty(pool) || pool.NumWorkers ~= self.n_jobs
                if ~isempty(pool), delete(pool); end
                % Usa profilo 'Processes' per max performance su singola macchina
                parpool('Processes', self.n_jobs);
            end
        end

        function [best_cost, best_pos, history] = run(self, max_iters)
            % RUN - Esegue l'ottimizzazione
            
            % Parametri locali per evitare overhead di comunicazione
            % nel passaggio delle proprietà dell'oggetto ai worker
            loc_interval = self.sync_interval;
            
            spmd
                % 1. SETUP WORKER
                % Iniezione n_jobs fondamentale per dividere il carico
                local_opts = self.options;
                local_opts.n_jobs = numlabs; 
                
                % Diversificazione RNG (Seed univoco per worker)
                rng_state = rng;
                base_seed = 0;
                if isfield(local_opts, 'seed') && ~isempty(local_opts.seed)
                    base_seed = local_opts.seed;
                else
                    base_seed = rng_state.Seed;
                end
                local_opts.seed = base_seed + (labindex * 10000);

                % Istanziazione Solver Locale
                solver = CPSO(self.objective_fn, self.dim, self.lb, self.ub, local_opts);

                % Strutture dati per comunicazione efficiente
                my_data.cost = inf;
                my_data.rank = labindex;
                loc_history  = [];

                % 2. LOOP EVOLUTIVO
                for iter = 1:max_iters
                    
                    % A. Calcolo (Step Evolutivo)
                    solver.update(iter-1, max_iters);

                    % B. Sincronizzazione (Star Topology / Reduction)
                    if mod(iter, loc_interval) == 0
                        
                        % Identificazione Globale del Migliore (HPC Optimized)
                        my_data.cost = solver.global_best_cost;
                        my_data.rank = labindex;
                        
                        % gop() confronta tutti i worker e ritorna il vincitore {cost, rank}
                        winner = gop(@ParallelCPSO.reduce_min, my_data);
                        
                        % Broadcast Selettivo: Solo il vincitore invia i dati pesanti (Posizione)
                        if labindex == winner.rank
                            payload = solver.global_best_position;
                        else
                            payload = [];
                        end
                        
                        % Tutti ricevono la posizione del vincitore
                        best_global_pos = labBroadcast(winner.rank, payload);
                        
                        % Assimilazione: Se il globale è meglio del mio, aggiorno
                        if winner.cost < solver.global_best_cost
                            solver.global_best_cost = winner.cost;
                            solver.global_best_position = best_global_pos;
                            
                            % Strategia "Replace Worst": Sostituisce la particella peggiore locale
                            [~, worst_idx] = max(solver.costs);
                            solver.positions(worst_idx, :) = best_global_pos;
                            solver.costs(worst_idx) = winner.cost;
                            solver.velocities(worst_idx, :) = 0;
                        end
                        
                        % Logging (Solo Master)
                        if labindex == 1
                            loc_history(end+1) = winner.cost;
                        end
                    end
                end
                
                % Output SPMD
                res_cost = solver.global_best_cost;
                res_pos  = solver.global_best_position;
                res_hist = loc_history;
            end 

            % 3. AGGREGAZIONE RISULTATI (Master)
            try
                % Estrae i risultati dall'oggetto Composite
                all_costs = [res_cost{:}];
                [min_val, idx] = min(all_costs);
                
                best_cost = min_val;
                
                % Estrazione cell array per posizioni (gestisce dimensioni diverse)
                all_pos_cells = {res_pos{:}};
                best_pos = all_pos_cells{idx};
                
                % Storico dal worker 1
                if isa(res_hist, 'Composite')
                    history = res_hist{1};
                else
                    history = res_hist;
                end
            catch ME
                warning('ParallelCPSO:ResultExtraction', 'Errore estrazione risultati: %s', ME.message);
                best_cost = NaN; best_pos = []; history = [];
            end
        end
    end

    methods (Static)
        function res = reduce_min(a, b)
            % Funzione helper per gop(): ritorna la struct con costo minore
            if a.cost < b.cost
                res = a;
            else
                res = b;
            end
        end
    end
end