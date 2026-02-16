classdef ParallelCPSO < handle
    % PARALLELCPSO Framework HPC per Ottimizzazione a Sciame di Particelle
    %
    % Descrizione:
    %   Framework parallelo per l'esecuzione distribuita dell'algoritmo CPSO.
    %   Supporta topologie di comunicazione STAR (Global Best) e RING (Local Best).
    %   Utilizza il costrutto SPMD (Single Program Multiple Data) per massimizzare
    %   le performance su cluster multi-core.
    %
    % Caratteristiche Chiave:
    %   - Deadlock-Free: Scambio dati simultaneo su topologia Ring.
    %   - RNG Robusto: Generatore 'mrg32k3a' con substream per indipendenza statistica.
    %   - Memory Efficient: Logging completo solo sul Master Worker.
    %
    % Autore: [Tuo Nome/Organizzazione]
    % Versione: 2.1 (Monte Carlo Ready)
    
    properties (SetAccess = private)
        objective_fn;   % Handle della funzione obiettivo
        dim;            % Dimensione del problema
        lb;             % Lower bounds (vettore o scalare)
        ub;             % Upper bounds (vettore o scalare)
        options;        % Struct delle opzioni (parametri CPSO)
        n_jobs;         % Numero di worker paralleli
        sync_interval;  % Intervallo di sincronizzazione (epoche)
    end

    methods
        function self = ParallelCPSO(obj_fn, dim, lb, ub, options, n_jobs, sync_interval)
            % Costruttore della classe ParallelCPSO
            %
            % Args:
            %   obj_fn: function handle @(x) ...
            %   dim: intero, dimensione dello spazio di ricerca
            %   lb, ub: vettori dei limiti
            %   options: struct opzioni algoritmo
            %   n_jobs: numero di processi paralleli desiderati
            %   sync_interval: ogni quante iterazioni sincronizzare i worker
            
            self.objective_fn = obj_fn; 
            self.dim = dim;
            self.lb = lb; 
            self.ub = ub; 
            self.options = options;
            self.n_jobs = n_jobs;
            
            if nargin < 7, sync_interval = 20; end
            self.sync_interval = sync_interval;
            
            % --- Gestione Pool Parallelo ---
            % Verifica lo stato attuale del pool per evitare overhead di riavvio
            pool = gcp('nocreate');
            if isempty(pool)
                % Nessun pool: avviane uno nuovo
                parpool('Processes', self.n_jobs);
            elseif pool.NumWorkers ~= self.n_jobs
                % Pool esistente ma dimensione errata: riavvia
                warning('ParallelCPSO:PoolSize', ...
                    'Riavvio pool parallelo: richiesti %d worker, attuali %d.', ...
                    self.n_jobs, pool.NumWorkers);
                delete(pool); 
                parpool('Processes', self.n_jobs);
            else
                % Pool esistente e corretto: non fare nulla (risparmia tempo)
            end
        end

        function [best_cost, best_pos, history, diversity, time_stats] = run(self, max_iters, seed_override)
            % RUN Esegue l'ottimizzazione distribuita
            %
            % Args:
            %   max_iters: numero massimo di iterazioni per worker
            %   seed_override (opzionale): intero per riproducibilità deterministica.
            %                              Se omesso, genera un seed casuale (modalità Monte Carlo).
            
            loc_interval = self.sync_interval;
            
            % --- 1. Gestione del Master Seed ---
            % Fondamentale per le simulazioni Monte Carlo. 
            % Se seed_override è vuoto, generiamo un seed basato sull'orologio/stato interno
            % garantendo che due chiamate consecutive a run() siano diverse.
            if nargin < 3 || isempty(seed_override)
                rng('shuffle');             % Rimescola il generatore del client
                master_seed = randi(2^32-1);% Genera un seed master ad alta entropia
            else
                master_seed = seed_override;
            end
            
            % Lettura Opzioni
            topology_type = 'star';
            if isfield(self.options, 'topology'), topology_type = self.options.topology; end
            
            mem_opt = true;
            if isfield(self.options, 'memory_optimize'), mem_opt = self.options.memory_optimize; end
            
            sync_strat = 'fixed';
            if isfield(self.options, 'sync_strategy'), sync_strat = self.options.sync_strategy; end
            
            % -------------------------------------------------------------
            % REGIONE PARALLELA (SPMD)
            % -------------------------------------------------------------
            spmd
                % --- A. Inizializzazione RNG Robusta (MRG32k3a) ---
                % Configuriamo un generatore parallelo che supporta flussi indipendenti.
                % 1. Creiamo lo stream basato sul master_seed (uguale per tutti)
                myStream = RandStream('mrg32k3a', 'Seed', master_seed);
                % 2. Assegniamo un Substream unico basato sul rank del worker
                set(myStream, 'Substream', labindex);
                % 3. Impostiamo questo stream come default per rand/randn/randi locali
                RandStream.setGlobalStream(myStream);
                
                % --- B. Setup Locale ---
                local_opts = self.options;
                local_opts.n_jobs = numlabs; 
                
                % Istanziazione Solver Fisico (CPSO)
                % Nota: Il solver userà internamente il RandStream configurato sopra.
                solver = CPSO(self.objective_fn, self.dim, self.lb, self.ub, local_opts);
                
                % Allocazione Memoria (Condizionale per risparmio RAM)
                if ~mem_opt || labindex == 1
                    loc_history = zeros(1, max_iters);
                    loc_diversity = zeros(1, max_iters);
                else
                    loc_history = []; loc_diversity = [];
                end
                
                % Stato Locale
                my_data.cost = inf;
                my_data.rank = labindex;
                
                t_calc_acc = 0; 
                t_comm_acc = 0;
                last_sync_iter = 0;
                
                % Pre-calcolo vicini Topologia Ring (logica circolare)
                right_neighbor = mod(labindex, numlabs) + 1;
                left_neighbor  = mod(labindex - 2, numlabs) + 1;

                % ---------------------------------------------------------
                % C. Loop di Ottimizzazione
                % ---------------------------------------------------------
                for iter = 1:max_iters
                    
                    % 1. Fase di Calcolo (Aggiornamento Particelle)
                    tic_calc = tic;
                    solver.update(iter-1, max_iters);
                    
                    % Calcolo metriche (solo master o tutti se mem_opt=false)
                    if ~mem_opt || labindex == 1
                        current_div = mean(std(solver.positions));
                        loc_diversity(iter) = current_div;
                    end
                    t_calc_acc = t_calc_acc + toc(tic_calc);

                    % 2. Fase di Comunicazione (Sincronizzazione)
                    tic_comm = tic;
                    do_sync = false;
                    
                    % Logica Trigger Sincronizzazione
                    if strcmp(sync_strat, 'fixed')
                        if mod(iter, loc_interval) == 0, do_sync = true; end
                    elseif strcmp(sync_strat, 'adaptive')
                        if (iter - last_sync_iter > loc_interval*2) || ...
                           (solver.global_best_cost < my_data.cost)
                            want_sync = true;
                        end
                    end

                    current_best_log = solver.global_best_cost; % Default log value

                    if do_sync
                        last_sync_iter = iter;
                        
                        % Snapshot dello stato corrente
                        current_best_cost = solver.global_best_cost;
                        current_best_pos  = solver.global_best_position;
                        
                        switch lower(topology_type)
                            case 'star'
                                % --- TOPOLOGIA STAR (All-to-One-to-All) ---
                                % Efficienza: O(log N) per la riduzione
                                
                                % 1. Elezione del Leader (solo metadati)
                                my_data.cost = current_best_cost;
                                my_data.rank = labindex;
                                winner = gop(@ParallelCPSO.reduce_min, my_data);
                                
                                % 2. Diffusione del Payload (solo dal vincitore)
                                payload = [];
                                if labindex == winner.rank
                                    payload = current_best_pos;
                                end
                                best_global_pos = labBroadcast(winner.rank, payload);
                                
                                % 3. Assimilazione
                                if winner.cost < current_best_cost
                                    ParallelCPSO.assimilate_best(solver, best_global_pos, winner.cost);
                                end
                                current_best_log = min(current_best_cost, winner.cost);

                            case 'ring'
                                % --- TOPOLOGIA RING (Neighbor Exchange) ---
                                % Efficienza: Scalabilità lineare, no colli di bottiglia sul master.
                                
                                packet_out.pos = current_best_pos;
                                packet_out.cost = current_best_cost;
                                
                                % Scambio simultaneo Send/Receive (Previene Deadlock)
                                packet_in = labSendReceive(right_neighbor, left_neighbor, packet_out);
                                
                                if packet_in.cost < current_best_cost
                                    ParallelCPSO.assimilate_best(solver, packet_in.pos, packet_in.cost);
                                    current_best_log = packet_in.cost;
                                end
                        end
                    end
                    
                    % Logging
                    if ~mem_opt || labindex == 1
                        loc_history(iter) = current_best_log;
                    end
                    
                    t_comm_acc = t_comm_acc + toc(tic_comm);
                end
                
                % --- D. Preparazione Output (Composite Objects) ---
                res_cost = solver.global_best_cost;
                res_pos  = solver.global_best_position;
                res_time = [t_calc_acc, t_comm_acc];
            end 

            % -------------------------------------------------------------
            % 3. AGGREGAZIONE DATI (Master Client)
            % -------------------------------------------------------------
            try
                % A. Trova il miglior costo assoluto tra tutti i worker
                % res_cost è un oggetto Composite {1, n_jobs}
                all_costs = [res_cost{:}];
                [min_val, idx] = min(all_costs);
                best_cost = min_val;
                
                % B. Recupera la posizione associata al miglior costo
                best_pos = res_pos{idx}; 
                
                % C. Estrazione History (solo dal worker 1 se ottimizzato)
                if isa(loc_history, 'Composite')
                    history = loc_history{1};
                else
                    history = loc_history;
                end
                
                % D. Estrazione Diversity
                if isa(loc_diversity, 'Composite')
                    diversity = loc_diversity{1};
                else
                    diversity = loc_diversity;
                end
                
                % E. Statistiche Tempi (Media su tutti i worker)
                if isa(res_time, 'Composite')
                    mat_time = vertcat(res_time{:}); % Matrice [n_jobs x 2]
                    time_stats = mean(mat_time, 1);  % Media colonne
                else
                    time_stats = res_time;
                end
                
            catch ME
                warning('ParallelCPSO:DataGathering', 'Errore durante l''aggregazione dati: %s', ME.message);
                best_cost = NaN; best_pos = []; history = []; diversity = []; time_stats = [];
            end
        end
    end

    methods (Static)
        function res = reduce_min(a, b)
            % REDUCE_MIN Funzione di riduzione per operazioni GOP (Global Operation)
            % Confronta due struct {cost, rank} e ritorna quella col costo minore.
            if a.cost < b.cost, res = a; else, res = b; end
        end

        function assimilate_best(solver, new_global_pos, new_global_cost)            
            % ASSIMILATE_BEST Strategia di aggiornamento
            %
            % Logica: "Non-Invasive Assimilation"
            % Aggiorniamo solo la memoria storica globale (Global Best).
            % NON modifichiamo le posizioni attuali delle particelle (teletrasporto),
            % preservando l'inerzia e la traiettoria fisica corrente.
            % Le particelle vireranno verso il nuovo ottimo "naturalmente"
            % tramite la componente sociale dell'equazione di moto.
            
            solver.global_best_cost = new_global_cost;
            solver.global_best_position = new_global_pos;
        end
    end
end