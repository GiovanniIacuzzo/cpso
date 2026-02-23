classdef CoCParallelCPSO < handle
    % CoCParallelCPSO Framework Parallelo SOTA per Ottimizzazione Globale su Larga Scala (LSGO)
    %
    % DESCRIZIONE:
    % Questo framework implementa un approccio ibrido all'avanguardia per
    % risolvere problemi di ottimizzazione non convessa ad alta dimensionalità.
    % Combina tre paradigmi principali:
    % 1. Cooperative Co-Evolution (CC): Decomposizione del problema originale in sottoproblemi.
    % 2. Differential Grouping (DG): Identificazione matematica delle interazioni tra variabili.
    % 3. Dynamic Population: Decadimento lineare dello sciame per accelerare la convergenza.
    %
    % DIPENDENZE:
    % - Parallel Computing Toolbox (per l'utilizzo di parpool e parfor)
    % - Classe CPSO (Continuous Particle Swarm Optimization) locale
    
    properties (SetAccess = private)
        % Core 
        objective_fn;       % Function handle della funzione di costo globale (Black-Box)
        dim;                % Dimensionalità totale del problema (D)
        lb;                 % Lower bounds (vettore [1 x D])
        ub;                 % Upper bounds (vettore [1 x D])
        options;            % Struct contenente i parametri base del solver locale
        
        % Parallelismo
        n_jobs;             % Numero massimo di worker attivi nel pool parallelo
        
        % Stato Algoritmico Globale
        context_vector;     % Vettore globale corrente (Context Vector)
        global_best_cost;   % Miglior fitness globale trovata finora
        history;            % Tracciamento della fitness per ogni epoca
        groups;             % Struttura a celle contenente i sottogruppi di variabili indipendenti
    end

    methods
        function self = CoCParallelCPSO(obj_fn, dim, lb, ub, options, n_jobs)
            % COSTRUTTORE della classe CoCParallelCPSO
            
            self.objective_fn = obj_fn; 
            self.dim = dim;
            
            % --- 1. Gestione dei Limiti di Ricerca ---
            if isscalar(lb), self.lb = lb * ones(1, dim); else, self.lb = lb(:)'; end
            if isscalar(ub), self.ub = ub * ones(1, dim); else, self.ub = ub(:)'; end
            
            self.options = options;
            self.n_jobs = n_jobs; 
            
            % --- 2. Setup dell'Infrastruttura Parallela ---
            pool = gcp('nocreate');
            if isempty(pool) || pool.NumWorkers ~= self.n_jobs
                delete(gcp('nocreate'));
                parpool('Processes', self.n_jobs);
            end
            
            % --- 3. Inizializzazione dello Stato Condiviso ---
            self.context_vector = self.lb + rand(1, self.dim) .* (self.ub - self.lb);
            self.global_best_cost = self.objective_fn(self.context_vector);
            self.history = [];
            
            % --- 4. Analisi Spaziale (Differential Grouping) ---
            self.groups = differential_grouping(self.objective_fn, self.dim, self.lb, self.ub);
        end

        function [best_cost, best_pos, history] = run(self, max_epochs, iters_per_epoch)
            % RUN Esegue il ciclo di co-evoluzione per l'ottimizzazione del dominio
            
            % Parametri per l'adattamento dinamico dello sciame
            N_max = self.options.particles;
            if isfield(self.options, 'min_particles')
                N_min = self.options.min_particles; 
            else
                N_min = max(4, floor(N_max * 0.2)); 
            end
            
            % --- Parametri Early Stopping ---
            if isfield(self.options, 'patience')
                patience = self.options.patience;
            else
                patience = Inf; % Disattivato se non specificato
            end
            stall_counter = 0;
            last_epoch_cost = self.global_best_cost;
            tol = 1e-12; % Tolleranza numerica per considerare valido un miglioramento
            
            K = length(self.groups); 
            
            for epoch = 1:max_epochs
                
                % --- A. Regolazione Fase Esplorativa/Sfruttamento ---
                current_particles = round(N_max - (N_max - N_min) * (epoch / max_epochs));
                
                % --- B. Setup Variabili Locali per Trasparenza Parallela ---
                ctx_vec = self.context_vector;
                obj_func = self.objective_fn;
                LBounds = self.lb;
                UBounds = self.ub;
                loc_opts = self.options;
                loc_opts.particles = current_particles; 
                group_indices_bcast = self.groups; 
                
                best_sub_costs = inf(1, K);
                best_sub_positions = cell(1, K);
                
                % --- C. Co-Evoluzione Distribuita ---
                parfor i = 1:K
                    my_dims = group_indices_bcast{i};
                    my_dim_size = length(my_dims);
                    
                    sub_obj_fn = @(x_sub) eval_sub_component(obj_func, ctx_vec, my_dims, x_sub);
                    
                    solver = CPSO(sub_obj_fn, my_dim_size, LBounds(my_dims), UBounds(my_dims), loc_opts);
                    
                    solver.positions(1, :) = ctx_vec(my_dims);
                    solver.costs(1) = solver.evaluate_population(solver.positions(1, :));
                    
                    [best_sub_costs(i), best_sub_positions{i}] = solver.run_local(iters_per_epoch);
                end
                
                % --- D. Assimilazione e Aggiornamento (Greedy Strategy) ---
                for i = 1:K
                    temp_ctx = self.context_vector;
                    temp_ctx(self.groups{i}) = best_sub_positions{i};
                    temp_cost = self.objective_fn(temp_ctx);
                    
                    if temp_cost < self.global_best_cost
                        self.global_best_cost = temp_cost;
                        self.context_vector = temp_ctx;
                    end
                end
                
                % --- E. Logging ---
                self.history(end+1) = self.global_best_cost;
                fprintf('Epoch %03d/%03d | Best Cost: %1.6e | Particles: %03d | Active Groups: %d\n', ...
                    epoch, max_epochs, self.global_best_cost, current_particles, K);
                    
                % --- F. Controllo Early Stopping ---
                improvement = last_epoch_cost - self.global_best_cost;
                
                if improvement > tol
                    % Se siamo migliorati, azzeriamo il contatore e salviamo il nuovo costo
                    stall_counter = 0;
                    last_epoch_cost = self.global_best_cost;
                else
                    % Altrimenti incrementiamo il contatore di stallo
                    stall_counter = stall_counter + 1;
                end
                
                % Se lo stallo supera la tolleranza (Patience), interrompiamo
                if stall_counter >= patience
                    fprintf('>>> Early Stopping Innescato: Nessun miglioramento rilevante per %d epoche consecutive.\n', patience);
                    break;
                end
            end
            
            % Costruzione output finali
            best_cost = self.global_best_cost;
            best_pos = self.context_vector;
            history = self.history;
        end
    end
end

% =========================================================================
%                        ROUTINE DI SUPPORTO ESTERNE                       
% =========================================================================

function cost = eval_sub_component(full_obj_fn, context_vector, active_dims, x_sub)
    % EVAL_SUB_COMPONENT
    % Valuta l'impatto di una modifica locale sul problema globale.
    
    n_particles = size(x_sub, 1);
    temp_vec = repmat(context_vector, n_particles, 1);
    temp_vec(:, active_dims) = x_sub;
    
    % --- Vettorizzazione: Chiamata unica alla funzione obiettivo ---
    try
        cost = full_obj_fn(temp_vec);
        % Se la funzione restituisce una matrice riga, la forziamo a colonna
        if size(cost, 1) == 1 && size(cost, 2) > 1
            cost = cost';
        end
    catch
        % Fallback di sicurezza se la funzione non supporta input matriciali
        cost = zeros(n_particles, 1);
        for i = 1:n_particles
            cost(i) = full_obj_fn(temp_vec(i, :));
        end
    end
end

function final_groups = differential_grouping(obj_fn, dim, lb, ub)
    fprintf('Avvio Analisi Topologica Spaziale (Differential Grouping). Attendere...\n');
    
    epsilon = 1e-4;              
    delta = (ub - lb) * 0.1;     
    
    base_vec = lb;               
    f_base = obj_fn(base_vec);
    
    % --- Fase 1 & 2: Mappatura Sensibilità ---
    f_delta_single = zeros(1, dim);
    for i = 1:dim
        vec_temp = base_vec;
        vec_temp(i) = vec_temp(i) + delta(i);
        f_delta_single(i) = obj_fn(vec_temp);
    end
    
    interaction_matrix = false(dim, dim);
    for i = 1:dim-1
        for j = i+1:dim
            vec_ij = base_vec;
            vec_ij(i) = vec_ij(i) + delta(i);
            vec_ij(j) = vec_ij(j) + delta(j);
            
            f_ij = obj_fn(vec_ij);
            D1 = f_delta_single(i) - f_base;
            D2 = f_ij - f_delta_single(j);
            
            if abs(D1 - D2) > epsilon
                interaction_matrix(i, j) = true;
                interaction_matrix(j, i) = true; 
            end
        end
    end
    
    % --- Fase 3: Teoria dei Grafi ---
    G = graph(interaction_matrix);
    bins = conncomp(G); 
    
    interacting_groups = {};
    separable_vars = [];
    
    num_components = max(bins);
    for c = 1:num_components
        vars_in_group = find(bins == c);
        if length(vars_in_group) > 1
            interacting_groups{end+1} = vars_in_group;
        else
            separable_vars(end+1) = vars_in_group;
        end
    end
    
    % --- Fase 4: Fallback ad Overlapping per Problemi Monolitici ---
    max_group_size = 10; % Oltre questa soglia, il PSO locale fatica troppo
    window_size = 5;     % Il PSO locale si muoverà agilmente su 5 dimensioni
    overlap_size = 2;    % Doppia cerniera per propagare le pendenze forti (es. Rosenbrock)
    
    refined_groups = {};
    for g = 1:length(interacting_groups)
        curr_group = interacting_groups{g};
        
        if length(curr_group) > max_group_size
            fprintf('  -> [WARNING] Rilevato macro-gruppo di %d variabili.\n', length(curr_group));
            fprintf('     Attivazione Fallback: Finestre Sovrapposte (Window: %d, Overlap: %d)...\n', window_size, overlap_size);
            
            step_size = window_size - overlap_size;
            start_idx = 1;
            
            while start_idx <= length(curr_group)
                % Taglia la porzione corretta degli indici originali
                end_idx = min(start_idx + window_size - 1, length(curr_group));
                refined_groups{end+1} = curr_group(start_idx:end_idx);
                
                if end_idx == length(curr_group)
                    break;
                end
                start_idx = start_idx + step_size;
            end
        else
            refined_groups{end+1} = curr_group;
        end
    end
    interacting_groups = refined_groups;
    
    final_groups = interacting_groups;

    % --- Fase 5: Bilanciamento Variabili Separabili ---
    if ~isempty(separable_vars)
        chunk_size = 5; 
        for i = 1:chunk_size:length(separable_vars)
            end_idx = min(i + chunk_size - 1, length(separable_vars));
            final_groups{end+1} = separable_vars(i:end_idx);
        end
    end
    
    fprintf('Analisi conclusa. Trovati %d gruppi attivi per la Co-Evoluzione.\n', length(final_groups));
end