classdef CoCParallelCPSO < handle
    % CoCParallelCPSO: Framework Parallelo per Cooperative Co-evolutionary PSO
    % Questo framework scompone un problema di ottimizzazione ad alta dimensionalità
    % in sotto-problemi più piccoli (gruppi di variabili) sfruttando il Differential Grouping.
    % Ogni sotto-problema viene ottimizzato in parallelo usando uno sciame (CPSO) locale.
    
    properties (SetAccess = private)
        % --- Core del Problema ---
        objective_fn;       % Funzione obiettivo globale da minimizzare
        dim;                % Dimensionalità totale del problema
        lb;                 % Limite inferiore dello spazio di ricerca (Lower Bound)
        ub;                 % Limite superiore dello spazio di ricerca (Upper Bound)
        options;            % Struttura contenente i parametri dell'algoritmo (es. particelle)
        
        % --- Infrastruttura Parallela ---
        n_jobs;             % Numero di worker/processi paralleli da utilizzare
        
        % --- Stato Algoritmico Globale ---
        context_vector;     % Vettore di contesto: la migliore soluzione globale trovata finora
        global_best_cost;   % Valore di fitness associato al context_vector
        history;            % Storico del miglior costo per ogni epoca
        groups;             % Cella contenente gli indici delle variabili raggruppati per interazione
    end

    methods
        function self = CoCParallelCPSO(obj_fn, dim, lb, ub, options, n_jobs)
            % Costruttore: Inizializza l'ambiente, il pool parallelo e calcola i gruppi.
            
            self.objective_fn = obj_fn; 
            self.dim = dim;
            
            % --- 1. Gestione e Normalizzazione dei Limiti di Ricerca ---
            % Se l'utente passa uno scalare, lo espande a un vettore di dimensione 'dim'
            if isscalar(lb), self.lb = lb * ones(1, dim); else, self.lb = lb(:)'; end
            if isscalar(ub), self.ub = ub * ones(1, dim); else, self.ub = ub(:)'; end
            
            self.options = options;
            self.n_jobs = n_jobs; 
            
            % --- 2. Setup dell'Infrastruttura Parallela ---
            % Controlla se esiste già un pool parallelo con il numero di worker richiesto,
            % altrimenti lo crea. Questo evita overhead inutili se il pool è già pronto.
            pool = gcp('nocreate');
            if isempty(pool) || pool.NumWorkers ~= self.n_jobs
                delete(gcp('nocreate'));
                parpool('Processes', self.n_jobs);
            end
            
            % --- 3. Inizializzazione dello Stato Condiviso ---
            % Crea una soluzione iniziale casuale (uniformemente distribuita) entro i limiti
            self.context_vector = self.lb + rand(1, self.dim) .* (self.ub - self.lb);
            self.global_best_cost = self.objective_fn(self.context_vector);
            self.history = [];
            
            % --- 4. Analisi Spaziale (Differential Grouping) ---
            % Analizza la funzione obiettivo per scoprire quali variabili interagiscono tra loro.
            % Questo permette di raggruppare le variabili dipendenti e separare quelle indipendenti.
            self.groups = differential_grouping(self.objective_fn, self.dim, self.lb, self.ub, self.options);
        end

        function [best_cost, best_pos, history] = run(self, max_epochs, iters_per_epoch)
            % Esegue il ciclo principale di ottimizzazione (Epoche).
            % Un'epoca consiste nell'ottimizzazione parallela di tutti i sotto-gruppi e
            % nella successiva assimilazione dei risultati nel vettore di contesto globale.
            
            % --- Setup Parametri Dinamici ed Early Stopping ---
            N_max = self.options.particles;
            if isfield(self.options, 'min_particles')
                N_min = self.options.min_particles; 
            else
                N_min = max(4, floor(N_max * 0.2)); % Default: N_min è il 20% di N_max o almeno 4
            end
            
            patience = Inf;
            if isfield(self.options, 'patience')
                patience = self.options.patience;
            end
            
            stall_counter = 0;
            last_epoch_cost = self.global_best_cost;
            tol = 1e-12; % Tolleranza minima per considerare valido un miglioramento
            
            K = length(self.groups); % Numero totale di sotto-problemi
            
            % Strutture per salvare lo stato degli sciami locali tra un'epoca e l'altra.
            % Necessario perché i worker del 'parfor' perdono lo stato a fine ciclo.
            saved_pos = cell(1, K);
            saved_vel = cell(1, K);
            saved_pbest_pos = cell(1, K);
            saved_pbest_costs = cell(1, K);
            
            for epoch = 1:max_epochs
                
                % --- A. Regolazione Fase Esplorativa/Sfruttamento ---
                % Riduzione lineare del numero di particelle. Esplorazione massiccia 
                % all'inizio, focalizzazione (sfruttamento) verso la fine.
                current_particles = round(N_max - (N_max - N_min) * (epoch / max_epochs));
                
                % --- B. Setup Variabili Locali per Trasparenza Parallela ---
                % Estrarre le variabili dalla classe (`self`) a variabili locali è obbligatorio 
                % per permettere a MATLAB di inviarle correttamente ai worker del `parfor` (Broadcast).
                ctx_vec = self.context_vector;
                obj_func = self.objective_fn;
                LBounds = self.lb;
                UBounds = self.ub;
                loc_opts = self.options;
                loc_opts.particles = current_particles; 
                group_indices_bcast = self.groups; 
                
                pos_bcast = saved_pos;
                vel_bcast = saved_vel;
                pbest_pos_bcast = saved_pbest_pos;
                pbest_costs_bcast = saved_pbest_costs;
                
                % Buffer di output per raccogliere i risultati dai worker
                out_pos = cell(1, K);
                out_vel = cell(1, K);
                out_pbest_pos = cell(1, K);
                out_pbest_costs = cell(1, K);
                
                best_sub_costs = inf(1, K);
                best_sub_positions = cell(1, K);
                
                % --- C. Co-Evoluzione Distribuita (PARFOR) ---
                parfor i = 1:K
                    my_dims = group_indices_bcast{i};
                    my_dim_size = length(my_dims);
                    
                    % Creazione di una funzione obiettivo locale (sub_obj_fn).
                    % Mantiene costanti le dimensioni non appartenenti al gruppo usando ctx_vec.
                    sub_obj_fn = @(x_sub) eval_sub_component(obj_func, ctx_vec, my_dims, x_sub);
                    
                    % 1. Istanziazione del solver locale (Lo Sciame per questo specifico gruppo)
                    solver = CPSO(sub_obj_fn, my_dim_size, LBounds(my_dims), UBounds(my_dims), loc_opts);
                    
                    % 2. INIEZIONE DELLO STATO (Memoria Storica)
                    % Ripristina le posizioni e velocità del gruppo dall'epoca precedente.
                    % Taglia le particelle in eccesso se 'current_particles' è diminuito.
                    if epoch > 1
                        old_pos = pos_bcast{i};
                        old_vel = vel_bcast{i};
                        old_pbest_pos = pbest_pos_bcast{i};
                        old_pbest_costs = pbest_costs_bcast{i};
                        
                        solver.positions = old_pos(1:current_particles, :);
                        solver.velocities = old_vel(1:current_particles, :);
                        solver.best_positions = old_pbest_pos(1:current_particles, :);
                        solver.best_costs = old_pbest_costs(1:current_particles);
                    end
                    
                    % 3. Ancoraggio della Particella Guida
                    % Inserisce forzatamente il vettore di contesto attuale come prima particella.
                    % Questo garantisce che lo sciame locale comunichi con le scoperte degli altri sciami.
                    solver.positions(1, :) = ctx_vec(my_dims);
                    
                    % 4. Ricalcolo obbligatorio dei costi correnti
                    % Poiché il context_vector è cambiato, il fitness delle posizioni attuali è diverso.
                    solver.costs = solver.evaluate_population(solver.positions);
                    
                    % Aggiorna il Personal Best della particella guida se il nuovo contesto è migliore
                    if solver.costs(1) < solver.best_costs(1) || epoch == 1
                        solver.best_positions(1, :) = solver.positions(1, :);
                        solver.best_costs(1) = solver.costs(1);
                    end
                    
                    % 5. Esecuzione Ottimizzazione Locale
                    % Fa avanzare lo sciame locale per un numero limitato di iterazioni
                    [best_sub_costs(i), best_sub_positions{i}] = solver.run_local(iters_per_epoch);
                    
                    % 6. Salvataggio stato finale per ricaricarlo nell'epoca successiva
                    out_pos{i} = solver.positions;
                    out_vel{i} = solver.velocities;
                    out_pbest_pos{i} = solver.best_positions;
                    out_pbest_costs{i} = solver.best_costs;
                end
                
                % Aggiornamento delle variabili di stato globali con gli output del parfor
                saved_pos = out_pos;
                saved_vel = out_vel;
                saved_pbest_pos = out_pbest_pos;
                saved_pbest_costs = out_pbest_costs;
                
                % --- D. Assimilazione e Aggiornamento del Contesto Globale ---
                
                % 1. Costruiamo il Vettore Unificato (Proposed Context)
                % Assembliamo i risultati di tutti i sotto-gruppi. Se dei gruppi si sovrappongono
                % (Overlapping in Fase 4), facciamo la media dei loro contributi.
                proposed_ctx = zeros(1, self.dim);
                contribution_count = zeros(1, self.dim);
                
                for i = 1:K
                    proposed_ctx(self.groups{i}) = proposed_ctx(self.groups{i}) + best_sub_positions{i};
                    contribution_count(self.groups{i}) = contribution_count(self.groups{i}) + 1;
                end
                
                for d = 1:self.dim
                    if contribution_count(d) > 0
                        proposed_ctx(d) = proposed_ctx(d) / contribution_count(d);
                    else
                        proposed_ctx(d) = self.context_vector(d); % Nessuna modifica a questa dimensione
                    end
                end
                
                % 2. Valutazione Globale Simulata (Salto Diagonale)
                % Valuta se l'unione simultanea di tutti i miglioramenti produce un miglioramento globale
                unified_cost = self.objective_fn(proposed_ctx);
                
                if unified_cost < self.global_best_cost
                    self.global_best_cost = unified_cost;
                    self.context_vector = proposed_ctx;
                else
                    % 3. Fallback Greedy (Round-Robin Aggiornamento)
                    % Se l'unione fallisce (es. per forti interazioni non lineari non catturate),
                    % applichiamo le soluzioni una per volta, tenendo solo quelle che migliorano il globale.
                    for i = 1:K
                        temp_ctx = self.context_vector;
                        temp_ctx(self.groups{i}) = best_sub_positions{i};
                        temp_cost = self.objective_fn(temp_ctx);
                        
                        if temp_cost < self.global_best_cost
                            self.global_best_cost = temp_cost;
                            self.context_vector = temp_ctx;
                        end
                    end
                end
                
                % --- E. Logging ---
                self.history(end+1) = self.global_best_cost;
                fprintf('Epoch %03d/%03d | Best Cost: %1.6e | Particles: %03d | Active Groups: %d\n', ...
                    epoch, max_epochs, self.global_best_cost, current_particles, K);
                    
                % --- F. Controllo Early Stopping ---
                improvement = last_epoch_cost - self.global_best_cost;
                
                if improvement > tol
                    stall_counter = 0; % Resetta il contatore se c'è stato un miglioramento
                    last_epoch_cost = self.global_best_cost;
                else
                    stall_counter = stall_counter + 1; % Incrementa se in stallo
                end
                
                if stall_counter >= patience
                    fprintf('>>> Early Stopping Innescato: Nessun miglioramento rilevante per %d epoche consecutive.\n', patience);
                    break;
                end
            end
            
            % Restituzione dei risultati finali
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
    % Valuta un sotto-insieme di variabili mantenendo le altre costanti (ancorate al context_vector).
    
    n_particles = size(x_sub, 1);
    
    % Crea una matrice dove ogni riga è una copia del context_vector
    temp_vec = repmat(context_vector, n_particles, 1);
    
    % Sostituisce solo le colonne (dimensioni) attive con le posizioni dello sciame locale
    temp_vec(:, active_dims) = x_sub;
    
    try
        % Prova a valutare l'intera popolazione vettorialmente (molto più veloce)
        cost = full_obj_fn(temp_vec);
        % Assicura che il risultato sia un vettore colonna
        if size(cost, 1) == 1 && size(cost, 2) > 1
            cost = cost';
        end
    catch
        % Fallback di sicurezza: se la funzione obiettivo non supporta l'esecuzione 
        % vettoriale, valuta una particella alla volta.
        cost = zeros(n_particles, 1);
        for i = 1:n_particles
            cost(i) = full_obj_fn(temp_vec(i, :));
        end
    end
end

function final_groups = differential_grouping(obj_fn, dim, lb, ub, options)
    % Implementa il Differential Grouping (DG) per scoprire le interazioni tra variabili.
    % Si basa sulla derivata discreta mista: se perturbando x_i, la sensibilità rispetto 
    % a x_j cambia, allora x_i e x_j interagiscono e devono stare nello stesso gruppo.
    
    fprintf('Avvio Analisi Topologica Spaziale (Differential Grouping). Attendere...\n');
    
    epsilon = 1e-8;              % Soglia di tolleranza per gli errori di arrotondamento float
    delta = (ub - lb) * 1e-4;    % Magnitudo della perturbazione (0.01% del range)
    
    base_vec = lb;               % Punto base di valutazione (tipicamente il lower bound)
    f_base = obj_fn(base_vec);
    
    % --- Fase 1 & 2: Mappatura Sensibilità (Calcolo derivate parziali singole) ---
    f_delta_single = zeros(1, dim);
    for i = 1:dim
        vec_temp = base_vec;
        vec_temp(i) = vec_temp(i) + delta(i);
        f_delta_single(i) = obj_fn(vec_temp);
    end
    
    % Calcolo derivate miste per costruire la matrice di interazione (Booleana)
    interaction_matrix = false(dim, dim);
    for i = 1:dim-1
        for j = i+1:dim
            vec_ij = base_vec;
            vec_ij(i) = vec_ij(i) + delta(i);
            vec_ij(j) = vec_ij(j) + delta(j);
            
            f_ij = obj_fn(vec_ij);
            
            % Differenza prima rispetto ad i
            D1 = f_delta_single(i) - f_base;
            % Differenza prima rispetto ad i, valutata dopo aver perturbato j
            D2 = f_ij - f_delta_single(j);
            
            % Se D1 e D2 differiscono significativamente, c'è interazione
            if abs(D1 - D2) > epsilon
                interaction_matrix(i, j) = true;
                interaction_matrix(j, i) = true; % Grafo non orientato
            end
        end
    end
    
    % --- Fase 3: Teoria dei Grafi (Componenti Connesse) ---
    % Trova i "cluster" di variabili interconnesse analizzando la matrice come un grafo
    G = graph(interaction_matrix);
    bins = conncomp(G); % Assegna a ogni variabile l'ID del suo gruppo
    
    interacting_groups = {};
    separable_vars = [];
    
    num_components = max(bins);
    for c = 1:num_components
        vars_in_group = find(bins == c);
        if length(vars_in_group) > 1
            interacting_groups{end+1} = vars_in_group;
        else
            % Variabili che non interagiscono con nessun'altra
            separable_vars(end+1) = vars_in_group;
        end
    end
    
    % --- Fase 4: Fallback ad Overlapping per Problemi Monolitici ---
    % Se un gruppo è troppo grande (mancata scomponibilità), verrebbe persa l'efficienza.
    % Lo dividiamo in sotto-gruppi più piccoli sovrapposti ("sliding window").
    if isfield(options, 'max_group_size'), max_group_size = options.max_group_size; else, max_group_size = 25; end
    if isfield(options, 'window_size'), window_size = options.window_size; else, window_size = 15; end
    if isfield(options, 'overlap_size'), overlap_size = options.overlap_size; else, overlap_size = 5; end
    
    refined_groups = {};
    for g = 1:length(interacting_groups)
        curr_group = interacting_groups{g};
        
        if length(curr_group) > max_group_size
            fprintf('  -> [WARNING] Rilevato macro-gruppo di %d variabili.\n', length(curr_group));
            fprintf('     Attivazione Fallback: Finestre Sovrapposte (Window: %d, Overlap: %d)...\n', window_size, overlap_size);
            
            step_size = window_size - overlap_size;
            start_idx = 1;
            
            while start_idx <= length(curr_group)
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
    % Le variabili totalmente indipendenti vengono impacchettate in gruppi artificiali
    % (chunk) per non sprecare risorse su un worker per una singola variabile.
    if ~isempty(separable_vars)
        chunk_size = 10; 
        for i = 1:chunk_size:length(separable_vars)
            end_idx = min(i + chunk_size - 1, length(separable_vars));
            final_groups{end+1} = separable_vars(i:end_idx);
        end
    end
    
    fprintf('Analisi conclusa. Trovati %d gruppi attivi per la Co-Evoluzione.\n', length(final_groups));
end