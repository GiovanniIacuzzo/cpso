classdef CPSO < handle
    % CPSO - Continuous Particle Swarm Optimization (Second Order)
    %
    % Implementazione professionale basata su equazioni differenziali stocastiche.
    % Le particelle si comportano come oscillatori armonici smorzati.
    %
    % FIX APPLICATI:
    % 1. Proprietà di stato (positions, etc.) ora PUBBLICHE per permettere
    %    la migrazione dal framework parallelo.
    % 2. Matematica completamente vettorizzata (NxD) per stabilità numerica.
    
    properties (SetAccess = private)
        % --- CONFIGURAZIONE (Immutabile durante il run) ---
        objective_fn    % Handle alla funzione costo
        dim             % Dimensionalità del problema
        VarMin, VarMax  % Limiti dello spazio di ricerca
        
        % --- Iperparametri Fisici ---
        mu_max, mu_min  % Coefficienti di inerzia (smorzamento)
        dt              % Passo temporale
        Cc, Sc          % Costanti Cognitiva e Sociale
        epsilon         % Rumore stocastico (diversità)
        max_velocity    % Limite velocità
        
        % --- Setup ---
        total_particles % Numero totale particelle richieste
        particles       % Numero particelle in questa istanza (locale)
        verbose         % Livello di log
        seed            % Seme random
        
        % --- Early Stopping ---
        early_delta
        early_patience
    end
    
    properties (Access = public)
        % --- STATO DELLO SCIAME (Mutabile dall'esterno) ---
        % Devono essere pubblici per permettere a ParallelCPSO di
        % sovrascrivere le particelle peggiori con i migranti migliori.
        
        positions       % Matrice Posizioni (NxD)
        velocities      % Matrice Velocità (NxD)
        costs           % Vettore Costi (Nx1)
        
        best_positions  % Personal Best Positions (NxD)
        best_costs      % Personal Best Costs (Nx1)
        
        global_best_position % Global Best (1xD)
        global_best_cost     % Global Best Cost (scalare)
        history              % Storico convergenza
    end
    
    methods
        function self = CPSO(objective_fn, dim, lb, ub, options)
            % COSTRUTTORE: Inizializza l'ambiente e lo sciame.
            
            self.objective_fn = objective_fn;
            self.dim = dim;
            
            % --- Parsing Parametri ---
            self.total_particles = self.getOption(options, 'particles', 30);
            num_islands          = self.getOption(options, 'n_jobs', 1);
            self.particles       = max(1, floor(self.total_particles / num_islands));
            
            self.mu_max     = self.getOption(options, 'mu_max', 0.9);
            self.mu_min     = self.getOption(options, 'mu_min', 0.4);
            self.dt         = self.getOption(options, 'dt', 1.0);
            self.Cc         = self.getOption(options, 'Cognitive_constant', 2.05);
            self.Sc         = self.getOption(options, 'Social_constant', 2.05);
            self.epsilon    = self.getOption(options, 'epsilon', 1e-2);
            self.max_velocity = self.getOption(options, 'max_velocity', []);
            self.verbose    = self.getOption(options, 'verbose', 1);
            self.seed       = self.getOption(options, 'seed', []);
            self.early_delta = self.getOption(options, 'early_stopping_delta', 1e-6);
            self.early_patience = self.getOption(options, 'early_stopping_patience', 10);
            
            % --- Gestione Bounds ---
            if isscalar(lb), self.VarMin = lb * ones(1, dim); else, self.VarMin = lb(:)'; end
            if isscalar(ub), self.VarMax = ub * ones(1, dim); else, self.VarMax = ub(:)'; end
            
            % --- Inizializzazione RNG ---
            if ~isempty(self.seed)
                rng(self.seed);
            end
            
            % --- Inizializzazione Sciame ---
            % x = lb + rand * (ub - lb)
            range_mat = repmat(self.VarMax - self.VarMin, self.particles, 1);
            min_mat   = repmat(self.VarMin, self.particles, 1);
            
            self.positions = min_mat + rand(self.particles, dim) .* range_mat;
            self.velocities = 0.1 * (2 * rand(self.particles, dim) - 1);
            
            % Clamping Iniziale
            if ~isempty(self.max_velocity)
                mv = self.max_velocity;
                self.velocities = max(min(self.velocities, mv), -mv);
            end
            
            % Valutazione Iniziale
            self.costs = self.evaluate_population(self.positions);
            
            % Inizializzazione Memorie
            self.best_positions = self.positions;
            self.best_costs = self.costs;
            
            [min_c, idx] = min(self.costs);
            self.global_best_cost = min_c;
            self.global_best_position = self.positions(idx, :);
            self.history = [self.global_best_cost];
            
            self.log(1, sprintf('[CPSO Init] Particles: %d | Initial Best: %.6e', self.particles, self.global_best_cost));
        end
        
        function update(self, iter_idx, max_iters)
            % UPDATE: Core matematico dell'algoritmo.
            % Utilizza matrici complete (NxD) per gestire indipendenza dimensionale.
            
            % 1. Coefficienti Stocastici (Matrici NxD)
            r1 = rand(self.particles, self.dim);
            r2 = rand(self.particles, self.dim);
            
            % Frequenza naturale (omega)
            omega2 = self.Cc * r1 + self.Sc * r2;
            omega = sqrt(omega2);
            
            % 2. Smorzamento (Zeta)
            mu = self.mu_max - (self.mu_max - self.mu_min) * (iter_idx / max_iters);
            % Aggiungiamo eps per evitare divisione per zero
            zeta = (1 - mu) ./ (2 * omega + eps);
            
            t = self.dt; 

            % 3. Forza Pilota (Attrattore)
            fk = (self.Cc * r1 .* self.best_positions) + ...
                 (self.Sc * r2 .* self.global_best_position);
            
            fk_omega = fk ./ (omega2 + eps); 
            
            % Copie locali per il calcolo
            new_pos = self.positions; 
            new_vel = self.velocities;
            
            % --- REGIME SOTTOSMORZATO (Underdamped: zeta < 1) ---
            % Comportamento oscillatorio (Esplorazione)
            mask_under = (zeta < 1);
            
            if any(mask_under(:))
                % Estrazione elementi specifici tramite maschera logica
                z = zeta(mask_under); 
                w = omega(mask_under);
                p = self.positions(mask_under); 
                v = self.velocities(mask_under);
                eq = fk_omega(mask_under);
                
                wd = w .* sqrt(1 - z.^2); % Frequenza smorzata
                
                diff = p - eq; 
                B = (v + z .* w .* diff) ./ (wd + eps);
                
                Ex = exp(-z .* w * t);
                Si = sin(wd * t); 
                Co = cos(wd * t);
                
                % Aggiornamento vettorizzato
                new_pos(mask_under) = eq + Ex .* (diff .* Co + B .* Si);
                new_vel(mask_under) = Ex .* (-z .* w .* (diff .* Co + B .* Si) - diff .* wd .* Si + B .* wd .* Co);
            end
            
            % --- REGIME SOVRASMORZATO (Overdamped: zeta >= 1) ---
            % Comportamento esponenziale (Convergenza rapida)
            mask_over = ~mask_under;
            
            if any(mask_over(:))
                z = zeta(mask_over); 
                w = omega(mask_over);
                p = self.positions(mask_over); 
                v = self.velocities(mask_over);
                eq = fk_omega(mask_over);
                
                sq = sqrt(z.^2 - 1);
                l1 = -w .* (z + sq); 
                l2 = -w .* (z - sq);
                
                den = l1 - l2; 
                den(abs(den) < 1e-9) = 1e-9; % Protezione numerica
                
                diff = p - eq;
                c1 = (v - diff .* l2) ./ den; 
                c2 = (diff .* l1 - v) ./ den;
                
                E1 = exp(l1 * t); 
                E2 = exp(l2 * t);
                
                new_pos(mask_over) = c1 .* E1 + c2 .* E2 + eq;
                new_vel(mask_over) = c1 .* l1 .* E1 + c2 .* l2 .* E2;
            end
            
            % 4. Post-Processing
            % Aggiunta rumore gaussiano (Diversità)
            new_pos = new_pos + self.epsilon * randn(size(new_pos));
            
            % Rispetto dei confini (Clamping Posizione)
            new_pos = min(max(new_pos, self.VarMin), self.VarMax);
            
            % Rispetto limiti velocità (Clamping Velocità)
            if ~isempty(self.max_velocity)
                mv = self.max_velocity;
                new_vel = max(min(new_vel, mv), -mv);
            else
                % Clamp dinamico (20% del range)
                vmax = 0.2 * (self.VarMax - self.VarMin);
                new_vel = min(max(new_vel, -vmax), vmax);
            end
            
            % 5. Commit dello stato
            self.positions = new_pos;
            self.velocities = new_vel;
            
            % 6. Valutazione e Aggiornamento Best
            self.costs = self.evaluate_population(self.positions);
            
            % Personal Best
            improved = self.costs < self.best_costs;
            self.best_positions(improved, :) = self.positions(improved, :);
            self.best_costs(improved) = self.costs(improved);
            
            % Global Best
            [min_c, idx] = min(self.costs);
            if min_c < self.global_best_cost
                self.global_best_cost = min_c;
                self.global_best_position = self.positions(idx, :);
            end
            
            self.history(end+1) = self.global_best_cost;
            self.log(2, sprintf('[Iter %d] Best: %.6e', iter_idx, self.global_best_cost));
        end
        
        function [best_cost, best_pos, history] = run(self, max_iters)
            % Modalità seriale standard
            self.log(1, sprintf('[Run] Starting optimization (%d iters)...', max_iters));
            
            patience = 0;
            prev_best = inf;
            
            for i = 1:max_iters
                self.update(i, max_iters);
                
                % Early Stopping Seriale
                if abs(prev_best - self.global_best_cost) < self.early_delta
                    patience = patience + 1;
                else
                    patience = 0;
                    prev_best = self.global_best_cost;
                end
                
                if patience >= self.early_patience
                    self.log(1, '[CPSO] Early stopping triggered.');
                    break;
                end
            end
            
            best_cost = self.global_best_cost;
            best_pos = self.global_best_position;
            history = self.history;
            self.log(1, sprintf('[Run] Finished. Cost: %.6e', best_cost));
        end
        
        function costs = evaluate_population(self, p)
            costs = self.objective_fn(p);
            costs = costs(:); % Assicura vettore colonna
        end
        
        function log(self, lvl, msg)
            if self.verbose >= lvl, fprintf('%s\n', msg); end
        end
    end
    
    methods (Static, Access = private)
        function val = getOption(opts, field, default)
            if isfield(opts, field), val = opts.(field); else, val = default; end
        end
    end
end