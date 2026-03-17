classdef CPSO < handle
    % CPSO - Continuous PSO
    
    properties (Access = public)
        positions; velocities; costs;
        best_positions; best_costs;
        global_best_position; global_best_cost;
        
        % Parametri Fisici
        mu_max; mu_min;
        c_c; c_s; 
        dt;
        
        % Configurazione
        objective_fn; dim; VarMin; VarMax; particles;
        history;
    end

    methods
        function self = CPSO(objective_fn, dim, lb, ub, options)
            self.objective_fn = objective_fn;
            self.dim = dim;
            
            % --- 1. Parsing Opzioni ---
            if isfield(options, 'particles'), N = options.particles; else, N = 30; end
            if isfield(options, 'n_jobs'), jobs = options.n_jobs; else, jobs = 1; end
            self.particles = max(1, floor(N / jobs));
            
            self.c_c = 2.05; 
            self.c_s = 2.05; 
            
            % Eq. (3) 
            self.mu_max = 0.9; 
            self.mu_min = 0.4;
            
            % Time step
            if isfield(options, 'dt'), self.dt = options.dt; else, self.dt = 1.0; end
            
            % Bounds
            if isscalar(lb), self.VarMin = lb * ones(1, dim); else, self.VarMin = lb(:)'; end
            if isscalar(ub), self.VarMax = ub * ones(1, dim); else, self.VarMax = ub(:)'; end
            
            % --- 2. Inizializzazione ---
            range_mat = repmat(self.VarMax - self.VarMin, self.particles, 1);
            min_mat   = repmat(self.VarMin, self.particles, 1);
            
            self.positions = min_mat + rand(self.particles, dim) .* range_mat;
            
            % Inizializzazione Velocità: Randomica (es. 10% del range) o Zero
            self.velocities = -0.1 * range_mat + 0.2 * rand(self.particles, dim) .* range_mat; 
            
            % Valutazione Iniziale
            self.costs = self.evaluate_population(self.positions);
            
            self.best_positions = self.positions;
            self.best_costs = self.costs;
            
            [min_val, idx] = min(self.costs);
            self.global_best_cost = min_val;
            self.global_best_position = self.positions(idx, :);
            self.history = [self.global_best_cost];
        end
        
        function update(self, k, N_max)            
            % 1. Aggiornamento Inerzia (Eq. 3) 
            mu = self.mu_max - (self.mu_max - self.mu_min) * (k / N_max);
            
            % 2. Numeri Casuali r1, r2 (Eq. 6)
            r1 = rand(self.particles, self.dim);
            r2 = rand(self.particles, self.dim);
            
            % 3. Parametri Sistema (Eq. 6) 
            omega2 = self.c_c * r1 + self.c_s * r2;
            omega  = sqrt(omega2);
            
            % Protezione divisione per zero
            zeta = (1 - mu) ./ (2 * omega + eps);
            
            % 4. Termine Forzante e Equilibrio (Eq. 9)
            gb_mat = repmat(self.global_best_position, self.particles, 1);
            f_k = (self.c_c * r1 .* self.best_positions) + (self.c_s * r2 .* gb_mat);
            
            P_steady = f_k ./ (omega2 + eps);
            
            % 5. Radici Caratteristiche (Eq. 13) 
            root_delta = sqrt(complex(zeta.^2 - 1)); 
            
            lambda1 = -omega .* (zeta + root_delta);
            lambda2 = -omega .* (zeta - root_delta);
            
            % 6. Risoluzione Problema di Cauchy
            diff_p = self.positions - P_steady;
            v0 = self.velocities;
            
            % Check Smorzamento Critico (zeta ~= 1)
            is_critical = abs(zeta - 1.0) < 1e-6;
            
            pos_next = zeros(size(self.positions));
            vel_next = zeros(size(self.velocities));
            t = self.dt;
            
            % --- CASO A: Non-Critico (Sovra o Sotto smorzato) ---
            % Matematica unificata dai numeri complessi
            if any(~is_critical(:))
                mask = ~is_critical;
                L1 = lambda1(mask); L2 = lambda2(mask);
                dp = diff_p(mask);  vv = v0(mask);
                
                % Risoluzione sistema lineare per c1, c2
                denom = L2 - L1;
                c1 = (dp .* L2 - vv) ./ denom;
                c2 = (vv - dp .* L1) ./ denom;
                
                E1 = exp(L1 * t);
                E2 = exp(L2 * t);
                
                pos_next(mask) = real(c1 .* E1 + c2 .* E2 + P_steady(mask));
                vel_next(mask) = real(c1 .* L1 .* E1 + c2 .* L2 .* E2);
            end
            
            % --- CASO B: Critico (zeta ~= 1) ---
            % Eq. 16, 17
            if any(is_critical(:))
                mask = is_critical;
                L = lambda1(mask); % L1 = L2
                dp = diff_p(mask); vv = v0(mask);
                
                c1 = dp;
                c2 = vv - c1 .* L;
                
                E = exp(L * t);
                pos_next(mask) = real((c1 + c2 * t) .* E + P_steady(mask));
                vel_next(mask) = real((c2 + (c1 + c2 * t) .* L) .* E);
            end
            
            % 7. Boundary Handling
            LB = repmat(self.VarMin, self.particles, 1);
            UB = repmat(self.VarMax, self.particles, 1);
            
            % Check violazioni
            lower_viol = pos_next < LB;
            upper_viol = pos_next > UB;

            viol_mask = lower_viol | upper_viol;
            
            % Clamping Posizione
            pos_next(lower_viol) = LB(lower_viol);
            pos_next(upper_viol) = UB(upper_viol);
            
            % Reset Velocità
            vel_next(viol_mask) = -0.5 * vel_next(viol_mask);
            
            % Update Stato
            self.positions = pos_next;
            self.velocities = vel_next;
            
            % 8. Valutazione
            self.costs = self.evaluate_population(self.positions);
            
            % Update Personal Best (Minimizzazione)
            improved = self.costs < self.best_costs;
            self.best_positions(improved, :) = self.positions(improved, :);
            self.best_costs(improved) = self.costs(improved);
            
            % Update Global Best
            [min_c, idx] = min(self.costs);
            if min_c < self.global_best_cost
                self.global_best_cost = min_c;
                self.global_best_position = self.positions(idx, :);
            end
            self.history(end+1) = self.global_best_cost;
            
            % ---------------------------------------------------------
            % 9. LOGGING LATO CONSOLE
            % ---------------------------------------------------------
            pos_str = mat2str(round(self.global_best_position, 4));
            fprintf('Iterazione %03d/%03d | Miglior Costo: %.4e | Posizione: %s\n', ...
                k, N_max, self.global_best_cost, pos_str);
        end
        
        function costs = evaluate_population(self, p)
             try
                 c = self.objective_fn(p);
                 if numel(c) ~= size(p,1)
                     error('DimensionMismatch');
                 end
                 costs = c(:);
             catch
                 n = size(p,1);
                 costs = zeros(n,1);
                 for i = 1:n
                     costs(i) = self.objective_fn(p(i,:));
                 end
             end
        end
        
        function [best_cost, best_pos, history] = run_local(self, max_iters)
            % Metodo helper per testare CPSO senza parallelismo
            
            % Preallocazione del vettore history
            history = zeros(1, max_iters);
            
            for i = 1:max_iters
                % Esegue l'aggiornamento dello sciame per l'iterazione corrente
                self.update(i, max_iters);
                
                % Salva la fitness globale corrente nella cronologia
                history(i) = self.global_best_cost;
            end
            
            % Assegnazione degli output finali
            best_cost = self.global_best_cost;
            best_pos = self.global_best_position;
        end
    end
end