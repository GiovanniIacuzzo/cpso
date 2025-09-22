classdef CPSO < handle
    % Continuous Particle Swarm Optimization (CPSO)
    
    properties
        objective_fn
        dim
        total_particles
        mu_max
        mu_min
        dt
        Cc
        Sc
        max_velocity
        epsilon
        verbose
        seed
        early_delta
        early_patience
        particles
        VarMin
        VarMax
        
        positions
        velocities
        costs
        best_positions
        best_costs
        global_best_position
        global_best_cost
        history
    end
    
    methods
        function self = CPSO(objective_fn, dim, lb, ub, options)
            % Constructor
            self.objective_fn = objective_fn;
            self.dim = dim;
            
            % Hyperparametri
            self.total_particles = getOption(options, 'particles', 30);
            self.mu_max = getOption(options, 'mu_max', 0.9);
            self.mu_min = getOption(options, 'mu_min', 0.4);
            self.dt = getOption(options, 'dt', 1.0);
            self.Cc = getOption(options, 'Cognitive_constant', 2.05);
            self.Sc = getOption(options, 'Social_constant', 2.05);
            self.max_velocity = getOption(options, 'max_velocity', []);
            self.epsilon = getOption(options, 'epsilon', 1e-2);
            self.verbose = getOption(options, 'verbose', 1);
            self.seed = getOption(options, 'seed', []);
            self.early_delta = getOption(options, 'early_stopping_delta', 1e-6);
            self.early_patience = getOption(options, 'early_stopping_patience', 10);
            
            num_islands = getOption(options, 'n_jobs', 1);
            self.particles = max(1, floor(self.total_particles / num_islands));
            
            % Boundaries
            if numel(lb) == 1
                self.VarMin = lb * ones(1, dim);
            else
                self.VarMin = lb(:)';
            end
            if numel(ub) == 1
                self.VarMax = ub * ones(1, dim);
            else
                self.VarMax = ub(:)';
            end
            
            % Random seed
            if ~isempty(self.seed)
                rng(self.seed);
            end
            
            % Initialize positions
            self.positions = repmat(self.VarMin, self.particles, 1) + ...
                rand(self.particles, dim) .* (repmat(self.VarMax - self.VarMin, self.particles, 1));
            
            % Initialize velocities
            self.velocities = 0.1 * (2 * rand(self.particles, dim) - 1);
            if ~isempty(self.max_velocity)
                mv = self.max_velocity;
                self.velocities = max(min(self.velocities, mv), -mv);
            end
            
            % Evaluate
            self.costs = self.evaluate_population(self.positions);
            self.best_positions = self.positions;
            self.best_costs = self.costs;
            
            [self.global_best_cost, idx] = min(self.costs);
            self.global_best_position = self.positions(idx, :);
            self.history = self.global_best_cost;
            
            self.log(1, sprintf('[Init] Best initial cost: %.6f', self.global_best_cost));
        end
        
        function costs = evaluate_population(self, positions)
            % Valuta la funzione obiettivo per tutta la popolazione
            costs = self.objective_fn(positions);
            costs = costs(:); % vettore colonna
        end
        
        function update(self, iter_idx, sub_interval)
            % Aggiornamento di una iterazione
            
            % --- Random coefficients ---
            r1 = rand(self.particles, 1);
            r2 = rand(self.particles, 1);
            omega2 = self.Cc * r1 + self.Sc * r2;
            omega = sqrt(omega2);
            
            % --- Inertia weight (linear decay) ---
            mu = self.mu_max - (self.mu_max - self.mu_min) * (iter_idx / sub_interval);
            
            % --- Damping ratio ---
            zeta = (1 - mu) ./ (2 * omega);
            t = (iter_idx + 1) * self.dt;
            
            % --- Driving force ---
            fk = (self.Cc * r1 .* (self.best_positions - self.positions)) + ...
                 (self.Sc * r2 .* (self.global_best_position - self.positions));
            fk_omega = fk ./ omega2;
            
            new_positions = zeros(size(self.positions));
            new_velocities = zeros(size(self.velocities));
            
            self.log(2, sprintf('--- Iter %d/%d ---', iter_idx+1, sub_interval));
            
            % --- Underdamped regime ---
            underdamped = (zeta < 1);
            if any(underdamped)
                omega_d = omega(underdamped) .* sqrt(1 - zeta(underdamped).^2);
                pos = self.positions(underdamped,:);
                vel = self.velocities(underdamped,:);
                fk_om = fk_omega(underdamped,:);
                
                A = pos - fk_om;
                B = (vel + zeta(underdamped).*omega(underdamped).*A) ./ omega_d;
                
                exp_term = exp(-zeta(underdamped).*omega(underdamped)*t);
                cos_term = cos(omega_d*t);
                sin_term = sin(omega_d*t);
                
                new_positions(underdamped,:) = fk_om + exp_term .* (A .* cos_term + B .* sin_term);
                new_velocities(underdamped,:) = exp_term .* (...
                    -zeta(underdamped).*omega(underdamped).*(A .* cos_term + B .* sin_term) ...
                    - A .* omega_d .* sin_term + B .* omega_d .* cos_term);
            end
            
            % --- Overdamped / critically damped regime ---
            overdamped = ~underdamped;
            if any(overdamped)
                pos = self.positions(overdamped,:);
                vel = self.velocities(overdamped,:);
                fk_om = fk_omega(overdamped,:);
                z = zeta(overdamped);
                om = omega(overdamped);
                
                sqrt_term = sqrt(z.^2 - 1);
                lambda1 = -om .* (z + sqrt_term);
                lambda2 = -om .* (z - sqrt_term);
                
                % reshaping per compatibilità con broadcasting
                lambda1_mat = repmat(lambda1, 1, self.dim);
                lambda2_mat = repmat(lambda2, 1, self.dim);
                
                c1 = ((pos - fk_om).*lambda2_mat - vel) ./ ((lambda2_mat - lambda1_mat) .* exp(lambda1*t));
                c2 = (vel - (pos - fk_om).*lambda1_mat) ./ ((lambda2_mat - lambda1_mat) .* exp(lambda2*t));
                
                new_positions(overdamped,:) = c1 .* exp(lambda1_mat*t) + c2 .* exp(lambda2_mat*t) + fk_om;
                new_velocities(overdamped,:) = ...
                    c1 .* lambda1_mat .* exp(lambda1_mat*t) + ...
                    c2 .* lambda2_mat .* exp(lambda2_mat*t);
            end
            
            % --- Add noise and clamp ---
            new_positions = new_positions + self.epsilon * randn(size(new_positions));
            new_positions = min(max(new_positions, self.VarMin), self.VarMax);
            
            % --- Velocity clamping ---
            if ~isempty(self.max_velocity)
                mv = self.max_velocity;
                new_velocities = max(min(new_velocities, mv), -mv);
            else
                vmax = 0.2 * (self.VarMax - self.VarMin);
                new_velocities = min(max(new_velocities, -vmax), vmax);
            end
            
            % --- Update state ---
            self.positions = new_positions;
            self.velocities = new_velocities;
            
            % --- Evaluate fitness ---
            self.costs = self.evaluate_population(self.positions);
            
            % --- Update personal best ---
            improved = self.costs < self.best_costs;
            self.best_positions(improved,:) = self.positions(improved,:);
            self.best_costs(improved) = self.costs(improved);
            
            % --- Update global best ---
            [min_cost, idx] = min(self.costs);
            if min_cost < self.global_best_cost
                self.global_best_cost = min_cost;
                self.global_best_position = self.positions(idx,:);
            end
            
            self.log(1, sprintf('[Iter %d] Best Cost: %.6f', iter_idx+1, self.global_best_cost));
            self.history(end+1) = self.global_best_cost;
        end

        
        function [best_cost, best_pos, history] = run(self, max_iters)
            patience_counter = 0;
            prev_best = self.global_best_cost;
            
            self.log(1, sprintf('[Run] Starting optimization for %d iterations', max_iters));
            
            for iter_idx = 1:max_iters
                self.update(iter_idx-1, max_iters);
                
                if abs(prev_best - self.global_best_cost) < self.early_delta
                    patience_counter = patience_counter + 1;
                else
                    patience_counter = 0;
                    prev_best = self.global_best_cost;
                end
                
                if patience_counter >= self.early_patience
                    self.log(1, sprintf('[CPSO] Early stopping at iteration %d', iter_idx));
                    break;
                end
            end
            
            self.log(1, sprintf('[Run] Finished. Best cost: %.6f', self.global_best_cost));
            
            best_cost = self.global_best_cost;
            best_pos = self.global_best_position;
            history = self.history;
        end
        
        function log(self, level, msg)
            if self.verbose >= level
                fprintf('%s\n', msg);
            end
        end
    end
end

% Funzione utility per leggere i parametri da options
function val = getOption(options, field, default)
    if isfield(options, field)
        val = options.(field);
    else
        val = default;
    end
end
