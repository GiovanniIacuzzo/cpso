import torch
import numpy as np

class CPSO:
    """
    Continuous Particle Swarm Optimization (CPSO) class.

    Implements a continuous-time variant of the standard PSO algorithm,
    modeling particle dynamics as a damped harmonic oscillator. Supports
    parallelism via islands and optional early stopping.

    Attributes
    ----------
    objective_fn : callable
        Function to minimize. Accepts a tensor of shape (particles, dim) and returns a tensor of costs.
    dim : int
        Dimensionality of the search space.
    device : str or torch.device
        Device for computation ('cpu', 'cuda', 'mps', etc.).
    total_particles : int
        Total number of particles across all islands.
    mu_max, mu_min : float
        Max and min inertia weight.
    dt : float
        Time step for continuous integration.
    Cc, Sc : float
        Cognitive and social constants.
    max_velocity : float or None
        Maximum allowed velocity per dimension.
    epsilon : float
        Small random noise added to positions to avoid stagnation.
    early_delta : float
        Minimum improvement threshold for early stopping.
    early_patience : int
        Number of iterations with insufficient improvement before stopping.
    constraints_fn : callable or None
        Optional function to enforce constraints on particle positions.
    """

    def __init__(self, objective_fn, dim, lb, ub, options, device="cpu", island_id=0, lock=None, constraints_fn=None):
        """
        Initialize the CPSO optimizer.

        Parameters
        ----------
        objective_fn : callable
            Objective function to minimize.
        dim : int
            Number of dimensions.
        lb : float or array-like
            Lower bound(s) of the search space.
        ub : float or array-like
            Upper bound(s) of the search space.
        options : dict
            Dictionary with hyperparameters:
                - "particles": total number of particles
                - "mu_max", "mu_min": inertia weight limits
                - "dt": time step
                - "Cognitive_constant": cognitive coefficient
                - "Social_constant": social coefficient
                - "max_velocity": maximum allowed velocity
                - "epsilon": random noise amplitude
                - "verbose": verbosity level
                - "seed": random seed
                - "early_stopping_delta": early stopping threshold
                - "early_stopping_patience": early stopping patience
                - "n_jobs": number of islands
        device : str, optional
            Device to run computations on, by default "cpu".
        island_id : int, optional
            ID of the island for parallel execution.
        lock : multiprocessing.Lock, optional
            Optional lock for thread-safe operations in parallel mode.
        constraints_fn : callable, optional
            Function that returns True if a position is valid.
        """
        self.objective_fn = objective_fn
        self.dim = dim
        self.device = torch.device(device)
        self.island_id = island_id
        self.lock = lock
        self.constraints_fn = constraints_fn

        # --- Hyperparameters ---
        self.total_particles = int(options.get("particles", 30))
        self.mu_max = float(options.get("mu_max", 0.9))
        self.mu_min = float(options.get("mu_min", 0.4))
        self.dt = float(options.get("dt", 1.0))
        self.Cc = float(options.get("Cognitive_constant", 2.05))
        self.Sc = float(options.get("Social_constant", 2.05))
        self.max_velocity = options.get("max_velocity", None)
        self.epsilon = float(options.get("epsilon", 1e-2))
        self.verbose = int(options.get("verbose", 1))
        self.seed = options.get("seed", None)
        self.early_delta = float(options.get("early_stopping_delta", 1e-6))
        self.early_patience = int(options.get("early_stopping_patience", 10))

        num_islands = int(options.get("n_jobs", 1))
        self.particles = max(1, self.total_particles // num_islands)

        # --- Variable bounds ---
        self.VarMin = torch.tensor(lb, device=self.device) if hasattr(lb, '__len__') else torch.full((dim,), lb, device=self.device)
        self.VarMax = torch.tensor(ub, device=self.device) if hasattr(ub, '__len__') else torch.full((dim,), ub, device=self.device)

        # --- Random generator ---
        if self.seed is not None:
            self.generator = torch.Generator(device=self.device)
            self.generator.manual_seed(int(self.seed) + int(island_id))
        else:
            self.generator = None

        # --- Initialize particles ---
        self.positions = self.VarMin + (self.VarMax - self.VarMin) * torch.rand(
            (self.particles, dim), generator=self.generator, device=self.device
        )

        # --- Apply initial constraints ---
        if self.constraints_fn is not None:
            for i in range(self.particles):
                while not self.constraints_fn(self.positions[i]):
                    self.positions[i] = self.VarMin + (self.VarMax - self.VarMin) * torch.rand(
                        (dim,), generator=self.generator, device=self.device
                    )

        self.velocities = 0.1 * (2 * torch.rand((self.particles, dim), generator=self.generator, device=self.device) - 1)
        if self.max_velocity is not None:
            mv = float(self.max_velocity)
            self.velocities = torch.clamp(self.velocities, -mv, mv)

        # --- Evaluate initial fitness ---
        self.costs = self.evaluate_population(self.positions)
        self.best_positions = self.positions.clone()
        self.best_costs = self.costs.clone()

        best_idx = torch.argmin(self.costs)
        self.global_best_position = self.positions[best_idx].clone()
        self.global_best_cost = float(self.costs[best_idx].item())
        self.history = [self.global_best_cost]

        self._log(1, f"[Init] Island {self.island_id} | Best initial cost: {self.global_best_cost:.6f}")
        self._log(2, f"Initial positions:\n{self.positions}")
        self._log(2, f"Initial velocities:\n{self.velocities}")

    def _log(self, level: int, message: str):
        """
        Utility function for logging based on verbosity level.
        """
        if self.verbose >= level:
            print(message)
        
    def evaluate_population(self, positions: torch.Tensor) -> torch.Tensor:
        """
        Evaluate the objective function for all particles.

        Parameters
        ----------
        positions : torch.Tensor
            Particle positions, shape (particles, dim)

        Returns
        -------
        torch.Tensor
            Tensor of costs for each particle.
        """
        costs = self.objective_fn(positions)
        if not isinstance(costs, torch.Tensor):
            costs = torch.tensor(np.asarray(costs), device=self.device)
        return costs.to(self.device).flatten()

    def update(self, iter_idx, sub_interval):
        """
        Perform a single CPSO iteration updating positions and velocities.

        Parameters
        ----------
        iter_idx : int
            Current iteration index.
        sub_interval : int
            Total number of iterations (used for time scaling).
        """
        # --- Random coefficients ---
        r1 = torch.rand((self.particles, 1), device=self.device)
        r2 = torch.rand((self.particles, 1), device=self.device)
        omega2 = self.Cc * r1 + self.Sc * r2
        omega = torch.sqrt(omega2)

        # --- Inertia weight (linear decay) ---
        mu = self.mu_max - (self.mu_max - self.mu_min) * (iter_idx / sub_interval)

        # --- Damping ratio ---
        zeta = (1 - mu) / (2 * omega)
        t = (iter_idx + 1) * self.dt

        # --- Driving force: attraction toward pbest and gbest ---
        fk = (self.Cc * r1 * (self.best_positions - self.positions)) \
             + (self.Sc * r2 * (self.global_best_position.unsqueeze(0) - self.positions))
        fk_omega = fk / omega2

        # --- Handle damping regimes ---
        underdamped = (zeta < 1).squeeze()
        overdamped = ~underdamped

        new_positions = torch.empty_like(self.positions)
        new_velocities = torch.empty_like(self.velocities)

        self._log(2, f"--- Iter {iter_idx+1}/{sub_interval} ---")
        self._log(2, f"Positions before update:\n{self.positions}")
        self._log(2, f"Velocities before update:\n{self.velocities}")

        # --- Underdamped ---
        if underdamped.any():
            omega_d = omega[underdamped] * torch.sqrt(1 - zeta[underdamped]**2)
            pos = self.positions[underdamped]
            vel = self.velocities[underdamped]
            fk_om = fk_omega[underdamped]

            # constants A, B from initial conditions
            A = pos - fk_om
            B = (vel + zeta[underdamped] * omega[underdamped] * A) / omega_d
            exp_term = torch.exp(-zeta[underdamped] * omega[underdamped] * t)
            cos_term = torch.cos(omega_d * t)
            sin_term = torch.sin(omega_d * t)
            new_positions[underdamped] = fk_om + exp_term * (A * cos_term + B * sin_term)
            new_velocities[underdamped] = exp_term * (
                -zeta[underdamped] * omega[underdamped] * (A * cos_term + B * sin_term)
                - A * omega_d * sin_term
                + B * omega_d * cos_term
            )

        # --- Overdamped / critically damped ---
        if overdamped.any():
            sqrt_term = torch.sqrt(zeta[overdamped]**2 - 1)
            lambda1 = -omega[overdamped] * (zeta[overdamped] + sqrt_term)
            lambda2 = -omega[overdamped] * (zeta[overdamped] - sqrt_term)
            pos = self.positions[overdamped]
            vel = self.velocities[overdamped]
            fk_om = fk_omega[overdamped]
            c1 = ((pos - fk_om) * lambda2 - vel) / ((lambda2 - lambda1) * torch.exp(lambda1 * t))
            c2 = (vel - (pos - fk_om) * lambda1) / ((lambda2 - lambda1) * torch.exp(lambda2 * t))
            new_positions[overdamped] = c1 * torch.exp(lambda1 * t) + c2 * torch.exp(lambda2 * t) + fk_om
            new_velocities[overdamped] = (
                c1 * lambda1 * torch.exp(lambda1 * t) +
                c2 * lambda2 * torch.exp(lambda2 * t)
            )

        # --- Add noise and clamp ---
        new_positions = new_positions + self.epsilon * torch.randn_like(new_positions)
        new_positions = torch.max(torch.min(new_positions, self.VarMax), self.VarMin)

        # --- Apply custom constraints ---
        if self.constraints_fn is not None:
            for i in range(self.particles):
                if not self.constraints_fn(new_positions[i]):
                    valid = False
                    attempts = 0
                    while not valid and attempts < 100:
                        candidate = self.VarMin + (self.VarMax - self.VarMin) * torch.rand(
                            (self.dim,), generator=self.generator, device=self.device
                        )
                        if self.constraints_fn(candidate):
                            new_positions[i] = candidate
                            valid = True
                        attempts += 1
                    if not valid:
                        new_positions[i] = torch.max(torch.min(new_positions[i], self.VarMax), self.VarMin)

        if self.max_velocity is not None:
            mv = float(self.max_velocity)
            new_velocities = torch.clamp(new_velocities, -mv, mv)
        else:
            vmax = 0.2 * (self.VarMax - self.VarMin)
            new_velocities = torch.max(torch.min(new_velocities, vmax), -vmax)

        self.positions = new_positions
        self.velocities = new_velocities

        # --- Evaluate fitness ---
        self.costs = self.evaluate_population(self.positions)

        # --- Update personal best ---
        improved = self.costs < self.best_costs
        if improved.any():
            self.best_positions[improved] = self.positions[improved]
            self.best_costs[improved] = self.costs[improved]

        # --- Update global best ---
        min_cost, min_idx = torch.min(self.costs, 0)
        if float(min_cost.item()) < self.global_best_cost:
            self.global_best_cost = float(min_cost.item())
            self.global_best_position = self.positions[min_idx].clone()

        self._log(1, f"[Iter {iter_idx+1}] Best Cost: {self.global_best_cost:.6f}")
        self._log(2, f"Positions after update:\n{self.positions}")
        self._log(2, f"Velocities after update:\n{self.velocities}")
        self._log(2, f"Costs:\n{self.costs}")

        self.history.append(self.global_best_cost)

    def run(self, max_iters=100, callback=None):
        """
        Execute CPSO optimization.

        Parameters
        ----------
        max_iters : int
            Maximum number of iterations to run.
        callback : callable, optional
            Function called at each iteration: callback(self, iter_idx)

        Returns
        -------
        tuple
            (global_best_cost, global_best_position, history)
        """
        patience_counter = 0
        prev_best = self.global_best_cost

        self._log(1, f"[Run] Starting optimization for {max_iters} iterations on island {self.island_id}")

        for iter_idx in range(max_iters):
            self.update(iter_idx, max_iters)

            # Callback function for external logging/visualization
            if callback is not None:
                callback(self, iter_idx)

            # Early stopping
            if abs(prev_best - self.global_best_cost) < self.early_delta:
                patience_counter += 1
            else:
                patience_counter = 0
                prev_best = self.global_best_cost

            if patience_counter >= self.early_patience:
                self._log(1, f"[CPSO-{self.island_id}] Early stopping at iteration {iter_idx+1}")
                break

        self._log(1, f"[Run] Finished. Best cost: {self.global_best_cost:.6f}")
        return self.global_best_cost, self.global_best_position.detach().cpu().numpy(), self.history
