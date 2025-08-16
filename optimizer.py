import torch
import numpy as np

class CPSO:
    def __init__(self, objective_fn, dim, lb, ub, options=None, device="cpu", island_id=0, lock=None):
        self.objective_fn = objective_fn
        self.dim = dim
        self.device = torch.device(device)
        self.island_id = island_id
        self.lock = lock

        options = options or {}
        self.total_particles = int(options.get("particles", 30))
        self.mu_max = float(options.get("mu_max", 0.9))
        self.mu_min = float(options.get("mu_min", 0.4))
        self.dt = float(options.get("dt", 1.0))
        self.Cc = float(options.get("Cognitive_constant", 2.05))
        self.Sc = float(options.get("Social_constant", 2.05))
        self.max_velocity = options.get("max_velocity", None)
        self.epsilon = float(options.get("epsilon", 1e-2))
        self.verbose = int(options.get("verbose", 1))
        self.iterations = int(options.get("sub_intervals", 10))
        self.seed = options.get("seed", None)

        num_islands = int(options.get("n_jobs", 1))
        self.particles = max(1, self.total_particles // num_islands)

        # seed handling
        if self.seed is not None:
            if self.device.type == "cpu":
                self.generator = torch.Generator().manual_seed(int(self.seed) + int(island_id))
            else:
                try:
                    self.generator = torch.Generator(device=self.device).manual_seed(int(self.seed) + int(island_id))
                except Exception:
                    self.generator = torch.Generator().manual_seed(int(self.seed) + int(island_id))
        else:
            self.generator = None

        # check constraints
        assert self.particles > 0, "Numero di particelle deve essere > 0"
        assert self.dt > 0, "Il passo temporale dt deve essere positivo"
        assert self.mu_max >= self.mu_min, "mu_max deve essere >= mu_min"
        assert self.dim > 0, "La dimensione dello spazio deve essere > 0"

        # bounds
        self.VarMin = torch.tensor(lb, device=self.device) if hasattr(lb, '__len__') else torch.full((dim,), lb, device=self.device)
        self.VarMax = torch.tensor(ub, device=self.device) if hasattr(ub, '__len__') else torch.full((dim,), ub, device=self.device)

        # initialize swarm
        self.positions, self.velocities = self._init_swarm()
        self.costs = self.evaluate_population(self.positions)
        self.best_positions = self.positions.clone()
        self.best_costs = self.costs.clone()

        best_idx = torch.argmin(self.costs)
        self.global_best_position = self.positions[best_idx].clone()
        self.global_best_cost = float(self.costs[best_idx].item())
        self.history = [self.global_best_cost]

        self._log(f"Avvio CPSO con {self.particles} particelle, dim={self.dim}", level=1)

    # -------------------------
    # API principali
    # -------------------------

    def run(self):
        """Esegue l’ottimizzazione per self.iterations step."""
        for iter_idx in range(self.iterations):
            self._update(iter_idx, self.iterations)
        return self.global_best_cost, self.global_best_position.cpu().numpy()

    def evaluate_population(self, positions: torch.Tensor) -> torch.Tensor:
        costs = self.objective_fn(positions)
        if not isinstance(costs, torch.Tensor):
            costs = torch.tensor(np.asarray(costs), device=self.device)
        return costs.to(self.device).flatten()

    # -------------------------
    # Internals
    # -------------------------

    def _init_swarm(self):
        if self.generator is not None and self.device.type == "cpu":
            positions = self.VarMin + (self.VarMax - self.VarMin) * torch.rand((self.particles, self.dim), generator=self.generator)
            velocities = 0.1 * (2 * torch.rand((self.particles, self.dim), generator=self.generator) - 1)
        else:
            positions = self.VarMin + (self.VarMax - self.VarMin) * torch.rand((self.particles, self.dim), device=self.device)
            velocities = 0.1 * (2 * torch.rand((self.particles, self.dim), device=self.device) - 1)

        if self.max_velocity is not None:
            mv = float(self.max_velocity)
            velocities = torch.clamp(velocities, -mv, mv)

        return positions, velocities

    def _update(self, iter_idx, sub_interval):
        r1 = torch.rand((self.particles, 1), device=self.device)
        r2 = torch.rand((self.particles, 1), device=self.device)
        omega2 = self.Cc * r1 + self.Sc * r2
        omega = torch.sqrt(omega2)

        mu = self.mu_max - ((self.mu_max - self.mu_min) / (sub_interval * self.dt)) * (iter_idx) * self.dt
        zeta = (1 - mu) / (2 * omega)
        t = (iter_idx + 1) * self.dt

        sqrt_term = torch.sqrt(torch.clamp(zeta ** 2 - 1, min=1e-8))
        lambda1 = -omega * (zeta + sqrt_term)
        lambda2 = -omega * (zeta - sqrt_term)

        fk = (self.Cc * r1 * self.best_positions) + (self.Sc * r2 * self.global_best_position.unsqueeze(0))
        fk_omega = fk / omega2

        if torch.mean(torch.abs(lambda1 - lambda2)) < 1e-8:
            lambda_val = lambda1
            c1 = ((self.positions - fk_omega) * (1 + lambda_val * t) - self.velocities * t)
            c2 = self.velocities - (self.positions - fk_omega) * lambda_val
            new_positions = (c1 + c2 * t) * torch.exp(lambda_val * t) + fk_omega
            new_velocities = c2 * torch.exp(lambda_val * t) + (c1 + c2 * t) * torch.exp(lambda_val * t) * lambda_val
        else:
            c1 = ((self.positions - fk_omega) * lambda2 - self.velocities) / (lambda2 - lambda1)
            c2 = (self.velocities - (self.positions - fk_omega) * lambda1) / (lambda2 - lambda1)
            new_positions = c1 * torch.exp(lambda1 * t) + c2 * torch.exp(lambda2 * t) + fk_omega
            new_velocities = c1 * lambda1 * torch.exp(lambda1 * t) + c2 * lambda2 * torch.exp(lambda2 * t)

        new_positions = new_positions + self.epsilon * torch.randn_like(new_positions)
        new_positions = torch.max(torch.min(new_positions, self.VarMax), self.VarMin)

        if self.max_velocity is not None:
            mv = float(self.max_velocity)
            new_velocities = torch.clamp(new_velocities, -mv, mv)
        else:
            new_velocities = torch.clamp(new_velocities, -1.0, 1.0)

        self.positions = new_positions
        self.velocities = new_velocities

        # evaluate
        self.costs = self.evaluate_population(self.positions)

        improved = self.costs < self.best_costs
        if improved.any():
            self.best_positions[improved] = self.positions[improved]
            self.best_costs[improved] = self.costs[improved]

        min_cost, min_idx = torch.min(self.costs, 0)
        if float(min_cost.item()) < self.global_best_cost:
            self.global_best_cost = float(min_cost.item())
            self.global_best_position = self.positions[min_idx].clone()

        self.history.append(self.global_best_cost)

    def _log(self, msg: str, level: int = 1):
        if self.verbose >= level:
            print(f"[Isola {self.island_id}] {msg}", flush=True)
