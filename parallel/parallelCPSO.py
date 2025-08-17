from parallel.master import master

class ParallelCPSO:
    def __init__(self, objective_fn, dim, lb, ub, options=None,
                 n_jobs=2, sync_interval=5, migration_strategy="best", device="cpu"):
        self.objective_fn = objective_fn
        self.dim = dim
        self.lb = lb
        self.ub = ub
        self.device = device
        self.n_jobs = n_jobs
        self.sync_interval = sync_interval
        self.migration_strategy = migration_strategy
        self.options = (options or {}).copy()
        self.options["n_jobs"] = n_jobs
        self.options["device"] = device

        self.best_cost = None
        self.best_position = None
        self.history = None

    def run(self, return_history=True):
        result = master(self.objective_fn,
                        dim=self.dim, lb=self.lb, ub=self.ub,
                        options=self.options,
                        sync_interval=self.sync_interval,
                        migration_strategy=self.migration_strategy,
                        return_history=return_history)

        if return_history:
            self.best_cost, self.best_position, self.history = result
            return self.best_cost, self.best_position, self.history
        else:
            self.best_cost, self.best_position = result
            return self.best_cost, self.best_position
