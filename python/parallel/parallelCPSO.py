import torch
import torch.multiprocessing as mp
from parallel.worker import worker_process

class ParallelCPSO:
    """
    Parallel Continuous Particle Swarm Optimization (CPSO) for CPU execution.

    This class manages multiple CPSO "islands" running in parallel processes.
    Islands periodically exchange particles according to a migration strategy
    to improve convergence.

    Attributes
    ----------
    objective_fn : callable
        Function to minimize. Accepts a tensor of shape (particles, dim).
    dim : int
        Dimensionality of the search space.
    lb, ub : float or array-like
        Lower and upper bounds for each dimension.
    options : dict
        Hyperparameters for each CPSO island.
    n_jobs : int
        Number of parallel processes (islands).
    sync_interval : int
        Number of iterations between migration events.
    migration_strategy : str
        Strategy for selecting migrant particles ("best" or "random").
    device : str or torch.device
        Device for computation (default CPU).
    """

    def __init__(self, objective_fn, dim, lb, ub, options=None,
                 n_jobs=2, sync_interval=50, migration_strategy="best", device="cpu"):
        """
        Initialize the Parallel CPSO instance.

        Parameters
        ----------
        objective_fn : callable
            Objective function to minimize.
        dim : int
            Number of dimensions in the search space.
        lb, ub : float or array-like
            Lower and upper bounds of the search space.
        options : dict, optional
            CPSO hyperparameters for each island.
        n_jobs : int, optional
            Number of parallel islands (default 2).
        sync_interval : int, optional
            Number of iterations between migration events (default 50).
        migration_strategy : str, optional
            "best" for migrating the best particle, "random" for random selection.
        device : str or torch.device, optional
            Device for computation (default "cpu").
        """
        self.objective_fn = objective_fn
        self.dim = dim
        self.lb = lb
        self.ub = ub
        self.options = options.copy() if options else {}
        self.n_jobs = n_jobs
        self.sync_interval = sync_interval
        self.device = device
        self.options["n_jobs"] = self.n_jobs
        self.migration_strategy = migration_strategy

    def run(self, max_iters=100, return_history=True):
        """
        Run the parallel CPSO optimization.

        Parameters
        ----------
        max_iters : int, optional
            Maximum number of iterations per island (default 100).
        return_history : bool, optional
            Whether to return the global best cost history at each migration.

        Returns
        -------
        tuple
            If return_history is True: ((best_cost, best_pos), global_history)
            If return_history is False: (best_cost, best_pos)
        """
        # --- Create inter-process communication queues ---
        queue_in = [mp.Queue() for _ in range(self.n_jobs)]
        queue_out = [mp.Queue() for _ in range(self.n_jobs)]

        # --- Launch worker processes ---
        processes = []
        for i in range(self.n_jobs):
            p = mp.Process(
                target=worker_process,
                args=(i, self.objective_fn, self.dim, self.lb, self.ub,
                      self.options, max_iters, self.sync_interval,
                      queue_in[i], queue_out[i], self.device)
            )
            processes.append(p)
            p.start()

        global_history = []

        # --- Main synchronization loop ---
        for iter_idx in range(max_iters):
            if (iter_idx + 1) % self.sync_interval == 0:
                # Collect best particles from all islands
                migrants = [q.get() for q in queue_out]

                # Select migrant based on strategy
                if self.migration_strategy == "best":
                    idx = int(torch.argmin(torch.tensor([c for c, _ in migrants])))
                    migrant = migrants[idx]
                else:  # random selection
                    import random
                    idx = random.randint(0, self.n_jobs - 1)
                    migrant = migrants[idx]

                # Broadcast migrant to all islands
                for q in queue_in:
                    q.put(migrant)

                # Save global best cost for history
                global_history.append(migrant[0])

        # --- Gather final results from all islands ---
        final_results = [q.get() for q in queue_out]
        best_idx = int(torch.argmin(torch.tensor([c for c, _ in final_results])))
        best_cost, best_pos = final_results[best_idx]

        # --- Wait for all processes to finish ---
        for p in processes:
            p.join()

        if return_history:
            return (best_cost, best_pos), global_history
        return (best_cost, best_pos)
