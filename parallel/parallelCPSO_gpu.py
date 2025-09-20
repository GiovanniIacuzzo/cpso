import torch
import torch.multiprocessing as mp
import time
from parallel.worker import worker_process_gpu

class ParallelCPSO_GPU:
    """
    Parallel Continuous Particle Swarm Optimization (CPSO) with GPU/CPU support.

    This class orchestrates multiple CPSO "islands" (processes) running in parallel.
    Islands periodically exchange particles according to a migration strategy
    to improve global convergence.

    Attributes
    ----------
    objective_fn : callable
        Function to minimize. Must accept a tensor of shape (particles, dim).
    dim : int
        Number of dimensions in the search space.
    lb, ub : float or array-like
        Lower and upper bounds of the search space.
    options : dict
        Dictionary with hyperparameters for each CPSO instance.
    n_jobs : int
        Number of parallel processes (islands).
    sync_interval : int
        Number of iterations between particle migration events.
    migration_strategy : str
        Strategy for selecting migrant particles ("best" or "random").
    device : torch.device
        Device used for computation (CPU, CUDA, MPS).
    """

    def __init__(self, objective_fn, dim, lb, ub, options=None,
                 n_jobs=2, sync_interval=50, migration_strategy="best", device=None):
        """
        Initialize the Parallel CPSO.

        Parameters
        ----------
        objective_fn : callable
            Objective function to minimize.
        dim : int
            Dimensionality of the search space.
        lb : float or array-like
            Lower bounds.
        ub : float or array-like
            Upper bounds.
        options : dict, optional
            CPSO hyperparameters for each island.
        n_jobs : int, optional
            Number of parallel islands, default is 2.
        sync_interval : int, optional
            Iterations between migration events, default is 50.
        migration_strategy : str, optional
            "best" for migrating the best particle, "random" for a random particle.
        device : str or torch.device, optional
            Device for computation. Auto-detects CUDA/MPS/CPU if None.
        """
        self.objective_fn = objective_fn
        self.dim = dim
        self.lb = lb
        self.ub = ub
        self.options = options.copy() if options else {}
        self.n_jobs = n_jobs
        self.sync_interval = sync_interval
        self.migration_strategy = migration_strategy

        # --- Device detection ---
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        # Set number of jobs in options to pass to each worker
        self.options["n_jobs"] = self.n_jobs
        # print(f"[ParallelCPSO_GPU] Using device: {self.device}")

    def run(self, max_iters=100, return_history=True):
        """
        Run the parallel CPSO optimization.

        Parameters
        ----------
        max_iters : int, optional
            Maximum number of iterations per island, default 100.
        return_history : bool, optional
            Whether to return the history of global best costs at each migration.

        Returns
        -------
        tuple
            If return_history is True: ((best_cost, best_pos), global_history, elapsed_time)
            If return_history is False: ((best_cost, best_pos), elapsed_time)
        """
        # --- Create inter-process communication queues ---
        queue_in = [mp.Queue() for _ in range(self.n_jobs)]
        queue_out = [mp.Queue() for _ in range(self.n_jobs)]

        # --- Launch worker processes ---
        processes = []
        for i in range(self.n_jobs):
            p = mp.Process(
                target=worker_process_gpu,
                args=(i, self.objective_fn, self.dim, self.lb, self.ub,
                      self.options, max_iters, self.sync_interval,
                      queue_in[i], queue_out[i], self.device)
            )
            processes.append(p)
            p.start()

        global_history = []

        print(f"Running with {self.n_jobs} jobs and particles per island: {self.options.get('particles')}")

        t0 = time.time()

        # --- Main synchronization loop ---
        for iter_idx in range(max_iters):
            if (iter_idx + 1) % self.sync_interval == 0:
                # Collect migrants from all islands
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

        # --- Wait for all processes to finish ---
        for p in processes:
            p.join()

        t1 = time.time()
        elapsed = t1 - t0
        print(f"Parallel CPSO ({self.n_jobs} jobs) completed in {elapsed:.2f} seconds")

        # --- Gather final results ---
        final_results = [q.get() for q in queue_out]
        best_idx = int(torch.argmin(torch.tensor([c for c, _ in final_results])))
        best_cost, best_pos = final_results[best_idx]

        if return_history:
            return (best_cost, best_pos), global_history, elapsed
        return (best_cost, best_pos), elapsed
