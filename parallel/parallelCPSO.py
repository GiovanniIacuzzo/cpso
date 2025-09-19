import torch
import torch.multiprocessing as mp
from parallel.worker import worker_process

class ParallelCPSO:
    def __init__(self, objective_fn, dim, lb, ub, options=None,
                 n_jobs=2, sync_interval=50, migration_strategy="best", device="cpu"):
        self.objective_fn = objective_fn
        self.dim = dim
        self.lb = lb
        self.ub = ub
        self.options = options if options else {}
        self.n_jobs = n_jobs
        self.sync_interval = sync_interval
        self.device = device
        self.options["n_jobs"] = self.n_jobs
        self.migration_strategy = migration_strategy

    def run(self, max_iters=100, return_history=True):
        queue_in = [mp.Queue() for _ in range(self.n_jobs)]
        queue_out = [mp.Queue() for _ in range(self.n_jobs)]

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
        for iter_idx in range(max_iters):
            if (iter_idx + 1) % self.sync_interval == 0:
                # raccoglie tutti i best dai worker
                migrants = [q.get() for q in queue_out]
                if self.migration_strategy == "best":
                    idx = int(torch.argmin(torch.tensor([c for c, _ in migrants])))
                    migrant = migrants[idx]
                else:
                    import random
                    idx = random.randint(0, self.n_jobs-1)
                    migrant = migrants[idx]

                # invia il migrante a tutti i worker
                for q in queue_in:
                    q.put(migrant)

                global_history.append(migrant[0])

        # raccogli risultati finali
        final_results = [q.get() for q in queue_out]
        best_idx = int(torch.argmin(torch.tensor([c for c, _ in final_results])))
        best_cost, best_pos = final_results[best_idx]

        for p in processes:
            p.join()

        if return_history:
            return (best_cost, best_pos), global_history
        return (best_cost, best_pos)