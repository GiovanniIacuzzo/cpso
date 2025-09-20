import torch
import torch.multiprocessing as mp
import time
from parallel.worker import worker_process_gpu

class ParallelCPSO_GPU:
    def __init__(self, objective_fn, dim, lb, ub, options=None,
                 n_jobs=2, sync_interval=50, migration_strategy="best", device=None):
        self.objective_fn = objective_fn
        self.dim = dim
        self.lb = lb
        self.ub = ub
        self.options = options.copy() if options else {}
        self.n_jobs = n_jobs
        self.sync_interval = sync_interval
        self.migration_strategy = migration_strategy

        # Rileva automaticamente il device
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        self.options["n_jobs"] = self.n_jobs
        # print(f"[ParallelCPSO_GPU] Using device: {self.device}")

    def run(self, max_iters=100, return_history=True):
        queue_in = [mp.Queue() for _ in range(self.n_jobs)]
        queue_out = [mp.Queue() for _ in range(self.n_jobs)]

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

        print(f"Sto eseguendo con {self.n_jobs} job con particelle: {self.options.get('particles')}")

        t0 = time.time()

        for iter_idx in range(max_iters):
            if (iter_idx + 1) % self.sync_interval == 0:
                migrants = [q.get() for q in queue_out]

                if self.migration_strategy == "best":
                    idx = int(torch.argmin(torch.tensor([c for c, _ in migrants])))
                    migrant = migrants[idx]
                else:
                    import random
                    idx = random.randint(0, self.n_jobs-1)
                    migrant = migrants[idx]

                for q in queue_in:
                    q.put(migrant)

                global_history.append(migrant[0])

        for p in processes:
            p.join()
        t1 = time.time()
        elapsed = t1 - t0
        print(f"Con n_job: {self.n_jobs}, impiego un tempo di {elapsed:.2f} secondi")

        # Risultati finali
        final_results = [q.get() for q in queue_out]
        best_idx = int(torch.argmin(torch.tensor([c for c, _ in final_results])))
        best_cost, best_pos = final_results[best_idx]

        if return_history:
            return (best_cost, best_pos), global_history, elapsed
        return (best_cost, best_pos), elapsed