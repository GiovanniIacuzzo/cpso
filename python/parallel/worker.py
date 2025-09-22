import torch
from python.optimizer import CPSO

def worker_process(island_id, objective_fn, dim, lb, ub, options,
                   max_iters, sync_interval, queue_in, queue_out, device="cpu"):
    """
    Worker process for a single CPSO island (CPU version).

    Parameters
    ----------
    island_id : int
        Unique identifier for the island.
    objective_fn : callable
        Function to minimize. Accepts a tensor of shape (particles, dim).
    dim : int
        Dimensionality of the search space.
    lb, ub : float or array-like
        Lower and upper bounds of the search space.
    options : dict
        CPSO hyperparameters for this island.
    max_iters : int
        Number of iterations to run.
    sync_interval : int
        Interval at which particles are migrated to/from master.
    queue_in : mp.Queue
        Queue to receive migrant particles from master.
    queue_out : mp.Queue
        Queue to send best particle to master.
    device : str or torch.device
        Device for computation (default CPU).
    """
    options = options.copy()
    options["n_jobs"] = options.get("n_jobs", 1)

    # --- Initialize CPSO instance ---
    isl = CPSO(objective_fn, dim, lb, ub, options, device=device, island_id=island_id)

    # --- Main optimization loop ---
    for iter_idx in range(max_iters):
        isl.update(iter_idx, max_iters)

        # --- Particle migration every sync_interval iterations ---
        if (iter_idx + 1) % sync_interval == 0:
            # Send global best to master
            queue_out.put((isl.global_best_cost, isl.global_best_position.detach().cpu().numpy()))

            # Receive migrant particle from master
            best_cost, best_pos = queue_in.get()
            # Update island global best if migrant is better
            if best_cost < isl.global_best_cost:
                isl.global_best_cost = best_cost
                isl.global_best_position = torch.tensor(best_pos, device=isl.device)

    # --- Final output after all iterations ---
    queue_out.put((isl.global_best_cost, isl.global_best_position.detach().cpu().numpy()))


def worker_process_gpu(island_id, objective_fn, dim, lb, ub, options,
                       max_iters, sync_interval, queue_in, queue_out, device="cuda"):
    """
    Worker process for a single CPSO island (GPU version).

    This function is identical to `worker_process` but uses GPU for computations.

    Parameters
    ----------
    island_id : int
        Unique identifier for the island.
    objective_fn : callable
        Function to minimize. Accepts a tensor of shape (particles, dim).
    dim : int
        Dimensionality of the search space.
    lb, ub : float or array-like
        Lower and upper bounds of the search space.
    options : dict
        CPSO hyperparameters for this island.
    max_iters : int
        Number of iterations to run.
    sync_interval : int
        Interval at which particles are migrated to/from master.
    queue_in : mp.Queue
        Queue to receive migrant particles from master.
    queue_out : mp.Queue
        Queue to send best particle to master.
    device : str or torch.device
        Device for computation (default CUDA).
    """
    options = options.copy()
    options["n_jobs"] = options.get("n_jobs", 1)

    # --- Initialize CPSO on GPU ---
    isl = CPSO(objective_fn, dim, lb, ub, options, device=device, island_id=island_id)

    # --- Main optimization loop ---
    for iter_idx in range(max_iters):
        isl.update(iter_idx, max_iters)

        # --- Particle migration every sync_interval iterations ---
        if (iter_idx + 1) % sync_interval == 0:
            # Send global best to master (on CPU)
            queue_out.put((isl.global_best_cost, isl.global_best_position.detach().cpu().numpy()))

            # Receive migrant particle from master
            best_cost, best_pos = queue_in.get()
            # Update island global best if migrant is better
            if best_cost < isl.global_best_cost:
                isl.global_best_cost = best_cost
                isl.global_best_position = torch.tensor(best_pos, device=isl.device)

    # --- Final output after all iterations ---
    queue_out.put((isl.global_best_cost, isl.global_best_position.detach().cpu().numpy()))
