import torch
from optimizer import CPSO

def worker_process(island_id, objective_fn, dim, lb, ub, options,
                   max_iters, sync_interval, queue_in, queue_out, device="cpu"):
    options = options.copy()
    options["n_jobs"] = options.get("n_jobs", 1)
    isl = CPSO(objective_fn, dim, lb, ub, options, device=device, island_id=island_id)

    for iter_idx in range(max_iters):
        isl.update(iter_idx, max_iters)

        # Ogni sync_interval migrazione
        if (iter_idx + 1) % sync_interval == 0:
            # manda il global best al master
            queue_out.put((isl.global_best_cost, isl.global_best_position.detach().cpu().numpy()))
            # riceve il migrante
            best_cost, best_pos = queue_in.get()
            if best_cost < isl.global_best_cost:
                isl.global_best_cost = best_cost
                isl.global_best_position = torch.tensor(best_pos, device=isl.device)

    # output finale
    queue_out.put((isl.global_best_cost, isl.global_best_position.detach().cpu().numpy()))

def worker_process_gpu(island_id, objective_fn, dim, lb, ub, options,
                       max_iters, sync_interval, queue_in, queue_out, device="cuda"):
    options = options.copy()
    options["n_jobs"] = options.get("n_jobs", 1)

    # CPSO su GPU
    isl = CPSO(objective_fn, dim, lb, ub, options, device=device, island_id=island_id)

    for iter_idx in range(max_iters):
        isl.update(iter_idx, max_iters)

        # Migrazione ogni sync_interval
        if (iter_idx + 1) % sync_interval == 0:
            # Invia solo il best globale al master (CPU)
            queue_out.put((isl.global_best_cost, isl.global_best_position.detach().cpu().numpy()))
            # Ricevi il migrante dal master
            best_cost, best_pos = queue_in.get()
            if best_cost < isl.global_best_cost:
                isl.global_best_cost = best_cost
                isl.global_best_position = torch.tensor(best_pos, device=isl.device)

    # Risultato finale
    queue_out.put((isl.global_best_cost, isl.global_best_position.detach().cpu().numpy()))
