from optimizer import CPSO

def worker(island_id, objective_fn, dim, lb, ub, options,
           global_cost, global_position,
           migration_buffer, migration_count,
           report_queue, sync_interval, lock):
    import numpy as np
    import torch

    local_options = options.copy()
    local_options["seed"] = int(options.get("seed", 42)) + int(island_id)
    device = options.get("device", "cpu")

    opt = CPSO(
        objective_fn=objective_fn,
        dim=dim, lb=lb, ub=ub,
        options=local_options,
        device=device,
        island_id=island_id,
        lock=lock
    )

    total_iters = int(local_options.get("sub_intervals", 100))

    for iter_idx in range(total_iters):
        opt.update(iter_idx, total_iters)

        if (iter_idx + 1) % sync_interval == 0 or iter_idx == total_iters - 1:
            report_queue.put({
                "island": island_id,
                "cost": float(opt.global_best_cost),
                "position": opt.global_best_position.detach().cpu().numpy().tolist()
            })

            # leggi migranti
            k = int(migration_count.value)
            if k > 0:
                mig = np.frombuffer(migration_buffer.get_obj(), dtype=np.float32).copy()
                candidates = []
                for i_m in range(k):
                    pos = mig[i_m * dim:(i_m + 1) * dim]
                    candidates.append(torch.tensor(pos, device=opt.device))

                if candidates:
                    cand_stack = torch.stack(candidates, dim=0)
                    cand_costs = opt.evaluate_population(cand_stack)
                    for c_idx in range(cand_stack.shape[0]):
                        worst_idx = torch.argmax(opt.best_costs)
                        opt.positions[worst_idx] = cand_stack[c_idx].clone()
                        opt.costs[worst_idx] = cand_costs[c_idx]
                        if opt.costs[worst_idx] < opt.best_costs[worst_idx]:
                            opt.best_positions[worst_idx] = opt.positions[worst_idx].clone()
                            opt.best_costs[worst_idx] = opt.costs[worst_idx]

                    min_cost, min_idx = torch.min(opt.costs, 0)
                    if float(min_cost.item()) < opt.global_best_cost:
                        opt.global_best_cost = float(min_cost.item())
                        opt.global_best_position = opt.positions[min_idx].clone()

    report_queue.put({"island": island_id, "done": True})
