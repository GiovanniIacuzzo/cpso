from optimizer import CPSO
import torch
import traceback
import numpy as np

def worker(island_id, objective_factory, dim, lb, ub, options,
           global_cost, global_position, migration_buffer, migration_count,
           report_queue, sync_interval, lock):
    try:
        print(f"[WORKER {island_id}] Avviato", flush=True)

        objective_fn = objective_factory(island_id, options)

        device = options.get("device", "cpu")
        cpso = CPSO(objective_fn, dim, lb, ub, options, device, island_id=island_id, lock=lock)

        total_iters = int(options.get("sub_intervals", 10))
        for iter_idx in range(total_iters):
            cpso._update(iter_idx, total_iters)

            if (iter_idx + 1) % sync_interval == 0 or iter_idx == total_iters - 1:
                try:
                    report_queue.put({
                        "island": island_id,
                        "cost": float(cpso.global_best_cost),
                        "position": cpso.global_best_position.detach().cpu().numpy()
                    })
                except Exception:
                    cpso._log("Impossibile inviare report al master.", level=1)

                with lock:
                    k = int(migration_count.value)
                    if k > 0:
                        mig = np.frombuffer(migration_buffer.get_obj(), dtype=np.float32).copy()
                        candidates = []
                        for i_m in range(k):
                            pos = mig[i_m * dim:(i_m + 1) * dim]
                            candidates.append(torch.tensor(pos, device=cpso.device))

                if k > 0:
                    cand_stack = torch.stack(candidates, dim=0)
                    cand_costs = cpso.evaluate_population(cand_stack)

                    for c_idx in range(cand_stack.shape[0]):
                        worst_idx = torch.argmax(cpso.best_costs)
                        cpso.positions[worst_idx] = cand_stack[c_idx].clone()
                        cpso.costs[worst_idx] = cand_costs[c_idx]
                        if cpso.costs[worst_idx] < cpso.best_costs[worst_idx]:
                            cpso.best_positions[worst_idx] = cpso.positions[worst_idx].clone()
                            cpso.best_costs[worst_idx] = cpso.costs[worst_idx]

                    min_cost, min_idx = torch.min(cpso.costs, 0)
                    if float(min_cost.item()) < cpso.global_best_cost:
                        cpso.global_best_cost = float(min_cost.item())
                        cpso.global_best_position = cpso.positions[min_idx].clone()

        report_queue.put({"island": island_id, "done": True})

    except Exception as e:
        tb = traceback.format_exc()
        print(f"[WORKER {island_id}] Crash: {e}\n{tb}", flush=True)
        try:
            report_queue.put({"island": island_id, "done": True})
        except Exception:
            pass
    finally:
        print(f"[WORKER {island_id}] Terminato", flush=True)
