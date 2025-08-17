def master(objective_fn, dim, lb, ub, options,
           sync_interval=5, migration_strategy="best", return_history=False):
    import time, math, numpy as np, random
    import multiprocessing as mp
    from queue import Empty
    from parallel.worker import worker  # importa la FUNZIONE, non il modulo

    total_sub_intervals = int(options.get("sub_intervals", 10))
    migration_topk = int(options.get("migration_topk", 1))
    max_time = float(options.get("max_time", 0.0))
    num_islands = int(options.get("n_jobs", 1))

    # memoria condivisa
    global_cost = mp.Value('f', float('inf'))
    global_position = mp.Array('f', dim)
    for i in range(dim):
        global_position[i] = 0.0

    migration_buffer = mp.Array('f', migration_topk * dim)
    migration_count = mp.Value('i', 0)

    lock = mp.Lock()
    report_queue = mp.Queue()

    processes = []
    for i in range(num_islands):
        p = mp.Process(
            target=worker,
            args=(i, objective_fn, dim, lb, ub, options,
                  global_cost, global_position,
                  migration_buffer, migration_count,
                  report_queue, sync_interval, lock)
        )
        p.start()
        processes.append(p)

    expected_syncs = int(math.ceil(total_sub_intervals / sync_interval))
    early_delta = float(options.get("early_stopping_delta", 1e-6))
    early_patience = int(options.get("early_stopping_patience", 5))
    patience_counter = 0
    prev_best_cost = float('inf')

    history = []
    start_time = time.time()

    try:
        for sync_round in range(expected_syncs):
            if max_time > 0 and (time.time() - start_time) > max_time:
                print("[MASTER] Tempo massimo raggiunto, stop.", flush=True)
                break

            local_reports = []
            t0_sync = time.time()

            while len(local_reports) < num_islands:
                try:
                    report = report_queue.get(timeout=5.0)
                    if report.get("stop") or report.get("done"):
                        continue
                    local_reports.append(report)
                except Empty:
                    print(f"[MASTER] Timeout: {len(local_reports)}/{num_islands} ricevuti", flush=True)
                    break

            if not local_reports:
                continue

            # selezione migranti
            candidates = [(float(r["cost"]), np.asarray(r["position"], dtype=np.float32))
                          for r in local_reports]

            if migration_strategy == "best":
                selected = sorted(candidates, key=lambda x: x[0])[:migration_topk]
            elif migration_strategy == "random":
                selected = random.sample(candidates, min(migration_topk, len(candidates)))
            elif migration_strategy == "ring":
                selected = []
                for idx, r in enumerate(local_reports):
                    next_idx = (idx + 1) % len(local_reports)
                    selected.append((r["cost"], r["position"]))
                selected = selected[:migration_topk]
            else:
                raise ValueError(f"Strategia migrazione sconosciuta: {migration_strategy}")

            best_cost, best_pos = min(selected, key=lambda x: x[0])

            with lock:
                if float(best_cost) < global_cost.value:
                    global_cost.value = float(best_cost)
                    for idx in range(dim):
                        global_position[idx] = float(best_pos[idx])
                migration_count.value = len(selected)
                for i_sel, pos in enumerate([p for _, p in selected]):
                    for d in range(dim):
                        migration_buffer[i_sel * dim + d] = float(pos[d])

            print(f"[MASTER] Sync {sync_round+1}/{expected_syncs} | Global Best: {global_cost.value:.6f} | Migrazione: {migration_count.value}", flush=True)

            history.append(float(global_cost.value))

            if abs(prev_best_cost - float(global_cost.value)) < early_delta:
                patience_counter += 1
            else:
                patience_counter = 0
                prev_best_cost = float(global_cost.value)

            if patience_counter >= early_patience:
                print(f"[MASTER] Early stopping (patience {patience_counter}).", flush=True)
                break

    finally:
        for _ in processes:
            report_queue.put({"stop": True})
        for p in processes:
            p.join(timeout=5)
            if p.is_alive():
                print(f"[MASTER] Forzo terminazione worker PID={p.pid}", flush=True)
                p.terminate()

    best_pos = np.frombuffer(global_position.get_obj(), dtype=np.float32).copy()
    if return_history:
        return float(global_cost.value), best_pos, history
    return float(global_cost.value), best_pos
