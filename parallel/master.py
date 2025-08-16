import time
import math
from parallel.worker import worker
import numpy as np
import multiprocessing as mp
from queue import Empty

def master(objective_factory, dim, lb, ub, options, sync_interval=5):
    """
    Master process che coordina le isole.
    :param objective_factory: funzione che crea la funzione obiettivo (picklable).
    :param dim: dimensione del problema
    :param lb: lower bound (scalare o lista)
    :param ub: upper bound (scalare o lista)
    :param options: dizionario di parametri CPSO
    :param sync_interval: ogni quanti step sincronizzare i worker
    """
    total_sub_intervals = int(options.get("sub_intervals", 10))
    migration_topk = int(options.get("migration_topk", 1))
    max_time = float(options.get("max_time", 0.0))  # 0 = no limit
    num_islands = int(options.get("n_jobs", 1))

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
            args=(i, objective_factory, dim, lb, ub, options,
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

    start_time = time.time()

    try:
        for sync_round in range(expected_syncs):
            if max_time > 0 and (time.time() - start_time) > max_time:
                print("[MASTER] Tempo massimo raggiunto, stop.", flush=True)
                break

            local_reports = []
            t0_sync = time.time()

            # attende report da tutti i worker
            while len(local_reports) < num_islands:
                try:
                    report = report_queue.get(timeout=5.0)
                    if report.get("stop") or report.get("done"):
                        continue
                    local_reports.append(report)
                except Empty:
                    elapsed_sync = time.time() - t0_sync
                    print(f"[MASTER] In attesa report... {len(local_reports)}/{num_islands} (elapsed {elapsed_sync:.1f}s)", flush=True)

            # Migrazione
            candidates = sorted(
                [(float(r["cost"]), np.asarray(r["position"], dtype=np.float32)) for r in local_reports],
                key=lambda x: x[0]
            )
            selected = candidates[:migration_topk]
            best_cost, best_pos = selected[0]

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

            # Early stopping
            if abs(prev_best_cost - float(global_cost.value)) < early_delta:
                patience_counter += 1
            else:
                patience_counter = 0
                prev_best_cost = float(global_cost.value)

            if patience_counter >= early_patience:
                print(f"[MASTER] Convergenza raggiunta (patience {patience_counter}). Stop.", flush=True)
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
    return float(global_cost.value), best_pos


def master_with_history(objective_factory, dim, lb, ub, options, sync_interval=5):
    """
    Versione di master che ritorna anche la storia del global best cost.
    """
    import time, math
    import numpy as np
    from queue import Empty
    import multiprocessing as mp

    total_sub_intervals = int(options.get("sub_intervals", 10))
    migration_topk = int(options.get("migration_topk", 1))
    max_time = float(options.get("max_time", 0.0))
    num_islands = int(options.get("n_jobs", 1))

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
            args=(i, objective_factory, dim, lb, ub, options,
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
                    elapsed_sync = time.time() - t0_sync
                    print(f"[MASTER] In attesa report... {len(local_reports)}/{num_islands} (elapsed {elapsed_sync:.1f}s)", flush=True)

            candidates = sorted(
                [(float(r["cost"]), np.asarray(r["position"], dtype=np.float32)) for r in local_reports],
                key=lambda x: x[0]
            )
            selected = candidates[:migration_topk]
            best_cost, best_pos = selected[0]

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

            # registra l'andamento
            history.append(float(global_cost.value))

            if abs(prev_best_cost - float(global_cost.value)) < early_delta:
                patience_counter += 1
            else:
                patience_counter = 0
                prev_best_cost = float(global_cost.value)

            if patience_counter >= early_patience:
                print(f"[MASTER] Convergenza raggiunta (patience {patience_counter}). Stop.", flush=True)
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
    return float(global_cost.value), best_pos, history
