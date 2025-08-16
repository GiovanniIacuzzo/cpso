from parallel.master import master
import benchmarks

def objective_factory(island_id, options):
    def fn(x):
        return benchmarks.rastrigin(x)
    return fn

if __name__ == "__main__":
    options = {
        "particles": 40,
        "sub_intervals": 100,
        "n_jobs": 4,   # 4 isole in parallelo
        "verbose": 1
    }
    best_cost, best_pos = master(objective_factory, dim=3, lb=-5.12, ub=5.12, options=options, sync_interval=5)
    print("Best cost:", best_cost)
    print("Best pos:", best_pos[:3])
