from optimizer import CPSO
import benchmarks

def run_test(obj_fn, name, dim=3, lb=-5.0, ub=5.0):
    opt = CPSO(
        objective_fn=obj_fn,
        dim=dim, lb=lb, ub=ub,
        options={"particles": 50, "sub_intervals": 200, "verbose": 1, "dt": 3.0},
        device="cpu"
    )
    best_cost, best_pos = opt.run()
    print(f"Benchmark: {name}")
    print(f"  ➡ Best cost = {best_cost:.6f}")
    print(f"  ➡ Best pos  = {best_pos[:3]}")  # stampa solo i primi 3 valori

if __name__ == "__main__":
    run_test(benchmarks.sphere, "Sphere", dim=3, lb=-5, ub=5)
    run_test(benchmarks.rastrigin, "Rastrigin", dim=3, lb=-5.12, ub=5.12)
    run_test(benchmarks.rosenbrock, "Rosenbrock", dim=3, lb=-5, ub=10)
