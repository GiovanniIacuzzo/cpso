import benchmarks
def objective_factory(island_id, options):
    def fn(x):
        return benchmarks.rastrigin(x)
    return fn