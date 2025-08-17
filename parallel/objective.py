def make_objective_factory(obj_fn):
    """
    Ritorna una factory picklable per multiprocessing.
    """
    def factory(island_id, options):
        return obj_fn
    return factory
