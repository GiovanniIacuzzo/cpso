"""Serial continuous particle swarm optimization."""
from importlib.metadata import version

from ._solver import Result, minimize

__version__ = version("myCPSO")
__all__ = ["Result", "minimize", "__version__"]
