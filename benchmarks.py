import torch
import math

def sphere(x: torch.Tensor) -> torch.Tensor:
    return (x**2).sum(dim=1)

def rastrigin(x: torch.Tensor) -> torch.Tensor:
    return (x**2 - 10*torch.cos(2*math.pi*x) + 10).sum(dim=1)

def rosenbrock(x: torch.Tensor) -> torch.Tensor:
    return ((1 - x[:, :-1])**2 + 100 * (x[:, 1:] - x[:, :-1]**2)**2).sum(dim=1)

def ackley(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[1]
    sum1 = (x**2).sum(dim=1)
    sum2 = torch.cos(2 * math.pi * x).sum(dim=1)
    return -20 * torch.exp(-0.2 * torch.sqrt(sum1 / n)) - torch.exp(sum2 / n) + 20 + math.e

def griewank(x: torch.Tensor) -> torch.Tensor:
    sum_sq = (x**2).sum(dim=1) / 4000
    prod_cos = torch.prod(torch.cos(x / torch.sqrt(torch.arange(1, x.shape[1]+1, device=x.device, dtype=x.dtype))), dim=1)
    return sum_sq - prod_cos + 1
