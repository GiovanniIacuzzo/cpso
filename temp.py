import torch
print(torch.backends.mps.is_available())   # True se MPS è pronto
print(torch.backends.mps.is_built())       # True se PyTorch è compilato con supporto MPS
