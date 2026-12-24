"""Action sampling from TouchWAM, expressed in Paidex's time convention."""
import torch
from functools import lru_cache
@lru_cache(maxsize=8)
def table(device):
    u = torch.linspace(1., 0., 1001, device="cpu", dtype=torch.float32)[:-1]
    q = 5*u/(1+4*u)
    step = 1000*q
    w = torch.exp(-2*((step-500)/1000)**2)
    w = w-w.min()
    w = w*(1000/w.sum())
    return q.to(device), w.to(device)
def sample(batch, device, dtype):
    q, w = table(device)
    idx = torch.randint(1000, (batch,), device=device)
    return (1-q[idx]).to(dtype), w[idx]
