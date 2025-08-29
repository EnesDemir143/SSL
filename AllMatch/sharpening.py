import torch

def sharpen_binary(p: torch.Tensor, T: float = 0.5):
    p = p.clamp(1e-6, 1-1e-6)
    pT = p.pow(1.0 / T)
    qT = (1 - p).pow(1.0 / T)
    return pT / (pT + qT)