# class_threshold.py
import torch

class ClassWiseThreshold:
    def __init__(self, num_classes, base_tau=0.95, ema=0.9, min_tau=0.7, device="cpu"):
        self.C = num_classes
        self.base_tau = base_tau
        self.ema = ema
        self.min_tau = min_tau
        self.device = device
        
        self.ema_conf = torch.zeros(self.C, device=device)

        self.tau = torch.full((self.C,), base_tau, device=device)
    
    @torch.no_grad()
    def update(self, probs, pseudo_labels):
        for c in range(self.C):
            mask = (pseudo_labels == c)
            if mask.any():
                avg_conf = probs[mask].mean()
                self.ema_conf[c] = self.ema * self.ema_conf[c] + (1.0 - self.ema) * avg_conf

                self.tau[c] = self.base_tau - self.alpha * (1.0 - self.ema_conf[c])
                self.tau[c] = torch.clamp(self.tau[c], min=self.min_tau, max=self.base_tau)
    
    def get(self, pseudo_labels):
        return self.tau[pseudo_labels]
