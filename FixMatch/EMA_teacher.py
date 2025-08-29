import copy
import torch
import sys
sys.path.append('..')
from FetureExtract.utils_feature import extract_feature_tensor

class EMATeacher:
    def __init__(self, student_backbone, student_head, ema_decay=0.999, device=None):
        self.ema_decay = ema_decay
        self.teacher_backbone = copy.deepcopy(student_backbone)
        self.teacher_head = copy.deepcopy(student_head)
        if device is not None:
            self.teacher_backbone.to(device)
            self.teacher_head.to(device)

        for p in self.teacher_backbone.parameters():
            p.requires_grad = False
        for p in self.teacher_head.parameters():
            p.requires_grad = False

        self.teacher_backbone.eval()
        self.teacher_head.eval()

    @torch.no_grad()
    def update(self, student_backbone, student_head):
        d = self.ema_decay
        t_sd = self.teacher_backbone.state_dict()
        s_sd = student_backbone.state_dict()
        for k in t_sd.keys():
            t = t_sd[k]
            s = s_sd[k]
            if torch.is_floating_point(t):
                t.mul_(d).add_(s, alpha=1.0 - d)
            else:
                t.copy_(s)
        self.teacher_backbone.load_state_dict(t_sd)

        t_sd = self.teacher_head.state_dict()
        s_sd = student_head.state_dict()
        for k in t_sd.keys():
            t = t_sd[k]; s = s_sd[k]
            if torch.is_floating_point(t):
                t.mul_(d).add_(s, alpha=1.0 - d)
            else:
                t.copy_(s)
        self.teacher_head.load_state_dict(t_sd)

    @torch.no_grad()
    def predict(self, x):
        feats = self.teacher_backbone(x)
        f = extract_feature_tensor(feats)
        return self.teacher_head(f)
