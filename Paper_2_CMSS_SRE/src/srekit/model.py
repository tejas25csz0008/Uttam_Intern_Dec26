"""Phase 3: LayoutLMv3 encoder, 7-way classifier and the two MLP heads."""
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from .config import *


def mlp(i, h, o): return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


def checkpoint_layers(layers):
    """Per-layer gradient checkpointing. transformers 5 has no built-in support for LayoutLMv3, so it is done here."""
    for lay in layers:
        def fwd(*a, _f=lay.forward, _l=lay, **k):
            if _l.training and torch.is_grad_enabled(): return checkpoint(_f, *a, use_reentrant=False, **k)
            return _f(*a, **k)
        lay.forward = fwd


class SREModel(nn.Module):
    def __init__(self, cfg, pretrained=True):
        super().__init__()
        from transformers import AutoConfig, LayoutLMv3Model
        if pretrained:
            self.backbone = LayoutLMv3Model.from_pretrained(cfg.model_name, revision=cfg.model_rev)
        else:                                   # weights come from one of our own checkpoints
            self.backbone = LayoutLMv3Model(AutoConfig.from_pretrained(cfg.model_name, revision=cfg.model_rev))
        self.backbone = self.backbone.float()
        if cfg.grad_ckpt: checkpoint_layers(self.backbone.encoder.layer)
        H = self.backbone.config.hidden_size
        self.drop = nn.Dropout(cfg.dropout)
        self.proj = mlp(H, H, cfg.proj_dim)          # Phi_pro: token embedding z
        self.classifier = nn.Linear(cfg.proj_dim, C) # Phi_cls on z, as in Algorithm 1 line 4
        self.proj_rep = mlp(cfg.proj_dim, cfg.proj_dim, cfg.proj_dim)   # 'another projection head' (Eq. 14)
        self.proj_cls = mlp(C, cfg.proj_dim, cfg.proj_dim)   # the same for class embeddings (Eq. 15)
        nn.init.zeros_(self.classifier.bias)

        self.mid = None
        self.backbone.encoder.layer[cfg.mid_layer - 1].register_forward_hook(self._keep)

    def _keep(self, mod, args, out):
        if not torch.is_grad_enabled(): self.mid = out[0] if isinstance(out, tuple) else out

    def forward(self, b):
        """Returns float32 (h, logits, z) for the first sub-word of every original word."""
        o = self.backbone(input_ids=b["input_ids"], attention_mask=b["attention_mask"], bbox=b["bbox"],
                          pixel_values=b["pixel_values"]).last_hidden_state
        h = o[b["win"], b["pos"]]                    # text positions come first, image patches after them
        z = self.proj(self.drop(h))
        return h.float(), self.classifier(z).float(), z.float()


def param_groups(model, wd):
    dec, no = [], []
    for n, p in model.named_parameters():
        (no if p.ndim < 2 or "norm" in n.lower() else dec).append(p)
    return [dict(params=dec, weight_decay=wd), dict(params=no, weight_decay=0.0)]
