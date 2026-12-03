"""CNN-GRU partner-anticipation model with optional rule conditioning.

frames t-T+1..t -> ResNet-18 (ImageNet) -> 1x1 conv + flatten -> GRU -> [FiLM(rule embedding)] -> MLP
-> logits for each chef's next subgoal. An auxiliary state head (held objects, pots) feeds the
rule-consistency loss during training only.

Variants (same backbone and head everywhere):
    vision  no rules anywhere
    film    C1: FiLM with the recipe-set embedding
    cons    C2: auxiliary state head + rule-consistency loss (rules used only in the loss)
    rule    C1 + C2
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from pa.data.events import HELD, SUBGOALS
from pa.data.rules import MAX_POTS, N_POT_CLASSES, feasibility

N_CLASSES = len(SUBGOALS)
N_HELD = len(HELD)
VARIANTS = ("vision", "film", "cons", "rule")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class RecipeSetEncoder(nn.Module):
    """DeepSets over the ordered recipes: phi per recipe, masked mean, rho -> (gamma, beta)."""

    def __init__(self, d: int, h: int = 64):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(4, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.rho = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 2 * d))
        nn.init.zeros_(self.rho[-1].weight)  # start as the identity FiLM
        nn.init.zeros_(self.rho[-1].bias)

    def forward(self, rule_feats: torch.Tensor):
        # rule_feats [B, 9, 5] = [n_onion/3, n_tomato/3, in_orders, in_bonus, value]
        mask = rule_feats[..., 2:3]
        x = torch.cat([rule_feats[..., :2], rule_feats[..., 3:]], -1)
        pooled = (self.phi(x) * mask).sum(1) / mask.sum(1).clamp(min=1)
        dgamma, beta = self.rho(pooled).chunk(2, -1)
        return 1 + dgamma, beta


class AvgMaxPool(nn.Module):
    def forward(self, x):
        return torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1)


class AnticipationNet(nn.Module):
    def __init__(self, variant: str = "rule", T: int = 8, d: int = 256, trunk: str = "layer3", pretrained: bool = True,
                 freeze_stem: bool = True, amp: bool = True, pool: str = "flatten", aux: bool | None = None):
        super().__init__()
        assert variant in VARIANTS
        self.variant, self.T = variant, T
        self.use_film = variant in ("film", "rule")
        self.use_cons = variant in ("cons", "rule")
        # auxiliary state head: always needed by the consistency loss; aux=True trains it in every variant so
        # that the rule/no-rule comparison does not also differ in extra state supervision
        self.use_aux = self.use_cons if aux is None else (aux or self.use_cons)
        r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        layers = [r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3]
        ch, hw = 256, (5, 13)  # layer3 on a 75x195 frame: one cell per kitchen tile
        if trunk == "layer4":
            layers.append(r.layer4)
            ch, hw = 512, (3, 7)
        self.backbone = nn.Sequential(*layers)
        # conv1 + bn1 + layer1 keep their ImageNet weights (generic edge/colour filters); ~1.7x faster training
        self.frozen = nn.ModuleList(layers[:5]) if freeze_stem else nn.ModuleList()
        for p in self.frozen.parameters():
            p.requires_grad = False
        self.amp = amp
        if pool == "flatten":  # keeps where things are in the frame
            self.reduce = nn.Sequential(nn.Conv2d(ch, 32, 1), nn.BatchNorm2d(32), nn.ReLU())
            self.proj = nn.Sequential(nn.Flatten(), nn.Linear(32 * hw[0] * hw[1], d), nn.ReLU())
        else:  # "pool": translation-invariant average + max pooling (layer3 units already see the whole frame)
            self.reduce = nn.Sequential(nn.Conv2d(ch, 128, 1), nn.BatchNorm2d(128), nn.ReLU())
            self.proj = nn.Sequential(AvgMaxPool(), nn.Linear(256, d), nn.ReLU())
        self.gru = nn.GRU(d, d, batch_first=True)
        self.rules = RecipeSetEncoder(d) if self.use_film else None
        self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(0.1), nn.Linear(d, 2 * N_CLASSES))
        if self.use_aux:
            self.aux_held = nn.Linear(d, 2 * N_HELD)
            self.aux_pots = nn.Linear(d, MAX_POTS * N_POT_CLASSES)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def train(self, mode: bool = True):
        super().train(mode)
        self.frozen.eval()  # frozen BatchNorms keep their ImageNet statistics
        return self

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        """frames uint8 [B, N, H, W, 3] -> [B, N, d]"""
        B, N = frames.shape[:2]
        x = frames.flatten(0, 1).permute(0, 3, 1, 2).contiguous().float().div(255)
        x = (x - self.mean) / self.std
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=self.amp and x.device.type in ("mps", "cuda")):
            x = self.proj(self.reduce(self.backbone(x)))
        return x.float().view(B, N, -1)

    def temporal(self, frames: torch.Tensor) -> torch.Tensor:
        """frames [B, L+T-1, H, W, 3] -> visual-history state h [B, L, d] (position j sees frames j..j+T-1)."""
        B = frames.shape[0]
        L = frames.shape[1] - self.T + 1
        f = self.encode(frames)
        win = f.unfold(1, self.T, 1).permute(0, 1, 3, 2)  # [B, L, T, d]
        _, h = self.gru(win.flatten(0, 1))
        return h[-1].view(B, L, -1)

    def heads(self, h: torch.Tensor, rule_feats: torch.Tensor):
        """h [B, L, d] -> logits [B, L, 2, 8], aux. The state head reads h before FiLM (pixels only)."""
        B, L = h.shape[:2]
        aux = {}
        if self.use_aux:
            aux["held"] = self.aux_held(h).view(B, L, 2, N_HELD)
            aux["pots"] = self.aux_pots(h).view(B, L, MAX_POTS, N_POT_CLASSES)
        if self.use_film:
            gamma, beta = self.rules(rule_feats)
            h = gamma[:, None] * h + beta[:, None]
        logits = self.head(h).view(B, L, 2, N_CLASSES)
        return logits, aux

    def forward(self, frames: torch.Tensor, rule_feats: torch.Tensor):
        return self.heads(self.temporal(frames), rule_feats)


def feasibility_from_aux(aux: dict, rule_mats: torch.Tensor, use_rules: bool = True) -> torch.Tensor:
    """Soft feasibility [B, L, 2, 8] from predicted state and the (true) rules."""
    held = aux["held"].float().softmax(-1)  # [B, L, 2, 5]
    pots = aux["pots"].float().softmax(-1)[:, :, None].expand(-1, -1, 2, -1, -1)  # [B, L, 2, P, 13]
    R = rule_mats[:, None, None].expand(-1, held.shape[1], 2, -1, -1)  # [B, L, 2, 13, 3]
    return feasibility(held, pots, R, use_rules)


def losses(model: AnticipationNet, logits, aux, batch, lam_aux: float = 0.5, lam_cons: float = 0.5) -> dict:
    labels = batch["labels"]  # [B, L, 2]
    valid = labels >= 0
    logits = logits.float()
    out = {"ce": F.cross_entropy(logits[valid], labels[valid])}
    total = out["ce"]
    if model.use_aux:
        pv = batch["pos_valid"][:, :, None].expand_as(labels)
        out["aux_held"] = F.cross_entropy(aux["held"].float()[pv], batch["held"][pv])
        pots_valid = batch["pos_valid"]
        out["aux_pots"] = F.cross_entropy(aux["pots"].float()[pots_valid].flatten(0, 1), batch["pots"][pots_valid].flatten())
        total = total + lam_aux * (out["aux_held"] + out["aux_pots"])
    if model.use_cons:
        Fe = feasibility_from_aux(aux, batch["rule_mats"])
        p = logits.softmax(-1)
        out["cons"] = -torch.log((p * Fe).sum(-1).clamp(min=1e-6))[valid].mean()
        total = total + lam_cons * out["cons"]
    out["total"] = total
    return out
