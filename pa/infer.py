"""Inference helpers for demos: load a trained run and predict every frame of a game."""
from __future__ import annotations

import json

import numpy as np
import torch

from pa.models.net import AnticipationNet
from pa.paths import RUNS


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")


def load_run(name: str, dev=None) -> AnticipationNet:
    args = json.load(open(RUNS / name / "metrics.json"))["args"]
    m = AnticipationNet(args["variant"], T=args["T"], trunk=args["trunk"], pretrained=False, pool=args.get("pool", "flatten"),
                       aux=None if args.get("aux", -1) < 0 else bool(args["aux"]))
    m.load_state_dict(torch.load(RUNS / name / "model.pt", map_location="cpu"))
    return m.to(dev or device()).eval()


@torch.no_grad()
def predict_frames(model: AnticipationNet, frames: np.ndarray, rule_feats: np.ndarray, dev=None) -> np.ndarray:
    """frames uint8 [n, H, W, 3] of one game -> probs [n, 2, 8]; frame t uses only frames <= t."""
    dev = dev or next(model.parameters()).device
    T, n = model.T, len(frames)
    padded = np.concatenate([np.repeat(frames[:1], T - 1, 0), frames])  # history before t=0 = first frame
    x = torch.from_numpy(padded)[None].to(dev)
    r = torch.from_numpy(rule_feats)[None].to(dev)
    logits, _ = model(x, r)
    return logits[0].float().softmax(-1).cpu().numpy()  # [n, 2, 8]
