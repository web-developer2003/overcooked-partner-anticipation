"""Train one model variant on one fold and seed, then write test predictions and metrics.

    python -m pa.train --fold 0 --variant rule --seed 0
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from pa.data.dataset import ChunkDataset
from pa.data.load import kitchen_grids
from pa.data.rules import pot_positions
from pa.data.rules import derangement
from pa.data.splits import fold_masks, pair_split
from pa.evaluate import metrics
from pa.models.net import AnticipationNet, feasibility_from_aux, losses
from pa.paths import CACHE, RUNS


def load_cache():
    index = pd.read_parquet(CACHE / "index.parquet")
    frames = np.load(CACHE / "frames.npy", mmap_mode="r")
    rules = np.load(CACHE / "rules.npz")
    return index, frames, rules["features"], rules["matrices"]


def get_assign(index: pd.DataFrame) -> dict:
    """The one pair split used by every run."""
    return pair_split(index.drop_duplicates("game")[["pair", "layout"]])


def to_device(b: dict, device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in b.items()}


@torch.no_grad()
def predict(model, ds, device, batch_size=4, shuffle_map: dict | None = None) -> dict[str, dict]:
    """Predictions for every labelled (row, chef) of a dataset, from one encoder pass.

    Returns {"plain": ...} plus "shuf" (FiLM variants, rules replaced via shuffle_map) and "mask"
    (consistency variants: test-time masking with the predicted state and the true rules).
    """
    model.eval()
    kinds = ["plain"] + (["shuf"] if model.use_film and shuffle_map else []) + (["mask"] if model.use_cons else [])
    shuf_feats = None
    if "shuf" in kinds:
        src = np.array([shuffle_map[i] for i in range(len(ds.rule_feats))])
        shuf_feats = torch.from_numpy(ds.rule_feats[src]).to(device)
    out = {k: {f: [] for f in ("probs", "row", "chef", "label", "lead")} for k in kinds}
    for b in DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0):
        rule_ids = b.pop("rule_id")
        b = to_device(b, device)
        h = model.temporal(b["frames"])
        logits, aux = model.heads(h, b["rule_feats"])
        probs = {"plain": logits.float().softmax(-1)}
        if "mask" in kinds:
            p = probs["plain"] * feasibility_from_aux(aux, b["rule_mats"])
            probs["mask"] = p / p.sum(-1, keepdim=True).clamp(min=1e-8)
        if "shuf" in kinds:
            probs["shuf"] = model.heads(h, shuf_feats[rule_ids.to(device)])[0].float().softmax(-1)
        valid = b["labels"] >= 0
        chef = torch.arange(2, device=device).expand_as(b["labels"])
        for k in kinds:
            out[k]["probs"].append(probs[k][valid].cpu())
            out[k]["row"].append(b["row"][:, :, None].expand_as(b["labels"])[valid].cpu())
            out[k]["chef"].append(chef[valid].cpu())
            out[k]["label"].append(b["labels"][valid].cpu())
            out[k]["lead"].append(b["lead"][valid].cpu())
    return {k: {f: torch.cat(v).numpy() for f, v in d.items()} for k, d in out.items()}


def add_meta(p: dict, index: pd.DataFrame) -> dict:
    p["game"] = index["game"].to_numpy()[p["row"]]
    p["layout"] = index["layout"].to_numpy()[p["row"]]
    p["step"] = index["step"].to_numpy()[p["row"]]
    return p


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0, help="-1 = every kitchen seen")
    ap.add_argument("--variant", default="rule", choices=["vision", "film", "cons", "rule"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--L", type=int, default=40)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--backbone_lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--trunk", default="layer3", choices=["layer3", "layer4"])
    ap.add_argument("--lam_aux", type=float, default=0.5)
    ap.add_argument("--lam_cons", type=float, default=0.5)
    ap.add_argument("--max_steps_per_epoch", type=int, default=0, help="0 = full epoch")
    ap.add_argument("--name", default=None)
    ap.add_argument("--save_model", action="store_true")
    ap.add_argument("--no_freeze", action="store_true")
    ap.add_argument("--aug", type=int, default=1, help="random flip + shift of the kitchen (train only)")
    ap.add_argument("--pool", default="flatten", choices=["flatten", "pool"])
    ap.add_argument("--aux", type=int, default=-1, help="1: state head in every variant; -1: only where C2 needs it")
    a = ap.parse_args(argv)

    name = a.name or f"{a.variant}_T{a.T}_f{a.fold}_s{a.seed}"
    out_dir = RUNS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

    index, frames, rule_feats, rule_mats = load_cache()
    assign = get_assign(index)
    masks = fold_masks(index, a.fold, assign)
    mk = lambda rows, train, L, override=None: ChunkDataset(  # noqa: E731
        index, rows, frames, rule_feats, rule_mats, T=a.T, L=L, train=train, rule_override=override)
    # a horizontal flip swaps the (row-major) order of two pots that share a row
    swaps = {k: len(pp) == 2 and pp[0][1] == pp[1][1] for k, pp in
             ((k, pot_positions(g)) for k, g in kitchen_grids().items())}
    train_ds = ChunkDataset(index, masks["train"], frames, rule_feats, rule_mats, T=a.T, L=a.L, train=True,
                            augment=bool(a.aug), flip_swaps_pots=swaps, seed=a.seed)
    val_ds = mk(masks["val"], False, 64)
    val_unseen_ds = mk(masks["val_unseen"], False, 64) if masks["val_unseen"].any() else None

    model = AnticipationNet(a.variant, T=a.T, trunk=a.trunk, freeze_stem=not a.no_freeze, pool=a.pool,
                           aux=None if a.aux < 0 else bool(a.aux)).to(device)
    bb = [p for n, p in model.named_parameters() if n.startswith("backbone.") and p.requires_grad]
    rest = [p for n, p in model.named_parameters() if not n.startswith(("backbone.", "frozen.")) and p.requires_grad]
    opt = torch.optim.AdamW([{"params": bb, "lr": a.backbone_lr}, {"params": rest, "lr": a.lr}], weight_decay=a.wd)
    rng = np.random.default_rng(a.seed)
    steps_per_epoch = math.ceil(len(train_ds) / a.batch)
    if a.max_steps_per_epoch:
        steps_per_epoch = min(steps_per_epoch, a.max_steps_per_epoch)
    total = steps_per_epoch * a.epochs
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))

    history, best, best_state = [], float("inf"), None
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        train_ds.resample(rng)
        loader = DataLoader(train_ds, batch_size=a.batch, shuffle=True, num_workers=0, drop_last=True,
                            generator=torch.Generator().manual_seed(int(rng.integers(1 << 31))))
        agg, n = {}, 0
        for i, b in enumerate(loader):
            if i >= steps_per_epoch:
                break
            b = to_device(b, device)
            logits, aux = model(b["frames"], b["rule_feats"])
            ls = losses(model, logits, aux, b, a.lam_aux, a.lam_cons)
            opt.zero_grad(set_to_none=True)
            ls["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            for k, v in ls.items():
                agg[k] = agg.get(k, 0.0) + float(v.detach())
            n += 1
        vp = add_meta(predict(model, val_ds, device)["plain"], index)
        vm = metrics(vp, ci=False)
        rec = {"epoch": ep, **{f"train_{k}": v / max(n, 1) for k, v in agg.items()},
               "val_acc": vm["acc"], "val_f1": vm["macro_f1"], "val_nll": vm["nll"]}
        if val_unseen_ds is not None:  # reported for design checks; early stopping uses seen-kitchen val only
            vu = metrics(add_meta(predict(model, val_unseen_ds, device)["plain"], index), ci=False)
            rec.update(val_unseen_acc=vu["acc"], val_unseen_nll=vu["nll"])
        rec["time"] = time.time() - t0
        history.append(rec)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}), flush=True)
        if vm["nll"] < best:
            best = vm["nll"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    if a.save_model:
        torch.save(best_state, out_dir / "model.pt")

    shuffle = derangement(list(range(len(rule_feats))), seed=0)
    results = {}
    for split in ("test_seen", "test_unseen"):
        if not masks[split].any():
            continue
        preds = predict(model, mk(masks[split], False, 64), device, shuffle_map=shuffle)
        for kind, p in preds.items():
            set_name = split if kind == "plain" else f"{split}_{kind}"
            p = add_meta(p, index)
            np.savez_compressed(out_dir / f"preds_{set_name}.npz", **p)
            results[set_name] = metrics(p)
            print(set_name, {k: round(results[set_name][k], 4) for k in ("acc", "macro_f1", "nll", "ece")}, flush=True)

    json.dump({"args": vars(a), "history": history, "results": results, "best_val_nll": best,
               "train_minutes": (time.time() - t0) / 60}, open(out_dir / "metrics.json", "w"), indent=1)


if __name__ == "__main__":
    main()
