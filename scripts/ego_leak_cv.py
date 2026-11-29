#!/usr/bin/env python
"""Is "scene context wins" partly the human driver's reaction leaking into the input?

The factorial (scripts/factorial_cv.py) found context alone matches or beats every arm with
pose in it. But three of the 21 context channels describe the ego car, not the pedestrian:
ego_speed, ego_accel and inv_ttc (box height x ego speed). JAAD was filmed by a human
driver who slows down for people about to cross, so those channels can carry the answer
through the driver's reaction. On a self-driving car that is circular: the car's own braking
would be the evidence that it should brake.

Arms, all without the gesture head, on the same video folds and seeds:

    context           all 21 context channels, pose zeroed (the factorial's winner)
    context-ego       the three ego channels zeroed
    ego_only          only the three ego channels, everything else zeroed
    context-ego+pose  pedestrian-side context plus pose
    pose_only         pose alone, for reference

Besides the full test fold, AP is reported on the "cruising" subset: windows where the
ego car was never stopped or decelerating in the 16 observed frames, i.e. before any visible
driver reaction. JAAD's ego speed is a categorical proxy (pif.features.context), so stopped
and decelerating are exactly the proxy values 0 and 5 m/s.

    python scripts/ego_leak_cv.py --pose-cache data/pose_jaad.npz --seeds 5 --folds 5
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from pif.config import load
from pif.data.build import build
from pif.data.dataset import PedestrianWindows, make_loader
from pif.features.context import CONTEXT_DIM, CTX, JAAD_EGO_SPEED_PROXY
from pif.metrics import intent_metrics
from pif.models.fusion import IntentForecaster
from pif.train.losses import MultiTaskLoss
from pif.train.loop import train

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts._common import add_hardware_args, resolve  # noqa: E402
from scripts.factorial_cv import video_folds  # noqa: E402
from scripts.run_ablation import subset_metrics, val_scores  # noqa: E402

EGO = [CTX["ego_speed"], CTX["ego_accel"], CTX["inv_ttc"]]
NOT_EGO = [i for i in range(CONTEXT_DIM) if i not in EGO]

# arm -> (context channels kept, keep_pose)
ARMS = {
    "context": ("all", False),
    "context-ego": ("no_ego", False),
    "ego_only": ("ego", False),
    "context-ego+pose": ("no_ego", True),
    "pose_only": ("none", True),
}
PAIRS = [("context", "context-ego", "how much do the ego channels add?"),
         ("context-ego+pose", "context-ego", "does pose add once the ego channels are gone?"),
         ("context-ego+pose", "pose_only", "does pedestrian-side context add to pose?")]


def masked(windows, channels: str, keep_pose: bool):
    out = []
    for w in windows:
        ctx = w.context.copy()
        if channels == "no_ego":
            ctx[:, EGO] = 0.0
        elif channels == "ego":
            ctx[:, NOT_EGO] = 0.0
        elif channels == "none":
            ctx[:] = 0.0
        pose = w.pose if keep_pose else np.zeros_like(w.pose)
        out.append(replace(w, context=ctx, pose=pose))
    return out


def cruising_mask(windows) -> np.ndarray:
    """True where the ego car was neither stopped nor decelerating in any observed frame."""
    reacting = {JAAD_EGO_SPEED_PROXY["stopped"], JAAD_EGO_SPEED_PROXY["decelerating"]}
    mask = []
    for w in windows:
        speeds = np.round(w.context[:, CTX["ego_speed"]] * 20.0, 3)
        mask.append(not any(s in reacting for s in speeds.tolist()))
    return np.array(mask, dtype=bool)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/fusion.yaml")
    p.add_argument("--pose-cache", dest="pose_cache", default="data/pose_jaad.npz")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--out", default="artifacts/ego_leak_cv_jaad.json")
    add_hardware_args(p)
    args = p.parse_args()

    cfg = load(args.config)
    if args.epochs:
        cfg.train.epochs = args.epochs
    cfg.data.source = "jaad"
    info, cfg = resolve(args, cfg)
    print(info.summary())

    tr, va = build(cfg.data, args.pose_cache)
    windows = tr + va
    folds = video_folds(windows, args.folds)
    labels_all = np.array([w.intent for w in windows])
    cruising_all = cruising_mask(windows)
    print(f"data: jaad {len(windows)} windows, positive rate {labels_all.mean():.3f}; "
          f"cruising {cruising_all.mean():.1%} of windows "
          f"(positive rate {labels_all[cruising_all].mean():.3f}) vs reacting "
          f"(positive rate {labels_all[~cruising_all].mean():.3f}); "
          f"{len(folds)} folds, {args.seeds} seeds, {cfg.train.epochs} epochs\n")
    workers = None if cfg.num_workers < 0 else cfg.num_workers
    variants = {arm: masked(windows, ch, kp) for arm, (ch, kp) in ARMS.items()}

    runs = []
    t0 = time.perf_counter()
    for f, test_idx in enumerate(folds):
        test_set = set(test_idx.tolist())
        train_idx = np.array([i for i in range(len(windows)) if i not in test_set])
        cruising = cruising_all[test_idx]
        loaders = {}
        for arm, src in variants.items():
            tr_ds = PedestrianWindows([src[i] for i in train_idx])
            te_ds = PedestrianWindows([src[i] for i in test_idx])
            loaders[arm] = (make_loader(tr_ds, cfg.batch_size, info, True, workers),
                            make_loader(te_ds, cfg.batch_size, info, False, workers),
                            tr_ds.pos_weight())
        for seed in range(args.seeds):
            row = {"fold": f, "seed": seed, "n_test": len(test_idx),
                   "n_cruising": int(cruising.sum()), "arms": {}}
            for arm in ARMS:
                torch.manual_seed(seed)
                if info.is_cuda:
                    torch.cuda.manual_seed_all(seed)
                train_loader, test_loader, pos_weight = loaders[arm]
                model = IntentForecaster(replace(cfg.model, use_context=True, use_gesture=False))
                train(model, train_loader, test_loader, info, cfg.train,
                      MultiTaskLoss(cfg.loss, pos_weight=pos_weight), log=lambda s: None)
                scores, labels = val_scores(model, test_loader, info)
                m = intent_metrics(scores, labels)
                cru = subset_metrics(scores, labels, cruising)
                rea = subset_metrics(scores, labels, ~cruising)
                row["arms"][arm] = {"ap": m.ap, "auc": m.auc,
                                    "ap_cruising": cru["ap"] if cru else None,
                                    "auc_cruising": cru["auc"] if cru else None,
                                    "ap_reacting": rea["ap"] if rea else None}
            runs.append(row)
            print(f"fold {f} seed {seed}  " + "  ".join(
                f"{a} {r['ap']:.3f}" for a, r in row["arms"].items())
                + f"  ({time.perf_counter() - t0:.0f}s)", flush=True)

    def vals(arm, key="ap"):
        return np.array([np.nan if r["arms"][arm][key] is None else r["arms"][arm][key]
                         for r in runs], dtype=float)

    summary = {a: {k + "_mean": float(np.nanmean(vals(a, k)))
                   for k in ("ap", "auc", "ap_cruising", "auc_cruising", "ap_reacting")}
               for a in ARMS}
    paired = {}
    for a, b, question in PAIRS:
        entry = {"question": question}
        for key in ("ap", "ap_cruising"):
            per_fold = [float(np.nanmean([(r["arms"][a][key] or np.nan) - (r["arms"][b][key] or np.nan)
                                          for r in runs if r["fold"] == f]))
                        for f in range(len(folds))]
            rng = np.random.default_rng(0)
            boot = [np.nanmean(rng.choice(per_fold, len(per_fold))) for _ in range(10000)]
            entry[key] = {"mean_dap": float(np.nanmean(vals(a, key) - vals(b, key))),
                          "per_fold_mean_dap": per_fold,
                          "folds_positive": int(sum(x > 0 for x in per_fold)),
                          "fold_bootstrap_95ci": [float(np.percentile(boot, 2.5)),
                                                  float(np.percentile(boot, 97.5))]}
        paired[f"{a} - {b}"] = entry
    out = {"source": "jaad", "folds": len(folds), "seeds": args.seeds,
           "epochs": cfg.train.epochs, "n_windows": len(windows),
           "cruising_share": float(cruising_all.mean()),
           "positive_rate": {"all": float(labels_all.mean()),
                             "cruising": float(labels_all[cruising_all].mean()),
                             "reacting": float(labels_all[~cruising_all].mean())},
           "summary": summary, "paired": paired, "runs": runs,
           "wall_clock_seconds": round(time.perf_counter() - t0, 1)}
    Path(args.out).write_text(json.dumps(out, indent=2))

    print(f"\n{'arm':18s} {'AP':>7s} {'AUC':>7s} {'AP cruise':>10s} {'AUC cruise':>11s} {'AP react':>9s}")
    for a, s in summary.items():
        print(f"{a:18s} {s['ap_mean']:7.4f} {s['auc_mean']:7.4f} {s['ap_cruising_mean']:10.4f} "
              f"{s['auc_cruising_mean']:11.4f} {s['ap_reacting_mean']:9.4f}")
    for k, v in paired.items():
        for key in ("ap", "ap_cruising"):
            e = v[key]
            print(f"{k:32s} {key:12s} dAP {e['mean_dap']:+.4f}  folds+ {e['folds_positive']}/"
                  f"{len(folds)}  95% CI [{e['fold_bootstrap_95ci'][0]:+.4f}, "
                  f"{e['fold_bootstrap_95ci'][1]:+.4f}]")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
