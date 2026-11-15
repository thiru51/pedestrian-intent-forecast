#!/usr/bin/env python
"""Which input actually carries the signal on real pedestrians? A cross-validated factorial.

Two earlier JAAD runs left a question open. Fusion beat pose-only by +0.25 AP, but a
context-only model *without any pose* scored about the same as fusion (0.634 vs 0.633),
in a different script. And the gesture head's effect (+0.023 AP) was smaller than the seed
spread. Both comparisons used JAAD's single 16-video validation split, which is small
enough that one video can move AP by several points.

This runs every arm on the same folds and seeds, so differences are paired:

    pose_only       pose only (no context, no gesture head)
    context         scene context + trajectory, pose zeroed
    context+pose    context + pose, no gesture head
    full            context + pose + gesture head (the project's model)

Folds: all JAAD windows (train and val ids together) split 5 ways **by video**, so no video
is ever in both train and test. Every (fold, seed) pair trains all four arms, so a
difference between arms is measured on identical data and initial seeds.

    python scripts/factorial_cv.py --pose-cache data/pose_jaad.npz --seeds 10 --folds 5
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
from pif.metrics import intent_metrics
from pif.models.fusion import IntentForecaster
from pif.train.losses import MultiTaskLoss
from pif.train.loop import train

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts._common import add_hardware_args, resolve  # noqa: E402
from scripts.run_ablation import occlusion_mask, subset_metrics, val_scores  # noqa: E402

# arm -> (use_context, use_gesture, keep_pose)
ARMS = {
    "pose_only": (False, False, True),
    "context": (True, False, False),
    "context+pose": (True, False, True),
    "full": (True, True, True),
}
PAIRS = [("context+pose", "context", "does pose add to context?"),
         ("full", "context+pose", "does the gesture head add?"),
         ("full", "pose_only", "fusion vs pose only (the original ablation)")]


def video_folds(windows, k: int, seed: int = 0) -> list[np.ndarray]:
    videos = sorted({w.video_id for w in windows})
    rng = np.random.default_rng(seed)
    rng.shuffle(videos)
    fold_of = {v: i % k for i, v in enumerate(videos)}
    ids = np.array([fold_of[w.video_id] for w in windows])
    return [np.flatnonzero(ids == f) for f in range(k)]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/fusion.yaml")
    p.add_argument("--pose-cache", dest="pose_cache", default="data/pose_jaad.npz")
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--folds", type=int, default=5,
                   help="video folds; 0 = JAAD's own train/val split as the single fold")
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--out", default="artifacts/factorial_cv_jaad.json")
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
    no_pose = [replace(w, pose=np.zeros_like(w.pose)) for w in windows]
    folds = (video_folds(windows, args.folds) if args.folds
             else [np.arange(len(tr), len(windows))])
    n_folds = len(folds)
    occluded_all = occlusion_mask(windows)
    labels_all = np.array([w.intent for w in windows])
    print(f"data: jaad {len(windows)} windows from {len({w.video_id for w in windows})} videos, "
          f"positive rate {labels_all.mean():.3f}; {n_folds} folds by video, "
          f"{args.seeds} seeds, {cfg.train.epochs} epochs\n")
    workers = None if cfg.num_workers < 0 else cfg.num_workers

    runs = []
    t0 = time.perf_counter()
    for f, test_idx in enumerate(folds):
        test_set = set(test_idx.tolist())
        train_idx = np.array([i for i in range(len(windows)) if i not in test_set])
        assert not ({windows[i].video_id for i in train_idx}
                    & {windows[i].video_id for i in test_idx}), "fold leaked a video"
        occluded = occluded_all[test_idx]
        loaders = {}
        for keep_pose in (True, False):
            src = windows if keep_pose else no_pose
            tr_ds = PedestrianWindows([src[i] for i in train_idx])
            te_ds = PedestrianWindows([src[i] for i in test_idx])
            loaders[keep_pose] = (make_loader(tr_ds, cfg.batch_size, info, True, workers),
                                  make_loader(te_ds, cfg.batch_size, info, False, workers),
                                  tr_ds.pos_weight())
        for seed in range(args.seeds):
            row = {"fold": f, "seed": seed, "n_test": len(test_idx),
                   "test_positive_rate": float(labels_all[test_idx].mean()), "arms": {}}
            for arm, (use_context, use_gesture, keep_pose) in ARMS.items():
                torch.manual_seed(seed)
                if info.is_cuda:
                    torch.cuda.manual_seed_all(seed)
                train_loader, test_loader, pos_weight = loaders[keep_pose]
                model = IntentForecaster(replace(cfg.model, use_context=use_context,
                                                 use_gesture=use_gesture))
                train(model, train_loader, test_loader, info, cfg.train,
                      MultiTaskLoss(cfg.loss, pos_weight=pos_weight), log=lambda s: None)
                scores, labels = val_scores(model, test_loader, info)
                m = intent_metrics(scores, labels)
                occ = subset_metrics(scores, labels, occluded)
                clr = subset_metrics(scores, labels, ~occluded)
                row["arms"][arm] = {"ap": m.ap, "auc": m.auc,
                                    "ap_occluded": occ["ap"] if occ else None,
                                    "ap_clear": clr["ap"] if clr else None}
            runs.append(row)
            print(f"fold {f} seed {seed}  " + "  ".join(
                f"{a} {r['ap']:.3f}" for a, r in row["arms"].items())
                + f"  ({time.perf_counter() - t0:.0f}s)", flush=True)

    def vals(arm, key="ap"):
        return np.array([r["arms"][arm][key] for r in runs], dtype=float)

    summary = {a: {"ap_mean": float(vals(a).mean()), "ap_std_over_runs": float(vals(a).std()),
                   "auc_mean": float(vals(a, "auc").mean()),
                   "ap_occluded_mean": float(np.nanmean(vals(a, "ap_occluded"))),
                   "ap_clear_mean": float(np.nanmean(vals(a, "ap_clear")))} for a in ARMS}
    paired = {}
    for a, b, question in PAIRS:
        d = vals(a) - vals(b)
        per_fold = [float(np.mean([r["arms"][a]["ap"] - r["arms"][b]["ap"]
                                   for r in runs if r["fold"] == f])) for f in range(n_folds)]
        # fold-level bootstrap: folds are the independent units, seeds within a fold are not
        rng = np.random.default_rng(0)
        boot = [np.mean(rng.choice(per_fold, len(per_fold))) for _ in range(10000)]
        paired[f"{a} - {b}"] = {"question": question, "mean_dap": float(d.mean()),
                                "share_of_runs_positive": float((d > 0).mean()),
                                "per_fold_mean_dap": per_fold,
                                "folds_positive": int(sum(x > 0 for x in per_fold)),
                                "fold_bootstrap_95ci": [float(np.percentile(boot, 2.5)),
                                                        float(np.percentile(boot, 97.5))]}
    out = {"source": "jaad", "pose_cache": args.pose_cache,
           "folds": n_folds if args.folds else "jaad_official_split",
           "seeds": args.seeds, "epochs": cfg.train.epochs, "n_windows": len(windows),
           "summary": summary, "paired": paired, "runs": runs,
           "wall_clock_seconds": round(time.perf_counter() - t0, 1)}
    Path(args.out).write_text(json.dumps(out, indent=2))

    print(f"\n{'arm':14s} {'AP':>7s} {'AUC':>7s} {'AP occl':>8s} {'AP clear':>9s}")
    for a, s in summary.items():
        print(f"{a:14s} {s['ap_mean']:7.4f} {s['auc_mean']:7.4f} "
              f"{s['ap_occluded_mean']:8.4f} {s['ap_clear_mean']:9.4f}")
    for k, v in paired.items():
        print(f"{k:28s} dAP {v['mean_dap']:+.4f}  folds+ {v['folds_positive']}/{n_folds}  "
              f"95% CI [{v['fold_bootstrap_95ci'][0]:+.4f}, {v['fold_bootstrap_95ci'][1]:+.4f}]")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
