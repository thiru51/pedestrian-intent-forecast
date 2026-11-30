#!/usr/bin/env python
"""Does a self-supervised video model beat the skeleton? V-JEPA 2 vs RTMPose on JAAD.

The 30 Nov RTMPose run showed the pose estimator was the bottleneck. This swaps the
skeleton for V-JEPA 2 video features (scripts/vjepa_features.py) and keeps everything
else fixed: same transformer, same heads, same 5 video folds, same seeds. The V-JEPA
features enter through the pose slot. Per fold, a PCA fitted on the training windows only
turns each 1024-number tubelet into 59 numbers (the size of the pose vector), and each
tubelet covers 2 of the 16 frames.

    context          scene context, body input zeroed
    rtm_pose_only    RTMPose skeleton only
    rtm_full         context + RTMPose + gesture head (the 30 Nov best arm)
    vjepa_only       V-JEPA only
    vjepa+context    context + V-JEPA
    vjepa_full       context + V-JEPA + gesture head

It also scores the gesture head itself (the communicative group: looking at traffic, hand
signal, phone) and tests V-JEPA "surprise": does the predictor's error on the window's last
8 frames flag crossings, or a change in what the person is doing (standing <-> walking)?

    python scripts/vjepa_cv.py --vjepa data/vjepa_jaad.npz --seeds 5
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
from pif.data.jaad import JAADAnnotations
from pif.features.gesture import GROUP_SLICES, IGNORE_INDEX
from pif.features.pose import POSE_DIM
from pif.metrics import intent_metrics
from pif.models.fusion import IntentForecaster
from pif.taxonomy import Communicative, map_atomic
from pif.train.losses import MultiTaskLoss
from pif.train.loop import train

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts._common import add_hardware_args, resolve  # noqa: E402
from scripts.ego_leak_cv import cruising_mask  # noqa: E402
from scripts.factorial_cv import video_folds  # noqa: E402
from scripts.run_ablation import subset_metrics  # noqa: E402

# arm -> (use_context, use_gesture, body input)
ARMS = {
    "context": (True, False, "zero"),
    "rtm_pose_only": (False, False, "rtm"),
    "rtm_full": (True, True, "rtm"),
    "vjepa_only": (False, False, "vjepa"),
    "vjepa+context": (True, False, "vjepa"),
    "vjepa_full": (True, True, "vjepa"),
}
PAIRS = [("vjepa_only", "rtm_pose_only", "V-JEPA alone vs RTMPose alone"),
         ("vjepa+context", "context", "does V-JEPA add to context?"),
         ("vjepa_full", "rtm_full", "full model: V-JEPA vs RTMPose body input"),
         ("vjepa_full", "context", "full V-JEPA model vs context alone")]
# communicative classes scored one-vs-rest; hand signal = waving through or asking to go
GESTURE_TARGETS = {"looking at traffic": [Communicative.LOOKING_AT_TRAFFIC],
                   "hand signal": [Communicative.WAVING_THROUGH,
                                   Communicative.REQUESTING_RIGHT_OF_WAY],
                   "on the phone": [Communicative.PHONE_DISTRACTED]}
CHANGE_AHEAD = 15   # frames (0.5 s) for the "behaviour about to change" label


def pca_body(feats: np.ndarray, train_idx: np.ndarray) -> np.ndarray:
    """(N, 8, D) tubelet features -> (N, 16, POSE_DIM), PCA fitted on train windows only."""
    x = feats.astype(np.float32)
    tr = x[train_idx].reshape(-1, x.shape[-1])
    mean = tr.mean(0)
    _, _, vt = np.linalg.svd(tr - mean, full_matrices=False)
    comps = vt[:POSE_DIM].T
    z = (x - mean) @ comps
    z /= z[train_idx].reshape(-1, POSE_DIM).std(0) + 1e-6
    return np.repeat(z, 2, axis=1).astype(np.float32)


@torch.no_grad()
def predict(model, loader, info):
    """Intent probability per window and communicative-group probabilities per frame."""
    model.eval()
    p_int, p_com, y_com = [], [], []
    sl = GROUP_SLICES["communicative"]
    for batch in loader:
        batch = batch.to(info.device, non_blocking=True)
        out = model(batch.pose, batch.context, batch.motion)
        p_int.append(torch.sigmoid(out.intent_logit.float()).cpu().numpy())
        if out.gesture_logits is not None:
            p_com.append(torch.softmax(out.gesture_logits[..., sl].float(), -1).cpu().numpy())
        y_com.append(batch.gesture[..., 1].cpu().numpy())
    return (np.concatenate(p_int), np.concatenate(p_com) if p_com else None,
            np.concatenate(y_com))


def gesture_scores(p_com, y_com) -> dict:
    lab = y_com.reshape(-1)
    keep = lab != IGNORE_INDEX
    p = p_com.reshape(-1, p_com.shape[-1])[keep]
    lab = lab[keep]
    out = {}
    for name, classes in GESTURE_TARGETS.items():
        pos = np.isin(lab, [int(c) for c in classes])
        if pos.sum() < 10 or pos.all():
            out[name] = None
            continue
        s = p[:, [int(c) for c in classes]].sum(1)
        m = intent_metrics(s, pos.astype(np.float32))
        out[name] = {"ap": float(m.ap), "auc": float(m.auc),
                     "positive_rate": float(pos.mean())}
    return out


def behaviour_change(windows, root) -> np.ndarray:
    """1 if the atomic action (standing / walking / running) at t_end + 0.5 s differs from
    the one at t_end, 0 if it is the same, -1 if the track ends before then."""
    db = JAADAnnotations(root)
    actions = {}
    for vid in sorted({w.video_id for w in windows}):
        for t in db.load(vid).behavior_tracks():
            actions[(vid, t.ped_id)] = {int(f): map_atomic(t.action[k] if k < len(t.action)
                                                         else None)
                                        for k, f in enumerate(t.frames)}
    out = np.full(len(windows), -1, dtype=np.int64)
    for i, w in enumerate(windows):
        a = actions.get((w.video_id, w.ped_id), {})
        now, later = a.get(w.t_end), a.get(w.t_end + CHANGE_AHEAD)
        if now is not None and later is not None:
            out[i] = int(now != later)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/fusion.yaml")
    p.add_argument("--pose-cache", dest="pose_cache", default="data/pose_jaad_rtm.npz")
    p.add_argument("--vjepa", default="data/vjepa_jaad.npz")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--out", default="artifacts/vjepa_cv_jaad.json")
    add_hardware_args(p)
    args = p.parse_args()

    cfg = load(args.config)
    cfg.data.source = "jaad"
    if args.epochs:
        cfg.train.epochs = args.epochs
    info, cfg = resolve(args, cfg)
    print(info.summary())

    tr, va = build(cfg.data, args.pose_cache)
    windows = tr + va
    z = np.load(args.vjepa)
    keys = [f"{w.video_id}|{w.ped_id}|{w.t_end}" for w in windows]
    assert list(z["keys"]) == keys, "V-JEPA cache does not match the window order"
    feats, surprise = z["feats"], z["surprise"]
    assert not np.isnan(surprise).any(), "V-JEPA cache is incomplete"
    labels_all = np.array([w.intent for w in windows])
    # windows where the car was never stopped or slowing: no visible driver reaction yet
    cruising_all = cruising_mask(windows)
    change_all = behaviour_change(windows, cfg.data.root or "external/jaad")
    folds = video_folds(windows, args.folds)
    print(f"{len(windows)} windows, {len(folds)} folds, {args.seeds} seeds, "
          f"{cfg.train.epochs} epochs; behaviour change ahead in "
          f"{(change_all == 1).sum()} of {(change_all >= 0).sum()} windows\n")
    workers = None if cfg.num_workers < 0 else cfg.num_workers

    runs, surprise_rows = [], []
    pooled = {}   # (arm, seed) -> gesture predictions over all test folds; hand signals are rare
    t0 = time.perf_counter()
    for f, test_idx in enumerate(folds):
        test_set = set(test_idx.tolist())
        train_idx = np.array([i for i in range(len(windows)) if i not in test_set])
        vj = pca_body(feats, train_idx)
        bodies = {"rtm": windows,
                  "zero": [replace(w, pose=np.zeros_like(w.pose)) for w in windows],
                  "vjepa": [replace(w, pose=vj[i]) for i, w in enumerate(windows)]}
        loaders = {}
        for name, src in bodies.items():
            tr_ds = PedestrianWindows([src[i] for i in train_idx])
            te_ds = PedestrianWindows([src[i] for i in test_idx])
            loaders[name] = (make_loader(tr_ds, cfg.batch_size, info, True, workers),
                             make_loader(te_ds, cfg.batch_size, info, False, workers),
                             tr_ds.pos_weight())

        y, s, ch = labels_all[test_idx], surprise[test_idx], change_all[test_idx]
        known = ch >= 0
        surprise_rows.append({
            "fold": f,
            "auc_crossing": float(intent_metrics(s, y).auc),
            "auc_change_ahead": float(intent_metrics(s[known], ch[known]).auc),
            "mean_surprise_cross": float(s[y == 1].mean()),
            "mean_surprise_no_cross": float(s[y == 0].mean())})

        for seed in range(args.seeds):
            row = {"fold": f, "seed": seed, "n_test": len(test_idx), "arms": {}}
            for arm, (use_context, use_gesture, body) in ARMS.items():
                torch.manual_seed(seed)
                if info.is_cuda:
                    torch.cuda.manual_seed_all(seed)
                train_loader, test_loader, pos_weight = loaders[body]
                model = IntentForecaster(replace(cfg.model, use_context=use_context,
                                                 use_gesture=use_gesture))
                train(model, train_loader, test_loader, info, cfg.train,
                      MultiTaskLoss(cfg.loss, pos_weight=pos_weight), log=lambda s: None)
                scores, p_com, y_com = predict(model, test_loader, info)
                m = intent_metrics(scores, y)
                cru = subset_metrics(scores, y, cruising_all[test_idx])
                row["arms"][arm] = {"ap": m.ap, "auc": m.auc,
                                    "ap_cruising": cru["ap"] if cru else None}
                if p_com is not None:
                    pooled.setdefault((arm, seed), []).append((p_com, y_com))
            runs.append(row)
            print(f"fold {f} seed {seed}  " + "  ".join(
                f"{a} {r['ap']:.3f}" for a, r in row["arms"].items())
                + f"  ({time.perf_counter() - t0:.0f}s)", flush=True)

    def vals(arm, key="ap"):
        return np.array([r["arms"][arm][key] for r in runs], dtype=float)

    summary = {a: {"ap_mean": float(vals(a).mean()), "auc_mean": float(vals(a, "auc").mean()),
                   "ap_cruising_mean": float(np.nanmean(vals(a, "ap_cruising")))} for a in ARMS}
    for a in ("rtm_full", "vjepa_full"):
        scored = [gesture_scores(np.concatenate([p for p, _ in v]), np.concatenate([y for _, y in v]))
                  for (arm, _), v in pooled.items() if arm == a]
        for g in GESTURE_TARGETS:
            got = [sc[g] for sc in scored if sc[g]]
            summary[a][f"gesture {g}"] = (
                {"ap": float(np.mean([x["ap"] for x in got])),
                 "auc": float(np.mean([x["auc"] for x in got])),
                 "positive_rate": float(np.mean([x["positive_rate"] for x in got])),
                 "runs": len(got)} if got else None)
    paired = {}
    for a, b, question in PAIRS:
        per_fold = [float(np.mean([r["arms"][a]["ap"] - r["arms"][b]["ap"]
                                   for r in runs if r["fold"] == f])) for f in range(len(folds))]
        rng = np.random.default_rng(0)
        boot = [np.mean(rng.choice(per_fold, len(per_fold))) for _ in range(10000)]
        paired[f"{a} - {b}"] = {"question": question, "mean_dap": float(np.mean(per_fold)),
                                "per_fold_mean_dap": per_fold,
                                "folds_positive": int(sum(x > 0 for x in per_fold)),
                                "fold_bootstrap_95ci": [float(np.percentile(boot, 2.5)),
                                                        float(np.percentile(boot, 97.5))]}
    out = {"source": "jaad", "vjepa": args.vjepa, "pose_cache": args.pose_cache,
           "folds": len(folds), "seeds": args.seeds, "epochs": cfg.train.epochs,
           "n_windows": len(windows), "summary": summary, "paired": paired,
           "surprise": surprise_rows, "runs": runs,
           "wall_clock_seconds": round(time.perf_counter() - t0, 1)}
    Path(args.out).write_text(json.dumps(out, indent=2))

    print(f"\n{'arm':15s} {'AP':>7s} {'AUC':>7s} {'AP cruising':>12s}")
    for a, s in summary.items():
        print(f"{a:15s} {s['ap_mean']:7.4f} {s['auc_mean']:7.4f} {s['ap_cruising_mean']:12.4f}")
    for k, v in paired.items():
        print(f"{k:30s} dAP {v['mean_dap']:+.4f}  folds+ {v['folds_positive']}/{len(folds)}  "
              f"95% CI [{v['fold_bootstrap_95ci'][0]:+.4f}, {v['fold_bootstrap_95ci'][1]:+.4f}]")
    print("\ngesture head, communicative group (per-frame, one-vs-rest, test folds pooled per seed):")
    for a in ("rtm_full", "vjepa_full"):
        for g in GESTURE_TARGETS:
            s = summary[a][f"gesture {g}"]
            print(f"  {a:11s} {g:20s} " + ("n/a" if s is None else
                  f"AP {s['ap']:.3f}  AUC {s['auc']:.3f}  (positives {s['positive_rate']:.3f})"))
    print("\nsurprise (no training):")
    for r in surprise_rows:
        print(f"  fold {r['fold']}: AUC crossing {r['auc_crossing']:.3f}  "
              f"AUC behaviour change in next 0.5 s {r['auc_change_ahead']:.3f}")
    print(f"  mean: AUC crossing {np.mean([r['auc_crossing'] for r in surprise_rows]):.3f}  "
          f"AUC change {np.mean([r['auc_change_ahead'] for r in surprise_rows]):.3f}")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
