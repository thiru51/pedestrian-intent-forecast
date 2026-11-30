#!/usr/bin/env python
"""V-JEPA 2 video features for every JAAD window, as a replacement for the skeleton.

V-JEPA 2 (Meta, 2025) is a video model pre-trained without labels on over a million
hours of video: it hides part of a clip and learns to predict the hidden part's
*embedding*, not its pixels. Here it is used frozen. For each 16-frame window the
pedestrian's box is cropped (square, with some surrounding street), resized to 256x256,
and passed through the ViT-L encoder. Two things are saved per window:

    feats     (8, 1024)  encoder tokens averaged over space, one row per 2-frame tubelet
    surprise  scalar     how wrong the V-JEPA predictor was about the window's last 8
                         frames when it only saw the first 8 (L1 between layer-normed
                         predicted and actual tokens, the V-JEPA training loss)

Surprise uses only frames inside the window, so it is available online.

Runs in an environment with `transformers>=4.53` (VJEPA2Model) and imageio-ffmpeg; it
does not need opencv. Window order matches scripts/factorial_cv.py (train ids then val).

    python scripts/vjepa_features.py --out data/vjepa_jaad.npz
    python scripts/vjepa_features.py --person-only --out data/vjepa_jaad_person.npz
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import imageio
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from pif.config import load  # noqa: E402
from pif.data.build import build  # noqa: E402
from pif.data.jaad import JAADAnnotations  # noqa: E402

MODEL = "facebook/vjepa2-vitl-fpc64-256"
SIZE = 256
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CROP_SCALE = 1.2   # square side = 1.2 x the box's longer side


def crop(frame: np.ndarray, box, person_only: bool = False) -> np.ndarray:
    x1, y1, x2, y2 = box
    if person_only:
        # control: black out everything outside the pedestrian's box, so the model
        # sees the body and not the street or the camera's own motion
        masked = np.zeros_like(frame)
        iy1, iy2, ix1, ix2 = int(max(y1, 0)), int(y2), int(max(x1, 0)), int(x2)
        masked[iy1:iy2, ix1:ix2] = frame[iy1:iy2, ix1:ix2]
        frame = masked
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    half = CROP_SCALE * max(x2 - x1, y2 - y1) / 2.0
    # PIL pads with black where the square leaves the frame
    img = Image.fromarray(frame).crop((int(cx - half), int(cy - half),
                                       int(cx + half), int(cy + half)))
    return np.asarray(img.resize((SIZE, SIZE), Image.BILINEAR))


@torch.no_grad()
def embed(model, clips: np.ndarray, device) -> tuple[np.ndarray, np.ndarray]:
    """clips (B, 16, 256, 256, 3) uint8 -> feats (B, 8, 1024), surprise (B,)."""
    x = (clips.astype(np.float32) / 255.0 - MEAN) / STD
    x = torch.from_numpy(x).permute(0, 1, 4, 2, 3).to(device, torch.float16)  # B T C H W
    B, T = x.shape[:2]
    full = model(pixel_values_videos=x, skip_predictor=True).last_hidden_state   # B, 2048, D
    n = full.shape[1]
    per_slot = n // (T // 2)
    feats = full.view(B, T // 2, per_slot, -1).mean(2)

    past = model(pixel_values_videos=x[:, : T // 2], skip_predictor=True).last_hidden_state
    half = past.shape[1]
    ctx = [torch.arange(half, device=device).unsqueeze(0).repeat(B, 1)]
    tgt = [torch.arange(half, n, device=device).unsqueeze(0).repeat(B, 1)]
    pred = model.predictor(encoder_hidden_states=past, context_mask=ctx,
                           target_mask=tgt).last_hidden_state
    ln = torch.nn.functional.layer_norm
    actual = full[:, half:]
    surprise = (ln(pred.float(), pred.shape[-1:]) - ln(actual.float(), actual.shape[-1:])
                ).abs().mean((1, 2))
    return feats.float().cpu().numpy(), surprise.cpu().numpy()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/fusion.yaml")
    p.add_argument("--pose-cache", default="data/pose_jaad_rtm.npz")
    p.add_argument("--clips", default="external/jaad_clips/JAAD_clips")
    p.add_argument("--out", default="data/vjepa_jaad.npz")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--person-only", action="store_true",
                   help="black out everything outside the box (control for scene/ego motion)")
    p.add_argument("--max-videos", type=int, default=0, help="debug: stop after N videos")
    args = p.parse_args()

    from transformers import VJEPA2Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VJEPA2Model.from_pretrained(MODEL, torch_dtype=torch.float16).to(device).eval()

    cfg = load(args.config)
    cfg.data.source = "jaad"
    tr, va = build(cfg.data, args.pose_cache)
    windows = tr + va
    db = JAADAnnotations(cfg.data.root or "external/jaad")
    by_video = defaultdict(list)
    for i, w in enumerate(windows):
        by_video[w.video_id].append(i)
    print(f"{len(windows)} windows from {len(by_video)} videos", flush=True)

    feats = np.zeros((len(windows), 8, model.config.hidden_size), dtype=np.float16)
    surprise = np.full(len(windows), np.nan, dtype=np.float32)
    t0 = time.perf_counter()
    for v, (vid, idx) in enumerate(sorted(by_video.items())):
        if args.max_videos and v >= args.max_videos:
            break
        boxes = {}
        for t in db.load(vid).behavior_tracks():
            for k, f in enumerate(t.frames):
                boxes[(t.ped_id, int(f))] = t.bbox[k]
        need = defaultdict(set)   # frame -> peds
        for i in idx:
            for f in windows[i].frames:
                need[int(f)].add(windows[i].ped_id)
        crops = {}
        reader = imageio.get_reader(str(Path(args.clips) / f"{vid}.mp4"), "ffmpeg")
        try:
            for f, frame in enumerate(reader):
                for ped in need.get(f, ()):
                    crops[(ped, f)] = crop(frame, boxes[(ped, f)], args.person_only)
                if f >= max(need):
                    break
        finally:
            reader.close()
        for s in range(0, len(idx), args.batch):
            chunk = idx[s:s + args.batch]
            clips = np.stack([np.stack([crops[(windows[i].ped_id, int(f))]
                                        for f in windows[i].frames]) for i in chunk])
            fe, su = embed(model, clips, device)
            feats[chunk] = fe
            surprise[chunk] = su
        print(f"{v + 1}/{len(by_video)} {vid}: {len(idx)} windows "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)

    keys = np.array([f"{w.video_id}|{w.ped_id}|{w.t_end}" for w in windows])
    np.savez(args.out, feats=feats, surprise=surprise, keys=keys)
    print(f"wrote {args.out} in {time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
