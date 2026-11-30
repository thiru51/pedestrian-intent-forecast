"""Render CARLA episodes as MP4s with the model's live crossing forecast drawn on.

For slides, not for measurement. Each frame shows the ego camera, the
pedestrian's box coloured by the model's P(crossing in the next lead seconds),
a probability bar, the predicted trajectory, and the ground-truth moment the
pedestrian stepped into the road.

    python -m scripts.render_carla_video --root data/carla_video \
        --pose-cache data/pose_carla_video.npz \
        --checkpoint artifacts/carla_video_model.pt --out results/videos

Needs ffmpeg on PATH. The model must have been trained with the same window
and lead as the config passed here (configs/carla.yaml by default).
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from pif.config import load
from pif.data.carla import CARLARecordings
from pif.data.windows import _normalised_motion
from pif.features.context import ContextEncoder
from pif.features.pose import POSE_DIM
from pif.models.fusion import ModelConfig, build_model

TITLES = {
    "straight": "Walks straight across",
    "hesitate": "Waits at the kerb, then crosses",
    "occluded": "Steps out from behind a parked car",
    "no_cross": "Walks along the pavement, never crosses",
}


def _font(size: int):
    for name in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _colour(p: float) -> tuple[int, int, int]:
    """green (safe) -> amber -> red (about to cross)."""
    p = float(np.clip(p, 0.0, 1.0))
    if p < 0.5:
        return (int(510 * p), 200, 40)
    return (255, int(200 - 300 * (p - 0.5)), 40)


@torch.no_grad()
def forecasts(model, video, track, pose, window: int):
    """Per track index: (P(cross), predicted future centres in pixels) or None
    before the first full window."""
    ctx = ContextEncoder(video).encode_track(track)
    w, h = float(video.width), float(video.height)
    out = [None] * len(track.frames)
    for end in range(window - 1, len(track.frames)):
        idx = np.arange(end - window + 1, end + 1)
        if int(track.frames[idx[-1]] - track.frames[idx[0]]) != window - 1:
            continue  # gap in the track: velocities would be wrong
        motion = _normalised_motion(track, idx, w, h)
        o = model(
            torch.from_numpy(pose[idx])[None],
            torch.from_numpy(ctx[idx])[None],
            torch.from_numpy(motion)[None],
        )
        p = float(torch.sigmoid(o.intent_logit)[0])
        x1, y1, x2, y2 = track.bbox[end]
        base = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0])
        traj = base + o.trajectory[0].numpy() * np.array([w, h])
        out[end] = (p, traj)
    return out


def render(db, vid, model, poses, window, lead_s, out_dir: Path, fps: int) -> Path:
    video = db.load(vid)
    track = video.behavior_tracks()[0]
    scenario = str(track.attributes.get("scenario", ""))
    pose = poses.get(f"{vid}|{track.ped_id}")
    if pose is None:
        pose = np.zeros((len(track.frames), POSE_DIM), dtype=np.float32)
    preds = forecasts(model, video, track, pose, window)
    pos = {int(f): i for i, f in enumerate(track.frames)}
    cp = track.crossing_point

    with np.load(db.frames_path(vid)) as z:
        frames = z["frames"]
    h, w = frames.shape[1:3]
    path = out_dir / f"carla_{vid}_{scenario}.mp4"
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-crf", "20", str(path)],
        stdin=subprocess.PIPE,
    )
    big, mid, small = _font(34), _font(26), _font(22)
    # only the stretch where the pedestrian is tracked, plus a second either side
    first = max(int(track.frames[0]) - fps, 0)
    last = min(int(track.frames[-1]) + fps, len(frames) - 1)
    for f in range(first, last + 1):
        img = Image.fromarray(frames[f])
        d = ImageDraw.Draw(img, "RGBA")
        d.rectangle([0, 0, w, 62], fill=(0, 0, 0, 150))
        d.text((20, 12), TITLES.get(scenario, scenario), font=big, fill="white")
        d.text((w - 150, 18), f"t = {f / fps:4.1f} s", font=mid, fill="white")

        i = pos.get(f)
        stepped = cp is not None and f >= cp
        p = None
        if i is not None:
            x1, y1, x2, y2 = track.bbox[i]
            occluded = i < len(track.occlusion) and track.occlusion[i] > 0
            pred = preds[i]
            p = pred[0] if pred else None
            col = _colour(p) if p is not None else (180, 180, 180)
            d.rectangle([x1, y1, x2, y2], outline=col, width=4)
            if pred:
                for k, (tx, ty) in enumerate(pred[1][::3]):
                    r = 5 - k // 2
                    d.ellipse([tx - r, ty - r, tx + r, ty + r], fill=col + (220,))
            if occluded:
                d.text((x1, y2 + 6), "partly hidden", font=small, fill=(255, 220, 120))

        # probability bar, bottom left
        bx, by, bw, bh = 20, h - 90, 420, 26
        d.rectangle([0, h - 132, 470, h], fill=(0, 0, 0, 150))
        d.text((bx, h - 125), f"Model: P(crossing within {lead_s:.1f} s)", font=small, fill="white")
        d.rectangle([bx, by, bx + bw, by + bh], outline="white", width=2)
        if p is not None:
            d.rectangle([bx + 2, by + 2, bx + 2 + int((bw - 4) * p), by + bh - 2], fill=_colour(p))
            d.text((bx + bw - 70, by + 32), f"{p:4.2f}", font=mid, fill="white")
        else:
            wait = "watching (needs 0.8 s)" if i is not None else "no pedestrian in view"
            d.text((bx, by + 32), wait, font=small, fill=(200, 200, 200))
        if p is not None:
            truth = "STEPPED INTO ROAD" if stepped else "on pavement"
            d.text((bx, by + 34), truth, font=small,
                   fill=(255, 90, 90) if stepped else (200, 200, 200))
        ff.stdin.write(img.convert("RGB").tobytes())
    ff.stdin.close()
    ff.wait()
    # how early the forecast fired, for the caption
    alarm = next((int(track.frames[k]) for k, pr in enumerate(preds) if pr and pr[0] > 0.5), None)
    lead = None if alarm is None or cp is None else (cp - alarm) / fps
    print(f"{vid} {scenario:9s} stepped_in={cp} first P>0.5 at frame {alarm} "
          f"-> warning {'n/a' if lead is None else f'{lead:+.2f} s'} before stepping in")
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="data/carla_video")
    ap.add_argument("--pose-cache", default="data/pose_carla_video.npz")
    ap.add_argument("--checkpoint", default="artifacts/carla_video_model.pt")
    ap.add_argument("--config", default="configs/carla.yaml")
    ap.add_argument("--out", default="results/videos")
    args = ap.parse_args()

    cfg = load(args.config)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_model(ck["model_name"], ModelConfig(**ck["config"]))
    model.load_state_dict(ck["state_dict"])
    model.eval()

    db = CARLARecordings(args.root)
    with np.load(args.pose_cache) as z:
        poses = {k: z[k] for k in z.files}
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    fps = 20
    lead_s = cfg.data.lead / fps
    for vid in db.video_ids():
        path = render(db, vid, model, poses, cfg.data.window, lead_s, out_dir, fps)
        print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
