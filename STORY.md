# Pedestrian intent: the story so far

**The question:** will this pedestrian step onto the road in the next 1.5 seconds? A
self-driving car wants to know *before* the person starts walking. The model watches 16
video frames of a pedestrian and combines three kinds of input:

- **pose**: the body's joint positions, from MediaPipe (a pose-estimation tool)
- **scene context**: the pedestrian's box, how far they are from the road, whether they
  are hidden behind something, the car's own speed, and the path so far
- **gesture head**: a small extra network trained to spot hand waves, nods and looks

If you only read one thing: **on real pedestrians (the JAAD dataset), scene context does
almost all the work. A cross-validated test on 16 Nov found that adding pose or the
gesture head gives no measurable gain. The earlier "+0.25 AP for fusion over pose-only"
is real on JAAD's official split, but that is a split where pose alone is no better than a
coin flip. Across other splits the gap almost disappears.**

Words used here:

- **AP (average precision)**: how well the model ranks crossers above non-crossers,
  from 0 to 1. A model that guesses scores about the share of crossers in the test set.
- **AUC**: the chance a random crosser gets a higher score than a random non-crosser.
  0.5 is a coin flip, 1.0 is perfect. Unlike AP, it does not depend on how many crossers
  the test set has.
- **Split by video**: no video is ever in both the training and the test data, so the
  model cannot memorise a street.
- **Cross-validation**: repeat the test on several different train/test splits, so the
  answer does not hinge on which videos happened to be held out.

---

## Past (Aug - Nov 2026)

**Simulator first (CARLA, 3 Sep).** 222 scripted crossing episodes with exact labels.
Fusion (pose + context + gesture) reached AP 0.943 against 0.830 for pose alone, and its
gain was 2.5x larger when the pedestrian was hidden behind something (occluded).

**Real pedestrians (JAAD).** 2.9 GB of clips downloaded, MediaPipe run over 686 tracks
(132,700 pedestrian-frames). On JAAD's own train/test split, 3 seeds:

| arm | AP | AUC |
|---|---|---|
| pose only | 0.385 | 0.546 |
| fusion | 0.633 | 0.766 |

Two things did **not** carry over from the simulator:

- The occlusion advantage (2.5x in CARLA) was 0.8x on JAAD, inside the noise.
- The gesture head showed no measurable effect, with or without pose (+0.023 AP against a
  seed spread of 0.037).

And one loose thread: a context-only model **with no pose at all**, run in a different
script, scored 0.634, about the same as fusion. That needed a proper test.

---

## Present (16 Nov 2026, overnight)

### A clean four-way comparison (`scripts/factorial_cv.py`)

Four versions of the model, trained on exactly the same data with the same seeds, so any
difference between them is a fair, paired comparison:

| arm | pose | scene context | gesture head |
|---|---|---|---|
| pose only | yes | - | - |
| context | (zeroed) | yes | - |
| context + pose | yes | yes | - |
| full (the project's model) | yes | yes | yes |

**Test 1 - 5-fold cross-validation by video** (all 7,060 JAAD windows from 143 videos,
10 seeds per fold, 200 trained models, 31 minutes):

| arm | AP | AUC |
|---|---|---|
| pose only | 0.640 | 0.627 |
| **context** | **0.685** | **0.668** |
| context + pose | 0.651 | 0.652 |
| full | 0.654 | 0.656 |

| comparison | AP difference | folds where it helps | 95% range over folds |
|---|---|---|---|
| does pose add to context? | -0.033 | 2 of 5 | -0.098 to +0.041 |
| does the gesture head add? | +0.002 | 2 of 5 | -0.013 to +0.020 |
| full vs pose only | +0.014 | 2 of 5 | -0.052 to +0.080 |

**Test 2 - JAAD's official split** (the split all earlier numbers used), 10 seeds:

| arm | AP | AUC |
|---|---|---|
| pose only | 0.372 | **0.519** |
| context | 0.638 | 0.759 |
| context + pose | 0.621 | 0.747 |
| full | 0.635 | 0.760 |

Full vs pose only: **+0.264 AP**, so the old headline reproduces exactly on this split.

### What it means

- **Scene context carries the signal.** On both tests, context alone is as good as the
  full model or better. Adding pose never helped by a measurable amount, and on average it
  slightly hurt.
- **The gesture head is a clear null.** +0.002 AP over 200 paired models.
- **The big fusion gain belongs to one split.** On JAAD's official test videos, pose alone
  scores AUC 0.52, a coin flip, so "fusion beats pose-only" there mostly means "context
  beats nothing". On five other splits, pose alone does reasonably (AUC 0.63) and the gap
  shrinks to +0.014 AP, within the noise.
- One fold is much harder than the others (fold 1: every arm drops), which is why a single
  16-video test set could never settle these questions.
- Honest limit: MediaPipe pose on real dashcam video is noisy, and small pedestrians often
  get poor skeletons. "Pose adds nothing" is a statement about *this* pose pipeline on
  JAAD, not about body language in general.

**For the CV / interviews:** the line "combining the two worked better than pose alone on
real JAAD video" is true on JAAD's official split only. The claim that holds up is:
*"scene context carried the prediction; pose and a gesture head added nothing measurable
under cross-validation"*. That is a stronger thing to be able to say, and to defend.

### Is it the driver's reaction? (`scripts/ego_leak_cv.py`, 30 Nov)

Three of the 23 context numbers describe **our own car**, not the pedestrian: its speed, its
acceleration, and box height x speed. JAAD was filmed by a human driver who slows down for
people about to cross, so the model could "predict" crossing by noticing the car braking.
On a self-driving car that would be circular. Tested with 5 versions of the model, same 5
video folds, 5 seeds each (125 models, 12 minutes):

| arm | AP | AUC | AP while car cruising |
|---|---|---|---|
| context (all 23) | 0.693 | 0.674 | 0.678 |
| context without the car's own speed | 0.689 | 0.664 | 0.679 |
| the car's own speed only | 0.535 | 0.511 | 0.588 |
| context without car speed + pose | 0.653 | 0.654 | 0.646 |
| pose only | 0.634 | 0.625 | 0.627 |

("While car cruising" = the 20% of windows where the car was never stopped or slowing down
in the 16 frames watched, i.e. before any visible driver reaction.)

- **No leak on JAAD.** Removing the car's speed changes AP by +0.004 (95% range -0.020 to
  +0.031). The car's speed alone scores AUC 0.51, a coin flip.
- So context wins because of **where the pedestrian is and how they move** (box position,
  distance to the car's path, velocity), not because of the driver.
- Pose still adds nothing once the car's speed is gone (-0.036 AP, helps in 1 of 5 folds).
- Limit: JAAD's car speed is a coarse label (stopped / slow / fast / slowing / speeding
  up). PIE has real speedometer data, and published work (PIP-Net, CAPFI) finds models do
  lean on it there, so the check still matters for PIE or a real car.

### Was it the pose estimator? RTMPose instead of MediaPipe (30 Nov)

MediaPipe was built for one large person close to the camera (fitness videos). On JAAD's
dashcam pedestrians (median box 190 px tall, 20% under 100 px) it returned **no skeleton at
all on 38.2% of pedestrian-frames**. RTMPose-m (OpenMMLab, top-down, uses the box we already
have, 16 ms per crop on CPU via onnxruntime) returns one on all but 0.1% (boxes too small to
try). Same 5 folds, same 10 seeds, same 200-model factorial, only the pose cache changed
(`data/pose_jaad_rtm.npz`, `--backend rtmpose`):

| arm | AP MediaPipe | AP RTMPose | AUC MediaPipe | AUC RTMPose |
|---|---|---|---|---|
| pose only | 0.640 | **0.677** | 0.627 | **0.697** |
| context (pose zeroed) | 0.685 | 0.685 | 0.668 | 0.668 |
| context + pose | 0.651 | 0.690 | 0.652 | 0.687 |
| full | 0.654 | **0.701** | 0.656 | **0.701** |

| comparison | MediaPipe dAP | RTMPose dAP | RTMPose 95% range over folds |
|---|---|---|---|
| does pose add to context? | -0.033 | +0.005 | -0.061 to +0.072 |
| does the gesture head add? | +0.002 | +0.011 | -0.007 to +0.029 |
| full vs pose only | +0.014 | +0.023 | -0.005 to +0.055 |

- **The pose estimator was the problem.** Pose alone goes from AUC 0.63 to 0.70, now on a
  par with context alone, and pose no longer drags the combined model down.
- **The full model is now the best arm** (AP 0.701, AUC 0.701), but its gain over context
  alone (+0.016) is still inside the fold noise. Pose and context look like two routes to
  the same information (where the person is heading), not complementary ones.
- On the hardest fold (fold 1), where context alone falls to AP ~0.40, RTMPose pose holds
  ~0.55-0.61: pose is the more robust input when context fails.
- The "context row" is identical between runs, as it must be (pose is zeroed there). A
  free check that nothing else changed.

### CARLA videos for slides (30 Nov)

`scripts/render_carla_video.py` draws the model's live P(crossing within 1.5 s), its
predicted path, and the ground-truth "stepped into road" moment onto freshly recorded
CARLA episodes (`data/carla_video`, 7 episodes, model trained on `data/carla_run`).
Warnings fired 1.25-1.65 s before stepping in for all four crossers; one of two
non-crossers was a false alarm. Illustration only, not a measurement.

---

## Future

1. ~~**Better pose, then re-test.**~~ Done 30 Nov with RTMPose: pose now matches context
   on its own, but still adds nothing measurable on top of it.
2. **Look at what context is using.** Own-car speed is ruled out (30 Nov). Next: ablate
   the pedestrian-side channels (distance to road, box position, past path, occlusion).
3. **PIE dataset** (74 GB of clips, not downloaded) for a second real-world test.
4. Report AUC alongside AP everywhere, since test sets differ in how many people cross.
