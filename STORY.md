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

---

## Future

1. **Better pose, then re-test.** Run a stronger pose model (or filter out tiny boxes where
   MediaPipe fails) and check whether pose starts to add over context.
2. **Look at what context is using.** Ablate inside context (distance to road, own-car
   speed, occlusion flag, past path) to find which part carries the prediction.
3. **PIE dataset** (74 GB of clips, not downloaded) for a second real-world test.
4. Report AUC alongside AP everywhere, since test sets differ in how many people cross.
