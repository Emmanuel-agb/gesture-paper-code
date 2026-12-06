# Protocol Freeze — Day 1
Date: December 6, 2026. Frozen before any model is trained. Any change after this point must be recorded here with a reason and date; the test pool is not touched until Day 3.

## Data source (frozen)
- HaGRID annotations, official repository https://github.com/hukenovs/hagrid
- Archive: `data/annotations.zip` (719,041,314 bytes, MD5 `46682b480699c04717821a58b0a192df`), the current official annotations release (v2 archive; only the 18 v1 classes are used — see DATA_CHECK.md for the deviation note).
- No images are used for the main experiment. Features come from the annotation landmarks, verified against MediaPipe on a 12-image subsample (see MediaPipe cross-check below).

## Class split (fixed in advance, from the plan — unchanged)
- **Known (12):** call, dislike, fist, four, like, mute, ok, one, palm, peace, rock, stop
- **Unknown (6, never trained on, never calibrated on):** three, three2, two_up, two_up_inverted, peace_inverted, stop_inverted
- `no_gesture` is excluded from all headline metrics (may appear as a clearly labeled appendix distractor analysis only).
- **Alternate split (robustness check, run only after the headline configuration is complete):** unknowns = dislike, mute, rock, three, two_up, peace_inverted.

## Pools (subject-disjoint by user_id; official splits verified 0 shared users)
- **Train pool:** official `train` split. Up to 5,000 usable samples per known class (usable = 19,872-23,895/class available; cap 5,000).
- **Calibration pool:** official `val` split. 1,000 samples per known class + 1,000 per unknown class (val usable 2,923-2,996/class available). All thresholds and hyperparameters are tuned here only.
- **Test pool:** official `test` split. 1,000 samples per known class + 1,000 per unknown class (test usable 4,877-4,991/class available). Touched once per configuration, on Day 3.
- Sampling within pools: fixed seed 31337 for all pool construction; subject-disjointness is inherited from the official splits (verified 0 user overlap), so no re-splitting by user is needed.

## Feature extraction (frozen)
Per sample, from the annotation record:
1. Select the **target hand**: the hand whose label equals the sample's class (labels and hand_landmarks are aligned by position). Samples where the target hand's landmark list is empty are dropped; drop counts per class are in DATA_CHECK.md (0.2-3.1%).
2. Take that hand's 21 `[x, y]` landmarks (normalized 0-1 coordinates). **Clip** any coordinate outside [0,1] to [0,1] (max observed deviation ~0.015; clipping affects at most ~186 points per ~20k-sample file).
3. Translate so the wrist (landmark 0) is the origin.
4. Scale by the wrist-to-middle-finger-MCP distance (landmark 0 to landmark 9).
5. Flatten to a 42-dimensional vector. No other feature engineering in the headline configuration. (Sensitivity variant adding the 5 fingertip-to-wrist distances may be reported as an ablation, labeled as such.)

## Few-shot evaluation (frozen)
- Episodic, mirroring the MSCL-X paper: each episode draws a K-shot support set per known class from the train pool, builds prototypes, and scores a fixed query set from the test pool (15 queries per known class + 15 per unknown class per episode, 1,000 episodes, fixed seeds).
- K in {1, 5, 10}. A full-data condition (prototypes and encoder trained on the whole train pool) is the upper reference, not the headline.

## Conditions, rejection scores, baselines, metrics (frozen — unchanged from the plan)
- Conditions: C0 prototype-only (42-d raw features); C1 learned embedding (MLP 42-128-64, ReLU, dropout 0.1, trained once on the full train pool and frozen; prototypes are support means in the 64-d embedding).
- Rejection scores, in planned order: (1) Euclidean distance to nearest prototype; (2) Mahalanobis distance (covariance from the train pool per class with shrinkage, never from the support set alone); (3) Mahalanobis + per-class Weibull tail fit on calibration distances; (4) raw Gaussian log-likelihood as a documented control, run once, reported as found, not tuned.
- Baselines: B1 closed-set MLP with softmax threshold (MSP); B2 OpenMax on the MLP head. Thresholds from the calibration pool by the same rule (maximize normalized accuracy).
- Metrics (definitions identical to the MSCL-X paper): known-class accuracy (AKS), unknown rejection rate (AUS), macro-F1 over 12 known classes + unknown as one class, normalized accuracy (NA, mean of per-class accuracies over 13 terms). AUROC of each rejection score as a threshold-free diagnostic.
- Every configuration is scored on the test pool exactly once. All configurations run are reported, including failures, in the results pack.

## MediaPipe cross-check
Done December 6, 2026. Method: 12 sample images (2 per class x call, fist, one, peace, three, stop_inverted) pulled individually by HTTP range request from the `cj-mills/hagrid-sample-30k-384p` Hugging Face sample archive, matched by image UUID to the train annotations. MediaPipe 1.3.0 HandLandmarker (official `hand_landmarker.task` model, CPU, XNNPACK) run on each; detected landmarks compared to the annotation target hand (the hand whose label matches the class) by mean per-point Euclidean distance in normalized coordinates. Full per-image results: `mediapipe_check/crosscheck_results.json`; images saved in `mediapipe_check/`.

- **9 of 12 images: near-perfect agreement.** Mean per-point distance 0.0020-0.0045; 100% of the 21 points within 0.02 of the annotation. This licenses describing the features as MediaPipe-style landmarks.
- **1 of 12 (peace, 001764c7): moderate disagreement**, mean 0.0549, only 19% of points within 0.02. Same gesture, same hand; displacement grows toward the fingertips (0.014 at finger bases, up to 0.10 at fingertips), consistent with a scale difference between MediaPipe run on the 384p sample image (853x384, the most aspect-distorted image in the set) and the annotation generated on the FullHD original. Recorded as a sample-image artifact, not an annotation error.
- **1 of 12 (three, 0051ed49, two-hand image): MediaPipe found the other hand.** The image's hands are labeled `three` and `no_gesture`; MediaPipe detected only the `no_gesture` hand, which matches its annotation to 0.0146 mean distance — confirming the per-hand label alignment and annotation accuracy for the hand it did find. The target hand was missed on the downscaled sample.
- **1 of 12 (stop_inverted, 001dc6a6): no hand detected** on the downscaled sample.
- Bottom line: the annotation landmarks are trustworthy MediaPipe-style landmarks. Target hand found in 10/12 images (9 near-perfect, 1 moderate); the two failures are detection misses on downscaled sample images, not annotation errors.

Environment note for Day 2+: MediaPipe 1.3.0 + opencv-python-headless installed in `~/workspace/.pylibs`. On this VM, MediaPipe's native library needs system EGL/GLES libraries that are absent (apt is proxy-blocked); the working setup is `~/workspace/.locallib/` containing Mesa `libEGL.so.1` (libglvnd dispatch, extracted from the Ubuntu `libegl1` .deb), `libEGL_mesa.so.0` (extracted from `libegl-mesa0` .deb), and Chromium `libGLESv2.so.1/.so.2`, run with `LD_PRELOAD=/lib/x86_64-linux-gnu/libGL.so.1 LD_LIBRARY_PATH=/home/hatch/workspace/.locallib PYTHONPATH=/home/hatch/workspace/.pylibs`. The main experiment does not need MediaPipe at runtime (features come from annotations), so this is only needed for verification work.

## Changes from the plan forced by the real data
1. **Data source is the v2 annotations archive, not v1-only files.** The official repo no longer serves a v1-only annotations archive. Only the 18 v1 classes are used; the protocol (class split, pools, caps) is unaffected. Recorded in DATA_CHECK.md.
2. **Target-hand selection rule added.** ~20-25% of samples show two hands performing two *different* gestures. The plan said "the leading hand's 21 landmarks" without defining which hand that is when two are present. Frozen rule: use the hand whose label matches the sample's class. Verified that every sample contains its file class in its labels list.
3. **Out-of-range coordinates are clipped, not dropped.** A small number of landmark points fall slightly outside [0,1] (max ~0.015). Clipping preserves the sample and changes a coordinate by at most 0.015 in normalized units. The plan's "drop samples with missing landmarks" still applies to empty landmark lists only.
4. **No cap reductions.** All pool caps are met with large margins; no change to the plan's caps.
