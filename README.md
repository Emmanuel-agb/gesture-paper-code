# Open-Set Hand Gesture Recognition on Landmark Features: A Held-Out Protocol and Rejection-Rule Study

Code for the paper "Open-Set Hand Gesture Recognition on Landmark Features: A Held-Out Protocol and Rejection-Rule Study" by Emmanuel Mawuli Agbator.

## What this is

Most hand gesture systems only recognize gestures they were trained on. When they meet a gesture they have never seen, they guess anyway, and they guess with confidence. This project asks a different question: can a system recognize the gestures it knows and say "I do not know" when it meets one it does not?

The work uses hand landmarks (21 points per hand, the format MediaPipe Hands produces) from the HaGRID dataset. It trains on 12 known gestures and tests rejection on 6 unknown gestures that were never trained on, including deliberately hard near-duplicates. It compares four rejection scores (Euclidean distance, Mahalanobis distance, Mahalanobis with a per-class Weibull tail, and raw Gaussian log-likelihood) and two baselines (a softmax threshold and OpenMax), in a few-shot setting of 1, 5, and 10 examples per gesture.

The honest contribution is the protocol and the study, not a new method. The rejection rules follow prototypical networks, OpenMax, and earlier prototype-based open-set gesture work. The paper reports what the rules actually do, including the places where they fail.

## Data

The data is HaGRID (Kapitanov et al., arXiv:2206.08219, 2022), from the official repository https://github.com/hukenovs/hagrid. Only the annotation files are used, not the images. The annotations already contain the 21 hand landmarks and a user ID for every sample, so the whole experiment runs on landmark numbers alone. This work uses the 18 v1 gesture classes from the current official annotations archive (the v2 release). HaGRID is released under the authors' variant of the CC BY-SA 4.0 license; research use is permitted with attribution and share-alike on derived data. Please cite the HaGRID paper if you use the data.

The annotations archive is 719 MB and is NOT included in this repository. Download it from the official HaGRID repository link and place it where `features.py` expects it (see below).

## How to reproduce

All files sit at the root of this repository (flat layout). The scripts were written for one machine, so set the paths first:

1. Install the requirements: `pip install -r requirements.txt`. MediaPipe is only needed for the optional landmark cross-check, not for the main experiment.
2. Download the HaGRID annotations archive (`annotations.zip`, 719 MB) from the official repository and set `ANN_ZIP` in `features.py` (line 23) to its path.
3. Set `BASE` at the top of `day2_calibration.py` (line 32) and `build_results_pack.py` (line 9) to the folder that holds these files. `day3_test_pass.py` takes its paths from `day2_calibration.py`.
4. Create the folders `data/pools` and `results` in that folder.
5. Day 2, pipeline and calibration: run `python day2_calibration.py`. This builds the frozen train pool (12 known classes x 5,000 samples) and calibration pool (12 known + 6 unknown x 1,000) from the train and val annotation splits, trains the small MLP embedding once, tunes every threshold on calibration data only, and writes `day2_numbers.json` and `day2_calibration_check.md`.
6. Day 3, the single test pass: run `python day3_test_pass.py`. This builds the test pool from the test annotation split, scores every method once with the frozen thresholds, and writes `day3_numbers.json` and `day3_run_log.txt`. Do not re-tune anything on the test pool.
7. Build the results pack: run `python build_results_pack.py` to regenerate `results_pack.md` from the two JSON files.
8. Figure (optional): set the path to `day3_numbers.json` in `make_figure.py` (line 11) and run it.

Total runtime on CPU is under 10 minutes. The trained MLP weights are included as `mlp_c1.pt` (60 KB); Day 2 retrains the MLP and overwrites it if you run the full reproduction.

## Headline results (test pool, K = 5 examples per gesture)

From the single test pass in `results_pack.md` (1,000 episodes x 15 queries per class, thresholds frozen from calibration):

- Best normalized accuracy: Gaussian log-likelihood on the learned embedding, 0.930 (known-class accuracy 0.981, unknown rejection 0.319).
- Best unknown rejection: Mahalanobis distance on raw landmarks, 0.751 of unknown gestures rejected.
- Best macro-F1: Mahalanobis with a per-class Weibull tail on raw landmarks, 0.897.
- The learned embedding beats plain landmark prototypes on known gestures by a large margin at every K: 0.798 vs 0.426 (K=1), 0.933 vs 0.477 (K=5), 0.954 vs 0.514 (K=10).
- OpenMax is a weak baseline here: it rejects essentially nothing (unknown rejection 0.000). Euclidean distance is anti-informative as a rejection score.
- One unknown gesture leaks: `two_up` is rejected at most 0.099 by any method at any K. Every other unknown is rejected 0.81 to 0.99 by Mahalanobis.

## What the results mean (and what did not transfer)

In the author's earlier MSCL-X study on wireless signals, raw Gaussian likelihood failed as a rejection score (AUROC 0.488, worse than chance). Here it works and has the best normalized accuracy at every K. The paper reports this plainly: the MSCL-X failure was a covariance-estimation failure (5 support examples in 128 dimensions), not a property of likelihood rejection in general. Here the covariances come from the full train pool (5,000 samples per class) with shrinkage, so the likelihood is well estimated. As a pure rejection score Mahalanobis is still far better (AUROC 0.967 vs 0.737); the likelihood wins normalized accuracy through known-class accuracy, because that metric weights the 12 known classes 12:1 against the unknown class.

## Protocol discipline

- The protocol was frozen before any model was trained (`PROTOCOL_FREEZE.md`). The class split, pool sizes, and evaluation settings were fixed in advance.
- All thresholds and hyperparameters are tuned on the calibration pool only. The test pool is touched once per configuration.
- Train, calibration, and test pools use different people (subject-disjoint by `user_id`; the official HaGRID splits share zero users).
- Two things the paper states honestly: (a) a Day 2 bug (logits computed with dropout active) was found and corrected before the test pass, with baseline thresholds re-derived in eval mode; (b) the Mahalanobis, Gaussian, and Weibull scores use full-train-pool class statistics, not episode prototypes, so their flatness across K is by construction. Only the Euclidean score measures distance to the episode's K-shot prototype.
- The predeclared alternate class split was not run; the Limitations section of the paper says so.

## Files in this repository

- `features.py` - Feature extraction (target-hand selection, clipping, wrist-centering, scaling) and pool construction from the annotations.
- `day2_calibration.py` - Day 2: builds the pools, trains the MLP embedding, tunes all thresholds on calibration, writes the calibration results.
- `day3_test_pass.py` - Day 3: the single test pass with frozen thresholds. Reads the pools and weights from `data/pools`.
- `build_results_pack.py` - Regenerates `results_pack.md` from `day2_numbers.json` and `day3_numbers.json`.
- `make_figure.py` - Generates Figure 1 from `day3_numbers.json` only.
- `mlp_c1.pt` - Trained MLP embedding weights (42-128-64, dropout 0.1).
- `results_pack.md` - Full results pack: six traced tables, frozen thresholds, calibration vs test comparison.
- `day2_numbers.json` - Machine-readable Day 2 calibration results.
- `day3_numbers.json` - Machine-readable Day 3 test results, including per-class breakdowns.
- `day2_calibration_check.md` - Day 2 calibration report.
- `DATA_CHECK.md` - Day 1 data verification: per-class usable sample counts, landmark quality, subject disjointness, MediaPipe cross-check.
- `PROTOCOL_FREEZE.md` - The frozen protocol: class split, pools, feature extraction, evaluation settings, and the changes the real data forced.
- `requirements.txt` - Python dependencies.

Not included: the 719 MB `annotations.zip` (download it from the official HaGRID repository) and the built `.npz` pools (14 MB total; they are rebuilt from the annotations by running `day2_calibration.py` and `day3_test_pass.py`).
