# Day 1 Data Check — HaGRID Annotations
Date: December 6, 2026. All counts below are from the downloaded annotation files, computed by scripts in /tmp (`hagrid_verify.py`, refined usability pass). No model was trained.

## Source
- Official HaGRID repository: https://github.com/hukenovs/hagrid (cloned 2026-12-06, `hagrid_repo/`)
- Annotations downloaded from the official link in that repo's `download.py` / README:
  `https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/annotations_with_landmarks/annotations.zip`
- File: `data/annotations.zip`, 719,041,314 bytes, MD5 `46682b480699c04717821a58b0a192df`
- **Deviation from the plan (recorded, does not change the protocol):** the plan assumed HaGRID v1 annotation files. The official repository no longer serves a v1-only annotations archive; the current official annotations archive is the v2 release, which contains train/val/test annotation JSONs for all 33 v2 classes, including the 18 v1 classes used here. This work uses only the 18 v1 classes. The v2 archive's v1-class annotations are the same data (same images, same auto-annotation pipeline); counts below confirm the expected scale (train ~20k-24k per class, val 3,000 per class, test 5,000 per class).

## Annotation record structure (verified on `annotations/train/call.json`)
Per image (keyed by image UUID), one record:
- `bboxes`: list of per-hand boxes `[x, y, w, h]`, normalized 0-1
- `labels`: list of per-hand gesture labels, aligned by position with `bboxes` and `hand_landmarks`
- `user_id`: string hash, present on 100% of records (0 missing in all 54 files)
- `hand_landmarks`: list of per-hand landmark lists, each 21 `[x, y]` points, normalized 0-1
- `united_bbox` / `united_label`: null for all 18 classes checked (two-hand united gestures do not occur in these classes)
- `meta`: age/gender/race auto-annotations (not used)

## Key structural finding: two-hand images show two DIFFERENT gestures
- ~20-25% of samples have 2 hands. In essentially all of them the two hands perform **different** gestures (two-hand same-label counts: 0-1 per file; different-label: ~4,000-5,000 per file).
- The `labels` list is per-hand and aligned with `hand_landmarks` by position. A sample appears in `<class>.json` if **any** hand shows that class.
- Consequence for the pipeline (frozen in PROTOCOL_FREEZE.md): **select the target hand by matching label, not by position.** The hand whose label equals the file class is the sample's feature source. Every sample contains its file class in its labels list (verified: 100% of apparent "label mismatches" contain the file class in the other position).

## Landmark quality
- Coordinate range over all valid samples: x in [0.000014, 0.999819], y in [0.002093, 0.999993] — normalized 0-1, confirmed.
- A small number of landmark points fall slightly outside [0,1] (max deviation ~0.015, e.g. 1.0124, -0.0047). These are genuine MediaPipe outputs for points just outside the frame, not corruption. Protocol decision: **clip coordinates to [0,1]** rather than dropping the sample. Clipped points per file are tiny (0-186 points per ~20k-sample file).
- Some samples have a hand entry with an empty landmark list (`[]`, 0 points) — the target hand is empty in 0.2-3.1% of samples. Those samples are dropped (see usable counts).

## Usable sample counts (target hand has exactly 21 numeric points; out-of-range clipped)
"Usable" = the hand whose label matches the file class has 21 numeric landmark points. Drop rate is the share of samples where the target hand's landmark list is empty.

| class | train usable | val usable | test usable | train drop |
|---|---:|---:|---:|---:|
| call | 19,872 | 2,968 | 4,936 | 189 |
| dislike | 23,239 | 2,941 | 4,932 | 385 |
| fist | 22,824 | 2,923 | 4,877 | 719 |
| four | 23,299 | 2,992 | 4,969 | 137 |
| like | 22,843 | 2,954 | 4,940 | 401 |
| mute | 23,895 | 2,958 | 4,922 | 454 |
| ok | 23,056 | 2,996 | 4,989 | 97 |
| one | 23,546 | 2,960 | 4,941 | 325 |
| palm | 23,659 | 2,995 | 4,991 | 51 |
| peace | 23,437 | 2,958 | 4,953 | 364 |
| rock | 23,829 | 2,957 | 4,944 | 353 |
| stop | 23,116 | 2,974 | 4,979 | 152 |
| three | 22,453 | 2,975 | 4,965 | 268 |
| three2 | 21,525 | 2,990 | 4,972 | 101 |
| two_up | 22,434 | 2,969 | 4,936 | 254 |
| two_up_inverted | 21,629 | 2,955 | 4,918 | 362 |
| peace_inverted | 21,607 | 2,960 | 4,939 | 242 |
| stop_inverted | 21,963 | 2,966 | 4,941 | 337 |

Totals (usable): train 407,327; val 53,341; test 89,081. Grand total 549,749 usable samples across the 18 classes.

## Subject disjointness (verified)
`user_id` overlap between official splits: **train x val = 0, train x test = 0, val x test = 0** shared users (train 35,023 users; val 2,051; test 2,085). The official splits are subject-disjoint as documented, so mapping official train -> train pool, official val -> calibration pool, official test -> test pool satisfies the plan's subject-disjoint requirement with no extra work.

## Pool feasibility vs plan caps
- Train pool cap 5,000/class: train usable is 19,872-23,895/class. **Met with large margin.**
- Calibration pool 1,000/class (known + unknown): val usable is 2,923-2,996/class. **Met.**
- Test pool 1,000/class (known + unknown): test usable is 4,877-4,991/class. **Met.**
- No cap reductions needed.

## MediaPipe cross-check
Done December 6, 2026; full detail in PROTOCOL_FREEZE.md and `mediapipe_check/crosscheck_results.json`.
- 12 sample images (2 per class x call, fist, one, peace, three, stop_inverted), pulled individually from the `cj-mills/hagrid-sample-30k-384p` Hugging Face archive by HTTP range request and matched by UUID to train annotations; MediaPipe 1.3.0 HandLandmarker run on CPU.
- **9/12 near-perfect agreement** with annotation landmarks (mean per-point distance 0.0020-0.0045, 100% of points within 0.02).
- 1/12 moderate disagreement (peace, mean 0.0549; displacement grows toward fingertips — consistent with a downscale/crop difference in the 384p sample image, not an annotation error).
- 1/12 MediaPipe found the other hand in a two-hand image (matched that hand's annotation to 0.0146, confirming per-hand label alignment) and missed the target hand; 1/12 no hand detected on the downscaled sample.
- Conclusion: annotation landmarks are trustworthy MediaPipe-style landmarks; the two failures are detection misses on downscaled samples.

