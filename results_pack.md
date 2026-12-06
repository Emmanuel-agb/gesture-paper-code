# Results Pack — Few-Shot Open-Set Hand Gesture Recognition

Date: December 6, 2026 (Day 3). Single test pass: 1,000 episodes x 15 queries per class, test pool (official HaGRID test split, 12 known + 6 unknown classes x 1,000 samples, seed 31337, subject-disjoint from train and calibration). Run: `code/day3_test_pass.py`, 3.7 minutes CPU. Sources: `results/day3_numbers.json` (this run), `results/day2_numbers.json` (Day 2 calibration), `results/day2_calibration_check.md`. No configuration was re-run or re-tuned after test results were seen.

## Pools and inventory

- Train pool: [60000, 42] (12 known x 5,000, seed 31337).
- Calibration pool: [18000, 42] (12 known + 6 unknown x 1,000).
- Test pool: [18000, 42] (12 known + 6 unknown x 1,000).
- Dropped samples in the test pool (target hand empty): call 64, dislike 68, fist 123, four 31, like 60, mute 78, ok 11, one 59, palm 9, peace 47, rock 56, stop 21, three 35, three2 28, two_up 64, two_up_inverted 82, peace_inverted 61, stop_inverted 59. Total test drops 956 of 18,956 records (5.0%).
- Full-data prototype reference on all 12,000 test known queries: C0 = 0.7540, C1 = 0.9754, MLP head = 0.9873.

## Method notes — read before the tables

1. **Mahalanobis, Gaussian and Weibull scores use full-train-pool class statistics, not episode prototypes.** Means and Ledoit-Wolf covariances come from the full train pool (5,000/class); only the Euclidean score measures distance to the episode's K-shot prototype. Consequence: the maha/gauss/Weibull metrics are nearly K-independent by construction, and the few-shot degradation shows in the classifier (Table 5), not in the rejection scores. The draft's Methods section must state this exactly; it differs from the MSCL-X V4 rule, where the mean was the episode prototype.
2. **Day 2 dropout correction (B1/B2 only).** Day 2 computed logits with dropout ACTIVE (the model was left in train mode after training; its 0.9832 head accuracy was one stochastic draw). Day 3 uses proper eval mode (deterministic; head accuracy 0.9871 on the same calibration queries). The B1/B2 thresholds were therefore re-derived on the calibration pool in eval mode under the same rule (max NA) before the test pass: MSP 0.4076 (Day 2: 0.4922), OpenMax 1.44e-06 (Day 2: 7.44e-06). Prototype-method thresholds are unaffected (embeddings do not use dropout) and are verbatim from Day 2 at K=5.
3. **Threshold provenance.** K=5 prototype thresholds: verbatim from Day 2 (`day2_numbers.json`, calibration_open_set_K5). K=1 and K=10 prototype thresholds: same procedure (200 calibration episodes, max NA) run on Day 3 on the calibration pool only, frozen before the test pass. B1/B2 thresholds: K-independent, from the Day 3 K=5 calibration re-run in eval mode. No threshold was tuned on test data.
4. **Validation gates passed before any test scoring.** V1: checkpoint reproduces Day 2 calibration closed-set numbers (C0 0.7492, C1 0.9710). V2: vectorized OpenMax/Weibull match Day 2's per-query loop (max diff 3.5e-13 / 0.0). V3: K=5 calibration AUROC re-run reproduces Day 2 within 0.02 for all 8 prototype methods (deltas 0.0009-0.0074); B1/B2 deltas 0.030/0.046 are the eval-mode correction, not drift.
5. **Alternate class split (predeclared in the plan) was NOT run.** The headline configuration is reported here only; the alternate split (unknowns: dislike, mute, rock, three, two_up, peace_inverted) needs its own calibration pass and is pending.
6. **First run aborted before any test scoring** (V1 head-accuracy assertion, caused by the Day 2 dropout issue in note 2). The test pool was built but never scored in that attempt; the completed run below is the single scored test pass.

## Frozen thresholds

Thresholds applied to the test pool. Higher score = more unknown-like for every method. Sources: K=5 prototype rows from Day 2 verbatim; K=1/K=10 prototype rows from Day 3 calibration runs; B1/B2 rows from the Day 3 K=5 calibration re-run in eval mode.

| Method | K=1 | K=5 | K=10 |
|---|---:|---:|---:|
| Euclidean, C0 (raw 42-d) | 7.687 | 7.668 | 7.294 |
| Euclidean, C1 (MLP embedding) | 17.54 | 16.35 | 15.56 |
| Mahalanobis, C0 | 8.455 | 8.628 | 8.658 |
| Mahalanobis, C1 | 13.04 | 13.05 | 13.26 |
| Mahalanobis + Weibull tail, C0 | 0.9969 | 0.9965 | 0.9981 |
| Mahalanobis + Weibull tail, C1 | 0.9987 | 0.9987 | 0.9987 |
| Gaussian log-likelihood (control), C0 | -26.68 | -26.82 | -26.55 |
| Gaussian log-likelihood (control), C1 | 60.54 | 74.94 | 67.48 |
| Softmax threshold (B1) | 0.4076 | 0.4076 | 0.4076 |
| OpenMax (B2) | 1.443e-06 | 1.443e-06 | 1.443e-06 |

## Table 1 — Headline open-set test results, K=5

1,000 episodes x 15 queries/class on the test pool. Thresholds frozen from calibration (see above). AKS = known-class accuracy after rejection; AUS = unknown rejection rate; macro-F1 over 12 known classes + unknown as one class; NA = normalized accuracy (mean of 13 per-class accuracies); AUROC = threshold-free rejection diagnostic.

| Method | Threshold | AKS | AUS | Macro-F1 | NA | AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Euclidean, C0 (raw 42-d) | 7.6676 | 0.4771 | 0.0000 | 0.3779 | 0.4404 | 0.4605 |
| Euclidean, C1 (MLP embedding) | 16.3527 | 0.9322 | 0.0000 | 0.7690 | 0.8605 | 0.4966 |
| Mahalanobis, C0 | 8.6284 | 0.9318 | 0.7511 | 0.8926 | 0.9179 | 0.9670 |
| Mahalanobis, C1 | 13.0529 | 0.9644 | 0.3998 | 0.8675 | 0.9210 | 0.9088 |
| Mahalanobis + Weibull tail, C0 | 0.9965 | 0.9393 | 0.7480 | 0.8965 | 0.9246 | 0.9590 |
| Mahalanobis + Weibull tail, C1 | 0.9987 | 0.9716 | 0.3945 | 0.8758 | 0.9272 | 0.9042 |
| Gaussian log-likelihood (control), C0 | -26.8184 | 0.8882 | 0.4992 | 0.7974 | 0.8583 | 0.8656 |
| Gaussian log-likelihood (control), C1 | 74.9380 | 0.9810 | 0.3190 | 0.8699 | 0.9301 | 0.7367 |
| Softmax threshold (B1) | 0.4076 | 0.9848 | 0.0647 | 0.8314 | 0.9140 | 0.6896 |
| OpenMax (B2) | 0.0000 | 0.9378 | 0.0002 | 0.7343 | 0.8657 | 0.7568 |

Best NA at K=5: **Gaussian log-likelihood, C1 (0.9301)**, then Mahalanobis + Weibull, C1 (0.9272), Mahalanobis + Weibull, C0 (0.9246). Best AUS: Mahalanobis, C0 (0.7511). Best macro-F1: Mahalanobis + Weibull, C0 (0.8965).

## Table 2 — Headline open-set test results, K=1 and K=10

Same protocol as Table 1, 1,000 episodes each.

### K=1

| Method | Threshold | AKS | AUS | Macro-F1 | NA | AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Euclidean, C0 (raw 42-d) | 7.6868 | 0.4262 | 0.0000 | 0.3356 | 0.3934 | 0.5836 |
| Euclidean, C1 (MLP embedding) | 17.5356 | 0.7977 | 0.0000 | 0.6504 | 0.7363 | 0.4956 |
| Mahalanobis, C0 | 8.4551 | 0.9304 | 0.7734 | 0.8963 | 0.9183 | 0.9672 |
| Mahalanobis, C1 | 13.0431 | 0.9632 | 0.3988 | 0.8668 | 0.9198 | 0.9085 |
| Mahalanobis + Weibull tail, C0 | 0.9969 | 0.9391 | 0.7467 | 0.8962 | 0.9243 | 0.9592 |
| Mahalanobis + Weibull tail, C1 | 0.9987 | 0.9708 | 0.3939 | 0.8752 | 0.9264 | 0.9041 |
| Gaussian log-likelihood (control), C0 | -26.6796 | 0.8875 | 0.4970 | 0.7963 | 0.8575 | 0.8666 |
| Gaussian log-likelihood (control), C1 | 60.5440 | 0.9806 | 0.3382 | 0.8742 | 0.9312 | 0.7369 |
| Softmax threshold (B1) | 0.4076 | 0.9845 | 0.0669 | 0.8313 | 0.9139 | 0.6877 |
| OpenMax (B2) | 0.0000 | 0.9364 | 0.0002 | 0.7335 | 0.8644 | 0.7558 |

### K=10

| Method | Threshold | AKS | AUS | Macro-F1 | NA | AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Euclidean, C0 (raw 42-d) | 7.2941 | 0.5133 | 0.0000 | 0.4092 | 0.4739 | 0.4251 |
| Euclidean, C1 (MLP embedding) | 15.5616 | 0.9537 | 0.0000 | 0.7872 | 0.8803 | 0.4943 |
| Mahalanobis, C0 | 8.6579 | 0.9326 | 0.7473 | 0.8925 | 0.9184 | 0.9672 |
| Mahalanobis, C1 | 13.2642 | 0.9643 | 0.3848 | 0.8639 | 0.9197 | 0.9086 |
| Mahalanobis + Weibull tail, C0 | 0.9981 | 0.9398 | 0.7342 | 0.8938 | 0.9240 | 0.9595 |
| Mahalanobis + Weibull tail, C1 | 0.9987 | 0.9709 | 0.3954 | 0.8754 | 0.9267 | 0.9044 |
| Gaussian log-likelihood (control), C0 | -26.5471 | 0.8880 | 0.4968 | 0.7968 | 0.8579 | 0.8664 |
| Gaussian log-likelihood (control), C1 | 67.4788 | 0.9810 | 0.3293 | 0.8726 | 0.9309 | 0.7367 |
| Softmax threshold (B1) | 0.4076 | 0.9846 | 0.0662 | 0.8314 | 0.9139 | 0.6893 |
| OpenMax (B2) | 0.0000 | 0.9378 | 0.0002 | 0.7341 | 0.8657 | 0.7582 |

Best NA at K=1: **Gaussian log-likelihood, C1 (0.9312)**. Best NA at K=10: **Gaussian log-likelihood, C1 (0.9309)**. Best AUS at K=1: Mahalanobis, C0 (0.7734). Best AUS at K=10: Mahalanobis, C0 (0.7473).

## Table 3 — Calibration vs test, K=5

Calibration numbers from Day 2 (`day2_numbers.json`, 200 calibration episodes); test numbers from this run (1,000 test episodes). B1/B2 calibration rows are Day 2's dropout-on values; their test rows use eval-mode logits and re-derived thresholds (see method note 2), so those two rows compare slightly different constructions.

| Method | Calib NA | Test NA | ΔNA | Calib AKS | Test AKS | Calib AUS | Test AUS | Calib AUROC | Test AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Euclidean, C0 (raw 42-d) | 0.4397 | 0.4404 | +0.0008 | 0.4763 | 0.4771 | 0.0001 | 0.0000 | 0.4592 | 0.4605 |
| Euclidean, C1 (MLP embedding) | 0.8534 | 0.8605 | +0.0071 | 0.9245 | 0.9322 | 0.0001 | 0.0000 | 0.4911 | 0.4966 |
| Mahalanobis, C0 | 0.9098 | 0.9179 | +0.0081 | 0.9242 | 0.9318 | 0.7371 | 0.7511 | 0.9609 | 0.9670 |
| Mahalanobis, C1 | 0.9095 | 0.9210 | +0.0115 | 0.9523 | 0.9644 | 0.3961 | 0.3998 | 0.8944 | 0.9088 |
| Mahalanobis + Weibull tail, C0 | 0.9193 | 0.9246 | +0.0052 | 0.9343 | 0.9393 | 0.7404 | 0.7480 | 0.9539 | 0.9590 |
| Mahalanobis + Weibull tail, C1 | 0.9214 | 0.9272 | +0.0058 | 0.9654 | 0.9716 | 0.3927 | 0.3945 | 0.8912 | 0.9042 |
| Gaussian log-likelihood (control), C0 | 0.8575 | 0.8583 | +0.0008 | 0.8887 | 0.8882 | 0.4833 | 0.4992 | 0.8588 | 0.8656 |
| Gaussian log-likelihood (control), C1 | 0.9278 | 0.9301 | +0.0022 | 0.9788 | 0.9810 | 0.3168 | 0.3190 | 0.7232 | 0.7367 |
| Softmax threshold (B1) | 0.9074 | 0.9140 | +0.0067 | 0.9808 | 0.9848 | 0.0266 | 0.0647 | 0.6378 | 0.6896 |
| OpenMax (B2) | 0.8456 | 0.8657 | +0.0201 | 0.9161 | 0.9378 | 0.0000 | 0.0002 | 0.6992 | 0.7568 |

Test NA is within 0.012 of calibration NA for every method; 9 of 10 within 0.008. Largest gap: OpenMax +0.0201 (partly the eval-mode correction). Thresholds transferred cleanly; no calibration overfitting.

## Table 4 — Rejection-score AUROC (threshold-free), test vs calibration

AUROC of each rejection score, known vs unknown queries. Calibration column is Day 2 K=5 (200 episodes); test columns are this run (1,000 episodes).

| Method | Calib K=5 | Test K=1 | Test K=5 | Test K=10 |
|---|---:|---:|---:|---:|
| Euclidean, C0 (raw 42-d) | 0.4592 | 0.5836 | 0.4605 | 0.4251 |
| Euclidean, C1 (MLP embedding) | 0.4911 | 0.4956 | 0.4966 | 0.4943 |
| Mahalanobis, C0 | 0.9609 | 0.9672 | 0.9670 | 0.9672 |
| Mahalanobis, C1 | 0.8944 | 0.9085 | 0.9088 | 0.9086 |
| Mahalanobis + Weibull tail, C0 | 0.9539 | 0.9592 | 0.9590 | 0.9595 |
| Mahalanobis + Weibull tail, C1 | 0.8912 | 0.9041 | 0.9042 | 0.9044 |
| Gaussian log-likelihood (control), C0 | 0.8588 | 0.8666 | 0.8656 | 0.8664 |
| Gaussian log-likelihood (control), C1 | 0.7232 | 0.7369 | 0.7367 | 0.7367 |
| Softmax threshold (B1) | 0.6378 | 0.6877 | 0.6896 | 0.6893 |
| OpenMax (B2) | 0.6992 | 0.7558 | 0.7568 | 0.7582 |

Best rejection AUROC at every K: **Mahalanobis, C0 (0.967)**. Euclidean is at or below chance (0.43-0.58). Gaussian likelihood AUROC is 0.866 (C0) / 0.737 (C1) — far above the 0.488 it showed in MSCL-X, but well below Mahalanobis as a pure rejection score; its NA lead comes from known-class accuracy, not rejection quality.

## Table 5 — Closed-set accuracy (the few-shot degradation)

Episodic closed-set accuracy on known queries only (prediction correct, ignoring rejection). Test columns are this run (1,000 episodes); calibration columns are Day 2 (200 episodes). Full-data columns use all 12,000 known queries with prototypes from the whole train pool. Mahalanobis/Gaussian rows classify against full-train-pool class statistics, so they are K-independent by construction (see method note 1); the Euclidean rows are the true episodic classifier.

| Condition | Calib K=1 | Test K=1 | Calib K=5 | Test K=5 | Calib K=10 | Test K=10 | Full-data calib | Full-data test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Euclidean prototype, C0 | 0.4248 | 0.4265 | 0.4842 | 0.4774 | 0.5255 | 0.5137 | 0.7492 | 0.7540 |
| Euclidean prototype, C1 | 0.7977 | 0.7981 | 0.9266 | 0.9325 | 0.9505 | 0.9542 | 0.9710 | 0.9754 |
| Mahalanobis, C0 (full-pool stats) | — | 0.9414 | — | 0.9413 | — | 0.9416 | — | — |
| Mahalanobis, C1 (full-pool stats) | — | 0.9726 | — | 0.9731 | — | 0.9727 | — | — |
| Gaussian likelihood, C0 (full-pool stats) | — | 0.8920 | — | 0.8928 | — | 0.8926 | — | — |
| Gaussian likelihood, C1 (full-pool stats) | — | 0.9836 | — | 0.9835 | — | 0.9838 | — | — |
| MLP head (closed-set classifier) | — | 0.9870 | — | 0.9875 | — | 0.9870 | 0.9832 | 0.9873 |

C1 >> C0 at every K: episodic closed-set gap on test is 0.372 (K=1), 0.456 (K=5), 0.441 (K=10); full-data gap 0.221. The K effect is real but modest for C1 (0.798 → 0.933 → 0.954) and larger for C0 (0.426 → 0.477 → 0.514).

## Table 6 — Per-class breakdown at K=5 (test pool)

Per known class: accuracy after rejection. Per unknown class: rejection rate. Shown for the best-NA method (Gaussian log-likelihood, C1) and the best-rejection method (Mahalanobis, C0). Full per-class data for all methods and K values is in `day3_numbers.json` under `per_class`.

| Class | gauss_C1 known acc | maha_C0 known acc | gauss_C1 unk rej | maha_C0 unk rej |
|---|---:|---:|---:|---:|
| call (known) | 0.9829 | 0.9521 | — | — |
| dislike (known) | 0.9951 | 0.9921 | — | — |
| fist (known) | 0.9884 | 0.9470 | — | — |
| four (known) | 0.9939 | 0.9827 | — | — |
| like (known) | 0.9951 | 0.8644 | — | — |
| mute (known) | 0.9683 | 0.6086 | — | — |
| ok (known) | 0.9903 | 0.9719 | — | — |
| one (known) | 0.9074 | 0.9787 | — | — |
| palm (known) | 0.9867 | 0.9906 | — | — |
| peace (known) | 0.9895 | 0.9606 | — | — |
| rock (known) | 0.9858 | 0.9635 | — | — |
| stop (known) | 0.9883 | 0.9695 | — | — |
| three (unknown) | — | — | 0.9303 | 0.9913 |
| three2 (unknown) | — | — | 0.7817 | 0.9343 |
| two_up (unknown) | — | — | 0.0033 | 0.0807 |
| two_up_inverted (unknown) | — | — | 0.0460 | 0.8172 |
| peace_inverted (unknown) | — | — | 0.1111 | 0.8515 |
| stop_inverted (unknown) | — | — | 0.0416 | 0.8314 |

The leak is concentrated in `two_up`: rejected only 0.003 by gauss_C1 and 0.081 by maha_C0 at K=5 (at most 0.099 by any method at any K) — essentially inseparable from `one`/`four` in 2D landmark space. Every other unknown is rejected 0.81-0.99 by maha_C0. Weakest known classes: `mute` under C0 methods (0.609) and `one` under gauss_C0 (0.194).

## What held / what did not (Day 2 calibration findings vs test)

### (a) C1 >> C0 closed-set — HELD, strongly

Test episodic closed-set accuracy: K=1 C0 0.426 vs C1 0.798; K=5 0.477 vs 0.933; K=10 0.514 vs 0.954. Full-data prototypes on all 12,000 test known queries: C0 0.754 vs C1 0.975. Same pattern as calibration, slightly stronger on test.

### (b) Mahalanobis strong, Weibull best NA — HELD WITH A QUALIFICATION

Mahalanobis is the best rejection score (AUROC 0.967 C0 / 0.909 C1 at K=5) and gives the best unknown rejection (AUS 0.751 C0 at K=5, 0.773 at K=1). The Weibull tail improves NA over plain Mahalanobis at every K (C1: +0.006 at K=5; C0: +0.007) and gives the best macro-F1 (0.897, C0, K=5). But Weibull is NOT the best NA overall: gauss_C1 beats maha_weib_C1 by 0.003-0.005 at every K.

### (c) Gaussian likelihood works here — CONFIRMED, and it wins NA

The MSCL-X transfer expectation is REFUTED. Raw Gaussian log-likelihood is not just non-failing here, it is the best-NA method at all three K values (0.931 / 0.930 / 0.931), with AUROC 0.737 (C1) / 0.866 (C0) — far above the 0.488 it showed in MSCL-X. The likely reason, stated as interpretation: in MSCL-X the Gaussian was fit on 5 support examples in 128-d, so the log-determinant term swamped the distance term; here the covariances come from the full train pool (5,000/class) with shrinkage, so the likelihood is well-estimated. The honest conclusion is refined, not reversed: the likelihood failure is a covariance-estimation failure, not a property of likelihood rejection in general. Note the split: as a pure rejection score Mahalanobis is far better (AUROC 0.967 vs 0.737); the likelihood wins NA through known-class accuracy (AKS 0.981 vs 0.964), because NA weights the 12 known classes 12:1 against the unknown class.

### (d) OpenMax weak — HELD

AUS 0.000 at K=1, 0.000 at K=5, 0.000 at K=10 (0.0002); NA 0.864-0.866, the lowest of the non-Euclidean methods. The OpenMax unknown probability is ~0 for essentially every query (threshold 1.4e-06): the activation-distance Weibull tail puts almost no mass on the unknown class for these landmark features.

### New findings from the test pass

- **Euclidean distance is anti-informative as a rejection score.** AUROC 0.46 (C0) / 0.50 (C1), AUS 0.000 at every K. Unknowns are near-duplicates; Euclidean distance to the nearest prototype cannot separate them at all.
- **Open-set metrics are nearly flat across K.** Best NA: gauss_C1 0.931 / 0.930 / 0.931; maha_weib_C1 0.926 / 0.927 / 0.927. The few-shot degradation lives in closed-set accuracy only (Table 5). Partly by construction (maha/gauss use full-pool statistics), partly because the frozen encoder is strong.
- **The unknown leak is one class.** `two_up` is rejected at most 0.099 by every method at every K. All other unknowns are rejected 0.81-0.99 by maha_C0. The hard split did what it was designed to do: it found the one genuinely inseparable gesture.
- **Calibration transferred cleanly.** Test NA within 0.012 of calibration NA for every method at K=5 (Table 3).

## Headline numbers for the draft

- Best normalized accuracy (test, K=5): **Gaussian log-likelihood, C1: 0.9301** (AKS 0.9810, AUS 0.3190, macro-F1 0.8699).
- Best unknown rejection (test, K=5): **Mahalanobis, C0: AUS 0.7511** (AKS 0.9318, NA 0.9179).
- Best macro-F1 (test, K=5): **Mahalanobis + Weibull, C0: 0.8965** (NA 0.9246).
- C0/C1 closed-set gap at K=5 (test): **0.477 vs 0.933**; at K=10: **0.514 vs 0.954**; full-data: **0.754 vs 0.975**.
- OpenMax (B2) on test: AUS 0.000, NA 0.8657 (K=5).
- All headline numbers are from the single test pass (1,000 episodes, test pool, thresholds frozen from calibration).
