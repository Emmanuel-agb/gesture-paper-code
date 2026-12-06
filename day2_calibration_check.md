# Day 2 — Calibration Check (closed-set sanity + rejection machinery)

Date: December 6, 2026. **Test pool untouched.** All numbers below are computed on the CALIBRATION pool (official val split) only, or on the train pool. Sources are named beside every number.

## Pools

- Train pool: (60000, 42) (12 known classes x 5000, seed 31337)
- Calibration pool: (18000, 42) (12 known + 6 unknown classes x 1000, seed 31337)
- Feature sanity: NaNs in train=0, NaNs in calib=0; mean feature norm train=5.402
- Dropped samples (target hand empty), train/val: {'train:call': 189, 'train:dislike': 385, 'train:fist': 719, 'train:four': 137, 'train:like': 401, 'train:mute': 454, 'train:ok': 97, 'train:one': 326, 'train:palm': 51, 'train:peace': 364, 'train:rock': 353, 'train:stop': 152, 'val:call': 32, 'val:dislike': 59, 'val:fist': 77, 'val:four': 8, 'val:like': 46, 'val:mute': 42, 'val:ok': 4, 'val:one': 40, 'val:palm': 5, 'val:peace': 42, 'val:rock': 43, 'val:stop': 26, 'val:three': 25, 'val:three2': 10, 'val:two_up': 31, 'val:two_up_inverted': 45, 'val:peace_inverted': 40, 'val:stop_inverted': 34}

## C1 encoder (MLP 42-128-64, dropout 0.1, Adam 1e-3, 10 epochs, batch 512)

- MLP training (C1 encoder, 42-128-64, dropout 0.1, Adam 1e-3, 10 epochs, batch 512): final train loss=0.0730, train acc=0.9821; epoch history: ep1:1.319/0.601, ep2:0.393/0.875, ep3:0.208/0.947, ep4:0.138/0.966, ep5:0.113/0.973, ep6:0.098/0.976, ep7:0.092/0.979, ep8:0.084/0.980, ep9:0.077/0.982, ep10:0.073/0.982
- C1 MLP head closed-set accuracy on calibration known queries (12,000 samples): 0.9832

## Closed-set sanity (calibration known queries)

- Full-data prototype accuracy, all 12,000 calibration known queries: C0 = 0.7492, C1 = 0.9710

- Episodic accuracy, K=1, 200 episodes x 15 queries/class (calibration queries): C0 = 0.4248, C1 = 0.7977
- Episodic accuracy, K=5, 200 episodes x 15 queries/class (calibration queries): C0 = 0.4842, C1 = 0.9266
- Episodic accuracy, K=10, 200 episodes x 15 queries/class (calibration queries): C0 = 0.5255, C1 = 0.9505

## Diagnostic trend check (Day 2 only, not in the frozen protocol)

Episodic accuracy as support grows (100 episodes each) — checks the K=10 result rises smoothly toward the full-data prototype accuracy rather than being a bug:

- K=25: C0 = 0.5677, C1 = 0.9629
- K=50: C0 = 0.6188, C1 = 0.9698
- K=100: C0 = 0.6496, C1 = 0.9696

## Rejection machinery check (calibration episodes only, K=5, 200 episodes, pooled queries)

Thresholds tuned on these same calibration episodes by maximizing normalized accuracy. These are machinery checks, not headline results.

- euclid_C0: AUROC = 0.4592, threshold = 7.6676, NA = 0.4397, AKS = 0.4763, AUS = 0.0001, macro-F1 = 0.3772
- euclid_C1: AUROC = 0.4911, threshold = 16.3527, NA = 0.8534, AKS = 0.9245, AUS = 0.0001, macro-F1 = 0.7634
- maha_C0: AUROC = 0.9609, threshold = 8.6284, NA = 0.9098, AKS = 0.9242, AUS = 0.7371, macro-F1 = 0.8854
- maha_C1: AUROC = 0.8944, threshold = 13.0529, NA = 0.9095, AKS = 0.9523, AUS = 0.3961, macro-F1 = 0.8597
- maha_weib_C0: AUROC = 0.9539, threshold = 0.9965, NA = 0.9193, AKS = 0.9343, AUS = 0.7404, macro-F1 = 0.8919
- maha_weib_C1: AUROC = 0.8912, threshold = 0.9987, NA = 0.9214, AKS = 0.9654, AUS = 0.3927, macro-F1 = 0.8715
- gauss_C0: AUROC = 0.8588, threshold = -26.8184, NA = 0.8575, AKS = 0.8887, AUS = 0.4833, macro-F1 = 0.7969
- gauss_C1: AUROC = 0.7232, threshold = 74.9380, NA = 0.9278, AKS = 0.9788, AUS = 0.3168, macro-F1 = 0.8679
- msp_B1: AUROC = 0.6378, threshold = 0.4922, NA = 0.9074, AKS = 0.9808, AUS = 0.0266, macro-F1 = 0.8156
- openmax_B2: AUROC = 0.6992, threshold = 0.0000, NA = 0.8456, AKS = 0.9161, AUS = 0.0000, macro-F1 = 0.7176

## Notes

- Weibull params are fit per class on calibration Mahalanobis distances to the class (mu, Sigma) from the full train pool; at episode time the same params are applied to the distance to the episode prototype's nearest class (documented approximation: the distance distribution depends on class spread, not the exact prototype).
- Mahalanobis covariances come from the FULL train pool per class with Ledoit-Wolf shrinkage, never from the support set alone.
- Gaussian log-likelihood is the documented control, run once, not tuned.
- Total Day 2 runtime: 3.3 minutes (CPU only).
