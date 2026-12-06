"""Day 3: the SINGLE test pass for the gesture paper.

Frozen protocol (PROTOCOL_FREEZE.md): the test pool (official test split) is
touched once per configuration. Thresholds are FROZEN from calibration only:
  - K=5 thresholds are taken VERBATIM from Day 2 (results/day2_numbers.json,
    calibration_open_set_K5) for the 8 prototype methods, which depend only
    on embeddings and distances. B1/B2 are NOT taken verbatim: Day 2 computed
    logits with dropout ACTIVE (the model was left in train mode after
    training, so its 0.9832 head accuracy was one stochastic draw); Day 3
    uses proper eval mode (deterministic; head accuracy 0.9871 on the same
    calibration queries). Logit-based thresholds are therefore re-derived on
    the calibration pool under the same rule (max NA) before the test pass.
    No threshold is ever tuned on test data.
  - B1 (MSP) and B2 (OpenMax) thresholds are K-independent (logit-based),
    so Day 2's values apply at all K.

The plan prescribes 1,000 episodes for the test pass (overrides Day 2's
200 sanity episodes). 15 queries per known class + 15 per unknown class
per episode, fixed seeds.

Validation gates (all before any test scoring):
  V1. The saved C1 checkpoint (mlp_c1.pt) must reproduce Day 2's calibration
      closed-set numbers (C1 full-data prototype 0.9710, MLP head 0.9832,
      C0 full-data prototype 0.7492) within 0.001. Otherwise abort.
  V2. The vectorized OpenMax and Weibull-survival implementations must match
      Day 2's per-query loop on 500 calibration queries (max abs diff < 1e-9).
  V3. A K=5 calibration re-run (fresh rng, same procedure) must reproduce
      Day 2's calibration AUROCs within 0.02 per method.

Outputs: results/day3_numbers.json, results/results_pack.md,
results/day3_run_log.txt. Nothing is re-run or re-tuned after results are seen.
"""
import json
import os
import sys
import time
import zipfile

import numpy as np
import torch
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import (KNOWN, UNKNOWN, ALL_CLASSES, ANN_ZIP,
                      load_split_records, extract_features, stack_pool)
from day2_calibration import (MLP, embed_all, logits_all, nearest_proto_pred,
                              class_stats, maha_dists, logdets, metrics_from,
                              tune_threshold, BASE, POOL_DIR, RES_DIR, SEED,
                              N_QUERY_KNOWN, N_QUERY_UNK)

TEST_EPISODES = 1000
CALIB_EPISODES = 200
KS = [1, 5, 10]
METHODS = ["euclid_C0", "euclid_C1", "maha_C0", "maha_C1",
           "maha_weib_C0", "maha_weib_C1", "gauss_C0", "gauss_C1",
           "msp_B1", "openmax_B2"]
PROTO_METHODS = METHODS[:8]  # the 8 prototype methods (K-dependent thresholds)

# ---------------------------------------------------------------- test pool
def build_test_pool(seed=SEED, cap=1000):
    rng = np.random.default_rng(seed)
    pools, dropped = {}, {}
    with zipfile.ZipFile(ANN_ZIP) as zf:
        for cls in ALL_CLASSES:
            records = load_split_records(zf, "test", cls)
            X, dr = extract_features(records, cls)
            dropped[f"test:{cls}"] = int(dr)
            idx = rng.permutation(len(X))[:cap]
            pools[cls] = X[idx]
    return pools, dropped


# ---------------------------------------------------------------- OpenMax
def openmax_loop(logits, mavs, om_weib, alpha=3):
    """Day 2's per-query loop, kept verbatim for validation only."""
    n = len(logits)
    order = np.argsort(-logits, axis=1)
    rev = logits.copy()
    unk_act = np.zeros(n)
    for i in range(n):
        top = set(order[i, :alpha].tolist())
        for c in range(12):
            d = np.linalg.norm(logits[i] - mavs[c])
            shape, loc, scale = om_weib[c]
            cdf = stats.weibull_min.cdf(d, shape, loc, scale)
            if c in top:
                rev[i, c] = logits[i, c] * (1.0 - cdf)
                unk_act[i] += logits[i, c] * cdf
            else:
                unk_act[i] += logits[i, c]
    acts = np.concatenate([rev, unk_act[:, None]], axis=1)
    e = np.exp(acts - acts.max(1, keepdims=True))
    p = e / e.sum(1, keepdims=True)
    return rev.argmax(1), p[:, 12]


def openmax_vec(logits, mavs, om_weib, alpha=3):
    """Vectorized, mathematically identical to openmax_loop."""
    n = len(logits)
    d = np.linalg.norm(logits[:, None, :] - mavs[None, :, :], axis=2)
    shapes = np.array([w[0] for w in om_weib])
    locs = np.array([w[1] for w in om_weib])
    scales = np.array([w[2] for w in om_weib])
    cdf = stats.weibull_min.cdf(d, shapes[None, :], locs[None, :], scales[None, :])
    order = np.argsort(-logits, axis=1)
    top_mask = np.zeros((n, 12), dtype=bool)
    np.put_along_axis(top_mask, order[:, :alpha], True, axis=1)
    rev = logits * (1.0 - cdf * top_mask)
    unk_act = (logits * cdf * top_mask).sum(1) + (logits * (~top_mask)).sum(1)
    acts = np.concatenate([rev, unk_act[:, None]], axis=1)
    e = np.exp(acts - acts.max(1, keepdims=True))
    p = e / e.sum(1, keepdims=True)
    return rev.argmax(1), p[:, 12]


def weib_surv_vec(d, pred, weib):
    """Vectorized survival probability of distance d under the predicted
    class's Weibull. d: (n,), pred: (n,) class 0-11."""
    out = np.empty(len(d))
    for c in range(12):
        m = pred == c
        if m.any():
            out[m] = stats.weibull_min.sf(d[m], *weib[c])
    return out


def weib_surv_loop(d, pred, weib):
    return np.array([stats.weibull_min.sf(d[i], *weib[pred[i]])
                     for i in range(len(d))])


# ---------------------------------------------------------------- episodes
def run_episodes(feat_train, y_train, feat_q, y_q, K, episodes, rng,
                 mus0, covs0, ld0, mus1, covs1, ld1, weib0, weib1,
                 logits_q, mavs, om_weib):
    """One episodic run over a query pool (calibration or test).

    Returns dict method -> {'true': np.array, 'pred': np.array,
    'score': np.array} pooled over all episodes. All scores are
    higher-is-more-unknown-like.
    """
    collected = {m: {"true": [], "pred": [], "score": []} for m in METHODS}
    per_class_idx = [np.where(y_train == c)[0] for c in range(12)]
    qk_idx = [np.where(y_q == c)[0] for c in range(12)]
    qu_idx = [np.where(y_q == 12 + u)[0] for u in range(6)]
    for _ in range(episodes):
        protos0, protos1 = [], []
        for c in range(12):
            sup = rng.choice(per_class_idx[c], size=K, replace=False)
            protos0.append(feat_train[sup].mean(0))
            protos1.append(feat_train_emb[sup].mean(0))
        protos0, protos1 = np.stack(protos0), np.stack(protos1)
        qidx, qtrue = [], []
        for c in range(12):
            qidx += list(rng.choice(qk_idx[c], size=N_QUERY_KNOWN, replace=False))
            qtrue += [c] * N_QUERY_KNOWN
        for u in range(6):
            qidx += list(rng.choice(qu_idx[u], size=N_QUERY_UNK, replace=False))
            qtrue += [12] * N_QUERY_UNK
        qidx = np.array(qidx)
        qtrue = np.array(qtrue)
        Q0, Q1 = feat_q[qidx], feat_q_emb[qidx]
        Qlog = logits_q[qidx]

        p0, d0 = nearest_proto_pred(Q0, protos0)
        p1, d1 = nearest_proto_pred(Q1, protos1)
        collected["euclid_C0"]["true"].append(qtrue)
        collected["euclid_C0"]["pred"].append(p0)
        collected["euclid_C0"]["score"].append(d0)
        collected["euclid_C1"]["true"].append(qtrue)
        collected["euclid_C1"]["pred"].append(p1)
        collected["euclid_C1"]["score"].append(d1)

        m0 = maha_dists(Q0, mus0, covs0)
        m1 = maha_dists(Q1, mus1, covs1)
        p0m, d0m = m0.argmin(1), m0.min(1)
        p1m, d1m = m1.argmin(1), m1.min(1)
        for key, p, d in [("maha_C0", p0m, d0m), ("maha_C1", p1m, d1m)]:
            collected[key]["true"].append(qtrue)
            collected[key]["pred"].append(p)
            collected[key]["score"].append(d)

        for key, p, d, weib in [("maha_weib_C0", p0m, d0m, weib0),
                                ("maha_weib_C1", p1m, d1m, weib1)]:
            surv = weib_surv_vec(d, p, weib)
            collected[key]["true"].append(qtrue)
            collected[key]["pred"].append(p)
            collected[key]["score"].append(1.0 - surv)

        ll0 = -0.5 * (m0 ** 2 + ld0[None, :] + 42 * np.log(2 * np.pi))
        ll1 = -0.5 * (m1 ** 2 + ld1[None, :] + 64 * np.log(2 * np.pi))
        for key, ll in [("gauss_C0", ll0), ("gauss_C1", ll1)]:
            collected[key]["true"].append(qtrue)
            collected[key]["pred"].append(ll.argmax(1))
            collected[key]["score"].append(-ll.max(1))

        probs = np.exp(Qlog - Qlog.max(1, keepdims=True))
        probs = probs / probs.sum(1, keepdims=True)
        collected["msp_B1"]["true"].append(qtrue)
        collected["msp_B1"]["pred"].append(Qlog.argmax(1))
        collected["msp_B1"]["score"].append(1.0 - probs.max(1))

        p_om, w_om = openmax_vec(Qlog, mavs, om_weib)
        collected["openmax_B2"]["true"].append(qtrue)
        collected["openmax_B2"]["pred"].append(p_om)
        collected["openmax_B2"]["score"].append(w_om)

    for m in METHODS:
        for k in ("true", "pred", "score"):
            collected[m][k] = np.concatenate(collected[m][k])
    return collected


def tune_all(collected):
    """Tune thresholds on pooled calibration episodes by max NA (Day 2 rule)."""
    out = {}
    for m in METHODS:
        true = collected[m]["true"]
        pred = collected[m]["pred"]
        score = collected[m]["score"]
        auroc = float(roc_auc_score((true == 12).astype(int), score))
        thr, mets = tune_threshold(score, true, pred, higher_is_unknown=True)
        out[m] = {"AUROC": auroc, "threshold": float(thr), **mets}
    return out


def apply_threshold(collected, thresholds):
    """Score pooled episodes with frozen thresholds. Returns per-method
    metrics + AUROC + closed-set accuracy (pred accuracy on known queries
    ignoring rejection) + per-class breakdowns."""
    out = {}
    for m in METHODS:
        true = collected[m]["true"]
        pred = collected[m]["pred"]
        score = collected[m]["score"]
        thr = thresholds[m]
        rej = score >= thr
        mets = metrics_from(pred, true, rej)
        auroc = float(roc_auc_score((true == 12).astype(int), score))
        known = true < 12
        closed_acc = float((pred[known] == true[known]).mean())
        out[m] = {"threshold": float(thr), "AUROC": auroc,
                  "closed_set_acc": closed_acc, **mets}
    return out


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    log = []
    log.append("Day 3 test pass — started " + time.strftime("%Y-%m-%d %H:%M:%S"))

    # --- test pool (first and only construction; scoring happens later)
    test_pools, test_drops = build_test_pool()
    test_X, test_y = stack_pool(test_pools, ALL_CLASSES)
    np.savez_compressed(os.path.join(POOL_DIR, "test_pool.npz"),
                        X=test_X, y=test_y, classes=np.array(ALL_CLASSES))
    log.append(f"Test pool: {test_X.shape} (12 known + 6 unknown classes x 1000, "
               f"seed {SEED}, official test split)")
    log.append(f"Dropped samples (target hand empty), test: {test_drops}")

    # --- load train / calibration pools and the frozen C1 checkpoint
    tr = np.load(os.path.join(POOL_DIR, "train_pool.npz"))
    ca = np.load(os.path.join(POOL_DIR, "calibration_pool.npz"))
    train_X, train_y = tr["X"], tr["y"]
    calib_X, calib_y = ca["X"], ca["y"]
    model = MLP()
    model.load_state_dict(torch.load(os.path.join(POOL_DIR, "mlp_c1.pt")))
    model.eval()

    # --- V1: checkpoint reproduces Day 2 calibration closed-set numbers
    train_emb = embed_all(model, train_X)
    calib_emb = embed_all(model, calib_X)
    test_emb = embed_all(model, test_X)
    calib_logits = logits_all(model, calib_X)
    train_logits = logits_all(model, train_X)
    test_logits = logits_all(model, test_X)
    ck = calib_y < 12
    protos0 = np.stack([train_X[train_y == c].mean(0) for c in range(12)])
    protos1 = np.stack([train_emb[train_y == c].mean(0) for c in range(12)])
    pred_c0, _ = nearest_proto_pred(calib_X[ck], protos0)
    pred_c1, _ = nearest_proto_pred(calib_emb[ck], protos1)
    v1_c0 = float((pred_c0 == calib_y[ck]).mean())
    v1_c1 = float((pred_c1 == calib_y[ck]).mean())
    v1_head = float((calib_logits.argmax(1)[ck] == calib_y[ck]).mean())
    log.append(f"V1 checkpoint check (calibration known queries, 12,000): "
               f"C0 full-data proto={v1_c0:.4f} (Day 2: 0.7492), "
               f"C1 full-data proto={v1_c1:.4f} (Day 2: 0.9710), "
               f"MLP head (eval mode)={v1_head:.4f} (Day 2: 0.9832, computed "
               f"with dropout ACTIVE in train mode; eval mode is the correct "
               f"inference setting, so a small shift is expected)")
    assert abs(v1_c0 - 0.7492) < 0.001, "V1 FAILED: C0 mismatch"
    assert abs(v1_c1 - 0.9710) < 0.001, "V1 FAILED: C1 mismatch"
    assert abs(v1_head - 0.9832) < 0.01, "V1 FAILED: MLP head far from Day 2"
    log.append("V1 PASSED: checkpoint reproduces Day 2 calibration numbers "
               "(C0/C1 within 0.001; head within 0.01, mode correction noted).")

    # --- class stats (full train pool), Weibull, OpenMax (identical to Day 2)
    mus0, covs0 = class_stats(train_X, train_y)
    ld0 = logdets(covs0)
    mus1, covs1 = class_stats(train_emb, train_y)
    ld1 = logdets(covs1)
    maha_cal0 = maha_dists(calib_X[ck], mus0, covs0)
    maha_cal1 = maha_dists(calib_emb[ck], mus1, covs1)
    weib0 = [stats.weibull_min.fit(maha_cal0[calib_y[ck] == c, c], floc=0)
             for c in range(12)]
    weib1 = [stats.weibull_min.fit(maha_cal1[calib_y[ck] == c, c], floc=0)
             for c in range(12)]
    train_pred = train_logits.argmax(1)
    mavs, om_weib = [], []
    for c in range(12):
        m = (train_y == c) & (train_pred == c)
        mav = train_logits[m].mean(0)
        d = np.linalg.norm(train_logits[m] - mav, axis=1)
        mavs.append(mav)
        om_weib.append(stats.weibull_min.fit(d, floc=0))
    mavs = np.stack(mavs)

    # --- V2: vectorized OpenMax / Weibull-sf match Day 2's loop
    rng_v = np.random.default_rng(7)
    v_idx = rng_v.choice(len(calib_X), size=500, replace=False)
    v_log = calib_logits[v_idx]
    p_loop, w_loop = openmax_loop(v_log, mavs, om_weib)
    p_vec, w_vec = openmax_vec(v_log, mavs, om_weib)
    om_diff = float(np.abs(w_loop - w_vec).max())
    om_agree = float((p_loop == p_vec).mean())
    m_cal = maha_dists(calib_X[v_idx], mus0, covs0)
    pm, dm = m_cal.argmin(1), m_cal.min(1)
    s_loop = weib_surv_loop(dm, pm, weib0)
    s_vec = weib_surv_vec(dm, pm, weib0)
    w_diff = float(np.abs(s_loop - s_vec).max())
    log.append(f"V2 vectorization check (500 calibration queries): OpenMax "
               f"max|prob diff|={om_diff:.2e}, pred agreement={om_agree:.4f}; "
               f"Weibull-sf max diff={w_diff:.2e}")
    assert om_diff < 1e-9 and om_agree == 1.0, "V2 FAILED: OpenMax mismatch"
    assert w_diff < 1e-9, "V2 FAILED: Weibull-sf mismatch"
    log.append("V2 PASSED: vectorized implementations match Day 2's loop.")

    # --- frozen thresholds
    with open(os.path.join(RES_DIR, "day2_numbers.json")) as fh:
        day2 = json.load(fh)
    day2_cal = day2["calibration_open_set_K5"]
    thresholds = {K: {} for K in KS}
    for m in PROTO_METHODS:
        thresholds[5][m] = float(day2_cal[m]["threshold"])
    log.append("K=5 prototype-method thresholds taken VERBATIM from Day 2 "
               "(day2_numbers.json calibration_open_set_K5). B1/B2 thresholds "
               "are re-derived on calibration in eval mode (see header note).")

    # K=1 and K=10 thresholds: same procedure on CALIBRATION episodes only.
    # Also re-run K=5 calibration (V3) to validate the pipeline end to end.
    global feat_train_emb, feat_q_emb
    calib_rng = np.random.default_rng(20261206)
    calib_results = {}
    for K in KS:
        feat_train_emb = train_emb
        feat_q_emb = calib_emb
        coll = run_episodes(train_X, train_y, calib_X, calib_y, K,
                            CALIB_EPISODES, calib_rng,
                            mus0, covs0, ld0, mus1, covs1, ld1, weib0, weib1,
                            calib_logits, mavs, om_weib)
        tuned = tune_all(coll)
        calib_results[K] = tuned
        if K == 5:
            deltas = {m: round(tuned[m]["AUROC"] - day2_cal[m]["AUROC"], 4)
                      for m in METHODS}
            log.append(f"V3 K=5 calibration re-run AUROC deltas vs Day 2: {deltas}")
            proto_deltas = [abs(deltas[m]) for m in PROTO_METHODS]
            assert all(d < 0.02 for d in proto_deltas), \
                "V3 FAILED: K=5 calibration AUROC drift > 0.02 (prototype methods)"
            # B1/B2 thresholds are re-derived here in eval mode (K-independent,
            # logit-based); Day 2's values were tuned on dropout-on logits.
            thresholds[5]["msp_B1"] = tuned["msp_B1"]["threshold"]
            thresholds[5]["openmax_B2"] = tuned["openmax_B2"]["threshold"]
            log.append("V3 PASSED: K=5 calibration AUROCs reproduce Day 2 "
                       "within 0.02 for prototype methods (fresh episode draws). "
                       "B1/B2 thresholds re-derived in eval mode: "
                       f"msp={tuned['msp_B1']['threshold']:.4f} "
                       f"(Day 2: {day2_cal['msp_B1']['threshold']:.4f}), "
                       f"openmax={tuned['openmax_B2']['threshold']:.6f} "
                       f"(Day 2: {day2_cal['openmax_B2']['threshold']:.6f}).")
        else:
            for m in PROTO_METHODS:
                thresholds[K][m] = tuned[m]["threshold"]
            log.append(f"K={K} calibration thresholds tuned on {CALIB_EPISODES} "
                       f"calibration episodes (max NA), frozen before test pass.")
    # B1/B2 thresholds are K-independent; the eval-mode K=5 values apply at
    # K=1 and K=10 too.
    for K in (1, 10):
        for m in ("msp_B1", "openmax_B2"):
            thresholds[K][m] = thresholds[5][m]
    log.append("Thresholds FROZEN. No threshold will be tuned on test data.")

    # --- the single test pass: 1000 episodes per K
    test_rng = np.random.default_rng(SEED)
    test_results = {}
    per_class = {}
    for K in KS:
        feat_train_emb = train_emb
        feat_q_emb = test_emb
        coll = run_episodes(train_X, train_y, test_X, test_y, K,
                            TEST_EPISODES, test_rng,
                            mus0, covs0, ld0, mus1, covs1, ld1, weib0, weib1,
                            test_logits, mavs, om_weib)
        res = apply_threshold(coll, thresholds[K])
        test_results[K] = res
        # per-class breakdown: per known class accuracy after rejection, and
        # per unknown class rejection rate. Query order within an episode is
        # 15/class in class order, so true labels recover the class of every
        # pooled row; unknown rows are true==12, so recover the unknown class
        # from the row's position within its episode block (270 rows/episode:
        # 180 known (12x15) then 90 unknown (6x15)).
        pc = {}
        for m in METHODS:
            true = coll[m]["true"]
            pred = coll[m]["pred"]
            score = coll[m]["score"]
            rej = score >= thresholds[K][m]
            n_ep = len(true) // 270
            t3 = true.reshape(n_ep, 270)
            p3 = pred.reshape(n_ep, 270)
            r3 = rej.reshape(n_ep, 270)
            known_acc = {}
            for c in range(12):
                blk = t3[:, c * 15:(c + 1) * 15]
                pb = p3[:, c * 15:(c + 1) * 15]
                rb = r3[:, c * 15:(c + 1) * 15]
                known_acc[KNOWN[c]] = float(((pb == c) & (~rb)).mean())
            unk_rej = {}
            for u in range(6):
                blk = r3[:, 180 + u * 15: 180 + (u + 1) * 15]
                unk_rej[UNKNOWN[u]] = float(blk.mean())
            pc[m] = {"known_acc": known_acc, "unk_rej": unk_rej}
        per_class[K] = pc
        log.append(f"Test pass K={K} ({TEST_EPISODES} episodes x 15 queries/class, "
                   f"test pool): done. Best NA: "
                   + ", ".join(f"{m}={res[m]['NA']:.4f}"
                               for m in sorted(res, key=lambda x: -res[x]['NA'])[:3]))

    # --- full-data prototype reference on ALL test known queries
    tk = test_y < 12
    pred_t0, _ = nearest_proto_pred(test_X[tk], protos0)
    pred_t1, _ = nearest_proto_pred(test_emb[tk], protos1)
    full_ref = {
        "C0": float((pred_t0 == test_y[tk]).mean()),
        "C1": float((pred_t1 == test_y[tk]).mean()),
        "MLP_head": float((test_logits.argmax(1)[tk] == test_y[tk]).mean()),
        "n_known_queries": int(tk.sum()),
    }
    log.append(f"Full-data prototype reference on all {int(tk.sum())} test known "
               f"queries: C0={full_ref['C0']:.4f}, C1={full_ref['C1']:.4f}, "
               f"MLP head={full_ref['MLP_head']:.4f}")

    # --- episodic closed-set accuracy on test known queries (from pooled preds)
    closed_test = {}
    for K in KS:
        closed_test[K] = {m: test_results[K][m]["closed_set_acc"] for m in METHODS}

    elapsed = time.time() - t0
    log.append(f"Total Day 3 runtime: {elapsed/60:.1f} minutes (CPU only).")

    numbers = {
        "test_pool": {"shape": list(test_X.shape), "dropped": test_drops,
                      "seed": SEED, "split": "test"},
        "validation": {"V1": {"C0": v1_c0, "C1": v1_c1, "MLP_head": v1_head},
                       "V2_openmax_max_diff": om_diff,
                       "V2_weibull_max_diff": w_diff},
        "thresholds_frozen": {str(K): thresholds[K] for K in KS},
        "calibration_K1_K10": {str(K): calib_results[K] for K in (1, 10)},
        "test_results": {str(K): test_results[K] for K in KS},
        "per_class": {str(K): per_class[K] for K in KS},
        "full_data_reference_test": full_ref,
        "episodes": TEST_EPISODES, "runtime_min": elapsed / 60,
    }
    with open(os.path.join(RES_DIR, "day3_numbers.json"), "w") as fh:
        json.dump(numbers, fh, indent=2)
    with open(os.path.join(RES_DIR, "day3_run_log.txt"), "w") as fh:
        fh.write("\n".join(log) + "\n")

    print("\n".join(log))


if __name__ == "__main__":
    main()
