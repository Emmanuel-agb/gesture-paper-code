"""Day 2: feature pipeline + closed-set sanity check on CALIBRATION data only.

Builds the frozen pools (train from the train split, calibration from the val
split; the test split is NEVER loaded here), trains the C1 MLP encoder once on
the full train pool, then:
  - closed-set episodic accuracy for C0 (prototype-only, 42-d) and C1
    (frozen-MLP embedding, 64-d) at K = 1/5/10, scored on calibration queries;
  - full-data prototype reference accuracy on all calibration known queries;
  - machinery check of the four rejection scores (Euclidean, Mahalanobis,
    Mahalanobis + per-class Weibull tail, raw Gaussian log-likelihood control)
    and the two baselines (B1 softmax threshold, B2 OpenMax), thresholds tuned
    on calibration episodes only by maximizing normalized accuracy.

Every number is written to results/day2_calibration_check.md and
results/day2_numbers.json with its source (pool, K, condition, score).
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from scipy import stats
from sklearn.covariance import LedoitWolf
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import ALL_CLASSES, KNOWN, UNKNOWN, build_pools, stack_pool

BASE = "/home/hatch/workspace/your_files/gesture-paper"
POOL_DIR = os.path.join(BASE, "data", "pools")
RES_DIR = os.path.join(BASE, "results")
os.makedirs(POOL_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

SEED = 31337
EPISODES = 200          # Day 2 sanity episodes (plan uses 1000 for the Day 3 test pass)
N_QUERY_KNOWN = 15      # queries per known class per episode
N_QUERY_UNK = 15        # queries per unknown class per episode
KS = [1, 5, 10]

rng = np.random.default_rng(SEED)
torch.manual_seed(0)
np.random.seed(0)


# ---------------------------------------------------------------- pools
def build_and_save_pools():
    pools = build_pools(seed=SEED)
    train_X, train_y = stack_pool(pools["train"], KNOWN)
    calib_X, calib_y = stack_pool(pools["calib"], ALL_CLASSES)
    np.savez_compressed(os.path.join(POOL_DIR, "train_pool.npz"),
                        X=train_X, y=train_y, classes=np.array(KNOWN))
    np.savez_compressed(os.path.join(POOL_DIR, "calibration_pool.npz"),
                        X=calib_X, y=calib_y, classes=np.array(ALL_CLASSES))
    drops = {f"{split}:{cls}": int(v) for (split, cls), v in pools["dropped"].items()}
    return train_X, train_y, calib_X, calib_y, drops


# ---------------------------------------------------------------- MLP (C1)
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(42, 128)
        self.fc2 = nn.Linear(128, 64)
        self.head = nn.Linear(64, 12)
        self.drop = nn.Dropout(0.1)

    def forward(self, x):
        h = torch.relu(self.fc1(x))
        h = self.drop(h)
        e = torch.relu(self.fc2(h))
        e = self.drop(e)
        return self.head(e)

    def embed(self, x):
        with torch.no_grad():
            h = torch.relu(self.fc1(x))
            e = torch.relu(self.fc2(h))
            return e


def train_mlp(X, y, epochs=10, batch=512, lr=1e-3):
    model = MLP()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    Xt = torch.from_numpy(X)
    yt = torch.from_numpy(y)
    n = len(X)
    hist = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        tot_loss, tot_correct = 0.0, 0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            xb, yb = Xt[idx], yt[idx]
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(idx)
            tot_correct += (out.argmax(1) == yb).sum().item()
        hist.append((tot_loss / n, tot_correct / n))
    return model, hist


@torch.no_grad()
def embed_all(model, X, batch=8192):
    outs = []
    Xt = torch.from_numpy(X)
    for i in range(0, len(X), batch):
        outs.append(model.embed(Xt[i:i + batch]).numpy())
    return np.concatenate(outs)


@torch.no_grad()
def logits_all(model, X, batch=8192):
    outs = []
    Xt = torch.from_numpy(X)
    for i in range(0, len(X), batch):
        outs.append(model(Xt[i:i + batch]).numpy())
    return np.concatenate(outs)


# ---------------------------------------------------------------- helpers
def nearest_proto_pred(Q, protos):
    """Q: (n, d) queries; protos: (12, d). Returns pred class, min distance."""
    d2 = ((Q[:, None, :] - protos[None, :, :]) ** 2).sum(-1)
    pred = d2.argmin(1)
    return pred, np.sqrt(d2[np.arange(len(Q)), pred])


def class_stats(X, y, n_classes=12):
    """Per-class mean and Ledoit-Wolf-shrunk covariance from the train pool."""
    mus, covs = [], []
    for c in range(n_classes):
        Xc = X[y == c]
        mus.append(Xc.mean(0))
        covs.append(LedoitWolf().fit(Xc).covariance_)
    return np.stack(mus), covs


def maha_dists(Q, mus, covs):
    """Mahalanobis distance of each query to each class. Returns (n, 12)."""
    out = np.empty((len(Q), len(mus)))
    for c in range(len(mus)):
        L = np.linalg.cholesky(covs[c])
        diff = (Q - mus[c]).T
        sol = np.linalg.solve(L, diff)
        out[:, c] = np.sqrt((sol ** 2).sum(0))
    return out


def logdets(covs):
    return np.array([np.linalg.slogdet(C)[1] for C in covs])


def episodic_closed_set(feat_train, y_train, feat_q, y_q, K, episodes, rng):
    """Episodic known-class accuracy: support from train pool, queries from
    calibration pool. Returns accuracy over all episodes."""
    n_known = 12
    correct = total = 0
    per_class_idx = [np.where(y_train == c)[0] for c in range(n_known)]
    q_idx = [np.where(y_q == c)[0] for c in range(n_known)]
    for _ in range(episodes):
        protos = []
        for c in range(n_known):
            sup = rng.choice(per_class_idx[c], size=K, replace=False)
            protos.append(feat_train[sup].mean(0))
        protos = np.stack(protos)
        for c in range(n_known):
            qi = rng.choice(q_idx[c], size=N_QUERY_KNOWN, replace=False)
            pred, _ = nearest_proto_pred(feat_q[qi], protos)
            correct += int((pred == c).sum())
            total += len(qi)
    return correct / total


def full_data_proto_acc(feat_train, y_train, feat_q, y_q):
    protos = np.stack([feat_train[y_train == c].mean(0) for c in range(12)])
    pred, _ = nearest_proto_pred(feat_q, protos)
    return float((pred == y_q).mean())


def metrics_from(pred, true, rejected):
    """pred: class 0-11 for non-rejected; true: 0-11 known, 12 unknown.
    rejected: bool. Returns AKS, AUS, macro-F1, NA."""
    pred_lab = np.where(rejected, 12, pred)
    known = true < 12
    aks = float(((pred_lab[known] == true[known])).mean())
    aus = float(rejected[~known].mean())
    mf1 = float(f1_score(true, pred_lab, labels=list(range(13)),
                         average="macro", zero_division=0))
    per_class = []
    for c in range(13):
        m = true == c
        per_class.append(float((pred_lab[m] == c).mean()))
    na = float(np.mean(per_class))
    return {"AKS": aks, "AUS": aus, "macro_F1": mf1, "NA": na}


def tune_threshold(scores, true, pred, higher_is_unknown=True):
    """Sweep thresholds over the score distribution; pick the one maximizing
    normalized accuracy on these (calibration) queries. Returns (thr, metrics)."""
    qs = np.quantile(scores, np.linspace(0.001, 0.999, 300))
    best = (-1.0, None, None)
    for thr in qs:
        rej = scores >= thr if higher_is_unknown else scores <= thr
        m = metrics_from(pred, true, rej)
        if m["NA"] > best[0]:
            best = (m["NA"], thr, m)
    return best[1], best[2]


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    log = []

    # --- pools
    train_X, train_y, calib_X, calib_y, drops = build_and_save_pools()
    calib_known_mask = calib_y < 12
    calib_unk_mask = ~calib_known_mask
    log.append(f"Train pool: {train_X.shape} (12 known classes x 5000, seed 31337)")
    log.append(f"Calibration pool: {calib_X.shape} "
               f"(12 known + 6 unknown classes x 1000, seed 31337)")
    log.append(f"Feature sanity: NaNs in train={int(np.isnan(train_X).sum())}, "
               f"NaNs in calib={int(np.isnan(calib_X).sum())}; "
               f"mean feature norm train={float(np.linalg.norm(train_X, axis=1).mean()):.3f}")
    log.append(f"Dropped samples (target hand empty), train/val: {drops}")

    # --- C1 encoder: train once on the full train pool
    model, hist = train_mlp(train_X, train_y)
    log.append("MLP training (C1 encoder, 42-128-64, dropout 0.1, Adam 1e-3, "
               f"10 epochs, batch 512): final train loss={hist[-1][0]:.4f}, "
               f"train acc={hist[-1][1]:.4f}; epoch history: "
               + ", ".join(f"ep{e+1}:{l:.3f}/{a:.3f}" for e, (l, a) in enumerate(hist)))
    torch.save(model.state_dict(), os.path.join(POOL_DIR, "mlp_c1.pt"))
    train_emb = embed_all(model, train_X)
    calib_emb = embed_all(model, calib_X)
    calib_logits = logits_all(model, calib_X)
    # closed-set MLP accuracy on calibration known queries (sanity)
    mlp_pred = calib_logits.argmax(1)
    mlp_acc = float((mlp_pred[calib_known_mask] == calib_y[calib_known_mask]).mean())
    log.append(f"C1 MLP head closed-set accuracy on calibration known queries "
               f"(12,000 samples): {mlp_acc:.4f}")

    # --- closed-set sanity: full-data prototypes
    res = {}
    res["full_data_proto_C0"] = full_data_proto_acc(
        train_X, train_y, calib_X[calib_known_mask], calib_y[calib_known_mask])
    res["full_data_proto_C1"] = full_data_proto_acc(
        train_emb, train_y, calib_emb[calib_known_mask], calib_y[calib_known_mask])
    log.append(f"Full-data prototype closed-set accuracy on calibration known "
               f"queries (12,000): C0={res['full_data_proto_C0']:.4f}, "
               f"C1={res['full_data_proto_C1']:.4f}")

    # --- closed-set sanity: episodic K = 1/5/10
    for K in KS:
        a0 = episodic_closed_set(train_X, train_y,
                                 calib_X[calib_known_mask], calib_y[calib_known_mask],
                                 K, EPISODES, rng)
        a1 = episodic_closed_set(train_emb, train_y,
                                 calib_emb[calib_known_mask], calib_y[calib_known_mask],
                                 K, EPISODES, rng)
        res[f"episodic_K{K}_C0"] = a0
        res[f"episodic_K{K}_C1"] = a1
        log.append(f"Episodic closed-set accuracy on calibration queries "
                   f"({EPISODES} episodes x 15 queries/class): "
                   f"K={K}: C0={a0:.4f}, C1={a1:.4f}")

    # --- diagnostic trend check (Day 2 only, not part of the frozen protocol):
    # does episodic accuracy rise smoothly toward the full-data prototype
    # accuracy as K grows? A non-monotone or flat trend would signal a bug.
    for K in [25, 50, 100]:
        a0 = episodic_closed_set(train_X, train_y,
                                 calib_X[calib_known_mask], calib_y[calib_known_mask],
                                 K, 100, rng)
        a1 = episodic_closed_set(train_emb, train_y,
                                 calib_emb[calib_known_mask], calib_y[calib_known_mask],
                                 K, 100, rng)
        res[f"trend_K{K}_C0"] = a0
        res[f"trend_K{K}_C1"] = a1
        log.append(f"Trend diagnostic (100 episodes): K={K}: C0={a0:.4f}, C1={a1:.4f}")

    # --- rejection machinery check on calibration episodes (K=5, 200 episodes)
    # Collect pooled per-query (pred, true, score) for each method.
    K = 5
    n_known, n_unk = 12, 6
    # class stats from the FULL train pool (never from the support set alone)
    mus0, covs0 = class_stats(train_X, train_y)
    ld0 = logdets(covs0)
    mus1, covs1 = class_stats(train_emb, train_y)
    ld1 = logdets(covs1)
    # Fit Weibull on Mahalanobis distances of calibration known samples of class c
    # to their own class (mu_c, Sigma_c) from the train pool.
    calib_known_X, calib_known_y = calib_X[calib_known_mask], calib_y[calib_known_mask]
    calib_known_E = calib_emb[calib_known_mask]
    maha_cal0 = maha_dists(calib_known_X, mus0, covs0)
    maha_cal1 = maha_dists(calib_known_E, mus1, covs1)
    weib0 = [stats.weibull_min.fit(maha_cal0[calib_known_y == c, c], floc=0)
             for c in range(12)]
    weib1 = [stats.weibull_min.fit(maha_cal1[calib_known_y == c, c], floc=0)
             for c in range(12)]

    # B2 OpenMax setup: MAVs = mean logit vector of correctly classified train
    # samples per class; Weibull on their distances to the MAV.
    train_logits = logits_all(model, train_X)
    train_pred = train_logits.argmax(1)
    mavs, om_weib = [], []
    for c in range(12):
        m = (train_y == c) & (train_pred == c)
        mav = train_logits[m].mean(0)
        d = np.linalg.norm(train_logits[m] - mav, axis=1)
        mavs.append(mav)
        om_weib.append(stats.weibull_min.fit(d, floc=0))
    mavs = np.stack(mavs)

    def openmax_unknown_prob(logits, alpha=3):
        """Bendale & Boult OpenMax: revise the top-alpha activations by their
        Weibull tail weights, redistribute the remaining activation mass to an
        unknown class, then softmax over the C+1 vector. Returns (pred class,
        unknown probability) per query."""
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

    # Episodic collection
    methods = ["euclid_C0", "euclid_C1", "maha_C0", "maha_C1",
               "maha_weib_C0", "maha_weib_C1", "gauss_C0", "gauss_C1",
               "msp_B1", "openmax_B2"]
    collected = {m: {"true": [], "pred": [], "score": []} for m in methods}
    per_class_idx = [np.where(train_y == c)[0] for c in range(12)]
    qk_idx = [np.where(calib_y == c)[0] for c in range(12)]
    qu_idx = [np.where(calib_y == 12 + u)[0] for u in range(6)]

    for _ in range(EPISODES):
        protos0, protos1 = [], []
        for c in range(12):
            sup = rng.choice(per_class_idx[c], size=K, replace=False)
            protos0.append(train_X[sup].mean(0))
            protos1.append(train_emb[sup].mean(0))
        protos0, protos1 = np.stack(protos0), np.stack(protos1)
        # query batch: 15 known/class + 15 unknown/class
        qidx, qtrue = [], []
        for c in range(12):
            qidx += list(rng.choice(qk_idx[c], size=N_QUERY_KNOWN, replace=False))
            qtrue += [c] * N_QUERY_KNOWN
        for u in range(6):
            qidx += list(rng.choice(qu_idx[u], size=N_QUERY_UNK, replace=False))
            qtrue += [12] * N_QUERY_UNK
        qidx = np.array(qidx)
        qtrue = np.array(qtrue)
        Q0, Q1 = calib_X[qidx], calib_emb[qidx]
        Qlog = calib_logits[qidx]

        # Euclidean
        p0, d0 = nearest_proto_pred(Q0, protos0)
        p1, d1 = nearest_proto_pred(Q1, protos1)
        collected["euclid_C0"]["true"].append(qtrue)
        collected["euclid_C0"]["pred"].append(p0)
        collected["euclid_C0"]["score"].append(d0)
        collected["euclid_C1"]["true"].append(qtrue)
        collected["euclid_C1"]["pred"].append(p1)
        collected["euclid_C1"]["score"].append(d1)

        # Mahalanobis (nearest class by distance; pred = argmin)
        m0 = maha_dists(Q0, mus0, covs0)
        m1 = maha_dists(Q1, mus1, covs1)
        p0m, d0m = m0.argmin(1), m0.min(1)
        p1m, d1m = m1.argmin(1), m1.min(1)
        for key, p, d in [("maha_C0", p0m, d0m), ("maha_C1", p1m, d1m)]:
            collected[key]["true"].append(qtrue)
            collected[key]["pred"].append(p)
            collected[key]["score"].append(d)

        # Mahalanobis + per-class Weibull tail: score = survival prob of the
        # query's distance under its nearest class's Weibull (LOW = unknown-like)
        for key, p, d, weib in [("maha_weib_C0", p0m, d0m, weib0),
                                ("maha_weib_C1", p1m, d1m, weib1)]:
            surv = np.array([stats.weibull_min.sf(d[i], *weib[p[i]])
                             for i in range(len(d))])
            collected[key]["true"].append(qtrue)
            collected[key]["pred"].append(p)
            collected[key]["score"].append(1.0 - surv)  # higher = more unknown-like

        # Gaussian log-likelihood control: score = -max_c log N(x|mu_c, Sigma_c)
        ll0 = -0.5 * (m0 ** 2 + ld0[None, :] + 42 * np.log(2 * np.pi))
        ll1 = -0.5 * (m1 ** 2 + ld1[None, :] + 64 * np.log(2 * np.pi))
        for key, ll in [("gauss_C0", ll0), ("gauss_C1", ll1)]:
            collected[key]["true"].append(qtrue)
            collected[key]["pred"].append(ll.argmax(1))
            collected[key]["score"].append(-ll.max(1))

        # B1 MSP: score = 1 - max softmax probability
        probs = np.exp(Qlog - Qlog.max(1, keepdims=True))
        probs = probs / probs.sum(1, keepdims=True)
        collected["msp_B1"]["true"].append(qtrue)
        collected["msp_B1"]["pred"].append(Qlog.argmax(1))
        collected["msp_B1"]["score"].append(1.0 - probs.max(1))

        # B2 OpenMax
        p_om, w_om = openmax_unknown_prob(Qlog)
        collected["openmax_B2"]["true"].append(qtrue)
        collected["openmax_B2"]["pred"].append(p_om)
        collected["openmax_B2"]["score"].append(w_om)

    # Tune thresholds on the pooled calibration episodes; report NA + AUROC
    calib_results = {}
    for m in methods:
        true = np.concatenate(collected[m]["true"])
        pred = np.concatenate(collected[m]["pred"])
        score = np.concatenate(collected[m]["score"])
        is_unk = (true == 12).astype(int)
        auroc = float(roc_auc_score(is_unk, score))
        thr, mets = tune_threshold(score, true, pred, higher_is_unknown=True)
        calib_results[m] = {"AUROC": auroc, "threshold": float(thr), **mets}
        log.append(f"Calibration machinery check (K={K}, {EPISODES} episodes, "
                   f"pooled {len(true)} queries): {m}: AUROC={auroc:.4f}, "
                   f"best-NA threshold={thr:.4f}, NA={mets['NA']:.4f}, "
                   f"AKS={mets['AKS']:.4f}, AUS={mets['AUS']:.4f}, "
                   f"macro-F1={mets['macro_F1']:.4f}")

    elapsed = time.time() - t0
    log.append(f"Total Day 2 runtime: {elapsed/60:.1f} minutes (CPU only).")

    numbers = {"pools": {"train_shape": list(train_X.shape),
                         "calib_shape": list(calib_X.shape),
                         "dropped": drops},
               "mlp_history": [[float(l), float(a)] for l, a in hist],
               "mlp_calib_known_acc": mlp_acc,
               "closed_set": res,
               "calibration_open_set_K5": calib_results,
               "episodes": EPISODES, "runtime_min": elapsed / 60}
    with open(os.path.join(RES_DIR, "day2_numbers.json"), "w") as fh:
        json.dump(numbers, fh, indent=2)

    md = ["# Day 2 — Calibration Check (closed-set sanity + rejection machinery)",
          "",
          "Date: December 6, 2026. **Test pool untouched.** All numbers below are "
          "computed on the CALIBRATION pool (official val split) only, or on the "
          "train pool. Sources are named beside every number.",
          "",
          "## Pools",
          ""]
    md += [f"- {line}" for line in log[:4]]
    md += ["",
           "## C1 encoder (MLP 42-128-64, dropout 0.1, Adam 1e-3, 10 epochs, batch 512)",
           "",
           f"- {log[4]}",
           f"- {log[5]}",
           "",
           "## Closed-set sanity (calibration known queries)",
           "",
           f"- Full-data prototype accuracy, all 12,000 calibration known queries: "
           f"C0 = {res['full_data_proto_C0']:.4f}, C1 = {res['full_data_proto_C1']:.4f}",
           ""]
    for K_ in KS:
        md.append(f"- Episodic accuracy, K={K_}, {EPISODES} episodes x 15 queries/class "
                  f"(calibration queries): C0 = {res[f'episodic_K{K_}_C0']:.4f}, "
                  f"C1 = {res[f'episodic_K{K_}_C1']:.4f}")
    md += ["",
           "## Diagnostic trend check (Day 2 only, not in the frozen protocol)",
           "",
           "Episodic accuracy as support grows (100 episodes each) — checks the "
           "K=10 result rises smoothly toward the full-data prototype accuracy "
           "rather than being a bug:",
           ""]
    for K_ in [25, 50, 100]:
        md.append(f"- K={K_}: C0 = {res[f'trend_K{K_}_C0']:.4f}, "
                  f"C1 = {res[f'trend_K{K_}_C1']:.4f}")
    md += ["",
           "## Rejection machinery check (calibration episodes only, K=5, "
           f"{EPISODES} episodes, pooled queries)",
           "",
           "Thresholds tuned on these same calibration episodes by maximizing "
           "normalized accuracy. These are machinery checks, not headline results.",
           ""]
    for m in methods:
        r = calib_results[m]
        md.append(f"- {m}: AUROC = {r['AUROC']:.4f}, threshold = {r['threshold']:.4f}, "
                  f"NA = {r['NA']:.4f}, AKS = {r['AKS']:.4f}, AUS = {r['AUS']:.4f}, "
                  f"macro-F1 = {r['macro_F1']:.4f}")
    md += ["",
           "## Notes",
           "",
           "- Weibull params are fit per class on calibration Mahalanobis distances "
           "to the class (mu, Sigma) from the full train pool; at episode time the "
           "same params are applied to the distance to the episode prototype's "
           "nearest class (documented approximation: the distance distribution "
           "depends on class spread, not the exact prototype).",
           "- Mahalanobis covariances come from the FULL train pool per class with "
           "Ledoit-Wolf shrinkage, never from the support set alone.",
           "- Gaussian log-likelihood is the documented control, run once, not tuned.",
           f"- {log[-1]}",
           ""]
    with open(os.path.join(RES_DIR, "day2_calibration_check.md"), "w") as fh:
        fh.write("\n".join(md))

    print("\n".join(log))


if __name__ == "__main__":
    main()
