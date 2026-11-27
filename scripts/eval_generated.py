"""Tables IV, VI and VII (CPU): metrics for generated images from Inception features.
Usage: python scripts/eval_generated.py RUN_DIR   (folder with feat_*.npz)
Output: RUN_DIR/eval_metrics.json
Note: the per-model FID_CI95 field resamples images with replacement, which
biases FID upwards; the paper reports only the paired differences.

Quality / realism (vs. real CUB TEST images, bbox-cropped):
  FID, KID (x1000), IS, Precision/Recall (k=3), Density/Coverage (k=5)
  with 95% bootstrap CIs over generated images and paired bootstrap tests
  between models (same prompts, same seeds).
Attribute faithfulness / semantics (linear probes on Inception pool features,
trained on real TRAIN images only):
  species top-1 / top-5 accuracy of the prompt's source species,
  swap-test binding accuracy (original / swapped / both), McNemar tests.
Usage: python eval_generated.py RESULTS_DIR [--selftest]
"""
import os as _os, sys as _sys
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("data", "results/phase1", "results/diffusion", "logs", "figures"): _os.makedirs(_os.path.join(ROOT, _d), exist_ok=True)
import sys, os, json, glob, itertools
import numpy as np
from scipy import linalg
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

RNG = np.random.RandomState(0)

_REF = {}
def _ref_stats(a):
    """cache mean, cov, sqrt(cov) of the reference (real) set."""
    key = (id(a), a.shape)
    if key not in _REF:
        m, S = a.mean(0), np.cov(a, rowvar=False)
        w, V = np.linalg.eigh(S)
        _REF[key] = (m, S, (V * np.sqrt(np.clip(w, 0, None))) @ V.T)
    return _REF[key]

def fid(a, b):
    """FID with a = reference set. Uses tr sqrt(S1 S2) = sum sqrt(eig(S1^1/2 S2 S1^1/2)),
    which equals the scipy.linalg.sqrtm formulation but reuses the reference statistics."""
    m1, s1, r1 = _ref_stats(a)
    m2, s2 = b.mean(0), np.cov(b, rowvar=False)
    ev = np.linalg.eigvalsh(r1 @ s2 @ r1)
    return float(((m1 - m2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.sqrt(np.clip(ev, 0, None)).sum())

def fid_fast(a, b):
    """Exact FID when len(b) < dim: the nonzero eigenvalues of r1 S2 r1 equal those of
    the n x n matrix (Xc r1)(Xc r1)^T / (n-1), Xc = centred b. Same value as fid()."""
    m1, s1, r1 = _ref_stats(a)
    m2 = b.mean(0); Xc = b - m2; n = len(b)
    if n >= b.shape[1]:
        return fid(a, b)
    Z = Xc @ r1
    ev = np.linalg.eigvalsh(Z @ Z.T / (n - 1))
    return float(((m1 - m2) ** 2).sum() + np.trace(s1) + (Xc ** 2).sum() / (n - 1) - 2 * np.sqrt(np.clip(ev, 0, None)).sum())

def fid_sqrtm(a, b):
    m1, m2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    cs = linalg.sqrtm(s1 @ s2)
    if isinstance(cs, tuple): cs = cs[0]
    return float(((m1 - m2) ** 2).sum() + np.trace(s1 + s2 - 2 * cs.real))

def kid(a, b, n_sub=100, size=500):
    d = a.shape[1]; size = min(size, len(a), len(b)); out = []
    for _ in range(n_sub):
        x, y = a[RNG.choice(len(a), size, False)], b[RNG.choice(len(b), size, False)]
        k = lambda u, v: (u @ v.T / d + 1) ** 3
        kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
        m = size
        out.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                   - 2 * kxy.mean())
    return 1000 * float(np.mean(out))

def inception_score(logits, splits=10):
    p = np.exp(logits - logits.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    sc = []
    for part in np.array_split(p, splits):
        py = part.mean(0, keepdims=True)
        sc.append(np.exp((part * (np.log(part + 1e-12) - np.log(py + 1e-12))).sum(1).mean()))
    return float(np.mean(sc)), float(np.std(sc))

def _pdist(a, b):
    """Euclidean distances via ||a||^2 + ||b||^2 - 2ab (memory O(len(a)*len(b)))."""
    d2 = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T
    return np.sqrt(np.maximum(d2, 0))

def _knn_radii(x, k):
    """distance of each point to its k-th nearest neighbour (excluding itself)."""
    return np.sort(_pdist(x, x), 1)[:, k]

def prdc(real, fake, k_pr=3, k_dc=5):
    real = real[RNG.choice(len(real), min(len(real), 3000), False)]
    rr3, rr5, ff3 = _knn_radii(real, k_pr), _knn_radii(real, k_dc), _knn_radii(fake, k_pr)
    D = _pdist(real, fake)  # [R,F]
    precision = float((D <= rr3[:, None]).any(0).mean())
    recall = float((D <= ff3[None, :]).any(1).mean())
    density = float((D <= rr5[:, None]).sum(0).mean() / k_dc)
    coverage = float((D.min(1) <= rr5).mean())
    return dict(precision=precision, recall=recall, density=density, coverage=coverage)

def quality_block(real_te, gen_pool, gen_logits, n_boot=100):
    r = dict(FID=fid(real_te, gen_pool), KIDx1000=kid(real_te, gen_pool))
    r["IS"], r["IS_std"] = inception_score(gen_logits)
    r.update(prdc(real_te, gen_pool))
    boots = [fid_fast(real_te, gen_pool[RNG.choice(len(gen_pool), len(gen_pool))]) for _ in range(n_boot)]
    r["FID_CI95"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    return r

def paired_fid_test(real_te, A, B, n_boot=100):
    """paired bootstrap over prompts: P(FID_A >= FID_B)."""
    diffs = []
    for _ in range(n_boot):
        ix = RNG.choice(len(A), len(A))
        diffs.append(fid_fast(real_te, A[ix]) - fid_fast(real_te, B[ix]))
    diffs = np.array(diffs)
    return dict(mean_diff=float(diffs.mean()), CI95=[float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
                p_A_not_better=float((diffs >= 0).mean()))

def mcnemar(a, b):
    """exact McNemar on paired booleans: is b better than a?"""
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    p = binomtest(n01, n01 + n10, 0.5, alternative="greater").pvalue if n01 + n10 else 1.0
    return dict(b_only=n01, a_only=n10, p_value=float(p))

def train_probes(pool_tr, cls_tr, Y_tr, M_tr, attr_cols):
    sc = StandardScaler().fit(pool_tr)
    X = sc.transform(pool_tr)
    sp = LogisticRegression(max_iter=300, C=0.5).fit(X, cls_tr)
    att = {}
    for j in attr_cols:
        keep = M_tr[:, j]
        y = Y_tr[keep, j]
        if y.sum() >= 10 and (1 - y).sum() >= 10:
            att[j] = LogisticRegression(max_iter=300, C=0.5, class_weight="balanced").fit(X[keep], y)
    return sc, sp, att

def att_scores(sc, att, pool, cols):
    X = sc.transform(pool)
    S = np.zeros((len(pool), 312)) + np.nan
    for j in cols:
        if j in att: S[:, j] = att[j].decision_function(X)
    return S

def swap_binding(S, items, id_index, suffix):
    ok = []
    for it in items:
        n = id_index.get(it["prompt_id"] + suffix)
        if n is None or np.isnan(S[n, it["correct"] + it["wrong"]]).any():
            ok.append(None); continue
        c, w = S[n, it["correct"]].sum(), S[n, it["wrong"]].sum()
        ok.append(c > w if suffix == "_orig" else w > c)
    return ok

def main(res_dir, meta_path, prompts_path):
    import pickle
    meta = np.load(meta_path, allow_pickle=True)
    Y, C, split, cls = meta["Y"], meta["C"], meta["split"], meta["cls"]
    names = list(meta["attr_names"])
    P = pickle.load(open(prompts_path, "rb"))
    R = np.load(os.path.join(res_dir, "feat_real.npz"))
    pool = R["pool"].astype(np.float64)
    te, tr = split == 0, split == 1
    colour_cols = [j for j, n in enumerate(names) if "_color::" in n and "primary" not in n]
    sc, sp, att = train_probes(pool[tr], cls[tr], Y[tr], C[tr] >= 3, colour_cols)
    Xte = sc.transform(pool[te])
    out = {"probe_reliability_on_real_test": dict(
        species_top1=float((sp.predict(Xte) == cls[te]).mean()),
        species_top5=float(np.mean([c in sp.classes_[np.argsort(-p)[:5]] for p, c in zip(sp.predict_proba(Xte), cls[te])])),
        n_attribute_probes=len(att))}
    # probe binding accuracy on the REAL images behind the swap prompts (upper reference)
    S_real = att_scores(sc, att, pool, colour_cols)
    real_ok = [S_real[it["img"], it["correct"]].sum() > S_real[it["img"], it["wrong"]].sum()
               for it in P["swap"] if not np.isnan(S_real[it["img"], it["correct"] + it["wrong"]]).any()]
    out["probe_reliability_on_real_test"]["swap_binding_real_images"] = float(np.mean(real_ok))
    real_te = pool[te]
    models, gen = {}, {}
    for f in sorted(glob.glob(os.path.join(res_dir, "feat_gen_*.npz"))):
        v = os.path.basename(f)[9:-4]; G = np.load(f)
        ids = list(G["ids"]); idx = {k: n for n, k in enumerate(ids)}
        fid_ids = [p["prompt_id"] for p in P["fid"] if p["prompt_id"] in idx]
        sel = [idx[k] for k in fid_ids]
        gp, gl = G["pool"].astype(np.float64)[sel], G["logits"].astype(np.float64)[sel]
        r = quality_block(real_te, gp, gl)
        Xg = sc.transform(gp)
        src = np.array([p["species"] for p in P["fid"] if p["prompt_id"] in idx])
        pr = sp.predict_proba(Xg)
        r["species_top1"] = float((sp.classes_[pr.argmax(1)] == src).mean())
        r["species_top5"] = float(np.mean([s in sp.classes_[np.argsort(-q)[:5]] for q, s in zip(pr, src)]))
        S = att_scores(sc, att, G["pool"].astype(np.float64), colour_cols)
        o, s = swap_binding(S, P["swap"], idx, "_orig"), swap_binding(S, P["swap"], idx, "_swap")
        both = [a and b for a, b in zip(o, s) if a is not None and b is not None]
        r["swap_acc_original"] = float(np.mean([a for a in o if a is not None]))
        r["swap_acc_swapped"] = float(np.mean([a for a in s if a is not None]))
        r["swap_acc_mean"] = (r["swap_acc_original"] + r["swap_acc_swapped"]) / 2
        r["swap_both_correct"] = float(np.mean(both)); r["n_fid"] = len(sel); r["n_swap_pairs"] = len(both)
        models[v] = r; gen[v] = dict(pool=gp, o=o, s=s)
    out["models"] = models
    tests = {}
    for a, b in itertools.permutations(models, 2):
        if not b.startswith(("syngraph", "abl")) and not (a == "base" and b == "lora"): continue
        if b.startswith(("syngraph", "abl")) and a.startswith(("syngraph", "abl")) and not b.endswith("_v2"): continue
        t = dict(fid=paired_fid_test(real_te, gen[b]["pool"], gen[a]["pool"]))
        # paired on the swap pairs that BOTH models generated
        common = [i for i in range(len(gen[a]["o"]))
                  if None not in (gen[a]["o"][i], gen[a]["s"][i], gen[b]["o"][i], gen[b]["s"][i])]
        pa = np.array([gen[a]["o"][i] and gen[a]["s"][i] for i in common])
        pb = np.array([gen[b]["o"][i] and gen[b]["s"][i] for i in common])
        t["swap_both_mcnemar"] = dict(mcnemar(pa, pb), n_pairs=len(common))
        tests[f"{b}_vs_{a}"] = t
    out["paired_tests"] = tests
    json.dump(out, open(os.path.join(res_dir, "eval_metrics.json"), "w"), indent=1)
    return out

if __name__ == "__main__":
    if "--selftest" in sys.argv:   # synthetic check of every metric
        a, b = RNG.randn(1500, 64), RNG.randn(1000, 64)
        c = RNG.randn(1000, 64) * 1.3 + 0.5
        print("fid_fast == fid:", round(fid(a, b[:40]), 6), round(fid_fast(a, b[:40]), 6))
        print("FID same-dist", round(fid(a, b), 3), "| shifted", round(fid(a, c), 3))
        print("KID same", round(kid(a, b), 3), "| shifted", round(kid(a, c), 3))
        print("PRDC same", {k: round(v, 3) for k, v in prdc(a, b).items()})
        print("PRDC shifted", {k: round(v, 3) for k, v in prdc(a, c).items()})
        print("IS uniform logits", inception_score(np.zeros((1000, 1008))), "| peaked", inception_score(np.eye(1008)[RNG.randint(0, 1008, 1000)] * 20))
        print("paired FID test (b better than c)", paired_fid_test(a, b, c, 30))
        print("mcnemar", mcnemar(np.array([0, 0, 1, 0, 0, 1] * 20, bool), np.array([1, 1, 1, 0, 1, 1] * 20, bool)))
    else:
        out = main(sys.argv[1], ROOT + "/data/cub_meta.npz", ROOT + "/data/prompt_sets.pkl")
        print(json.dumps(out, indent=1))
