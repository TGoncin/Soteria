#!/usr/bin/env python3
"""
Strongest standard method for the PatchDB comparison:
gradient boosting (Ensemble Methods II) stacked on linear text models.

Stage 1  Linear models on sparse TF-IDF text features, fitted on the training commits only:
           * commit message : word unigrams + bigrams
           * code diff      : added / removed / context tokens (the same tokens the MIL model sees,
                              but with a real vocabulary instead of hashing)
         Logistic regression or a linear SVM is trained on each block separately. Their
         out-of-fold scores on the training commits (5-fold) become inputs to stage 2, so the
         booster never sees a score from a model that was trained on the same commit.
Stage 2  Gradient boosting (scikit-learn HistGradientBoostingClassifier) on
           [message score, diff score, size features, message length, security-keyword flag].
         The trees can learn interactions such as "weak message but strong code evidence"
         that a single linear model cannot.

Methods written to the results (all on exactly the same split and seed as results_patchdb/):
    LR: msg + diff TF-IDF               one logistic regression on all text + size features
    Linear SVM: msg + diff TF-IDF       one linear SVM on all text + size features
    GB + LR stack                       stage 1 = logistic regression, stage 2 = gradient boosting
    GB + linear SVM stack               stage 1 = linear SVM,           stage 2 = gradient boosting
    GB + LR stack (no message)          code-only version, to compare with "Ablation: no message"

The regularisation strength C of every linear model is chosen on the validation commits
(never the test commits), and so is the decision threshold, exactly as for the Keras models.

Splits, seeds, cleaned messages, metrics and threshold choice are imported from
security_fix_mil.py, so the two result files can be paired seed by seed.

Usage (same folder as security_fix_mil.py and data/):
    pip install scikit-learn
    python ensemble_baselines.py --seeds 30            # -> results_ensemble/results_raw.csv
    python generate_patchdb_report.py                  # report now includes these methods
Options:
    --jobs 4        run 4 split/seed pairs at once (one CPU core each; about 1-2 GB of memory each)
    --resume        skip split/seed pairs already in results_ensemble/results_raw.csv
    --splits time repo random     run only some splits
    --synthetic     synthetic stand-in data (for a quick test)
"""
import argparse, os, time, warnings
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")       # security_fix_mil imports tensorflow

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.exceptions import ConvergenceWarning

base = None    # security_fix_mil, imported in main() only, so parallel workers do not load tensorflow

warnings.filterwarnings("ignore", category=ConvergenceWarning)

C_GRID = {"lr": [0.3, 1.0, 3.0, 10.0], "svm": [0.03, 0.1, 0.3, 1.0]}
N_FOLDS = 5

M_LR = "LR: msg + diff TF-IDF"
M_SVM = "Linear SVM: msg + diff TF-IDF"
M_GB_LR = "GB + LR stack"
M_GB_SVM = "GB + linear SVM stack"
M_GB_CODE = "GB + LR stack (no message)"
METHODS = [M_LR, M_SVM, M_GB_LR, M_GB_SVM, M_GB_CODE]


# ----------------------------------------------------------------------------------
# Features
# ----------------------------------------------------------------------------------
def _identity(x):
    return x


def build_text(df):
    """Token lists for message and diff, plus dense size/structure features (all known at commit time)."""
    msg_tok, diff_tok, dense, n_hunks = [], [], [], []
    for diff, msg in zip(df["diff"], df["message"]):
        hunks, nf, add, dele = base.split_hunks(diff)
        diff_tok.append([t for h in hunks for t in h])
        mt = base.tokenize(str(msg))
        msg_tok.append(mt + [a + " " + b for a, b in zip(mt, mt[1:])])
        biggest = max((len(h) for h in hunks), default=0)
        dense.append([nf, len(hunks), add, dele, biggest, len(mt)])
        n_hunks.append(len(hunks))
    dense = np.log1p(np.asarray(dense, np.float64))
    kw = np.array([base.has_sec_keyword(m) for m in df["message"]], np.float64)[:, None]
    # column order: files, hunks, added, deleted, largest hunk, message length, keyword flag
    return dict(msg_tok=msg_tok, diff_tok=diff_tok, dense=np.hstack([dense, kw]),
                n_hunks=np.asarray(n_hunks, np.int64))


CODE_COLS = [0, 1, 2, 3, 4]          # dense columns that do not depend on the message


def vectorise(T, tr):
    """TF-IDF vocabularies and IDF weights learned on the training commits only."""
    vm = TfidfVectorizer(analyzer=_identity, sublinear_tf=True, min_df=2, max_features=100_000, dtype=np.float32)
    vd = TfidfVectorizer(analyzer=_identity, sublinear_tf=True, min_df=3, max_features=200_000, dtype=np.float32)
    vm.fit([T["msg_tok"][i] for i in tr])
    vd.fit([T["diff_tok"][i] for i in tr])
    Xm = vm.transform(T["msg_tok"]).tocsr()
    Xd = vd.transform(T["diff_tok"]).tocsr()
    mu, sd = T["dense"][tr].mean(0), T["dense"][tr].std(0) + 1e-6
    Xs = sp.csr_matrix(((T["dense"] - mu) / sd).astype(np.float32))
    return dict(msg=Xm, diff=Xd, all=sp.hstack([Xm, Xd, Xs]).tocsr())


# ----------------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------------
def linear(kind, C):
    if kind == "lr":
        return LogisticRegression(C=C, solver="liblinear", class_weight="balanced", max_iter=2000, random_state=0)
    return LinearSVC(C=C, class_weight="balanced", dual=True, max_iter=5000, random_state=0)


def average_precision(y, s):
    """Same as security_fix_mil.average_precision (copied so worker processes need no tensorflow)."""
    y = np.asarray(y); s = np.asarray(s)
    if y.sum() == 0:
        return float("nan")
    o = np.argsort(-s, kind="stable"); y = y[o]
    tp = np.cumsum(y); prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / y.sum())


def fit_best_C(kind, X, y, tr, va):
    """Fit one model per C on the training commits; keep the one with the best validation PR-AUC."""
    best = None
    for C in C_GRID[kind]:
        mdl = linear(kind, C).fit(X[tr], y[tr])
        ap = average_precision(y[va], mdl.decision_function(X[va]))
        if best is None or ap > best[0]:
            best = (ap, C, mdl)
    return best[1], best[2]


def oof_scores(kind, C, X, y, tr, seed):
    """Out-of-fold decision scores for the training commits (5 folds)."""
    out = np.zeros(len(tr))
    for a, b in StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed).split(tr, y[tr]):
        out[b] = linear(kind, C).fit(X[tr[a]], y[tr[a]]).decision_function(X[tr[b]])
    return out


def booster(seed):
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=600, max_leaf_nodes=15, min_samples_leaf=40,
                                          l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                                          n_iter_no_change=30, class_weight="balanced", random_state=seed)


# ----------------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------------
def evaluate(kind, seed, X, D, y, tr, va, te, fitted=None):
    """Everything for one split/seed. Returns the validation and test scores of every method.
    Runs in a worker process when --jobs > 1, so it only receives arrays, not the commit table."""
    if fitted is None:
        fitted = select_all(X, y, tr, va)
    score = lambda lk, block, idx: fitted[(lk, block)][1].decision_function(X[block][idx])
    out = []

    # single linear models on all text + size features
    out.append((M_LR, score("lr", "all", va), score("lr", "all", te)))
    out.append((M_SVM, score("svm", "all", va), score("svm", "all", te)))

    # stacking: out-of-fold linear scores -> gradient boosting
    for lk, name in (("lr", M_GB_LR), ("svm", M_GB_SVM)):
        o_msg = oof_scores(lk, fitted[(lk, "msg")][0], X["msg"], y, tr, seed)
        o_dif = oof_scores(lk, fitted[(lk, "diff")][0], X["diff"], y, tr, seed)

        def Z(idx, om=None, od=None):
            return np.column_stack([om if om is not None else score(lk, "msg", idx),
                                    od if od is not None else score(lk, "diff", idx), D[idx]])
        gb = booster(seed).fit(Z(tr, o_msg, o_dif), y[tr])
        out.append((name, gb.predict_proba(Z(va))[:, 1], gb.predict_proba(Z(te))[:, 1]))

        if lk == "lr":      # code-only stack: diff score + size features, no message information at all
            def Zc(idx, od=None):
                return np.column_stack([od if od is not None else score("lr", "diff", idx), D[idx][:, CODE_COLS]])
            gbc = booster(seed).fit(Zc(tr, o_dif), y[tr])
            out.append((M_GB_CODE, gbc.predict_proba(Zc(va))[:, 1], gbc.predict_proba(Zc(te))[:, 1]))

    chosen = dict(split=kind, seed=seed, **{f"C_{lk}_{b}": fitted[(lk, b)][0] for (lk, b) in fitted})
    return kind, seed, va, te, out, chosen


def select_all(X, y, tr, va):
    return {(lk, b): fit_best_C(lk, X[b], y, tr, va) for lk in ("lr", "svm") for b in ("msg", "diff", "all")}


def run(df, T, kinds, seeds, out, resume, jobs):
    y = df["label"].values.astype(np.int64)
    D = T["dense"]
    path = os.path.join(out, "results_raw.csv")
    records = pd.read_csv(path).to_dict("records") if resume and os.path.exists(path) else []
    cpath = os.path.join(out, "chosen_C.csv")
    chosen = pd.read_csv(cpath).to_dict("records") if resume and os.path.exists(cpath) else []
    done = {(r["split"], int(r["seed"])) for r in records}
    todo = [(k, s) for k in kinds for s in seeds if (k, s) not in done]
    if done:
        print(f"resuming: {len(done)} split/seed pairs already done, {len(todo)} to go", flush=True)
    F = dict(n_hunks=T["n_hunks"])

    def tasks():
        shared = {}          # time split: the training set is the same for every seed -> select C once
        for kind, seed in todo:
            tr, va, te = base.make_split(df, kind, seed)
            X = vectorise(T, tr)
            fitted = None
            if kind == "time":
                if "time" not in shared:
                    shared["time"] = select_all(X, y, tr, va)
                fitted = shared["time"]
            yield kind, seed, X, D, y, tr, va, te, fitted

    if jobs == 1:
        results = (evaluate(*a) for a in tasks())
    else:
        from joblib import Parallel, delayed
        try:
            par = Parallel(n_jobs=jobs, pre_dispatch="n_jobs", return_as="generator")
        except TypeError:        # joblib < 1.3: no streaming, results (and progress lines) arrive at the end
            par = Parallel(n_jobs=jobs, pre_dispatch="n_jobs")
        results = par(delayed(evaluate)(*a) for a in tasks())

    t0 = time.time()
    for k, (kind, seed, va, te, preds, ch) in enumerate(results, 1):
        for name, pv, pt in preds:
            base._record(records, {}, name, kind, seed, y, va, te, pv, pt, df, F)
        chosen.append(ch)
        pd.DataFrame(records).to_csv(path, index=False)       # keep progress if interrupted (use --resume)
        pd.DataFrame(chosen).to_csv(cpath, index=False)
        last = {r["method"]: r["pr_auc"] for r in records if r["split"] == kind and r["seed"] == seed}
        el = time.time() - t0
        print(f"[{k}/{len(todo)}  {kind} | seed {seed}]  elapsed {el / 60:.1f} min, about "
              f"{el / k * (len(todo) - k) / 60:.0f} min left   " +
              "  ".join(f"{m}={last[m]:.3f}" for m in METHODS), flush=True)
    return pd.DataFrame(records)


def main():
    global base
    import security_fix_mil as base
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/patchdb.jsonl")
    ap.add_argument("--dates", default="data/dates.csv")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--n", type=int, default=5000, help="synthetic commits")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--splits", nargs="+", choices=["random", "time", "repo"])
    ap.add_argument("--out", help="output folder (default: results_ensemble, or results_ensemble_synthetic)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--jobs", type=int, default=1, help="split/seed pairs run in parallel (processes); "
                                                         "each needs about 1-2 GB of memory")
    args = ap.parse_args()
    args.out = args.out or ("results_ensemble_synthetic" if args.synthetic else "results_ensemble")
    os.makedirs(args.out, exist_ok=True)

    if not args.synthetic and not os.path.exists(args.data):
        raise SystemExit(f"{args.data} not found: run download_patchdb.py first, or use --synthetic")
    dates = args.dates if args.dates and os.path.exists(args.dates) else None
    df = base.make_synthetic(args.n) if args.synthetic else base.load_patchdb(args.data, dates)
    print(f"{len(df)} commits | {df['label'].mean():.1%} security fixes | {df['repo'].nunique()} repositories", flush=True)
    kinds = ["random", "time", "repo"] if df["date"].notna().all() else ["random", "repo"]
    if args.splits:
        kinds = [k for k in kinds if k in args.splits]
    # time first: it is the primary split, and its seeds share one training set (fast after the first seed)
    kinds = sorted(kinds, key=["time", "repo", "random"].index)

    t0 = time.time(); T = build_text(df); print(f"text features built in {time.time() - t0:.0f}s", flush=True)
    res = run(df, T, kinds, list(range(args.seeds)), args.out, args.resume, max(1, args.jobs))
    cols = ["pr_auc", "precision", "recall", "f1", "pr_auc_large", "pr_auc_small", "pr_auc_uninformative_msg"]
    res.groupby(["split", "method"])[cols].agg(["mean", "std"]).to_csv(os.path.join(args.out, "results_summary.csv"))
    pd.set_option("display.width", 200)
    print(res.groupby(["split", "method"])[["pr_auc", "f1", "pr_auc_large", "pr_auc_uninformative_msg"]]
          .mean().round(3).to_string())


if __name__ == "__main__":
    main()
