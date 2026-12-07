#!/usr/bin/env python3
"""
Train the two demo models once (our MIL model and the gradient-boosting + LR ensemble), save them,
and write 5 test sets of unseen commits. Run it from anywhere; it reads ../Code/data/patchdb.jsonl.

    python train_demo_models.py            # about 5-10 minutes on a CPU
    streamlit run demo_app.py              # then open the app (or double-click run_demo.bat)

The models are trained exactly like seed 0 of the time-based split in the experiments: on commits
before March 15, 2016, with the latest 10% of that period used for validation (early stopping and
the decision threshold). The test sets are drawn only from the test period, so no model has seen them.

Writes
    demo_models/          model weights, fitted vocabularies, thresholds, list of training commit ids
    demo_test_sets/       1_mixed_A.jsonl ... 5_one_project.jsonl  (PatchDB format, 40 commits each)
"""
import argparse, json, os, time
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

import demo_models as dm                 # sets up the import path to the project folder
import security_fix_mil as base
import ensemble_baselines as eb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(dm.CODE, "data", "patchdb.jsonl"))
    ap.add_argument("--dates", default=os.path.join(dm.CODE, "data", "dates.csv"))
    ap.add_argument("--set-size", type=int, default=40, help="commits per test set")
    args = ap.parse_args()
    os.makedirs(dm.MODEL_DIR, exist_ok=True)
    os.makedirs(dm.SET_DIR, exist_ok=True)

    t0 = time.time()
    df = base.load_patchdb(args.data, args.dates if os.path.exists(args.dates) else None)
    if df["date"].isna().any():
        raise SystemExit("commit dates are needed for the time-based split (data/dates.csv)")
    y = df["label"].values.astype(np.float32)
    tr, va, te = base.make_split(df, "time", 0)
    print(f"{len(df)} commits: {len(tr)} training, {len(va)} validation, {len(te)} test", flush=True)

    meta = {"thresholds": {}, "test_pr_auc": {}, "val_pr_auc": {},
            "train_until": str(pd.to_datetime(df["date"].iloc[va]).max().date()),
            "test_from": str(pd.to_datetime(df["date"].iloc[te]).min().date()),
            "test_to": str(pd.to_datetime(df["date"].iloc[te]).max().date()), "n_test": int(len(te))}

    def keep(name, pv, pt):
        meta["thresholds"][name] = base.best_threshold(y[va], pv)
        meta["val_pr_auc"][name] = base.average_precision(y[va], pv)
        meta["test_pr_auc"][name] = base.average_precision(y[te], pt)
        print(f"  {name:22s} test PR-AUC {meta['test_pr_auc'][name]:.3f}   ({time.time() - t0:.0f}s)", flush=True)

    # ---------------- Keras models (hashed features)
    print("building hashed features ...", flush=True)
    F = base.build_features(df)
    cnt = dm.msg_counts(F["msg_tok"])
    stats = {"msg_idf": dm.fit_idf(cnt[tr]).tolist(),
             "size_mu": F["size"][tr].mean(0).tolist(), "size_sd": (F["size"][tr].std(0) + 1e-6).tolist()}
    meta["keras_stats"] = stats
    inp = dm.keras_inputs(F, stats)
    take = lambda x, idx: [a[idx] for a in x] if isinstance(x, list) else x[idx]
    for name, fn in dm.KERAS_FILES.items():
        tf.keras.utils.set_random_seed(0)
        model, _ = dm.build_keras(name)
        X = inp[name]
        pv, pt = base.fit_predict(model, take(X, tr), y[tr], take(X, va), y[va], take(X, te))
        model.save_weights(os.path.join(dm.MODEL_DIR, fn))
        keep(name, pv, pt)
    del F, inp

    # ---------------- scikit-learn models (real vocabulary)
    print("building real-vocabulary features ...", flush=True)
    yi = y.astype(np.int64)
    T = eb.build_text(df)
    vec = dm.fit_vectorizers(T, tr)
    X = dm.sk_matrices(T, vec)
    bundle = {"vec": vec}
    C_msg, bundle["lr_msg"] = eb.fit_best_C("lr", X["msg"], yi, tr, va)
    C_dif, bundle["lr_diff"] = eb.fit_best_C("lr", X["diff"], yi, tr, va)
    o_msg = eb.oof_scores("lr", C_msg, X["msg"], yi, tr, 0)
    o_dif = eb.oof_scores("lr", C_dif, X["diff"], yi, tr, 0)
    bundle["gb"] = eb.booster(0).fit(np.column_stack([o_msg, o_dif, T["dense"][tr]]), yi[tr])
    p = dm.sk_predict(dm.GB, bundle, T, X)
    keep(dm.GB, p[va], p[te])
    joblib.dump(bundle, os.path.join(dm.MODEL_DIR, "sklearn_models.joblib"), compress=3)

    # ---------------- bookkeeping
    with open(os.path.join(dm.MODEL_DIR, "train_ids.txt"), "w") as f:
        f.write("\n".join(df["commit_id"].iloc[np.r_[tr, va]]))
    with open(os.path.join(dm.MODEL_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)

    # ---------------- 5 test sets from the test period only
    rng = np.random.default_rng(0)
    test = df.iloc[te].copy()
    test["n_hunks"] = [len(base.split_hunks(d)[0]) for d in test["diff"]]
    test["kw"] = [base.has_sec_keyword(m) for m in test["message"]]
    used = set()

    def pick(pool, n, balanced=False):
        pool = pool[~pool.commit_id.isin(used)]
        if balanced:
            a = pool[pool.label == 1]; b = pool[pool.label == 0]
            k = min(n // 2, len(a), len(b))
            sel = pd.concat([a.sample(k, random_state=int(rng.integers(1e9))), b.sample(k, random_state=int(rng.integers(1e9)))])
        else:
            sel = pool.sample(min(n, len(pool)), random_state=int(rng.integers(1e9)))
        used.update(sel.commit_id)
        return sel.sample(frac=1, random_state=0)       # shuffle

    top_repo = test.repo.value_counts().index[0]
    n = args.set_size
    sets = [
        ("1_mixed_A", pick(test, n), "Random commits from the test period"),
        ("2_mixed_B", pick(test, n), "Another random draw, no overlap with set 1"),
        ("3_silent_messages", pick(test[~test.kw], n, balanced=True),
         "Messages without a security keyword, half security fixes"),
        ("4_large_commits", pick(test[test.n_hunks >= base.LARGE_COMMIT], n), "Commits with 8 or more hunks"),
        ("5_one_project", pick(test[test.repo == top_repo], n), f"Commits from one project: {top_repo}"),
    ]
    with open(args.data, encoding="utf-8") as f:          # json or jsonl, as in load_patchdb
        txt = f.read()
    try:
        recs = json.loads(txt)
        recs = list(recs.values()) if isinstance(recs, dict) else recs
    except json.JSONDecodeError:
        recs = [json.loads(l) for l in txt.splitlines() if l.strip()]
    raw = {}
    for r in recs:
        raw.setdefault(r.get("commit_id", r.get("commit-id")), r)
    del txt, recs
    descr = {}
    for fname, sel, text in sets:
        with open(os.path.join(dm.SET_DIR, fname + ".jsonl"), "w", encoding="utf-8") as f:
            for cid in sel.commit_id:
                f.write(json.dumps(raw[cid]) + "\n")
        descr[fname + ".jsonl"] = f"{text} ({len(sel)} commits, {int(sel.label.sum())} security fixes)"
        print(f"  wrote {fname}.jsonl: {descr[fname + '.jsonl']}")
    with open(os.path.join(dm.SET_DIR, "descriptions.json"), "w") as f:
        json.dump(descr, f, indent=1)
    print(f"done in {(time.time() - t0) / 60:.1f} min. Now run:  streamlit run demo_app.py")


if __name__ == "__main__":
    main()
