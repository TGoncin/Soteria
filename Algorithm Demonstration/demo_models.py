"""
Shared code for the demo app: the features, the models, and saving / loading / scoring them.

Everything here reuses security_fix_mil.py and ensemble_baselines.py, so a commit is turned into
features exactly as in the experiments. The only difference is that the statistics learned on the
training commits (IDF weights, vocabularies, standardization) are saved, so new commits can be
scored later without the training data.
"""
import json, os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

# This folder sits inside the project folder, next to security_fix_mil.py and ensemble_baselines.py
HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
# the experiment scripts live in ../Code (or directly in the project folder in older layouts)
CODE = os.path.join(PROJECT, "Code") if os.path.isdir(os.path.join(PROJECT, "Code")) else PROJECT
for _p in (HERE, CODE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import numpy as np
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

import security_fix_mil as base
import ensemble_baselines as eb
import tensorflow as tf
tf.get_logger().setLevel("ERROR")      # silence harmless retracing warnings when scoring small sets
eb.base = base                      # ensemble_baselines normally sets this in its main()

MODEL_DIR = os.path.join(HERE, "demo_models")
SET_DIR = os.path.join(HERE, "demo_test_sets")

# the two algorithms shown as buttons: name -> (kind, short description)
MIL = "Our model (MIL)"
GB = "Gradient boosting + LR (ensemble)"
MODELS = {
    MIL: ("keras", "Hunk-level attention + commit message + size features (the proposed neural model)"),
    GB: ("sklearn", "Gradient boosting stacked on logistic-regression scores of the message and the diff, plus size features (the strongest standard method)"),
}
KERAS_FILES = {MIL: "mil.weights.h5"}


# ----------------------------------------------------------------------------------
# Keras features (hashed, as in security_fix_mil.py)
# ----------------------------------------------------------------------------------
def msg_counts(msg_tok, dim=256):
    return np.stack([np.abs(base.hash_counts(t, dim)) for t in msg_tok])


def fit_idf(cnt_train):
    n = len(cnt_train)
    return np.log((1 + n) / (1 + (cnt_train > 0).sum(0))) + 1


def apply_idf(cnt, idf):
    M = np.log1p(cnt) * idf
    return (M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)).astype(np.float32)


def keras_inputs(F, stats):
    """Inputs of the three Keras models for featurized commits F (from base.build_features)."""
    M = apply_idf(msg_counts(F["msg_tok"]), np.asarray(stats["msg_idf"]))
    S = ((F["size"] - np.asarray(stats["size_mu"])) / np.asarray(stats["size_sd"])).astype(np.float32)
    return {MIL: [F["X"], F["mask"], M, S]}


def build_keras(name):
    """Same architectures as in run_all(); returns (model, attention model or None)."""
    if name == MIL:
        return base.build_mil(use_attention=True, use_msg=True, use_size=True)
    raise KeyError(name)


# ----------------------------------------------------------------------------------
# scikit-learn features (real vocabulary, as in ensemble_baselines.py)
# ----------------------------------------------------------------------------------
def _identity(x):
    return x


def fit_vectorizers(T, tr):
    vm = TfidfVectorizer(analyzer=_identity, sublinear_tf=True, min_df=2, max_features=100_000, dtype=np.float32)
    vd = TfidfVectorizer(analyzer=_identity, sublinear_tf=True, min_df=3, max_features=200_000, dtype=np.float32)
    vm.fit([T["msg_tok"][i] for i in tr])
    vd.fit([T["diff_tok"][i] for i in tr])
    return dict(vm=vm, vd=vd)


def sk_matrices(T, vec):
    Xm = vec["vm"].transform(T["msg_tok"]).tocsr()
    Xd = vec["vd"].transform(T["diff_tok"]).tocsr()
    return dict(msg=Xm, diff=Xd)


def sk_predict(name, bundle, T, X):
    if name != GB:
        raise KeyError(name)
    s_msg = bundle["lr_msg"].decision_function(X["msg"])
    s_dif = bundle["lr_diff"].decision_function(X["diff"])
    return bundle["gb"].predict_proba(np.column_stack([s_msg, s_dif, T["dense"]]))[:, 1]


# ----------------------------------------------------------------------------------
# Loading test sets
# ----------------------------------------------------------------------------------
def load_set(path):
    """A PatchDB-style .jsonl/.json file, or a .csv with columns message, diff and optionally label,
    commit_id, repo. Returns commit_id, repo, message (cleaned), diff, label (NaN if unknown)."""
    if path.lower().endswith(".csv"):
        d = pd.read_csv(path)
        cols = {c.lower(): c for c in d.columns}
        if "message" not in cols or "diff" not in cols:
            raise ValueError("a CSV test set needs the columns 'message' and 'diff'")
        out = pd.DataFrame({
            "commit_id": d[cols["commit_id"]].astype(str) if "commit_id" in cols else [f"row{i + 1}" for i in range(len(d))],
            "repo": d[cols["repo"]].astype(str) if "repo" in cols else "",
            "message": d[cols["message"]].fillna("").astype(str).map(base.clean_message),
            "diff": d[cols["diff"]].fillna("").astype(str),
        })
        if "label" in cols:
            lab = d[cols["label"]]
            out["label"] = lab.map(lambda v: 1.0 if str(v).strip().lower() in ("1", "1.0", "security", "true", "yes")
                                   else (0.0 if str(v).strip().lower() in ("0", "0.0", "non-security", "false", "no") else np.nan))
        else:
            out["label"] = np.nan
        return out.reset_index(drop=True)
    df = base.load_patchdb(path)                 # same reading and cleaning as the experiments
    has_cat = _has_category(path)
    df["label"] = df["label"].astype(float) if has_cat else np.nan
    return df[["commit_id", "repo", "message", "diff", "label"]].reset_index(drop=True)


def _has_category(path):
    with open(path, encoding="utf-8") as f:
        head = f.read(20000)
    return '"category"' in head


def raw_hunks(diff):
    """The text of each hunk, split at the same @@ lines as base.split_hunks."""
    hunks, cur, fname = [], None, ""
    for line in diff.splitlines():
        if line.startswith("diff --git"):
            parts = line.split(" b/")
            fname = parts[-1] if len(parts) > 1 else line[11:]
        elif line.startswith("@@"):
            cur = [line]; hunks.append((fname, cur))
        elif cur is not None:
            cur.append(line)
    return hunks


# ----------------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------------
class Models:
    """Loads everything in demo_models/ once and scores commits."""

    def __init__(self, folder=MODEL_DIR):
        self.folder = folder
        with open(os.path.join(folder, "meta.json")) as f:
            self.meta = json.load(f)
        with open(os.path.join(folder, "train_ids.txt")) as f:
            self.train_ids = set(f.read().split())
        self.keras, self.att = {}, None
        for name, fn in KERAS_FILES.items():
            m, a = build_keras(name)
            m.load_weights(os.path.join(folder, fn))
            self.keras[name] = m
            if a is not None:
                self.att = a
        self.sk = joblib.load(os.path.join(folder, "sklearn_models.joblib"))

    def threshold(self, name):
        return self.meta["thresholds"][name]

    def score(self, df, names=None):
        """Returns {model name: probabilities}, plus attention weights for the MIL model."""
        names = names or list(MODELS)
        out, att = {}, None
        need_k = [n for n in names if MODELS[n][0] == "keras"]
        need_s = [n for n in names if MODELS[n][0] == "sklearn"]
        if need_k:
            F = base.build_features(df)
            inp = keras_inputs(F, self.meta["keras_stats"])
            for n in need_k:
                out[n] = self.keras[n].predict(inp[n], verbose=0).ravel()
            if MIL in need_k:
                att = self.att.predict(inp[MIL], verbose=0)
        if need_s:
            T = eb.build_text(df)
            X = sk_matrices(T, self.sk["vec"])
            for n in need_s:
                out[n] = sk_predict(n, self.sk, T, X)
        return out, att


def attention_per_hunk(diff, att_row):
    """Map the MIL model's attention (one weight per slot of the 24 largest hunks) back to the hunks."""
    hunks, *_ = base.split_hunks(diff)
    order = sorted(range(len(hunks)), key=lambda j: -len(hunks[j]))[: base.K]
    slots = sorted(order)
    w = np.full(len(hunks), np.nan)
    for slot, j in enumerate(slots):
        w[j] = float(att_row[slot])
    return w
