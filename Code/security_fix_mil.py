#!/usr/bin/env python3
"""
Identifying security-fix commits with hunk-level multiple-instance learning (MIL).

Libraries: numpy, pandas, matplotlib, tensorflow (Keras) only.

What this script does
---------------------
1. Loads commits (columns: commit_id, repo, date, message, diff, label).
   * default    : the real PatchDB file data/patchdb.jsonl (see load_patchdb, download_patchdb.py)
   * --synthetic: a SYNTHETIC stand-in generator (used while PatchDB access was pending)
2. Turns every commit into a bag of hunks (hashed token vectors) + message + size features.
3. Trains the proposed model (attention MIL + message/size fusion) and the reference methods.
4. Evaluates under random / time-based / repository-held-out splits, several seeds.
5. Writes tables (CSV) and figures (PNG) into --out.

Usage
-----
    python download_patchdb.py                     # once: creates data/patchdb.jsonl and data/dates.csv
    python security_fix_mil.py                     # real PatchDB, 10 seeds -> results_patchdb/
    python security_fix_mil.py --seeds 30          # more seeds (about 7-8 min per seed on a CPU)
    python security_fix_mil.py --synthetic         # synthetic stand-in data -> results/
"""
import argparse, json, os, re, zlib, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

# ----------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------
D = 512            # size of hashed token vectors
K = 24             # max hunks kept per commit (the largest ones, as in the proposal: 64 -> 24 for speed)
MAX_FLAT_TOKENS = 512   # truncation of the "flat whole-commit" baseline (CodeBERT-like limit)
LARGE_COMMIT = 8   # commits with >= this many hunks are "large / tangled"
SEC_WORDS = {"overflow", "sanitize", "validate", "bounds", "out", "security", "vulnerability",
             "injection", "leak", "null", "dereference", "prevent", "unsafe", "exploit", "cve"}


# ----------------------------------------------------------------------------------
# 1. Data loading
# ----------------------------------------------------------------------------------
def load_patchdb(path, dates_csv=None):
    """Load PatchDB (https://sunlab-gmu.github.io/PatchDB/). Attribute names follow the
    dataset documentation: category, source, owner, repo, commit-id, commit-message,
    diff-code. Adjust the key names below if your copy differs.
    PatchDB has no commit dates; supply dates_csv with columns commit_id,date
    (taken from `git log` of each repository)."""
    with open(path, "r", encoding="utf-8") as f:
        txt = f.read()
    try:
        records = json.loads(txt)
        if isinstance(records, dict):
            records = list(records.values())
    except json.JSONDecodeError:
        records = [json.loads(l) for l in txt.splitlines() if l.strip()]
    g = lambda r, *keys: next((r[k] for k in keys if k in r), "")
    df = pd.DataFrame({
        "commit_id": [g(r, "commit_id", "commit-id") for r in records],
        "repo": [f"{g(r, 'owner')}/{g(r, 'repo')}" for r in records],
        "message": [g(r, "commit_message", "commit-message") for r in records],
        "diff": [g(r, "diff_code", "diff-code") for r in records],
        "label": [1 if g(r, "category") == "security" else 0 for r in records],
        "source": [g(r, "source") for r in records],
    })
    df = df[df["source"] != "synthetic"].drop(columns="source")   # real patches only
    n0 = len(df)

    # Duplicate commit ids (the same commit listed more than once) would let one commit
    # land in both training and test data. Keep one copy; drop ids whose copies disagree on the label.
    conflict = df.groupby("commit_id")["label"].transform("nunique") > 1
    df = df[~conflict].drop_duplicates("commit_id")
    print(f"load_patchdb: {n0} rows -> {len(df)} unique commits "
          f"({conflict.sum()} rows with conflicting labels dropped)")

    # The message is stored in `git show` form. Keep only the text the developer wrote:
    # remove the commit/Author/Date header and the people-tag lines (Signed-off-by etc.),
    # whose names and e-mail addresses could let the model recognise authors instead of fixes.
    df["message"] = df["message"].map(clean_message)

    if dates_csv:
        dates = pd.read_csv(dates_csv, parse_dates=["date"])
        df = df.merge(dates, on="commit_id", how="left")
        missing = df["date"].isna().sum()
        if missing:
            print(f"load_patchdb: dropping {missing} commits without a date")
            df = df[df["date"].notna()]
    else:
        df["date"] = pd.NaT
    return df.reset_index(drop=True)


_HEADER = re.compile(r"^(commit [0-9a-f]{7,40}|Merge:|Author:|AuthorDate:|Commit:|CommitDate:|Date:)", re.I)
_PEOPLE_TAG = re.compile(r"^(Signed-off-by|Acked-by|Reviewed-by|Tested-by|Reported-by|Suggested-by|"
                         r"Co-developed-by|Reported-and-tested-by|Cc|CC):", re.I)
_EMAIL = re.compile(r"\S+@\S+")


def clean_message(msg):
    out = []
    for line in str(msg).splitlines():
        s = line.strip()
        if _HEADER.match(s) or _PEOPLE_TAG.match(s):
            continue
        out.append(_EMAIL.sub(" ", s))
    return "\n".join(out).strip()


_GENERIC = ("int char buf len ret ptr ctx i j size count data flags state node list next free alloc "
            "init update name path file open read write close printf log debug config option value "
            "index tmp cb handler struct static const void return if else for while break continue").split()
_REPO_WORDS = ("parse node cache pool queue conn sock frame header table entry item buffer stream "
               "token rule tree hash lock timer event").split()
_IDIOM_COMMON = ["if ( len > MAX_LEN ) return - 1 ;", "snprintf ( buf , sizeof ( buf ) , fmt ) ;",
                 "if ( ptr == NULL ) return - 1 ;", "validate ( input ) ;", "sanitize ( name ) ;",
                 "if ( idx >= count ) goto out ;", "free ( p ) ; p = NULL ;", "unsigned int size = limit ;"]
_IDIOM_OLD = ["strlcpy ( dst , src , n ) ;", "bzero_s ( buf , n ) ;"]
_IDIOM_NEW = ["if ( check_mul_overflow ( a , b , & r ) ) return - 1 ;", "kfree_sensitive ( p ) ;",
              "size = array_size ( n , sizeof ( * p ) ) ;"]
_MSG_SEC = ["fix buffer overflow in {w}", "sanitize input in {w}", "validate length before copy",
            "prevent out of bounds read in {w}", "check null dereference in {w}"]
_MSG_GEN = ["fix bug in {w}", "update {w}", "refactor {w}", "cleanup", "minor fix", "wip", "bump version",
            "add {w} support", "improve {w} handling"]
_MSG_DECOY = ["fix overflow in test harness", "add validate helper", "null check in example code"]


def make_synthetic(n=5000, n_repos=40, seed=0):
    """Synthetic commits that mimic the structure of the task: a security fix is ONE (sometimes two)
    hunk(s) with security idioms hidden inside a possibly large, tangled commit; messages are informative
    for only 35% of fixes; vocabulary drifts over time; repositories have their own identifiers.
    Ground-truth fix-hunk indices are stored in `fix_idx` (used only to check attention)."""
    rng = np.random.default_rng(seed)
    repo_p = rng.dirichlet(np.ones(n_repos) * 2.0)
    start, end = pd.Timestamp("2015-01-01"), pd.Timestamp("2024-12-31")
    span = (end - start).days
    rows = []

    def tokens_line(repo, era, rng):
        pool = list(_GENERIC) + [f"r{repo}_{w}" for w in rng.choice(_REPO_WORDS, 6, replace=False)] \
               + [f"api_{era}_{k}" for k in rng.choice(10, 3, replace=False)]
        m = int(rng.integers(4, 10))
        return " ".join(rng.choice(pool, m)) + " ;"

    def noise_hunk(repo, era, decoy_p, allowed, rng):
        lines = []
        for _ in range(int(rng.integers(3, 9))):
            pre = rng.choice(["+", "-", " "], p=[0.4, 0.3, 0.3])
            lines.append(pre + " " + tokens_line(repo, era, rng))
        if rng.random() < decoy_p:
            lines.insert(int(rng.integers(0, len(lines) + 1)), "+ " + rng.choice(allowed))
        return lines

    def fix_hunk(repo, era, allowed, rng):
        lines = [("+" if rng.random() < 0.5 else " ") + " " + tokens_line(repo, era, rng) for _ in range(int(rng.integers(2, 5)))]
        if rng.random() < 0.25:                         # weak fix: only a single idiom token
            lines.insert(1, "+ " + tokens_line(repo, era, rng) + " " + rng.choice(allowed).split()[0])
        else:
            for idi in rng.choice(allowed, int(rng.integers(1, 4)), replace=False):
                lines.insert(int(rng.integers(0, len(lines) + 1)), "+ " + idi)
        lines.insert(0, "- " + tokens_line(repo, era, rng))
        return lines

    for cid in range(n):
        label = int(rng.random() < 0.34)                # PatchDB-like prevalence (~1/3)
        repo = int(rng.choice(n_repos, p=repo_p))
        date = start + pd.Timedelta(days=int(rng.integers(0, span)))
        era = (date.year - 2015) // 3
        allowed = _IDIOM_COMMON + (_IDIOM_NEW if date.year >= 2019 else _IDIOM_OLD)
        scale = 3.0 if label else 4.5                   # security fixes are slightly smaller on average
        n_h = 1 + min(K + 6, int(rng.exponential(scale)))
        n_fix = (1 if rng.random() < 0.8 else 2) if label else 0
        n_fix = min(n_fix, n_h)
        kinds = ["fix"] * n_fix + ["noise"] * (n_h - n_fix)
        rng.shuffle(kinds)
        hunks = [fix_hunk(repo, era, allowed, rng) if k == "fix" else noise_hunk(repo, era, 0.12, allowed, rng) for k in kinds]
        n_files = int(rng.integers(1, min(n_h, 4) + 1))
        file_of = np.sort(rng.integers(0, n_files, n_h))
        diff, cur = [], -1
        for h, f in zip(hunks, file_of):
            if f != cur:
                cur = f
                diff.append(f"diff --git a/src/r{repo}_f{f}.c b/src/r{repo}_f{f}.c")
            diff.append("@@ -1,5 +1,6 @@")
            diff.extend(h)
        w = rng.choice(_REPO_WORDS)
        if label and rng.random() < 0.35:
            msg = rng.choice(_MSG_SEC).format(w=w)
        elif (not label) and rng.random() < 0.06:
            msg = rng.choice(_MSG_DECOY)
        else:
            msg = rng.choice(_MSG_GEN).format(w=w)
        rows.append(dict(commit_id=f"s{cid}", repo=f"repo{repo}", date=date, message=msg,
                         diff="\n".join(diff), label=label,
                         fix_idx=[i for i, k in enumerate(kinds) if k == "fix"]))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------
# 2. Feature extraction
# ----------------------------------------------------------------------------------
_TOK = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]")


def tokenize(text, prefix=""):
    out = []
    for t in _TOK.findall(text):
        t = t.lower()
        out.append(prefix + t)
        if "_" in t and len(t) > 3:
            out.extend(prefix + s for s in t.split("_") if s)
    return out


def hash_counts(tokens, dim=D):
    v = np.zeros(dim, dtype=np.float32)
    for t in tokens:
        h = zlib.crc32(t.encode())
        v[h % dim] += 1.0 if (h >> 31) & 1 else -1.0      # signed hashing
    return v


def split_hunks(diff):
    """Split a unified diff into hunks. Returns (list of hunk token lists, n_files, added, deleted)."""
    hunks, cur = [], None
    n_files = added = deleted = 0
    for line in diff.splitlines():
        if line.startswith("diff --git"):
            n_files += 1
        elif line.startswith("@@"):
            cur = []
            hunks.append(cur)
        elif cur is not None:
            if line.startswith("+") and not line.startswith("+++"):
                cur.extend(tokenize(line[1:], "A_")); added += 1
            elif line.startswith("-") and not line.startswith("---"):
                cur.extend(tokenize(line[1:], "R_")); deleted += 1
            else:
                cur.extend(tokenize(line[1:] if line[:1] == " " else line, "C_"))
    return hunks, max(n_files, 1), added, deleted


def l2log(v):
    v = np.sign(v) * np.log1p(np.abs(v))
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def build_features(df):
    """Hunk bags, flat vectors and size features for every commit."""
    N = len(df)
    X = np.zeros((N, K, D), np.float32)           # hunk embeddings (hashed stand-in for CodeBERT)
    mask = np.zeros((N, K), np.float32)
    flat_full = np.zeros((N, D), np.float32)      # raw counts over the whole diff (classical baselines)
    flat_trunc = np.zeros((N, D), np.float32)     # first 512 tokens only (flat-transformer stand-in)
    size = np.zeros((N, 4), np.float32)
    n_hunks = np.zeros(N, np.int32)
    msg_tok = []
    for i, (diff, msg) in enumerate(zip(df["diff"], df["message"])):
        hunks, nf, add, dele = split_hunks(diff)
        n_hunks[i] = len(hunks)
        order = sorted(range(len(hunks)), key=lambda j: -len(hunks[j]))[:K]   # keep largest hunks
        for slot, j in enumerate(sorted(order)):
            X[i, slot] = l2log(hash_counts(hunks[j]))
            mask[i, slot] = 1.0
        alltok = [t for h in hunks for t in h]
        flat_full[i] = hash_counts(alltok)
        flat_trunc[i] = l2log(hash_counts(alltok[:MAX_FLAT_TOKENS]))
        size[i] = np.log1p([nf, len(hunks), add, dele])
        msg_tok.append(tokenize(str(msg)))
    return dict(X=X, mask=mask, flat_full=flat_full, flat_trunc=flat_trunc, size=size,
                n_hunks=n_hunks, msg_tok=msg_tok)


def message_matrix(msg_tok, train_idx, dim=256):
    """TF-IDF of hashed message tokens; IDF learned on the training commits only (no leakage)."""
    cnt = np.stack([np.abs(hash_counts(t, dim)) for t in msg_tok])
    df_ = (cnt[train_idx] > 0).sum(0)
    idf = np.log((1 + len(train_idx)) / (1 + df_)) + 1
    M = np.log1p(cnt) * idf
    return (M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)).astype(np.float32)


def tfidf_flat(flat_full, train_idx):
    cnt = np.abs(flat_full)
    idf = np.log((1 + len(train_idx)) / (1 + (cnt[train_idx] > 0).sum(0))) + 1
    M = np.log1p(cnt) * idf
    return (M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)).astype(np.float32)


def has_sec_keyword(msg):
    return bool(SEC_WORDS & set(tokenize(str(msg))))


# ----------------------------------------------------------------------------------
# 3. Splits
# ----------------------------------------------------------------------------------
def make_split(df, kind, seed):
    rng = np.random.default_rng(seed)
    n = len(df)
    if kind == "time":
        order = np.argsort(df["date"].values.astype("datetime64[ns]"))
        cut = int(0.8 * n); tr_all, te = order[:cut], order[cut:]
        v = int(0.9 * len(tr_all)); tr, va = tr_all[:v], tr_all[v:]       # validation = latest 10% of training period
    elif kind == "repo":
        repos = rng.permutation(df["repo"].unique())
        te_repos = set(repos[: int(0.2 * len(repos))])
        is_te = df["repo"].isin(te_repos).values
        te = np.where(is_te)[0]; tr_all = np.where(~is_te)[0]; rng.shuffle(tr_all)
        v = int(0.9 * len(tr_all)); tr, va = tr_all[:v], tr_all[v:]
    else:  # random
        idx = rng.permutation(n)
        te = idx[: int(0.2 * n)]; tr_all = idx[int(0.2 * n):]
        v = int(0.9 * len(tr_all)); tr, va = tr_all[:v], tr_all[v:]
    return tr, va, te


# ----------------------------------------------------------------------------------
# 4. Metrics (numpy)
# ----------------------------------------------------------------------------------
def average_precision(y, s):
    """Area under the precision-recall curve (average precision)."""
    y = np.asarray(y); s = np.asarray(s)
    if y.sum() == 0:
        return float("nan")
    o = np.argsort(-s, kind="stable"); y = y[o]
    tp = np.cumsum(y); prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / y.sum())


def prf(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def best_threshold(y, s):
    cands = np.unique(np.quantile(s, np.linspace(0.02, 0.98, 97)))
    f1s = [prf(y, (s >= t).astype(int))[2] for t in cands]
    return float(cands[int(np.argmax(f1s))])


# ----------------------------------------------------------------------------------
# 5. Models (Keras)
# ----------------------------------------------------------------------------------
class MaskedAttentionPool(tf.keras.layers.Layer):
    """a_k = softmax_k( w^T tanh(V h_k) ) over the real (unmasked) hunks; z = sum_k a_k h_k  (Ilse et al., 2018).
    use_attention=False gives masked mean pooling (ablation)."""
    def __init__(self, units=64, use_attention=True, **kw):
        super().__init__(**kw)
        self.units, self.use_attention = units, use_attention
        self.built = True
        self.V = tf.keras.layers.Dense(units, activation="tanh")
        self.w = tf.keras.layers.Dense(1, use_bias=False)

    def call(self, h, mask):
        if self.use_attention:
            logits = tf.squeeze(self.w(self.V(h)), -1)
            logits += (1.0 - mask) * -1e9
            a = tf.nn.softmax(logits, axis=-1)
        else:
            a = mask / tf.maximum(tf.reduce_sum(mask, -1, keepdims=True), 1.0)
        z = tf.reduce_sum(h * a[..., None], axis=1)
        return z, a


class MessageDropout(tf.keras.layers.Layer):
    """During training, zero the whole message vector for a random subset of commits so the model
    cannot rely on messages (they are uninformative for many silent fixes)."""
    def __init__(self, rate=0.3, **kw):
        super().__init__(**kw); self.rate = rate

    def call(self, x, training=None):
        if not training:
            return x
        keep = tf.cast(tf.random.uniform((tf.shape(x)[0], 1)) > self.rate, x.dtype)
        return x * keep


def build_mil(use_attention=True, use_msg=True, use_size=True, msg_dim=256, size_dim=4, H=128):
    hunks = tf.keras.Input((K, D), name="hunks")
    mask = tf.keras.Input((K,), name="mask")
    msg = tf.keras.Input((msg_dim,), name="msg")
    size = tf.keras.Input((size_dim,), name="size")
    h = tf.keras.layers.Dense(H, activation="relu", name="hunk_encoder_head")(hunks)   # shared across hunks
    z, a = MaskedAttentionPool(64, use_attention, name="pool")(h, mask)
    parts = [z]
    if use_msg:
        parts.append(MessageDropout(0.3)(tf.keras.layers.Dense(32, activation="relu")(msg)))
    if use_size:
        parts.append(tf.keras.layers.Dense(8, activation="relu")(size))
    x = tf.keras.layers.Concatenate()(parts) if len(parts) > 1 else z
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    out = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model([hunks, mask, msg, size], out)
    att = tf.keras.Model([hunks, mask, msg, size], a)
    return model, att


def build_dense(in_dim, hidden=(), name="dense"):
    inp = tf.keras.Input((in_dim,))
    x = inp
    for hdim in hidden:
        x = tf.keras.layers.Dense(hdim, activation="relu")(x)
        x = tf.keras.layers.Dropout(0.3)(x)
    out = tf.keras.layers.Dense(1, activation="sigmoid")(x)      # no hidden layers = logistic regression
    return tf.keras.Model(inp, out, name=name)


def fit_predict(model, Xtr, ytr, Xva, yva, Xte, epochs=40, lr=1e-3, batch=128, l2=0.0):
    w = (len(ytr) - ytr.sum()) / max(ytr.sum(), 1)                  # class weighting
    model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="binary_crossentropy",
                  metrics=[tf.keras.metrics.AUC(curve="PR", name="prauc")])
    cb = tf.keras.callbacks.EarlyStopping(monitor="val_prauc", mode="max", patience=5, restore_best_weights=True)
    model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=epochs, batch_size=batch, verbose=0,
              class_weight={0: 1.0, 1: float(w)}, callbacks=[cb])
    return model.predict(Xva, verbose=0).ravel(), model.predict(Xte, verbose=0).ravel()


# ----------------------------------------------------------------------------------
# 6. Experiment driver
# ----------------------------------------------------------------------------------
METHODS = ["Size-only (LR)", "TF-IDF diff (LR)", "TF-IDF diff (MLP)", "Message-only (LR)",
           "Flat truncated diff (MLP)", "Proposed: MIL attention + msg + size",
           "Ablation: mean pooling", "Ablation: no message", "Ablation: no size"]


def run_all(df, F, split_kinds, seeds, out):
    y = df["label"].values.astype(np.float32)
    records, preds = [], {}
    for kind in split_kinds:
        for seed in seeds:
            tr, va, te = make_split(df, kind, seed)
            tf.keras.utils.set_random_seed(seed)
            size_mu, size_sd = F["size"][tr].mean(0), F["size"][tr].std(0) + 1e-6
            S = (F["size"] - size_mu) / size_sd
            M = message_matrix(F["msg_tok"], tr)
            T = tfidf_flat(F["flat_full"], tr)
            mil_in = lambda idx: [F["X"][idx], F["mask"][idx], M[idx], S[idx]]
            runs = {
                "Size-only (LR)": (build_dense(4), S, None),
                "TF-IDF diff (LR)": (build_dense(D), T, None),
                "TF-IDF diff (MLP)": (build_dense(D, (64,)), T, None),
                "Message-only (LR)": (build_dense(M.shape[1]), M, None),
                "Flat truncated diff (MLP)": (build_dense(D, (128, 64)), F["flat_trunc"], None),
            }
            t0 = time.time()
            for name, (model, feats, _) in runs.items():
                pv, pt = fit_predict(model, feats[tr], y[tr], feats[va], y[va], feats[te])
                _record(records, preds, name, kind, seed, y, va, te, pv, pt, df, F)
            mil_variants = {
                "Proposed: MIL attention + msg + size": dict(use_attention=True, use_msg=True, use_size=True),
                "Ablation: mean pooling": dict(use_attention=False, use_msg=True, use_size=True),
                "Ablation: no message": dict(use_attention=True, use_msg=False, use_size=True),
                "Ablation: no size": dict(use_attention=True, use_msg=True, use_size=False),
            }
            for name, kw in mil_variants.items():
                model, att = build_mil(**kw)
                pv, pt = fit_predict(model, mil_in(tr), y[tr], mil_in(va), y[va], mil_in(te))
                _record(records, preds, name, kind, seed, y, va, te, pv, pt, df, F)
                if name.startswith("Proposed"):
                    preds[("attn", kind, seed)] = (te, att.predict(mil_in(te), verbose=0))
            print(f"[{kind} | seed {seed}] done in {time.time() - t0:.0f}s", flush=True)
            # save after every split/seed so an interrupted long run keeps what it finished
            pd.DataFrame(records).to_csv(os.path.join(out, "results_raw.csv"), index=False)
    res = pd.DataFrame(records)
    res.to_csv(os.path.join(out, "results_raw.csv"), index=False)
    return res, preds


def _record(records, preds, name, kind, seed, y, va, te, pv, pt, df, F):
    thr = best_threshold(y[va], pv)                       # threshold chosen on validation only
    pred = (pt >= thr).astype(int)
    p, r, f = prf(y[te], pred)
    n_h = F["n_hunks"][te]
    uninf = np.array([not has_sec_keyword(m) for m in df["message"].values[te]])
    records.append(dict(method=name, split=kind, seed=seed, pr_auc=average_precision(y[te], pt),
                        precision=p, recall=r, f1=f,
                        pr_auc_large=average_precision(y[te][n_h >= LARGE_COMMIT], pt[n_h >= LARGE_COMMIT]),
                        pr_auc_small=average_precision(y[te][n_h < LARGE_COMMIT], pt[n_h < LARGE_COMMIT]),
                        pr_auc_uninformative_msg=average_precision(y[te][uninf], pt[uninf])))
    preds[(name, kind, seed)] = (te, pt)


def attention_localisation(df, preds, kind, seeds):
    """Share of positive test commits whose top-attention hunk is a true fix hunk (synthetic data only)."""
    if "fix_idx" not in df:
        return None
    hit, rnd, tot = 0, 0.0, 0
    for seed in seeds:
        te, a = preds[("attn", kind, seed)]
        for row, i in enumerate(te):
            if df["label"].iloc[i] != 1:
                continue
            hunks, *_ = split_hunks(df["diff"].iloc[i])
            order = sorted(range(len(hunks)), key=lambda j: -len(hunks[j]))[:K]
            slots = sorted(order)                         # slot -> original hunk index
            top_slot = int(np.argmax(a[row][: len(slots)]))
            hit += slots[top_slot] in df["fix_idx"].iloc[i]
            rnd += len(df["fix_idx"].iloc[i]) / max(len(hunks), 1)
            tot += 1
    return hit / tot, rnd / tot, tot


# ----------------------------------------------------------------------------------
# 7. Tables and figures
# ----------------------------------------------------------------------------------
def summarise(res, out):
    cols = ["pr_auc", "precision", "recall", "f1", "pr_auc_large", "pr_auc_small", "pr_auc_uninformative_msg"]
    g = res.groupby(["split", "method"])[cols].agg(["mean", "std"])
    g.to_csv(os.path.join(out, "results_summary.csv"))
    return g


def make_figures(res, df, preds, seeds, out):
    colors = {m: c for m, c in zip(METHODS, ["#9e9e9e", "#bdbdbd", "#8d6e63", "#a1887f", "#5c7cfa", "#d6336c", "#f59f00", "#74b816", "#20c997"])}
    short = {m: m.replace("Proposed: MIL attention + msg + size", "Proposed (MIL)") for m in METHODS}

    # Fig 1: PR-AUC per method, time-based split
    if "time" in set(res["split"]):
        g = res[res["split"] == "time"].groupby("method")["pr_auc"].agg(["mean", "std"]).reindex(METHODS[:6])
        fig, ax = plt.subplots(figsize=(7.2, 3.6))
        ax.barh([short[m] for m in g.index][::-1], g["mean"][::-1], xerr=g["std"][::-1], color=[colors[m] for m in g.index][::-1], capsize=3)
        ax.set_xlabel("PR-AUC (time-based split, mean ± sd over seeds)"); ax.set_xlim(0, 1.0); ax.grid(axis="x", alpha=.3)
        fig.tight_layout(); fig.savefig(os.path.join(out, "fig1_prauc_time_split.png"), dpi=200); plt.close(fig)

    # Fig 2: three splits side by side
    splits = [s for s in ["random", "time", "repo"] if s in set(res["split"])]
    sel = ["TF-IDF diff (LR)", "Message-only (LR)", "Flat truncated diff (MLP)", "Proposed: MIL attention + msg + size"]
    fig, ax = plt.subplots(figsize=(7.2, 3.6)); w = 0.2
    for k, m in enumerate(sel):
        vals = [res[(res.split == s) & (res.method == m)]["pr_auc"].mean() for s in splits]
        errs = [res[(res.split == s) & (res.method == m)]["pr_auc"].std() for s in splits]
        ax.bar(np.arange(len(splits)) + k * w, vals, w, yerr=errs, label=short[m], color=colors[m], capsize=2)
    ax.set_xticks(np.arange(len(splits)) + 1.5 * w); ax.set_xticklabels([s + " split" for s in splits])
    ax.set_ylabel("PR-AUC"); ax.set_ylim(0, 1.0); ax.legend(fontsize=7, loc="lower right"); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig2_splits.png"), dpi=200); plt.close(fig)

    # Fig 3: small vs large commits and uninformative messages (time split)
    if "time" in splits:
        sel3 = ["TF-IDF diff (LR)", "Flat truncated diff (MLP)", "Proposed: MIL attention + msg + size", "Ablation: mean pooling"]
        cats = [("pr_auc_small", "small commits\n(< %d hunks)" % LARGE_COMMIT), ("pr_auc_large", "large commits\n(≥ %d hunks)" % LARGE_COMMIT),
                ("pr_auc_uninformative_msg", "messages without\nsecurity keywords")]
        fig, ax = plt.subplots(figsize=(7.2, 3.6)); w = 0.2
        for k, m in enumerate(sel3):
            vals = [res[(res.split == "time") & (res.method == m)][c].mean() for c, _ in cats]
            ax.bar(np.arange(len(cats)) + k * w, vals, w, label=short[m], color=colors[m])
        ax.set_xticks(np.arange(len(cats)) + 1.5 * w); ax.set_xticklabels([l for _, l in cats], fontsize=8)
        ax.set_ylabel("PR-AUC"); ax.set_ylim(0, 1.0); ax.legend(fontsize=7, loc="lower left"); ax.grid(axis="y", alpha=.3)
        fig.tight_layout(); fig.savefig(os.path.join(out, "fig3_subsets.png"), dpi=200); plt.close(fig)

    # Fig 4: ablations (time split)
    if "time" in splits:
        ab = ["Proposed: MIL attention + msg + size", "Ablation: mean pooling", "Ablation: no message", "Ablation: no size"]
        g = res[res.split == "time"].groupby("method")["pr_auc"].agg(["mean", "std"]).reindex(ab)
        fig, ax = plt.subplots(figsize=(7.2, 3.0))
        ax.barh([m.replace("Proposed: MIL attention + msg + size", "Full model") for m in ab][::-1], g["mean"][::-1], xerr=g["std"][::-1],
                color=[colors[m] for m in ab][::-1], capsize=3)
        ax.set_xlabel("PR-AUC (time-based split)"); ax.set_xlim(0, 1.0); ax.grid(axis="x", alpha=.3)
        fig.tight_layout(); fig.savefig(os.path.join(out, "fig4_ablations.png"), dpi=200); plt.close(fig)


# ----------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/patchdb.jsonl", help="PatchDB json/jsonl file (made by download_patchdb.py)")
    ap.add_argument("--dates", default="data/dates.csv", help="CSV with columns commit_id,date for the time-based split")
    ap.add_argument("--synthetic", action="store_true", help="use the synthetic stand-in data instead of PatchDB")
    ap.add_argument("--n", type=int, default=5000, help="synthetic commits")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", help="output folder (default: results_patchdb, or results with --synthetic)")
    args = ap.parse_args()
    args.out = args.out or ("results" if args.synthetic else "results_patchdb")
    os.makedirs(args.out, exist_ok=True)

    if not args.synthetic and not os.path.exists(args.data):
        raise SystemExit(f"{args.data} not found: run download_patchdb.py first, or use --synthetic")
    dates = args.dates if args.dates and os.path.exists(args.dates) else None
    df = make_synthetic(args.n) if args.synthetic else load_patchdb(args.data, dates)
    print(f"{len(df)} commits | {df['label'].mean():.1%} security fixes | {df['repo'].nunique()} repositories", flush=True)
    kinds = ["random", "time", "repo"] if df["date"].notna().all() else ["random", "repo"]
    if "time" not in kinds:
        print("WARNING: no commit dates -> time-based split skipped")
    t0 = time.time(); F = build_features(df); print(f"features built in {time.time() - t0:.0f}s", flush=True)
    seeds = list(range(args.seeds))
    res, preds = run_all(df, F, kinds, seeds, args.out)
    summ = summarise(res, args.out)
    pd.set_option("display.width", 200)
    print(res.groupby(["split", "method"])[["pr_auc", "precision", "recall", "f1"]].mean().round(3).to_string())
    loc = attention_localisation(df, preds, "time" if "time" in kinds else kinds[0], seeds)
    if loc:
        txt = f"attention top-1 hit rate on positive test commits: {loc[0]:.3f} (random choice would give {loc[1]:.3f}; n={loc[2]})"
        print(txt); open(os.path.join(args.out, "attention_localisation.txt"), "w").write(txt)
    make_figures(res, df, preds, seeds, args.out)
    stats = dict(n=len(df), pos_rate=float(df["label"].mean()), repos=int(df["repo"].nunique()),
                 median_hunks=float(np.median(F["n_hunks"])), pct_large=float((F["n_hunks"] >= LARGE_COMMIT).mean()),
                 pct_sec_with_kw=float(np.mean([has_sec_keyword(m) for m in df.loc[df.label == 1, "message"]])),
                 pct_nonsec_with_kw=float(np.mean([has_sec_keyword(m) for m in df.loc[df.label == 0, "message"]])))
    json.dump(stats, open(os.path.join(args.out, "dataset_stats.json"), "w"), indent=2)
    print(stats)


if __name__ == "__main__":
    main()
