"""
Demo app: pick one of the two algorithms, pick a sample set of unseen commits, and see what it predicts.

    Double-click run_demo.bat   (installs the packages the first time, then opens the app)
or
    pip install -r requirements.txt
    python train_demo_models.py     # only if demo_models/ is missing
    streamlit run demo_app.py

Add your own test sets by dropping a file into demo_test_sets/ or with "Add your own test set":
    * PatchDB format (.jsonl / .json): commit_id, commit_message, diff_code, category, owner, repo
    * .csv with the columns message and diff, and optionally label (1/0 or security/non-security),
      commit_id and repo. Without labels the app shows predictions only.
"""
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Security-fix commit detector", layout="wide", initial_sidebar_state="collapsed")

import demo_models as dm          # noqa: E402  (imports tensorflow; after set_page_config)
import security_fix_mil as base   # noqa: E402

OTHER = {dm.MIL: dm.GB, dm.GB: dm.MIL}


# ----------------------------------------------------------------------------------
# cached loading and scoring
# ----------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the trained models ...")
def models():
    return dm.Models()


@st.cache_data(show_spinner=False)
def test_set(path, mtime):
    return dm.load_set(path)


@st.cache_data(show_spinner="Scoring the commits with every model ...")
def scores(path, mtime):
    df = test_set(path, mtime)
    out, att = models().score(df)
    return out, att


def set_files():
    files = sorted(glob.glob(os.path.join(dm.SET_DIR, "*.jsonl")) + glob.glob(os.path.join(dm.SET_DIR, "*.json"))
                   + glob.glob(os.path.join(dm.SET_DIR, "*.csv")))
    return [f for f in files if os.path.basename(f) != "descriptions.json"]


def descriptions():
    p = os.path.join(dm.SET_DIR, "descriptions.json")
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        return json.load(f)


def pretty(path):
    name = os.path.splitext(os.path.basename(path))[0]
    head, _, rest = name.partition("_")
    return f"{head} · {rest.replace('_', ' ')}" if head.isdigit() else name.replace("_", " ")


def metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    prec, rec, f1 = base.prf(y.astype(int), pred)
    ap = base.average_precision(y, p) if 0 < y.sum() < len(y) else float("nan")
    return dict(pr_auc=ap, f1=f1, precision=prec, recall=rec, correct=int((pred == y).sum()), flagged=int(pred.sum()))


fmt = lambda v, d=3: "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"

# ----------------------------------------------------------------------------------
# page
# ----------------------------------------------------------------------------------
if not os.path.exists(os.path.join(dm.MODEL_DIR, "meta.json")):
    st.error("No trained models found. Run  `python train_demo_models.py`  first, in this folder.")
    st.stop()
M = models()
meta = M.meta
ss = st.session_state
ss.setdefault("model", dm.MIL)
if ss.model not in dm.MODELS:
    ss.model = dm.MIL
files = set_files()
ss.setdefault("set", files[0] if files else None)
if ss.set not in files:
    ss.set = files[0] if files else None

st.title("Is this commit a security fix?")
st.caption(f"Both algorithms were trained on PatchDB commits up to {meta['train_until']}. The sample sets come from "
           f"{meta['test_from']} to {meta['test_to']}, so neither has seen them.")

# 1. algorithm buttons
st.markdown("##### 1 · Pick an algorithm")
for c, name in zip(st.columns(2), dm.MODELS):
    if c.button(name, key="m_" + name, help=dm.MODELS[name][1], width="stretch",
                type="primary" if ss.model == name else "secondary"):
        ss.model = name
        st.rerun()

# 2. sample-set buttons
st.markdown("##### 2 · Pick a sample set to test")
descr = descriptions()
for row in range(0, len(files), 5):
    cols = st.columns(5)
    for c, f in zip(cols, files[row:row + 5]):
        if c.button(pretty(f), key="s_" + f, help=descr.get(os.path.basename(f), os.path.basename(f)),
                    width="stretch", type="primary" if ss.set == f else "secondary"):
            ss.set = f
            st.rerun()
with st.expander("Add your own sample set"):
    st.write("A PatchDB-format **.jsonl** file, or a **.csv** with the columns `message` and `diff` "
             "(optional: `label` as 1/0, `commit_id`, `repo`). It is saved into `demo_test_sets/` and gets its own button.")
    up = st.file_uploader("Test set file", type=["jsonl", "json", "csv"], label_visibility="collapsed")
    if up is not None and st.button("Add this test set", type="primary"):
        dest = os.path.join(dm.SET_DIR, os.path.basename(up.name))
        with open(dest, "wb") as f:
            f.write(up.getbuffer())
        try:
            n = len(dm.load_set(dest))
            if n == 0:
                raise ValueError("no commits found")
            ss.set = dest
            st.success(f"Added {os.path.basename(dest)} ({n} commits).")
            st.rerun()
        except Exception as e:
            os.remove(dest)
            st.error(f"Could not read that file: {e}")

if ss.set is None:
    st.info("No sample sets yet: run train_demo_models.py, or add your own above.")
    st.stop()

# ----------------------------------------------------------------------------------
# results
# ----------------------------------------------------------------------------------
mtime = os.path.getmtime(ss.set)
df = test_set(ss.set, mtime)
P, ATT = scores(ss.set, mtime)
labeled = df["label"].notna().all()
y = df["label"].values.astype(float) if labeled else None

st.divider()
st.markdown(f"#### {pretty(ss.set)}  ·  {ss.model}")
st.caption(descr.get(os.path.basename(ss.set), f"{len(df)} commits"))
seen = int(df["commit_id"].isin(M.train_ids).sum())
if seen:
    st.warning(f"{seen} of these {len(df)} commits were in the training data, so the results on them are not a fair test.")
if not labeled:
    st.info("This test set has no labels, so the app shows predictions only.")

def title(m):
    """First line of the message; for git format-patch messages, the Subject line without [PATCH]."""
    lines = m.strip().splitlines() or [""]
    if lines[0].startswith("From ") and any(l.startswith("Subject:") for l in lines[:6]):
        subj = next(l for l in lines[:6] if l.startswith("Subject:"))[8:].strip()
        if subj.startswith("[") and "]" in subj:
            subj = subj[subj.index("]") + 1:].strip()
        return subj[:90]
    return lines[0][:90]


first_line = df["message"].map(title)
repo_name = df["repo"].replace({"NA/NA": "unknown", "": "unknown"})
n_hunks = df["diff"].map(lambda d: len(base.split_hunks(d)[0]))

# ---------------- one model
name, p, thr = ss.model, P[ss.model], M.threshold(ss.model)
pred = p >= thr
c = st.columns(6)
c[0].metric("Commits", len(df))
c[1].metric("Flagged as fix", int(pred.sum()))
if labeled:
    mm = metrics(y, p, thr)
    c[2].metric("Actual fixes", int(y.sum()))
    c[3].metric("Correct", f"{mm['correct']} / {len(df)}")
    c[4].metric("PR-AUC", fmt(mm["pr_auc"]))
    c[5].metric("F1", fmt(mm["f1"]))
other = OTHER[name]
cmp_ = ""
if labeled:
    mo = metrics(y, P[other], M.threshold(other))
    cmp_ = (f" On this set, **{other}** gets PR-AUC {fmt(mo['pr_auc'])}, F1 {fmt(mo['f1'])} and "
            f"{mo['correct']} / {len(df)} correct.")
st.caption(f"{dm.MODELS[name][1]}. A commit is flagged when its probability is at least {thr:.2f}, the threshold "
           f"chosen on validation commits. On all {meta['n_test']:,} test-period commits this algorithm's PR-AUC is "
           f"{meta['test_pr_auc'][name]:.3f}.")
if cmp_:
    st.markdown(cmp_.strip())

order = np.argsort(-p)
table = pd.DataFrame({
    "#": np.arange(1, len(df) + 1)[order],
    "Project": repo_name.values[order],
    "Message (first line)": first_line.values[order],
    "Hunks": n_hunks.values[order],
    "P(fix)": p[order],
    "Model says": np.where(pred[order], "fix", "not a fix"),
})
if labeled:
    table["Actually"] = np.where(y[order] == 1, "fix", "not a fix")
    table["Right?"] = np.where(pred[order] == (y[order] == 1), "✓", "✗")
st.dataframe(table, hide_index=True, width="stretch", height=380,
             column_config={"P(fix)": st.column_config.ProgressColumn("P(fix)", min_value=0.0, max_value=1.0, format="%.2f")})

# ---------------- one commit in detail
st.markdown("##### Look inside a commit")
labels_ = [f"#{i + 1} · {first_line.iloc[i][:70]}" for i in order]
pick = st.selectbox("Commit", options=list(order), format_func=lambda i: labels_[list(order).index(i)],
                    label_visibility="collapsed")
i = int(pick)
a, b = st.columns([2, 3])
with a:
    verdict = "fix" if pred[i] else "not a fix"
    truth = "" if not labeled else (" · actually a **fix**" if y[i] == 1 else " · actually **not a fix**")
    st.markdown(f"**{name}**: P(fix) = **{p[i]:.2f}** → {verdict}{truth}")
    st.markdown("Commit message")
    st.text(df["message"].iloc[i][:1500] or "(empty)")
    st.markdown("Both algorithms on this commit")
    st.dataframe(pd.DataFrame({"Model": list(dm.MODELS), "P(fix)": [float(P[n][i]) for n in dm.MODELS]}),
                 hide_index=True, width="stretch",
                 column_config={"P(fix)": st.column_config.ProgressColumn("P(fix)", min_value=0.0, max_value=1.0, format="%.2f")})
with b:
    hunks = dm.raw_hunks(df["diff"].iloc[i])
    if name == dm.MIL and ATT is not None and hunks:
        w = dm.attention_per_hunk(df["diff"].iloc[i], ATT[i])
        st.markdown(f"**Where the attention went** ({len(hunks)} hunks; the model reads the 24 largest)")
        idx = sorted(range(len(hunks)), key=lambda j: -(w[j] if not np.isnan(w[j]) else -1))
        show_all = len(hunks) <= 5 or st.toggle("Show all hunks", value=False)
        for rank, j in enumerate(idx if show_all else idx[:5]):
            fname, lines = hunks[j]
            wt = "not read" if np.isnan(w[j]) else f"{w[j]:.0%}"
            st.markdown(f"{'**Top hunk** · ' if rank == 0 else ''}Hunk {j + 1} · `{fname}` · attention {wt}")
            if not np.isnan(w[j]):
                st.progress(float(w[j]))
            st.code("\n".join(lines[:40]) + ("\n..." if len(lines) > 40 else ""), language="diff")
    else:
        st.markdown(f"**The diff** ({len(hunks)} hunks)")
        for j, (fname, lines) in enumerate(hunks[:5]):
            st.markdown(f"Hunk {j + 1} · `{fname}`")
            st.code("\n".join(lines[:40]) + ("\n..." if len(lines) > 40 else ""), language="diff")
        if len(hunks) > 5:
            st.caption(f"... and {len(hunks) - 5} more hunks. Pick “{dm.MIL}” to see which ones it attends to.")

with st.sidebar:
    st.markdown("### How to read this")
    st.markdown("- **P(fix)**: the model's probability that the commit is a security fix.\n"
                "- **PR-AUC**: how well the model ranks fixes above other commits (1 = perfect). A random guess "
                "scores about the share of fixes in the set.\n"
                "- **F1**: balance of precision and recall at the threshold.\n"
                "- Small sample sets give noisy numbers; compare the two algorithms on the same set.")
    st.markdown("### Full test period")
    st.dataframe(pd.DataFrame({"Model": list(meta["test_pr_auc"]), "PR-AUC": list(meta["test_pr_auc"].values())}),
                 hide_index=True, width="stretch",
                 column_config={"PR-AUC": st.column_config.NumberColumn(format="%.3f")})
