#!/usr/bin/env python3
"""Builds PatchDB_Results.pdf from the files security_fix_mil.py (and, if present, ensemble_baselines.py)
write for the real PatchDB data.

    python security_fix_mil.py --seeds 30        # writes results_patchdb/
    python ensemble_baselines.py --seeds 30      # writes results_ensemble/   (optional)
    python generate_patchdb_report.py            # writes PatchDB_Results.pdf

Optional:  python generate_patchdb_report.py <results folder> <output.pdf> <ensemble results folder>

All statements in the "What the numbers show" section are computed from the results,
so they stay correct whatever the run produces. Read them before copying anything
into the final report.
"""
import json, os, sys, datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether

RES = sys.argv[1] if len(sys.argv) > 1 else "results_patchdb"
OUT = sys.argv[2] if len(sys.argv) > 2 else "PatchDB_Results.pdf"
ENS = sys.argv[3] if len(sys.argv) > 3 else "results_ensemble"
AUTHORS = "Tom Goncin; Mathias Guterres Bergmann"   # edit if needed
TITLE = "Identifying Security-Fix Commits Using Hunk-Level Multiple-Instance Learning: Results on PatchDB"

r = pd.read_csv(os.path.join(RES, "results_raw.csv"))
nseeds = r.seed.nunique()                     # seeds of the MIL run (security_fix_mil.py)
ens_path = os.path.join(ENS, "results_raw.csv")
HAVE_ENS = os.path.exists(ens_path)
if HAVE_ENS:
    r = pd.concat([r, pd.read_csv(ens_path)], ignore_index=True)
    print("including", ens_path)
st = json.load(open(os.path.join(RES, "dataset_stats.json")))
splits = [s for s in ["time", "repo", "random"] if s in set(r.split)]
MAIN = "time" if "time" in splits else splits[0]

P = "Proposed: MIL attention + msg + size"
ENS_METHODS = ["LR: msg + diff TF-IDF", "Linear SVM: msg + diff TF-IDF", "GB + LR stack (no message)",
               "GB + LR stack", "GB + linear SVM stack"]
STACKS = ["GB + LR stack", "GB + linear SVM stack"]
present = set(r.method)
REFS = [x for x in ["Size-only (LR)", "TF-IDF diff (LR)", "TF-IDF diff (MLP)", "Message-only (LR)",
                    "Flat truncated diff (MLP)"] + ENS_METHODS if x in present]
ABL = ["Ablation: mean pooling", "Ablation: no message", "Ablation: no size"]
ORDER = REFS + ABL + [P]
CODE_ONLY = [x for x in ["TF-IDF diff (LR)", "TF-IDF diff (MLP)", "Flat truncated diff (MLP)",
                         "GB + LR stack (no message)"] if x in present]
STACKS = [x for x in STACKS if x in present]
ens_seeds = r[r.method.isin(ENS_METHODS)].seed.nunique() if HAVE_ENS else 0
SPLIT_NAME = {"time": "time-based", "repo": "repository-held-out", "random": "random"}


def m(split, method, col="pr_auc"):
    return r[(r.split == split) & (r.method == method)][col].mean()


def s(split, method, col="pr_auc"):
    return r[(r.split == split) & (r.method == method)][col].std()


# t critical values (two-sided 95%) for the paired confidence intervals; no scipy needed
_T = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
      12: 2.179, 14: 2.145, 16: 2.120, 19: 2.093, 20: 2.086, 24: 2.064, 29: 2.045, 30: 2.042, 40: 2.021, 60: 2.000}


def tcrit(df):
    k = max(x for x in _T if x <= df) if df >= 1 else None
    return _T[k] if k else float("nan")


def paired(split, a, b, col="pr_auc"):
    """Mean difference a - b over seeds (same split and seed), with 95% CI."""
    A = r[(r.split == split) & (r.method == a)].set_index("seed")[col]
    B = r[(r.split == split) & (r.method == b)].set_index("seed")[col]
    d = (A - B).dropna()
    n = len(d)
    if n < 2:
        return float(d.mean()) if n else float("nan"), float("nan"), float("nan"), n
    half = tcrit(n - 1) * d.std(ddof=1) / np.sqrt(n)
    return float(d.mean()), float(d.mean() - half), float(d.mean() + half), n


def verdict(split, a, b, col="pr_auc", what=None):
    d, lo, hi, n = paired(split, a, b, col)
    what = what or "PR-AUC"
    if np.isnan(lo):
        return f"difference {d:+.3f} in {what} (only one seed, so no confidence interval)"
    ci = f"{d:+.3f}, 95% CI {lo:+.3f} to {hi:+.3f}"
    if lo > 0:
        return f"higher {what} ({ci})"
    if hi < 0:
        return f"lower {what} ({ci})"
    return f"no clear difference in {what} ({ci})"


def short(x):
    return x.replace(P, "Proposed model (MIL)")


# ---------------------------------------------------------------- styles
ss = getSampleStyleSheet()
body = ParagraphStyle("b", parent=ss["BodyText"], fontName="Helvetica", fontSize=10, leading=13.2, spaceAfter=6)
h1 = ParagraphStyle("h1", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=12, spaceBefore=10, spaceAfter=4,
                    textColor=colors.HexColor("#0F4761"))
title = ParagraphStyle("t", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=16, leading=20)
small = ParagraphStyle("s", parent=body, fontSize=8.5, leading=11)
cap = ParagraphStyle("c", parent=small, textColor=colors.HexColor("#444444"), spaceAfter=8)
bul = ParagraphStyle("bl", parent=body, leftIndent=14, bulletIndent=2, spaceAfter=3)
warn = ParagraphStyle("w", parent=body, backColor=colors.HexColor("#FFF4E5"), borderColor=colors.HexColor("#F59F00"),
                      borderWidth=0.8, borderPadding=6, spaceBefore=4, spaceAfter=10)


def B(t):
    return Paragraph(t, bul, bulletText="•")


def table(rows, widths, highlight_last=True):
    t = Table(rows, colWidths=widths, repeatRows=1)
    style = [("FONT", (0, 0), (-1, -1), "Helvetica", 7.8), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 7.4),
             ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#595959")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
             ("ALIGN", (1, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F2F2")]),
             ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#BFBFBF")),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if highlight_last:
        style += [("BACKGROUND", (0, len(rows) - 1), (-1, len(rows) - 1), colors.HexColor("#FCE4EC")),
                  ("FONT", (0, len(rows) - 1), (-1, len(rows) - 1), "Helvetica-Bold", 7.8)]
    t.setStyle(TableStyle(style))
    return t


E = [Paragraph(TITLE, title),
     Paragraph(f"ENSE 412 &mdash; {AUTHORS} &mdash; generated {datetime.date.today():%B %d, %Y}",
               ParagraphStyle("sub", parent=body, alignment=1)), Spacer(1, 4)]

# ---------------------------------------------------------------- data
E += [Paragraph("1. Data", h1),
      Paragraph(f"<b>PatchDB</b> [1], downloaded from Hugging Face (sunlab/patch_db). After removing duplicate commit ids "
                f"and commits whose date could not be read, <b>{st['n']:,} commits</b> from <b>{st['repos']} repositories</b> remain, "
                f"of which {st['pos_rate']:.1%} are security fixes. The median commit has {st['median_hunks']:.0f} hunks and "
                f"{st['pct_large']:.1%} have 8 or more (“large”). A security keyword appears in the message of "
                f"{st['pct_sec_with_kw']:.0%} of security fixes and {st['pct_nonsec_with_kw']:.0%} of other commits.", body),
      Paragraph("<b>Preparation.</b> Commit dates are the author dates read from the <font face='Courier'>Date:</font> line of "
                "each stored commit message. Before training, the commit header (hash, author, date) and people tags such as "
                "<font face='Courier'>Signed-off-by</font> are removed from the message, together with e-mail addresses, so the "
                "model cannot learn to recognise authors.", body)]

# ---------------------------------------------------------------- setup
E += [Paragraph("2. Setup", h1),
      Paragraph(f"Same pipeline as the progress report: hunk text as 512-dimensional signed hashed token vectors (at most 24 hunks "
                f"per commit), hashed TF-IDF of the message, and log size features. Three splits: time-based (train on the oldest 80% "
                f"of commits, primary), repository-held-out (20% of repositories only in the test set) and random. "
                f"<b>{nseeds} seed{'s' if nseeds != 1 else ''}</b> per split; tables report the mean, and ± is the standard "
                f"deviation over seeds. In the time-based split the train/test division is the same for every seed, so there the "
                f"seeds only change model initialisation and training order. Differences between two methods are paired by seed and "
                f"given with a 95% confidence interval.", body)]
if HAVE_ENS:
    E += [Paragraph(
        "<b>Ensemble reference methods (scikit-learn).</b> To give the proposed model the strongest standard competitor, "
        "gradient boosting is stacked on linear text models. Stage 1: logistic regression (or a linear SVM) on TF-IDF of the "
        "commit message (word unigrams and bigrams) and, separately, on TF-IDF of the diff tokens (the same added, removed and "
        "context tokens the proposed model sees, with a real vocabulary instead of hashing); vocabularies and IDF weights are "
        "learned on the training commits only. Their 5-fold out-of-fold scores on the training commits, together with the size "
        "features, message length and a security-keyword flag, are the inputs of stage 2, a histogram-based gradient boosting "
        "classifier with early stopping. The regularisation strength of every linear model and the decision threshold are "
        "chosen on the validation commits. The same splits and seeds are used, so these methods are paired with the "
        f"proposed model seed by seed ({ens_seeds} seed{'s' if ens_seeds != 1 else ''}). "
        "“LR / Linear SVM: msg + diff TF-IDF” are single linear models on all text and size features; "
        "“GB + LR stack (no message)” uses no message information at all.", body)]

# ---------------------------------------------------------------- table 1
cols = [("pr_auc", "PR-AUC"), ("f1", "F1"), ("pr_auc_large", "PR-AUC\nlarge commits"),
        ("pr_auc_uninformative_msg", "PR-AUC\nno-keyword msg")]
hdr = ["Method"] + [f"{lab}\n({MAIN})" if c in ("pr_auc", "f1") else lab for c, lab in cols] + \
      [f"PR-AUC\n{x} split" for x in splits if x != MAIN]
rows = [hdr]
for me in ORDER:
    row = [short(me), f"{m(MAIN, me):.3f} ± {s(MAIN, me):.3f}" if nseeds > 1 else f"{m(MAIN, me):.3f}"]
    row += [f"{m(MAIN, me, c):.3f}" for c, _ in cols[1:]]
    row += [f"{m(x, me):.3f}" for x in splits if x != MAIN]
    rows.append(row)
widths = [2.0 * inch, 0.95 * inch, 0.5 * inch, 0.8 * inch, 0.9 * inch] + [0.75 * inch] * (len(splits) - 1)
E += [Paragraph("3. Results", h1),
      KeepTogether([table(rows, widths),
                    Paragraph(f"Table 1. Results on PatchDB (mean over {nseeds} seed{'s' if nseeds != 1 else ''}). "
                              f"The positive rate is {st['pos_rate']:.2f}, which is the PR-AUC of a random scorer. "
                              f"“Large” = 8 or more hunks; “no-keyword msg” = commits whose cleaned message "
                              f"contains no security keyword."
                              + (f" The scikit-learn methods (LR / Linear SVM / GB rows) use {ens_seeds} seeds; paired "
                                 f"comparisons use only the seeds both runs have." if HAVE_ENS and ens_seeds != nseeds else ""),
                              cap)])]

# ---------------------------------------------------------------- table 2 (paired differences)
rows2 = [["Proposed model minus …", "PR-AUC (all)", "PR-AUC (large)", "PR-AUC (no-keyword msg)"]]
for me in [x for x in ORDER if x != P]:
    cells = [short(me)]
    for c in ["pr_auc", "pr_auc_large", "pr_auc_uninformative_msg"]:
        d, lo, hi, n = paired(MAIN, P, me, c)
        cells.append(f"{d:+.3f}" if np.isnan(lo) else f"{d:+.3f}  [{lo:+.3f}, {hi:+.3f}]")
    rows2.append(cells)
E += [KeepTogether([table(rows2, [2.1 * inch, 1.6 * inch, 1.6 * inch, 1.6 * inch], highlight_last=False),
                    Paragraph(f"Table 2. Paired difference (proposed model minus each method) on the {SPLIT_NAME[MAIN]} split, "
                              f"with 95% confidence intervals in brackets. An interval that contains 0 means no clear difference.", cap)])]

if STACKS:
    STRONG = max(STACKS, key=lambda x: m(MAIN, x))
    rows3 = [["Split", "Proposed", STRONG, "Difference in PR-AUC [95% CI]", "Difference in F1 [95% CI]"]]
    for x in splits:
        cells = [SPLIT_NAME[x], f"{m(x, P):.3f}", f"{m(x, STRONG):.3f}"]
        for c in ("pr_auc", "f1"):
            d, lo, hi, n = paired(x, P, STRONG, c)
            cells.append(f"{d:+.3f}" if np.isnan(lo) else f"{d:+.3f}  [{lo:+.3f}, {hi:+.3f}]")
        rows3.append(cells)
    E += [KeepTogether([table(rows3, [1.45 * inch, 0.75 * inch, 1.05 * inch, 1.7 * inch, 1.7 * inch], highlight_last=False),
                        Paragraph(f"Table 3. Proposed model against the strongest standard method ({STRONG}, chosen as the "
                                  f"stacked ensemble with the higher PR-AUC on the {SPLIT_NAME[MAIN]} split), on every split. "
                                  f"Differences are proposed minus {STRONG}, paired by seed.", cap)])]

# ---------------------------------------------------------------- computed observations
best = max(ORDER, key=lambda x: m(MAIN, x))
best_ref = max(REFS, key=lambda x: m(MAIN, x))
obs = [
    f"<b>Best method</b> on the {SPLIT_NAME[MAIN]} split: {short(best)} (PR-AUC {m(MAIN, best):.3f}). "
    f"The strongest reference method is {best_ref} ({m(MAIN, best_ref):.3f}); against it the proposed model shows "
    f"{verdict(MAIN, P, best_ref)}.",
    f"<b>Attention vs mean pooling:</b> over all commits, {verdict(MAIN, P, 'Ablation: mean pooling')}; on large commits, "
    f"{verdict(MAIN, P, 'Ablation: mean pooling', 'pr_auc_large', 'large-commit PR-AUC')}. Only {st['pct_large']:.1%} of "
    f"commits are large, which limits how much hunk selection can matter overall.",
    f"<b>Role of the message:</b> the message-only classifier reaches {m(MAIN, 'Message-only (LR)'):.3f}; removing the message "
    f"branch from the proposed model gives {m(MAIN, 'Ablation: no message'):.3f}. On commits without a security keyword, the "
    f"proposed model scores {m(MAIN, P, 'pr_auc_uninformative_msg'):.3f}, the message-only classifier "
    f"{m(MAIN, 'Message-only (LR)', 'pr_auc_uninformative_msg'):.3f} and the no-message variant "
    f"{m(MAIN, 'Ablation: no message', 'pr_auc_uninformative_msg'):.3f}.",
    f"<b>Code-only comparison:</b> without messages, the proposed architecture ({m(MAIN, 'Ablation: no message'):.3f}) versus the "
    f"best code-only reference ({max(CODE_ONLY, key=lambda x: m(MAIN, x))}, {max(m(MAIN, x) for x in CODE_ONLY):.3f}); "
    f"the proposed architecture shows {verdict(MAIN, 'Ablation: no message', max(CODE_ONLY, key=lambda x: m(MAIN, x)))}.",
    f"<b>Size features:</b> {verdict(MAIN, P, 'Ablation: no size')} when they are included.",
    "<b>Splits:</b> proposed model PR-AUC " + ", ".join(f"{m(x, P):.3f} ({SPLIT_NAME[x]})" for x in splits) + ".",
]
if STACKS:
    obs.insert(1,
        f"<b>Against the strongest standard method</b> ({STRONG}): "
        + "; ".join(f"{SPLIT_NAME[x]} split, {verdict(x, P, STRONG)}" for x in splits)
        + f". On large commits ({SPLIT_NAME[MAIN]}): {verdict(MAIN, P, STRONG, 'pr_auc_large', 'large-commit PR-AUC')}; on "
        f"commits without a security keyword: {verdict(MAIN, P, STRONG, 'pr_auc_uninformative_msg', 'no-keyword PR-AUC')}.")
    obs.insert(2,
        f"<b>What boosting adds:</b> on the {SPLIT_NAME[MAIN]} split the stacked {STRONG} against the single linear model "
        f"on the same features ({'LR' if 'LR' in STRONG else 'Linear SVM'}: msg + diff TF-IDF) shows "
        f"{verdict(MAIN, STRONG, ('LR' if 'LR' in STRONG else 'Linear SVM') + ': msg + diff TF-IDF')}.")
E += [Paragraph("What the numbers show (computed automatically &mdash; check before quoting):", body)] + [B(o) for o in obs]

# ---------------------------------------------------------------- figures
figs = [("fig1_prauc_time_split.png", "PR-AUC on the time-based split (mean ± sd over seeds).", 2.6),
        ("fig2_splits.png", "PR-AUC under the random, time-based and repository-held-out splits.", 2.6),
        ("fig3_subsets.png", "PR-AUC by commit size and message type (time-based split).", 2.6),
        ("fig4_ablations.png", "Ablations of the proposed model (time-based split).", 2.17)]
if STACKS:
    sel = [x for x in ["Message-only (LR)", "LR: msg + diff TF-IDF", "GB + LR stack", "GB + linear SVM stack", P] if x in present]
    col = {"Message-only (LR)": "#a1887f", "LR: msg + diff TF-IDF": "#74c0fc", "GB + LR stack": "#1971c2",
           "GB + linear SVM stack": "#0b7285", P: "#d6336c"}
    fs = [x for x in ["random", "time", "repo"] if x in splits]
    fig, ax = plt.subplots(figsize=(7.2, 3.8)); w = 0.8 / len(sel)
    for k_, me in enumerate(sel):
        ax.bar(np.arange(len(fs)) + k_ * w, [m(x, me) for x in fs], w, yerr=[s(x, me) for x in fs], capsize=2,
               color=col[me], label=short(me))
    lo_ = min(m(x, me) for x in fs for me in sel)
    ax.set_xticks(np.arange(len(fs)) + (len(sel) - 1) * w / 2); ax.set_xticklabels([x + " split" for x in fs])
    ax.set_ylim(max(0, np.floor((lo_ - 0.05) * 20) / 20), 1.0); ax.set_ylabel("PR-AUC (axis does not start at 0)")
    ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); f5 = os.path.join(ENS, "fig5_ensemble_vs_proposed.png"); fig.savefig(f5, dpi=200); plt.close(fig)
    figs.append((f5, "Proposed model against the gradient-boosting ensembles and the linear text models on every split "
                     "(mean ± sd over seeds). The vertical axis is cut to make the differences visible.", 2.74))

k = 0
for fn, c, h in figs:
    p = fn if os.path.exists(fn) else os.path.join(RES, fn)
    if os.path.exists(p):
        k += 1
        E += [KeepTogether([Image(p, width=5.2 * inch, height=h * inch), Paragraph(f"Figure {k}. {c}", cap)])]

ref_note = ("The first five reference methods are implemented in Keras; the linear SVM, logistic regression and gradient "
            "boosting ensembles use scikit-learn; random forest is not included. " if HAVE_ENS else
            "The reference methods are implemented in Keras; random forest, SVM and gradient boosting are not included yet. ")
E += [KeepTogether([Paragraph(
    "<b>Limitations.</b> Hunks are represented by hashed token vectors, not the CodeBERT embeddings planned in the proposal. "
    + ref_note + "Commit dates "
    "are author dates, which can be earlier than the date a commit entered the main branch. PatchDB labels were checked by experts "
    "but may contain errors, and its non-security commits were selected by the dataset authors, so precision on an unfiltered "
    "commit stream would be lower.", warn)])]

E += [Paragraph("References", h1),
      Paragraph("[1] Wang, X., Wang, S., Feng, P., Sun, K., &amp; Jajodia, S. (2021). PatchDB: A Large-Scale Security Patch "
                "Dataset. <i>2021 51st Annual IEEE/IFIP International Conference on Dependable Systems and Networks (DSN)</i>, "
                "pp. 149–160.", ParagraphStyle("r", parent=small, leftIndent=14, firstLineIndent=-14))]


def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 8); c.setFillColor(colors.grey)
    c.drawCentredString(letter[0] / 2, 0.5 * inch, f"PatchDB results – page {d.page}"); c.restoreState()


SimpleDocTemplate(OUT, pagesize=letter, leftMargin=0.9 * inch, rightMargin=0.9 * inch, topMargin=0.8 * inch,
                  bottomMargin=0.8 * inch, title=TITLE, author=AUTHORS).build(E, onFirstPage=footer, onLaterPages=footer)
print("wrote", OUT)
