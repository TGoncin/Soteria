#!/usr/bin/env python3
"""Builds PatchDB_Results.pdf from the files security_fix_mil.py writes for the real PatchDB data.

    python security_fix_mil.py --seeds 30        # writes results_patchdb/
    python generate_patchdb_report.py            # writes PatchDB_Results.pdf

Optional:  python generate_patchdb_report.py <results folder> <output.pdf>

All statements in the "What the numbers show" section are computed from the results,
so they stay correct whatever the run produces. Read them before copying anything
into the final report.
"""
import json, os, sys, datetime
import numpy as np
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether

RES = sys.argv[1] if len(sys.argv) > 1 else "results_patchdb"
OUT = sys.argv[2] if len(sys.argv) > 2 else "PatchDB_Results.pdf"
AUTHORS = "Tom Goncin; Mathias Guterres Bergmann"   # edit if needed
TITLE = "Identifying Security-Fix Commits Using Hunk-Level Multiple-Instance Learning: Results on PatchDB"

r = pd.read_csv(os.path.join(RES, "results_raw.csv"))
st = json.load(open(os.path.join(RES, "dataset_stats.json")))
splits = [s for s in ["time", "repo", "random"] if s in set(r.split)]
MAIN = "time" if "time" in splits else splits[0]
nseeds = r.seed.nunique()

P = "Proposed: MIL attention + msg + size"
REFS = ["Size-only (LR)", "TF-IDF diff (LR)", "TF-IDF diff (MLP)", "Message-only (LR)", "Flat truncated diff (MLP)"]
ABL = ["Ablation: mean pooling", "Ablation: no message", "Ablation: no size"]
ORDER = REFS + ABL + [P]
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
                              f"contains no security keyword.", cap)])]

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
    f"best code-only reference ({max(['TF-IDF diff (LR)', 'TF-IDF diff (MLP)', 'Flat truncated diff (MLP)'], key=lambda x: m(MAIN, x))}, "
    f"{max(m(MAIN, x) for x in ['TF-IDF diff (LR)', 'TF-IDF diff (MLP)', 'Flat truncated diff (MLP)']):.3f}).",
    f"<b>Size features:</b> {verdict(MAIN, P, 'Ablation: no size')} when they are included.",
    "<b>Splits:</b> proposed model PR-AUC " + ", ".join(f"{m(x, P):.3f} ({SPLIT_NAME[x]})" for x in splits) + ".",
]
E += [Paragraph("What the numbers show (computed automatically &mdash; check before quoting):", body)] + [B(o) for o in obs]

# ---------------------------------------------------------------- figures
figs = [("fig1_prauc_time_split.png", "PR-AUC on the time-based split (mean ± sd over seeds).", 2.6),
        ("fig2_splits.png", "PR-AUC under the random, time-based and repository-held-out splits.", 2.6),
        ("fig3_subsets.png", "PR-AUC by commit size and message type (time-based split).", 2.6),
        ("fig4_ablations.png", "Ablations of the proposed model (time-based split).", 2.17)]
k = 0
for fn, c, h in figs:
    p = os.path.join(RES, fn)
    if os.path.exists(p):
        k += 1
        E += [KeepTogether([Image(p, width=5.2 * inch, height=h * inch), Paragraph(f"Figure {k}. {c}", cap)])]

E += [KeepTogether([Paragraph(
    "<b>Limitations.</b> Hunks are represented by hashed token vectors, not the CodeBERT embeddings planned in the proposal. "
    "The reference methods are implemented in Keras; random forest, SVM and gradient boosting are not included yet. Commit dates "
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
