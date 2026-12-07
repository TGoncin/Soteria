#!/usr/bin/env python3
"""Builds Progress_Report.pdf from the files in ./results (written by security_fix_mil.py).
Edit CONTRIBUTIONS below, then run:  python generate_report.py"""
import json, os
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether

RES = "results"
OUT = "Progress_Report.pdf"

# ---- EDIT THIS: what each student has actually done (the report asks for it; it cannot be inferred) ----
CONTRIBUTIONS = {
    "Tom Goncin":(
        "Edited the project proposal to align with the project's current direction."
        "<br/><br/>"
        "Working on the standard methods that our hunk-level neural network (MIL) model will be compared against, to test whether it is "
        "the superior solution. Our proposal targeted Python-only commits from the CVEfixes database, which provides only a few thousand "
        "security-fix commits and would have required us to build our own negative examples. Because neural networks usually need larger "
        "datasets to perform well, at that size gradient boosting and linear models would be more likely to match or beat them. This led us "
        "to switch to PatchDB, which is larger, already includes negatives, and covers C/C++ projects: 12,073 security patches and 23,742 "
        "non-security patches. Submitted an access request to SunLab for the PatchDB dataset."
        "<br/><br/>"
        "Next, implementing gradient boosting (Ensemble Methods II, scheduled for our November 30th lecture) combined with logistic "
        "regression or a linear SVM on the text features. This is expected to be the strongest standard method, so it is the main "
        "test of whether our hunk-level MIL model outperforms existing approaches."
    ),
    "Mathias Guterres Bergmann":(
        "Revised the project proposal in response to the professor's feedback: replaced the product-style title with a descriptive one, "
        "reframed the project from a comparison of algorithms into a proposed solution, added a state-of-the-art review of how industry and "
        "research identify security-fix commits, and corrected the reference format."
        "<br/><br/>"
        "Designed the proposed hunk-level multiple-instance model (hunk attention combined with commit-message and change-size features, "
        "with the message branch randomly dropped during training)."
        "<br/><br/>"
        "Implemented the pipeline in TensorFlow, numpy and pandas with the help of an AI assistant (Claude), then reviewed and ran it: hunk "
        "parsing, feature extraction, the proposed model, three ablations, five reference methods, three types of data split, and evaluation. "
        "Wrote a synthetic stand-in dataset to test the pipeline while PatchDB access was pending, ran the experiments and produced the "
        "results in section d."
        "<br/><br/>"
        "Selected PatchDB as the main dataset, wrote a loader for it, and agreed with Tom on a shared evaluation protocol so all models are "
        "compared fairly."
    ),
}

TITLE = "Identifying Security-Fix Commits in Open-Source Repositories Using Hunk-Level Multiple-Instance Learning"
SUMMARY = ("Open-source projects often fix security vulnerabilities silently, without mentioning them in the commit "
           "message. We are building a machine-learning model that decides whether a commit is a security fix. "
           "The model treats a commit as a bag of code hunks, learns with attention which hunks carry the security "
           "signal, and combines this with commit-message and size information. It is meant to work on tangled "
           "commits and uninformative messages. A first implementation has been tested on a synthetic stand-in "
           "dataset while access to the real PatchDB dataset is arranged.")
assert len(SUMMARY.split()) <= 100, len(SUMMARY.split())

r = pd.read_csv(f"{RES}/results_raw.csv")
st = json.load(open(f"{RES}/dataset_stats.json"))
loc = open(f"{RES}/attention_localisation.txt").read()
def m(split, method, col="pr_auc"): return r[(r.split == split) & (r.method == method)][col].mean()
def s(split, method, col="pr_auc"): return r[(r.split == split) & (r.method == method)][col].std()
P_ = "Proposed: MIL attention + msg + size"
nseeds = r.seed.nunique()
import re
hit = re.search(r"([\d.]+) \(random choice would give ([\d.]+)", loc)

ss = getSampleStyleSheet()
body = ParagraphStyle("b", parent=ss["BodyText"], fontName="Helvetica", fontSize=10, leading=13.2, spaceAfter=6)
h1 = ParagraphStyle("h1", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=12, spaceBefore=10, spaceAfter=4, textColor=colors.HexColor("#0F4761"))
title = ParagraphStyle("t", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=17, leading=21)
small = ParagraphStyle("s", parent=body, fontSize=8.5, leading=11)
cap = ParagraphStyle("c", parent=small, textColor=colors.HexColor("#444444"), spaceAfter=8)
bul = ParagraphStyle("bl", parent=body, leftIndent=14, bulletIndent=2, spaceAfter=3)
warn = ParagraphStyle("w", parent=body, backColor=colors.HexColor("#FFF4E5"), borderColor=colors.HexColor("#F59F00"),
                      borderWidth=0.8, borderPadding=6, spaceBefore=4, spaceAfter=10)
def B(t): return Paragraph(t, bul, bulletText="•")

E = []
E += [Paragraph(TITLE, title), Paragraph("Project Progress Report &mdash; ENSE 412", ParagraphStyle("sub", parent=body, alignment=1, fontSize=11)),
      Spacer(1, 4),
      Paragraph("<b>Students:</b> Tom Goncin; Mathias Guterres Bergmann &nbsp;&nbsp; (University of Regina) &nbsp;&nbsp; <b>Date:</b> October 19, 2026", ParagraphStyle("c", parent=body, alignment=1))]

E += [Paragraph("a) Project summary", h1), Paragraph(SUMMARY, body)]

E += [Paragraph("b) Problem we intend to solve", h1),
 Paragraph("Many security vulnerabilities in open-source software are fixed in ordinary-looking commits. The commit message does not "
           "mention security and no advisory is published at the time, so downstream users and security teams learn about the fix late, "
           "or never. Repositories receive thousands of commits, so manual review is not feasible. Our task is: <b>given a commit, "
           "predict whether it is a security fix, using only information available at commit time.</b>", body),
 Paragraph("We reviewed how the problem is handled today. Industry combines manual curation by security researchers with machine-learning "
           "triage (for example the Veracode system of Chen et al. [3]); research methods classify the commit message, the code change treated "
           "as text, or the code change plus linked issue reports (HERMES [4], VulCurator [5], PatchRNN [6]). We identified three weaknesses "
           "that motivate our own model: (1) messages are often uninformative and many commits have no linked issue; (2) commits are often "
           "<i>tangled</i>, so the few security-relevant lines are mixed with unrelated edits, and transformer encoders truncate long diffs "
           "(CodeBERT accepts 512 tokens [2]); (3) evaluation is frequently done on randomly shuffled commits, which can overstate how well a model "
           "works on future code or new projects.", body),
 Paragraph("<b>Proposed solution.</b> A hunk-level multiple-instance classifier. A commit is a \u201cbag\u201d of hunks; only the commit label "
           "is known. A shared layer embeds each hunk, an attention layer [1] learns a weight for each hunk and pools them into one commit vector, "
           "and this vector is fused with a commit-message branch (randomly dropped during training so the model does not depend on it) and "
           "change-size features before a final classifier. The attention weights also show which hunk drove a prediction.", body)]

E += [Paragraph("c) Data and algorithms", h1),
 Paragraph("<b>Planned real data: PatchDB</b> [7], a public dataset of about 12,000 security and 23,000 non-security patches from open-source C/C++ "
           "projects, so both classes already exist and we do not have to build our own negative examples. Access requires accepting a "
           "non-commercial research agreement, and PatchDB has no commit dates, which must be added from repository history for the time-based split. "
           "<b>The real dataset has not been used yet.</b> The code contains a loader for it (<font face='Courier'>load_patchdb</font>), but its field names "
           "are taken from the dataset documentation and must be checked against the downloaded file.", body),
 Paragraph(f"<b>Synthetic stand-in data (used for all results below).</b> To build and debug the full pipeline before the real data is available, we wrote "
           f"a generator that mimics the structure of the problem: {st['n']:,} commits from {st['repos']} repositories over ten years; "
           f"{st['pos_rate']:.0%} are security fixes; a fix is one hunk (sometimes two) containing security idioms hidden among up to 30 other "
           f"hunks; {st['pct_sec_with_kw']:.0%} of fixes have a message with a security keyword (versus {st['pct_nonsec_with_kw']:.0%} of non-fixes); "
           f"some ordinary commits contain look-alike checks; vocabulary changes over time and differs per repository. "
           f"{st['pct_large']:.0%} of commits have 8 or more hunks (\u201clarge\u201d). Because we designed this data, it is a test of our code and of "
           f"the mechanism under controlled conditions; it is <b>not</b> evidence about real-world performance.", body),
 Paragraph("<b>Features.</b> Each diff is split into hunks. Hunk text (separating added, removed and context lines) is turned into a 512-dimensional "
           "signed hashed token vector, a lightweight stand-in for the CodeBERT embeddings planned for the real data. The message is a hashed TF-IDF vector "
           "(IDF fitted on training commits only), and size features are the log of the number of files, hunks, lines added and lines deleted. "
           "At most 24 hunks (the largest) are kept per commit.", body),
 Paragraph("<b>Algorithms</b> (all in TensorFlow/Keras with numpy and pandas): (i) the proposed model; (ii) three ablations (mean pooling instead of "
           "attention, no message branch, no size features); (iii) reference methods: size-only logistic regression, logistic regression and a "
           "one-hidden-layer network on TF-IDF of the whole diff, message-only logistic regression, and a network on the first 512 tokens of the "
           "whole diff (a stand-in for a flat, truncating transformer). Models are trained with class-weighted cross-entropy and Adam, early stopping on a "
           "validation set, and a decision threshold chosen on validation data only. Random forest, SVM and gradient boosting, which appear in our proposal, "
           "are not implemented yet because they need scikit-learn, which we did not use so far.", body)]

E += [Paragraph("d) Initial results", h1),
 Paragraph(f"We evaluate with PR-AUC (area under the precision-recall curve), precision, recall and F1, under a time-based split (train on the first 80% by "
           f"date, last 10% of training used for validation), a repository-held-out split, and a random split, each with {nseeds} random seeds. "
           f"Table 1 gives means; the standard deviation over seeds is shown for the main metric.", body)]

rows = [["Method", "PR-AUC\n(time)", "F1\n(time)", "PR-AUC\nlarge commits", "PR-AUC\nno-keyword msg", "PR-AUC\nrepo split", "PR-AUC\nrandom"]]
order = ["Size-only (LR)", "TF-IDF diff (LR)", "TF-IDF diff (MLP)", "Message-only (LR)", "Flat truncated diff (MLP)",
         "Ablation: mean pooling", "Ablation: no message", "Ablation: no size", P_]
for me in order:
    rows.append([me.replace(P_, "Proposed model (MIL)"),
                 f"{m('time', me):.3f} ± {s('time', me):.3f}", f"{m('time', me, 'f1'):.3f}",
                 f"{m('time', me, 'pr_auc_large'):.3f}", f"{m('time', me, 'pr_auc_uninformative_msg'):.3f}",
                 f"{m('repo', me):.3f}", f"{m('random', me):.3f}"])
t = Table(rows, colWidths=[2.15*inch, 0.95*inch, 0.5*inch, 0.85*inch, 0.95*inch, 0.65*inch, 0.65*inch], repeatRows=1)
t.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), "Helvetica", 7.8), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 7.4),
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#595959")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("ALIGN", (1, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F2F2")]),
    ("BACKGROUND", (0, len(rows) - 1), (-1, len(rows) - 1), colors.HexColor("#FCE4EC")),
    ("FONT", (0, len(rows) - 1), (-1, len(rows) - 1), "Helvetica-Bold", 7.8),
    ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#BFBFBF")), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
E += [KeepTogether([t, Paragraph(f"Table 1. Results on the <b>synthetic</b> stand-in dataset (mean over {nseeds} seeds). The base rate of the positive class is {st['pos_rate']:.2f}, "
                                 "which is the PR-AUC of a random scorer.", cap)])]

best_ref = max(["TF-IDF diff (LR)", "TF-IDF diff (MLP)", "Message-only (LR)", "Flat truncated diff (MLP)", "Size-only (LR)"], key=lambda x: m("time", x))
E += [Paragraph("What the numbers show (with caveats stated):", body),
 B(f"<b>The pipeline works end to end.</b> On the time split the proposed model reaches PR-AUC {m('time', P_):.3f} (F1 {m('time', P_, 'f1'):.3f}), "
   f"above the best reference method ({best_ref}, {m('time', best_ref):.3f}) and the flat truncated-diff network ({m('time', 'Flat truncated diff (MLP)'):.3f}). "
   f"The size-only baseline ({m('time', 'Size-only (LR)'):.3f}) is close to the base rate, so size alone carries little signal in this data."),
 B(f"<b>Hunk attention helps mainly on large (tangled) commits.</b> For commits with 8 or more hunks, PR-AUC is {m('time', P_, 'pr_auc_large'):.3f} with attention versus "
   f"{m('time', 'Ablation: mean pooling', 'pr_auc_large'):.3f} with mean pooling and {m('time', 'Flat truncated diff (MLP)', 'pr_auc_large'):.3f} for the flat truncated network. "
   f"Over all commits the gain over mean pooling is small ({m('time', P_):.3f} vs {m('time', 'Ablation: mean pooling'):.3f}, about one standard deviation across seeds), so overall it is not conclusive."),
 B(f"<b>The attention weights point at the right hunk.</b> For positive test commits (time split), the hunk with the highest weight is a true fix hunk in "
   f"{float(hit.group(1)):.0%} of cases, versus {float(hit.group(2)):.0%} expected by chance. This check is only possible because the synthetic data records the true fix hunk."),
 B(f"<b>The message branch adds accuracy but the model does not depend on it.</b> Removing it lowers overall PR-AUC to {m('time', 'Ablation: no message'):.3f}, but on commits whose message has no security keyword "
   f"the no-message variant ({m('time', 'Ablation: no message', 'pr_auc_uninformative_msg'):.3f}) is close to the full model ({m('time', P_, 'pr_auc_uninformative_msg'):.3f}), while the message-only classifier falls to "
   f"{m('time', 'Message-only (LR)', 'pr_auc_uninformative_msg'):.3f}."),
 B(f"<b>Size features show no consistent benefit</b> (without them: {m('time', 'Ablation: no size'):.3f}, within seed-to-seed variation)."),
 B(f"<b>The expected inflation from random splits was not reproduced.</b> PR-AUC for the proposed model is {m('random', P_):.3f} (random), {m('time', P_):.3f} (time) and {m('repo', P_):.3f} (repository-held-out). "
   "The synthetic data has only mild drift, so this says nothing about real data, where we still expect random splits to look better.")]

for fn, c in [("fig1_prauc_time_split.png", "Figure 1. PR-AUC on the time-based split (synthetic data; mean ± sd over seeds)."),
              ("fig3_subsets.png", "Figure 2. PR-AUC by commit size and message type (time split, synthetic data).")]:
    E += [KeepTogether([Image(f"{RES}/{fn}", width=5.2*inch, height=2.6*inch), Paragraph(c, cap)])]

E += [KeepTogether([Paragraph("<b>Limitations of these results.</b> One synthetic dataset that we designed, three seeds, hashed token vectors instead of a pre-trained code model, and "
                "no real commits. The comparison with reference methods therefore demonstrates that the implementation behaves as intended, not that the method beats "
                "existing work on real security fixes. That claim can only be made after the experiments are repeated on PatchDB.", warn)])]

E += [Paragraph("e) Directions for the rest of the semester", h1),
 B("<b>Real data first.</b> Obtain PatchDB, check the loader against the real file format, remove synthetic patches, and add commit dates from the repositories\u2019 git history (needed for the time-based split)."),
 B("<b>Replace hashed vectors with CodeBERT hunk embeddings</b> (frozen, cached once), as in the proposal, and compare against the hashed version."),
 B("<b>Complete the reference methods:</b> add random forest, SVM and gradient boosting (scikit-learn), and a flat CodeBERT classifier on the truncated diff; run the public VulCurator tool [5] if time allows."),
 B("<b>Strengthen the evaluation:</b> more seeds, confidence intervals, statistical tests, and a manual check of the high-attention hunks on real fixes."),
 B("<b>Improve the model if the real results justify it:</b> unfreeze the top encoder layers, tune the attention and fusion layers, and study failure cases (hard negatives such as ordinary bug fixes)."),
 B("<b>Final report and presentation</b>, including a candid analysis of where the method does not help.")]

E += [Paragraph("f) What each student has achieved", h1)]
for name, txt in CONTRIBUTIONS.items():
    E += [Paragraph(f"<b>{name}:</b> {txt}", body)]

E += [Paragraph("g) References", h1)]
refs = [
 "[1] Ilse, M., Tomczak, J. M., &amp; Welling, M. (2018). Attention-based Deep Multiple Instance Learning. <i>Proceedings of the 35th International Conference on Machine Learning (ICML 2018)</i>, Stockholm, Sweden, July 10\u201315, 2018, PMLR 80, pp. 2127\u20132136.",
 "[2] Feng, Z., Guo, D., Tang, D., et al. (2020). CodeBERT: A Pre-Trained Model for Programming and Natural Languages. <i>Findings of the Association for Computational Linguistics: EMNLP 2020</i>, online, November 2020.",
 "[3] Chen, Y., Santosa, A. E., Ang, M. Y., Sharma, A., Sharma, A., &amp; Lo, D. (2020). A Machine Learning Approach for Vulnerability Curation. <i>Proceedings of the 17th International Conference on Mining Software Repositories (MSR \u201920)</i>, Seoul, Republic of Korea (virtual), October 5\u20136, 2020, pp. 32\u201342.",
 "[4] Nguyen-Truong, G., Kang, H. J., Lo, D., Sharma, A., Santosa, A. E., Sharma, A., &amp; Ang, M. Y. (2022). HERMES: Using Commit-Issue Linking to Detect Vulnerability-Fixing Commits. <i>2022 IEEE International Conference on Software Analysis, Evolution and Reengineering (SANER)</i>, Honolulu, HI, March 15\u201318, 2022, pp. 51\u201362.",
 "[5] Nguyen, T. G., Le-Cong, T., Kang, H. J., Le, X.-B. D., &amp; Lo, D. (2022). VulCurator: A Vulnerability-Fixing Commit Detector. <i>Proceedings of the 30th ACM Joint European Software Engineering Conference and Symposium on the Foundations of Software Engineering (ESEC/FSE 2022)</i>, Singapore, November 14\u201318, 2022, pp. 1726\u20131730.",
 "[6] Wang, X., Wang, S., Feng, P., Sun, K., Jajodia, S., Benchaaboun, S., &amp; Geck, F. (2021). PatchRNN: A Deep Learning-Based System for Security Patch Identification. <i>2021 IEEE Military Communications Conference (MILCOM)</i>, San Diego, CA, November 29\u2013December 2, 2021, pp. 595\u2013600.",
 "[7] Wang, X., Wang, S., Feng, P., Sun, K., &amp; Jajodia, S. (2021). PatchDB: A Large-Scale Security Patch Dataset. <i>2021 51st Annual IEEE/IFIP International Conference on Dependable Systems and Networks (DSN)</i>, Taipei, Taiwan, June 21\u201324, 2021.",
]
for x in refs:
    E += [Paragraph(x, ParagraphStyle("r", parent=small, leftIndent=14, firstLineIndent=-14, spaceAfter=3))]

def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 8); c.setFillColor(colors.grey)
    c.drawCentredString(letter[0] / 2, 0.5 * inch, f"Progress report \u2013 Goncin & Guterres Bergmann \u2013 page {d.page}"); c.restoreState()

SimpleDocTemplate(OUT, pagesize=letter, leftMargin=0.9*inch, rightMargin=0.9*inch, topMargin=0.8*inch, bottomMargin=0.8*inch,
                  title=TITLE, author="Tom Goncin; Mathias Guterres Bergmann").build(E, onFirstPage=footer, onLaterPages=footer)
print("wrote", OUT)
