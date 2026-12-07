# Soteria: Hunk-Level Multiple-Instance Learning for Security-Fix Commit Detection

**ENSE 412 – Machine Learning · University of Regina · December 2026**
Tom Goncin · Mathias Guterres Bergmann

Open-source projects often fix security vulnerabilities *silently*: neither the commit message nor any advisory mentions the fix, so downstream users learn about it late or never. This project asks: **given a commit, is it a security fix?** It uses only the information available when the commit is made.

We propose a **hunk-level multiple-instance learning (MIL)** model. Each commit is treated as a *bag* of code hunks. Attention learns which hunks carry the security signal, and that evidence is fused with commit-message and change-size features. We compare the model against standard methods on **PatchDB** (34,291 real C/C++ commits) under time-based, repository-held-out and random splits, with 30 seeds each.

📄 Full report and slides: [`Documentation/`](Documentation/)

---

## Key results

PR-AUC, mean over 30 seeds. Higher is better.

| Method | Time-based | Repo-held-out | Random |
|---|---|---|---|
| Size-only (LR) | 0.499 | 0.396 | 0.401 |
| Flat truncated diff (MLP, 512 tokens) | 0.700 | 0.600 | 0.640 |
| Message-only (LR) | 0.919 | 0.789 | 0.801 |
| **Hunk-level MIL (proposed)** | **0.928** | **0.838** | **0.847** |
| LR: message + diff TF-IDF | 0.978 | 0.939 | 0.942 |
| GB + LR stack | 0.978 | 0.943 | 0.946 |

**What we found**

- The proposed model beats every method that uses the same hashed features, and is slightly ahead of a message-only classifier (+0.009 overall, +0.023 on commits without a security keyword).
- It **does not** beat standard methods that use a real TF-IDF vocabulary. A single logistic regression and a gradient-boosting stack both reach 0.978. Gradient boosting adds nothing over the linear model.
- Attention pooling performs no better than mean pooling. Only 8.6% of PatchDB commits are large enough (8+ hunks) to be tangled, and hashed hunk vectors give the attention layer little to work with.
- **Main lesson:** on PatchDB, how the text is represented matters more than the model architecture.
- The time-based split scores highest only because its test period contains more security fixes (46% vs 29%). Compare methods within a split, not across splits.

---

## Repository layout

```
.
├── Code/                          Experiments
│   ├── download_patchdb.py        Downloads PatchDB from Hugging Face → data/patchdb.jsonl
│   ├── security_fix_mil.py        Proposed MIL model, ablations, Keras baselines, splits, evaluation
│   ├── ensemble_baselines.py      scikit-learn baselines: LR / linear SVM, GB + LR / GB + SVM stacks
│   ├── *generate*_report.py       Build PDF result reports from the results folders
│   ├── check_time_split.py        Class-balance check of the time-based split (Table 9 of the report)
│   ├── data/                      dates.csv (commit dates); patchdb.jsonl is not in the repo
│   ├── results_patchdb/           Raw results: proposed model + Keras baselines
│   └── results_ensemble/          Raw results: scikit-learn baselines
├── Algorithm Demonstration/       Interactive demo app (Streamlit)
└── Documentation/                 Final report, presentation, speaker script
```

---

## Demo app

The demo compares **Our model (MIL)** against the strongest standard method, the **gradient boosting + LR ensemble**. Pick an algorithm, then pick one of five sample sets of unseen 2016–2019 commits: two random mixes, silent messages, large commits, and a single project (Linux). For each set the app shows PR-AUC, F1, accuracy and per-commit predictions. For any commit you can see the diff and, for the MIL model, which hunks it attended to. You can also upload your own sample set.

**Windows:** double-click `Algorithm Demonstration/run_demo.bat`. The first run sets up a Python 3.14 environment and installs the packages (a few minutes). After that the app opens at <http://localhost:8501>.

**Any OS:**

```bash
cd "Algorithm Demonstration"
pip install -r requirements.txt      # pinned versions: the saved models need a matching scikit-learn
streamlit run demo_app.py
```

The trained models (`demo_models/`) and sample sets (`demo_test_sets/`) are included, so the demo does not need the dataset. To retrain them, download PatchDB first (see below) and run `python train_demo_models.py` (about 5–10 minutes on a CPU).

> Requires **Python 3.13 or 3.14**. TensorFlow does not support Python 3.15 yet.

---

## Reproducing the experiments

### 1. Get PatchDB

PatchDB is from the Sun Security Laboratory, George Mason University (DSN 2021). Access requires accepting a research agreement at [huggingface.co/datasets/sunlab/patch_db](https://huggingface.co/datasets/sunlab/patch_db). Once you have access:

```bash
cd Code
python download_patchdb.py           # writes data/patchdb.jsonl (~143 MB, git-ignored)
```

### 2. Run

```bash
python security_fix_mil.py --seeds 30          # proposed model, ablations, Keras baselines → results_patchdb/
python ensemble_baselines.py --seeds 30        # scikit-learn baselines → results_ensemble/
```

Both scripts accept `--synthetic` to run on a small synthetic stand-in dataset, with no PatchDB needed. `ensemble_baselines.py` also takes `--splits time repo random`, `--jobs N` and `--resume`.

### Data preparation (done inside the scripts)

- Only real patches are kept (NVD-based and wild-based); PatchDB's synthetic oversampled patches are dropped.
- Duplicate commit IDs are removed, and IDs whose copies disagree on the label are dropped entirely.
- Commit dates come from the author `Date:` line. Commits without a readable date are removed.
- Commit headers, `Signed-off-by` tags and e-mail addresses are stripped from messages.
- All vocabularies, IDF weights, scalers and thresholds are fit on training (or validation) commits only.

---

## Method

| Component | Details |
|---|---|
| **Hunk encoder** | Tokens per hunk, with removed, added and context lines prefixed differently. Hashed into a 512-dim signed count vector, log-scaled and L2-normalized, then a shared 128-unit dense layer. Up to 24 hunks per commit (the largest). |
| **Attention pooling** | `a_k = softmax(wᵀ tanh(V h_k))`, `z = Σ a_k h_k` (Ilse et al., 2018) |
| **Message branch** | Hashed TF-IDF (256 buckets) → 32 units. Zeroed for 30% of each training batch so the model cannot rely on the message alone. |
| **Size branch** | Files, hunks, lines added and lines deleted. Log-scaled and standardized, then 8 units. |
| **Fusion** | Concatenate → 64 ReLU units, 30% dropout → sigmoid |
| **Training** | Class-weighted BCE, Adam (lr 0.001), batch 128, ≤ 40 epochs, early stopping on validation PR-AUC (patience 5). Threshold chosen on validation to maximize F1. |

**Splits:** *time-based* (oldest 80% train, newest 20% test; the primary split), *repository-held-out* (20% of repositories test only), and *random* (reference only).
**Metrics:** PR-AUC, precision, recall, F1.
**Ablations:** mean pooling instead of attention, no message branch, no size features.

---

## Limitations

- PatchDB's non-security commits were selected by its authors. About one commit in three is a security fix, far more than in a real commit stream, so precision in practice would be lower.
- CVE and CWE identifiers were not removed from messages. Every method sees the same messages, but message-based scores may be inflated.
- Hashed hunk vectors replaced the CodeBERT embeddings planned in the proposal. As a result, the comparison with the scikit-learn methods mixes the effect of the architecture with the effect of the representation.
- Manual inspection of high-attention hunks and error analysis were not done.

## Future work

- Give the hunk-level model the same real-vocabulary (or CodeBERT) features as the linear models, so the architecture can be compared fairly.
- Test attention where tangling is common, for example by merging fixes with unrelated commits.
- Re-run the evaluation with CVE and CWE identifiers removed, and with a class-balanced time split.

---

## References (selected)

- X. Wang et al., *PatchDB: A Large-Scale Security Patch Dataset*, DSN 2021.
- M. Ilse, J. Tomczak, M. Welling, *Attention-based Deep Multiple Instance Learning*, ICML 2018.
- A. Sabetta, M. Bezzi, *A Practical Approach to the Automatic Classification of Security-Relevant Commits*, ICSME 2018.
- J. Zhou et al., *Finding A Needle in a Haystack: Automated Mining of Silent Vulnerability Fixes*, ASE 2021.
- T. G. Nguyen et al., *VulCurator: A Vulnerability-Fixing Commit Detector*, ESEC/FSE 2022.

The full reference list is in the report.

## Use of AI tools

Claude (Anthropic) helped write the pipeline code and the demo app, and helped restructure the report. The students designed the project, chose the dataset and evaluation protocol, ran every experiment and reviewed all code and text. All reported numbers come from the students' own runs.
