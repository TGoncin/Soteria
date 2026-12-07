#!/usr/bin/env python3
"""Download PatchDB from Hugging Face (sunlab/patch_db) and prepare the two files
security_fix_mil.py expects:

    data/patchdb.jsonl   one commit per line (category, source, CVE_ID, CWE_ID,
                         commit_id, owner, repo, commit_message, diff_code)
    data/dates.csv       commit_id,date   (for the time-based split)

One-time setup:
    pip install datasets huggingface_hub pandas
    hf auth login            # older versions: huggingface-cli login
                             # paste a "Read" token from https://huggingface.co/settings/tokens

Then:
    python download_patchdb.py
    python security_fix_mil.py --data data/patchdb.jsonl --dates data/dates.csv

PatchDB's licence forbids redistribution: keep data/ out of any public git repo
(add "data/" to .gitignore).
"""
import os
import re
import pandas as pd
from datasets import load_dataset

OUT = "data"
os.makedirs(OUT, exist_ok=True)

# 1. Download (gated dataset: uses the token saved by `hf auth login`)
ds = load_dataset("sunlab/patch_db", split="train")
print(ds)
df = ds.to_pandas()
print(df["category"].value_counts().to_string())
print(df["source"].value_counts().to_string())

# 2. Save as JSON lines (load_patchdb reads this format directly)
jsonl = os.path.join(OUT, "patchdb.jsonl")
ds.to_json(jsonl, lines=True)
print("wrote", jsonl)

# 3. Commit dates. commit_message is stored in `git show` form ("commit <hash>",
#    "Author: ...", "Date: ...", blank line, message), so the date can be read
#    from it instead of cloning every repository.
_DATE = re.compile(r"^Date:\s+(.+?)\s*$", re.M)


def commit_date(msg):
    m = _DATE.search(str(msg)[:2000])  # header is at the top
    return m.group(1) if m else None


raw = df["commit_message"].map(commit_date)
# git's default format, e.g. "Mon Jan 7 14:03:21 2019 +0100"
dates = pd.to_datetime(raw, format="%a %b %d %H:%M:%S %Y %z", errors="coerce", utc=True)
retry = dates.isna() & raw.notna()  # any other date format
if retry.any():
    dates[retry] = pd.to_datetime(raw[retry], errors="coerce", utc=True)
dates = dates.dt.tz_convert(None)  # tz-naive UTC, which make_split expects

out = pd.DataFrame({"commit_id": df["commit_id"], "date": dates})
out = out.dropna().drop_duplicates("commit_id")
csv = os.path.join(OUT, "dates.csv")
out.to_csv(csv, index=False)

found = len(out) / df["commit_id"].nunique()
print(f"wrote {csv}: dates for {len(out):,} commits ({found:.1%})")
if found < 1:
    print("NOTE: security_fix_mil.py skips the time-based split unless EVERY commit has a date.\n"
          "      Either drop the undated commits or fill them from `git log` of their repositories.")
print("\nExample commit_message header:\n" + str(df["commit_message"].iloc[0])[:400])
