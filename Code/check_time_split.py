#!/usr/bin/env python3
"""
Why does the time-based split give the highest scores?

Compares the training period (oldest 80% of commits, incl. validation) with the test period (newest 20%)
of the time-based split used by security_fix_mil.py: same loader, same cleaning, same split.
No training; runs in about a minute.

    python check_time_split.py                 # prints the comparison, writes time_split_check.txt and .csv

What it reports, for training vs test period:
    * share of security fixes
    * share of NVD-based vs wild-based patches (PatchDB's own "source" field)
    * share of messages with a security keyword (security fixes and other commits separately)
    * share of messages that still contain a CVE or CWE identifier
    * share of large commits (8 or more hunks) and the median message length
and the same numbers per year, to see whether the change is gradual or sudden.
"""
import argparse, json, os, re
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import pandas as pd
import security_fix_mil as base

CVE_ID = re.compile(r"\b(?:CVE-\d{4}-\d{3,}|CWE-\d+)\b", re.I)


def sources(path):
    """commit id -> PatchDB source (nvd / wild / ...), read with the same key names as load_patchdb."""
    txt = open(path, encoding="utf-8").read()
    try:
        recs = json.loads(txt)
        recs = list(recs.values()) if isinstance(recs, dict) else recs
    except json.JSONDecodeError:
        recs = [json.loads(l) for l in txt.splitlines() if l.strip()]
    g = lambda r, *k: next((r[x] for x in k if x in r), "")
    return {g(r, "commit_id", "commit-id"): g(r, "source") for r in recs}


def describe(d):
    sec, oth = d[d.label == 1], d[d.label == 0]
    return {
        "commits": len(d),
        "security fixes (%)": 100 * d.label.mean(),
        "NVD-based patches (%)": 100 * d.source.astype(str).str.lower().str.contains("nvd").mean(),
        "fixes with security keyword (%)": 100 * sec.kw.mean(),
        "other commits with security keyword (%)": 100 * oth.kw.mean(),
        "fixes with CVE/CWE id in message (%)": 100 * sec.cve.mean(),
        "other commits with CVE/CWE id (%)": 100 * oth.cve.mean(),
        "large commits, 8+ hunks (%)": 100 * (d.n_hunks >= base.LARGE_COMMIT).mean(),
        "median message length (words)": float(d.msg_words.median()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/patchdb.jsonl")
    ap.add_argument("--dates", default="data/dates.csv")
    args = ap.parse_args()
    dates = args.dates if os.path.exists(args.dates) else None
    df = base.load_patchdb(args.data, dates)
    if df["date"].isna().any():
        raise SystemExit("no dates: the time-based split cannot be built")

    src = sources(args.data)
    df["source"] = df["commit_id"].map(src).fillna("")
    df["kw"] = [base.has_sec_keyword(m) for m in df["message"]]
    df["cve"] = df["message"].astype(str).str.contains(CVE_ID)
    df["n_hunks"] = [len(base.split_hunks(d)[0]) for d in df["diff"]]
    df["msg_words"] = df["message"].astype(str).str.split().str.len()

    tr, va, te = base.make_split(df, "time", 0)            # same division for every seed
    train, test = df.iloc[np.r_[tr, va]], df.iloc[te]
    table = pd.DataFrame({"training period": describe(train), "test period": describe(test)})
    table["test minus training"] = table["test period"] - table["training period"]
    period = (f"training period: {train.date.min():%Y-%m-%d} to {train.date.max():%Y-%m-%d}   "
              f"test period: {test.date.min():%Y-%m-%d} to {test.date.max():%Y-%m-%d}")

    df["year"] = pd.to_datetime(df["date"]).dt.year
    by_year = df.groupby("year").apply(lambda d: pd.Series(describe(d))).round(1)

    pd.set_option("display.width", 200)
    out = (period + "\n\n" + table.round(1).to_string() + "\n\nPer year:\n" + by_year.to_string() + "\n")
    print(out)
    open("time_split_check.txt", "w").write(out)
    table.round(2).to_csv("time_split_check.csv")
    by_year.to_csv("time_split_check_by_year.csv")
    print("wrote time_split_check.txt, time_split_check.csv, time_split_check_by_year.csv")


if __name__ == "__main__":
    main()
