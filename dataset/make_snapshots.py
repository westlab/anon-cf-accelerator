#!/usr/bin/env python3
"""Cumulative time snapshots of ml-latest-small with their splits."""

import csv
import os
import sys

import numpy as np
import pandas as pd

from split_common import SEED, TRAIN_FRAC, split_by_user, write_csv

SRC = os.environ.get("RATINGS_CSV", "ml-latest-small/ratings.csv")
PCTS = [20, 40, 60, 80, 100]
VAL_TRAIN_FRAC = 0.75


def main():
    work = sys.argv[1]
    nseeds = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    df = pd.read_csv(SRC).sort_values("timestamp", kind="stable")
    stats = []
    for pct in PCTS:
        n = int(round(len(df) * pct / 100))
        sub = df.iloc[:n]
        uid = np.searchsorted(np.sort(sub["userId"].unique()), sub["userId"].values) + 1
        iid = np.searchsorted(np.sort(sub["movieId"].unique()), sub["movieId"].values) + 1
        rat = sub["rating"].values
        order = np.lexsort((iid, uid))
        uid, iid, rat = uid[order], iid[order], rat[order]

        tr = np.flatnonzero(split_by_user(uid, TRAIN_FRAC, SEED)[0])
        te = np.setdiff1d(np.arange(n), tr)
        d = os.path.join(work, f"p{pct}")
        write_csv(os.path.join(d, "full", "TRAINF.CSV"), uid, iid, rat, tr)
        write_csv(os.path.join(d, "full", "TESTF.CSV"), uid, iid, rat, te)
        for seed in range(nseeds):
            m, _ = split_by_user(uid[tr], VAL_TRAIN_FRAC, seed)
            write_csv(os.path.join(d, f"s{seed}", "TRAINF.CSV"), uid, iid, rat, tr[m])
            write_csv(os.path.join(d, f"s{seed}", "TESTF.CSV"), uid, iid, rat, tr[~m])
            if seed == 0:
                trainprime, val = int(m.sum()), int((~m).sum())
        stats.append(
            dict(
                pct=pct,
                ratings=n,
                last_timestamp=int(sub["timestamp"].iloc[-1]),
                users=int(uid.max()),
                items=int(iid.max()),
                train=len(tr),
                test=len(te),
                train_items=len(np.unique(iid[tr])),
                trainprime=trainprime,
                val=val,
            )
        )
        print(stats[-1], file=sys.stderr)
    with open(os.path.join(work, "snapshot_stats.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0].keys()))
        w.writeheader()
        w.writerows(stats)


if __name__ == "__main__":
    main()
