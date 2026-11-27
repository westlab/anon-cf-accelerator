#!/usr/bin/env python3
"""MovieLens 32M -> dense block (610 users x 2000 items) for the scaling experiment."""

import argparse
import os

import numpy as np
import pandas as pd

from split_common import SEED, TRAIN_FRAC, split_by_user, write_csv

HERE = os.path.dirname(os.path.abspath(__file__))
RATINGS = os.path.join(HERE, "ml-32m", "ratings.csv")
N_USERS = 610
N_ITEMS = 2000
MAX_TEST = 30000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int, help="number of training rows")
    ap.add_argument("--out", default=os.path.join(HERE, "ml32m_dense", "split_data"))
    a = ap.parse_args()

    df = pd.read_csv(RATINGS, usecols=["userId", "movieId", "rating"])
    uc = df.groupby("userId").size().rename("c").reset_index()
    uc = uc.sort_values(["c", "userId"], ascending=[False, True])
    top_users = np.sort(uc["userId"].values[:N_USERS])
    df = df[df["userId"].isin(top_users)]
    ic = df.groupby("movieId").size().rename("c").reset_index()
    ic = ic.sort_values(["c", "movieId"], ascending=[False, True])
    top_items = ic["movieId"].values[:N_ITEMS]
    df = df[df["movieId"].isin(top_items)]

    perm = np.random.default_rng(SEED).permutation(N_USERS) + 1
    umap = dict(zip(top_users.tolist(), perm.tolist()))
    imap = {m: i + 1 for i, m in enumerate(top_items.tolist())}
    uid = df["userId"].map(umap).values.astype(np.int64)
    mid = df["movieId"].map(imap).values.astype(np.int64)
    rat = df["rating"].values.astype(np.float64)
    order = np.lexsort((mid, uid))
    uid, mid, rat = uid[order], mid[order], rat[order]

    train_mask, _ = split_by_user(uid, TRAIN_FRAC, SEED)
    tr = np.flatnonzero(train_mask)
    te = np.flatnonzero(~train_mask)
    print(f"selected: {len(uid)} ratings, split: train={len(tr)} test={len(te)}")
    assert a.n <= len(tr), f"N={a.n} exceeds the train size {len(tr)}"

    tr_sel = np.sort(np.random.default_rng(SEED + 1).permutation(tr)[: a.n])
    te_sel = np.sort(np.random.default_rng(SEED + 2).permutation(te)[:MAX_TEST])

    write_csv(os.path.join(a.out, f"train_data_N{a.n}.csv"), uid, mid, rat, tr_sel)
    write_csv(os.path.join(a.out, "test_data.csv"), uid, mid, rat, te_sel)
    per_item = np.bincount(mid[tr_sel], minlength=N_ITEMS + 1)
    print(
        f"train rows={len(tr_sel)} items={int((per_item > 0).sum())} "
        f"max users/item={int(per_item.max())} test rows={len(te_sel)}"
    )


if __name__ == "__main__":
    main()
