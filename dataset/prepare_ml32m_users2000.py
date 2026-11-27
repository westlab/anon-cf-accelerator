#!/usr/bin/env python3
"""MovieLens 32M -> 2,000 randomly chosen users."""

import hashlib
import os

import numpy as np
import pandas as pd

from split_common import SEED, split_and_write

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(HERE, "ml-32m")
RATINGS = os.path.join(SRC_DIR, "ratings.csv")
SPLIT_DIR = os.path.join(HERE, "ml32m_users2000", "split_data")

N_USERS = 2000
MIN_ITEM_RATINGS = 2


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def expected_md5():
    with open(os.path.join(SRC_DIR, "checksums.txt")) as f:
        for line in f:
            p = line.split()
            if len(p) == 2 and p[1] == "ratings.csv":
                return p[0]
    raise RuntimeError("ratings.csv not in checksums.txt")


def main():
    got, exp = md5_of(RATINGS), expected_md5()
    assert got == exp, f"md5 mismatch {got} != {exp}"

    df = pd.read_csv(RATINGS, usecols=["userId", "movieId", "rating"])
    all_users = np.sort(df["userId"].unique())
    chosen = np.sort(np.random.default_rng(SEED).choice(all_users, size=N_USERS, replace=False))
    df = df[df["userId"].isin(chosen)]
    ic = df["movieId"].value_counts()
    df = df[df["movieId"].isin(ic[ic >= MIN_ITEM_RATINGS].index)]
    assert df["userId"].nunique() == N_USERS, "a chosen user lost all ratings"

    uid = np.searchsorted(chosen, df["userId"].values) + 1
    iid = np.searchsorted(np.sort(df["movieId"].unique()), df["movieId"].values) + 1
    split_and_write(SPLIT_DIR, uid, iid, df["rating"].values, "MovieLens 32M ratings.csv")


if __name__ == "__main__":
    main()
