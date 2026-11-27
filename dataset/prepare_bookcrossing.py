#!/usr/bin/env python3
"""Book-Crossing preparation."""

import os

import numpy as np
import pandas as pd

from split_common import split_and_write

HERE = os.path.dirname(os.path.abspath(__file__))
SPLIT_DIR = os.path.join(HERE, "bookcrossing", "split_data")
SOURCE_URL = (
    "https://github.com/caserec/Datasets-for-Recommender-Systems/raw/"
    "master/Processed%20Datasets/BookCrossing/book_crossing.zip"
)
MIN_ITEM_RATINGS = 2


def get_raw_path():
    return os.path.join(HERE, "book_crossing", "book_ratings.dat")


def main():
    df = pd.read_csv(
        get_raw_path(),
        sep="\t",
        header=0,
        names=["user", "item", "rating"],
        encoding="utf-8",
        encoding_errors="replace",
    )
    print(f"raw: {len(df)} ratings, {df.user.nunique()} users, {df.item.nunique()} items")
    ic = df["item"].value_counts()
    df = df[df["item"].isin(ic[ic >= MIN_ITEM_RATINGS].index)]

    uid = np.searchsorted(np.sort(df["user"].unique()), df["user"].values) + 1
    iid = np.searchsorted(np.sort(df["item"].unique()), df["item"].values) + 1
    split_and_write(SPLIT_DIR, uid, iid, df["rating"].values / 2.0, SOURCE_URL)


if __name__ == "__main__":
    main()
