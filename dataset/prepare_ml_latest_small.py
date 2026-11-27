#!/usr/bin/env python3
"""MovieLens ml-latest-small preparation."""

import os

import numpy as np
import pandas as pd

from split_common import split_and_write

HERE = os.path.dirname(os.path.abspath(__file__))
RATINGS = os.path.join(HERE, "ml-latest-small", "ratings.csv")
SPLIT_DIR = os.path.join(HERE, "ml_latest_small", "split_data")


def main():
    df = pd.read_csv(RATINGS, usecols=["userId", "movieId", "rating"])
    item_sorted = np.sort(df["movieId"].unique())
    iid = np.searchsorted(item_sorted, df["movieId"].values) + 1
    split_and_write(SPLIT_DIR, df["userId"].values, iid, df["rating"].values, "MovieLens ml-latest-small ratings.csv")


if __name__ == "__main__":
    main()
