#!/usr/bin/env python3
"""Amazon Reviews 2023 (Musical_Instruments) preparation."""

import json
import os

import numpy as np
import pandas as pd

from split_common import split_and_write

REPO_ID = "McAuley-Lab/Amazon-Reviews-2023"
CATEGORY = "Musical_Instruments"
K_USER, K_ITEM = 12, 9

HERE = os.path.dirname(os.path.abspath(__file__))
SPLIT_DIR = os.path.join(HERE, "amazon_reviews", CATEGORY, "split_data")


def get_raw_path():
    return os.path.join(HERE, f"{CATEGORY}.jsonl")


def load_reviews(jsonl_path):
    rows = []
    with open(jsonl_path) as f:
        for line in f:
            d = json.loads(line)
            rows.append((d["user_id"], d["parent_asin"], float(d["rating"]), int(d["timestamp"])))
    df = pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "timestamp"])
    df = df.sort_values("timestamp").drop_duplicates(subset=["user_id", "item_id"], keep="last")
    return df.reset_index(drop=True)


def k_core_filter(df, k_user, k_item):
    prev_len = -1
    cur = df
    while len(cur) != prev_len:
        prev_len = len(cur)
        uc = cur["user_id"].value_counts()
        cur = cur[cur["user_id"].isin(uc[uc >= k_user].index)]
        ic = cur["item_id"].value_counts()
        cur = cur[cur["item_id"].isin(ic[ic >= k_item].index)]
    return cur


def main():
    df = load_reviews(get_raw_path())
    print(f"raw: {len(df)} ratings, {df.user_id.nunique()} users, {df.item_id.nunique()} items")
    core = k_core_filter(df, K_USER, K_ITEM)

    uid = np.searchsorted(np.sort(core["user_id"].unique()), core["user_id"].values) + 1
    iid = np.searchsorted(np.sort(core["item_id"].unique()), core["item_id"].values) + 1
    split_and_write(SPLIT_DIR, uid, iid, core["rating"].values, f"{REPO_ID} raw/review_categories/{CATEGORY}.jsonl")


if __name__ == "__main__":
    main()
