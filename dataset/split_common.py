"""Per-user random split and output format shared by all dataset scripts."""

import json
import os

import numpy as np

SEED = 2
TRAIN_FRAC = 0.8


def split_by_user(user_ids, train_frac, seed):
    user_ids = np.asarray(user_ids)
    n = len(user_ids)
    assert n > 0 and np.all(np.diff(user_ids) >= 0), "rows must be sorted by user"
    rng = np.random.default_rng(seed)
    train_mask = np.zeros(n, dtype=bool)
    details = []
    boundaries = np.flatnonzero(np.diff(user_ids)) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [n]))
    for s, e in zip(starts.tolist(), ends.tolist()):
        perm = rng.permutation(np.arange(s, e))
        train_count = int(round(len(perm) * train_frac))
        train_idx, test_idx = perm[:train_count], perm[train_count:]
        train_mask[train_idx] = True
        details.append(
            {
                "userId": int(user_ids[s]),
                "total_ratings": len(perm),
                "test_count": len(test_idx),
                "train_count": len(train_idx),
                "test_indices": sorted(int(x) for x in test_idx),
                "train_indices": sorted(int(x) for x in train_idx),
            }
        )
    return train_mask, details


def write_csv(path, uid, iid, rating, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("userId,itemId,rating\n")
        f.writelines(f"{int(uid[r])},{int(iid[r])},{float(rating[r]):.1f}\n" for r in rows)


def split_and_write(split_dir, uid, iid, rating, source):
    uid, iid, rating = np.asarray(uid), np.asarray(iid), np.asarray(rating)
    order = np.lexsort((iid, uid))
    uid, iid, rating = uid[order], iid[order], rating[order]
    train_mask, details = split_by_user(uid, TRAIN_FRAC, SEED)
    write_csv(os.path.join(split_dir, "train_data.csv"), uid, iid, rating, np.flatnonzero(train_mask))
    write_csv(os.path.join(split_dir, "test_data.csv"), uid, iid, rating, np.flatnonzero(~train_mask))
    info = {
        "seed": SEED,
        "train_frac": TRAIN_FRAC,
        "total_records": int(len(uid)),
        "train_records": int(train_mask.sum()),
        "test_records": int((~train_mask).sum()),
        "users": int(len(np.unique(uid))),
        "items": int(len(np.unique(iid))),
        "source": source,
        "split_details": details,
    }
    with open(os.path.join(split_dir, "split_info.json"), "w") as f:
        json.dump(info, f)
    print(
        f"users={info['users']} items={info['items']} "
        f"train={info['train_records']} test={info['test_records']} -> {split_dir}"
    )
    return info
