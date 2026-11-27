#!/usr/bin/env python3
"""Split a training CSV into train' (75%) and the validation set V (25%)."""

import os
import sys

import numpy as np

from split_common import split_by_user

TRAIN_FRAC = 0.75


def main():
    src, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    with open(src) as f:
        header, *rows = f.read().splitlines()
    is_tr, _ = split_by_user([int(r.split(",")[0]) for r in rows], TRAIN_FRAC, seed)
    os.makedirs(out, exist_ok=True)
    for name, mask in (("TRAINF.CSV", is_tr), ("TESTF.CSV", ~is_tr)):
        with open(os.path.join(out, name), "w") as f:
            f.write(header + "\n")
            f.writelines(rows[i] + "\n" for i in np.flatnonzero(mask))
    print(f"seed={seed} train'={int(is_tr.sum())} val={int((~is_tr).sum())}", file=sys.stderr)


if __name__ == "__main__":
    main()
