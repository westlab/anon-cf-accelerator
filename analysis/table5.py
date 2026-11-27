#!/usr/bin/env python3
"""Selection of k (Table 5) from the SERVER runs of run_table5.sh."""

import csv
import json
import os
import statistics as st
import sys
from collections import Counter

DATA, RUN = sys.argv[1], sys.argv[2]
S = 10.0
SRC = {
    "movielens": "ml_latest_small/split_data",
    "bookcrossing": "bookcrossing/split_data",
    "amazon": "amazon_reviews/Musical_Instruments/split_data",
}
DS = [ds for ds in SRC if os.path.isdir(f"{RUN}/{ds}")]
KS = list(range(2, 21))
CAPS = ("nonanon", "itemavg")


def mode(xs):
    c = Counter(xs)
    m = max(c.values())
    t = sorted(k for k, v in c.items() if v == m)
    return t[0], t


def server(d):
    res = {int(k): r for k, r in json.load(open(f"{d}/results.json"))["icf"]}
    b = json.load(open(f"{d}/baseline.json"))
    return res, {"nonanon": b["nonanon_rmse"], "itemavg": b["itemavg_rmse"]}


def select(val, cap, surv):
    ok = [k for k in KS if val[k] <= cap and surv[k] >= S]
    return max(ok) if ok else None


SV = {}
for ds in DS:
    for sd in range(10):
        cnt = Counter(r[1] for r in list(csv.reader(open(f"{RUN}/{ds}/s{sd}/TRAINF.CSV")))[1:])
        SV[(ds, sd)] = {k: 100.0 * sum(c >= k for c in cnt.values()) / len(cnt) for k in KS}

sel_rows = []
for ds in DS:
    for sd in range(10):
        val, caps = server(f"{RUN}/{ds}/s{sd}")
        kopt = min(KS, key=lambda k: (val[k], k))
        for cn in CAPS:
            ks = select(val, caps[cn], SV[(ds, sd)])
            sel_rows.append(dict(dataset=ds, seed=sd, cap=cn, k_star=ks if ks else "--", k_opt=kopt))

cov = {}
for ds in DS:

    def rd(n):
        return list(csv.DictReader(open(f"{DATA}/{SRC[ds]}/{n}_data.csv")))

    train, test = rd("train"), rd("test")
    cnt = Counter(r["itemId"] for r in train)
    for k in KS:
        alive = {i for i, c in cnt.items() if c >= k}
        cov[(ds, k)] = (
            100.0 * len(alive) / len(cnt),
            100.0 - 100.0 * sum(r["itemId"] in alive for r in test) / len(test),
        )

rows = []
for ds in DS:
    res, capsT = server(f"{RUN}/{ds}/T")
    Tk = {k: res[k] for k in KS}
    nonT = capsT["nonanon"]
    for cn in CAPS:
        rs = [r for r in sel_rows if r["dataset"] == ds and r["cap"] == cn]
        ks = [int(r["k_star"]) for r in rs if r["k_star"] != "--"]
        ko = [int(r["k_opt"]) for r in rs]
        capT = capsT[cn]
        diffs = [100 * (Tk[k] - nonT) / nonT for k in ks]
        meet = sum(Tk[k] <= capT for k in ks)
        row = dict(dataset=ds, cap=cn, n_seeds_k_star_exists=len(ks))
        if ks:
            km, ties = mode(ks)
            sp, ga = cov[(ds, km)]
            spr = [cov[(ds, k)][0] for k in ks]
            gar = [cov[(ds, k)][1] for k in ks]
            row.update(
                k_star_mode=km,
                k_star_mode_ties=" ".join(map(str, ties)),
                k_star_min=min(ks),
                k_star_max=max(ks),
                T_diff_mean_pct=f"{st.mean(diffs):.3f}",
                T_diff_sd_pct=f"{st.stdev(diffs) if len(diffs) > 1 else 0:.3f}",
                T_diff_min_pct=f"{min(diffs):.3f}",
                T_diff_max_pct=f"{max(diffs):.3f}",
                n_seeds_T_meets_cap=meet,
                survive_pct_at_mode=f"{sp:.3f}",
                global_avg_pct_at_mode=f"{ga:.3f}",
                survive_pct_min=f"{min(spr):.3f}",
                survive_pct_max=f"{max(spr):.3f}",
                global_avg_pct_min=f"{min(gar):.3f}",
                global_avg_pct_max=f"{max(gar):.3f}",
            )
        else:
            row.update(k_star_mode="--", k_star_mode_ties="", k_star_min="--", k_star_max="--", n_seeds_T_meets_cap=0)
        km2, _ = mode(ko)
        row.update(k_opt_mode=km2, k_opt_min=min(ko), k_opt_max=max(ko))
        row.update(k_star_per_seed=" ".join(str(r["k_star"]) for r in rs))
        rows.append(row)
cols = [
    "dataset",
    "cap",
    "n_seeds_k_star_exists",
    "k_star_mode",
    "k_star_mode_ties",
    "k_star_min",
    "k_star_max",
    "k_opt_mode",
    "k_opt_min",
    "k_opt_max",
    "T_diff_mean_pct",
    "T_diff_sd_pct",
    "T_diff_min_pct",
    "T_diff_max_pct",
    "n_seeds_T_meets_cap",
    "survive_pct_at_mode",
    "global_avg_pct_at_mode",
    "survive_pct_min",
    "survive_pct_max",
    "global_avg_pct_min",
    "global_avg_pct_max",
    "k_star_per_seed",
]
w = csv.DictWriter(sys.stdout, fieldnames=cols, restval="", lineterminator="\n")
w.writeheader()
w.writerows(rows)
