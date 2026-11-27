# anon-cf-accelerator

Source code for the paper "Implementation of a Hardware Accelerator for Anonymization-Aware Collaborative Filtering".

```
hls/        HLS sources of the accelerators and testbenches
ps/         bare-metal software for the ZCU102 (PS and PS+PL)
server/     C++ implementation for SERVER and the Raspberry Pi 5
dataset/    preprocessing and splitting scripts
analysis/   selection of k (Table 5)
```

## Data

The source files are not redistributed. `dataset/CHECKSUMS.md` gives their SHA-256 and those of the outputs. Unzip `ml-latest-small.zip`, `ml-32m.zip`, and `book_crossing.zip` in `dataset/`, place `Musical_Instruments.jsonl` there, and run from `dataset/`:

```bash
python3 prepare_ml_latest_small.py
python3 prepare_bookcrossing.py
python3 prepare_amazon_reviews.py
python3 prepare_ml32m_users2000.py
python3 prepare_ml32m_dense.py 568670
python3 prepare_ml32m_dense.py 300000
for s in 0 1 2 3 4 5 6 7 8 9; do
  python3 make_splits.py ml_latest_small/split_data/train_data.csv $s splits/ml/s$s
  python3 make_splits.py bookcrossing/split_data/train_data.csv $s splits/bx/s$s
  python3 make_splits.py amazon_reviews/Musical_Instruments/split_data/train_data.csv $s splits/az/s$s
done
```

Subsets:

- **Runtime sample.** Fisher-Yates shuffle of the training CSV with the LCG `s = s * 1664525 + 1013904223 (mod 2^32)`, `s = 0x2a6f5b6b`, keeping the first min(n, 80,000) records. `server/main_icf.cpp --dump_sample <file>` writes it.
- **Dense block of N ratings (Fig. 7(a)).** The first N records of the same shuffle of `train_data_N300000.csv` (N <= 300,000) or `train_data_N568670.csv`.
- **User sweep (Fig. 7(b)).** All ratings of the MovieLens users with ID <= U, U = 100, 200, ..., 600.

## Build

Vitis HLS and Vivado 2024.1, part `xczu9eg-ffvb1156-2-e`. PS: `aarch64-none-elf-gcc -O2`, `standalone` BSP, `ps/lscript.ld`. SERVER and the Raspberry Pi 5: `g++ -std=c++17 -O2`.

**HLS.** Each top function is named after its file. Clock 3.333 ns (4.0 ns for `cosine_pairwise`). Testbenches, with environment variables set before Vitis HLS starts:

| IP | Testbench files | Settings |
|---|---|---|
| `k_anonymize` | `tb_k_anonymize_bnd.cpp`, `k_anonymize_ref.cpp` | `-DNO_REAL_DATA` |
| `cosine_pairwise` | `tb_cosine_pairwise.cpp` | - |
| `cosine_o2m_w1`, `cosine_o2m_wide` | `tb_<IP>.cpp`, `cosine_pairwise.cpp` | `O2M_TB_CSV=<training CSV>` |
| `cosine_o2m_topk` | `tb_cosine_o2m_topk.cpp`, `cosine_topk_front.cpp`, `cosine_o2m_topk_ref.cpp` | `TOPK_TB_BND=1 TOPK_TB_SYN=0`, `-I hls/` |

The `k_anonymize` and `cosine_o2m_topk` testbenches write the boundary test vectors under `testvectors/` and check the IP against them.

The defaults of the `-cflags` macros are the MovieLens build. Other datasets add (`k_anonymize` reads only `UID_WIDTH`):

| Dataset | All IPs | `cosine_pairwise`, `cosine_o2m_w1` | `cosine_o2m_wide`, `cosine_o2m_topk` | `cosine_o2m_topk` |
|---|---|---|---|---|
| Book-Crossing | `-DMAX_USERS=1295 -DUID_WIDTH=11` | `-DAXIS_WIDTH=32` | `-DWIDE_LANES=4 -DWIDE_WORD_BITS=32` | `-DTOPK_MAX_ITEMS=11000` |
| Amazon | `-DMAX_USERS=1524 -DUID_WIDTH=11` | `-DAXIS_WIDTH=32` | `-DWIDE_LANES=4 -DWIDE_WORD_BITS=32` | - |
| 2,000 users | `-DMAX_USERS=2000 -DUID_WIDTH=11` | - | `-DWIDE_LANES=4 -DWIDE_WORD_BITS=32` | `-DTOPK_MAX_ITEMS=11000` |

Only `k_anonymize` and `cosine_o2m_topk` are built for 2,000 users.

**PS.** The Vitis platform has a `standalone` domain on `psu_cortexa53_0` with `xilffs` (`use_strfunc` = 1, `read_only`) and `xiltimer`, and stdout on `psu_uart_0`. The application holds all files of `ps/` and reads `TRAINF.CSV` and `TESTF.CSV` (training and test CSV) from the SD card. MovieLens, the dense block, and the user sweep use the defaults. Other builds add:

| Dataset | Macros | Heap |
|---|---|---|
| Book-Crossing | `-DMAX_USERS_PER_ITEM=256 -DMAX_USERS_TOTAL=2048 -DKANON_UID_WIDTH=11 -DCOSINE_UID_BITS=11 -DCOSINE_PKT_BYTES=4 -DPACK16_UID_MAX=1295 -DMAX_ITEMS=11000 -DMAX_SIM_RESULTS=60000000` | default |
| Amazon | `-DMAX_USERS_PER_ITEM=384 -DMAX_USERS_TOTAL=2048 -DKANON_UID_WIDTH=11 -DCOSINE_UID_BITS=11 -DCOSINE_PKT_BYTES=4 -DPACK16_UID_MAX=1524` | default |
| 2,000 users | `-DMAX_USERS_PER_ITEM=832 -DMAX_USERS_TOTAL=2048 -DKANON_UID_WIDTH=11 -DCOSINE_UID_BITS=11 -DCOSINE_PKT_BYTES=4 -DPACK16_UID_MAX=2000 -DMAX_ITEMS=11000 -DMAX_SIM_RESULTS=60000000 -DMAX_TEST_DATA=60000 -DEVAL_RATING_COUNT=238062` | `-Wl,--defsym=_HEAP_SIZE=0x10000000` |
| Dense block | `-DEVAL_RATING_COUNT=<N>`, plus `-DN_CAP=600000U` for N > 300,000 | `-Wl,--defsym=_HEAP_SIZE=0x10000000` |

## Block designs

ZCU102 board preset (board file 3.4). One 300 MHz PL clock (`pl_clk0`) drives every IP, DMA engine, and interconnect. AXI DMA: simple mode, 26-bit length register, burst 256, no DRE. Default implementation strategies, except `Performance_NetDelay_high` for (c) on Book-Crossing.

| Design | Blocks and connections |
|---|---|
| (c), (d) | `axi_dma_0` serves the similarity accelerator: 128-bit MM2S to S_AXI_HP0_FPD, S2MM (64 bits for (d), 32 bits for (c)) to S_AXI_HP1_FPD. `axi_dma_4` serves `k_anonymize` with 32-bit channels to S_AXI_HP2_FPD and S_AXI_HP3_FPD. Control through M_AXI_HPM0_FPD and one SmartConnect. In (d), the similarity accelerator is at 0xA005_0000. |
| (b') | As (c), with `cosine_o2m_w1`, a 16-bit (MovieLens) or 32-bit MM2S stream, and 32-bit HP ports. |
| (b) | Engines `cosine_pairwise_0` and `_1`, plus `axi_dma_4` for `k_anonymize`. Engine 0 reads through `axi_dma_0` and `axi_dma_1` (MM2S) and writes through `axi_dma_5` (S2MM). Engine 1 uses `axi_dma_2`, `axi_dma_3`, and `axi_dma_6`. All DMA memory ports share S_AXI_HPC0_FPD through one SmartConnect. |

## Measurement

One search starts once the input data are in memory and ends when $k = 20$ has been evaluated. On the board, its time is `grand_total` plus `Invariant structure build` in the UART output. SERVER and the Raspberry Pi 5 report `search_time`.

## Tables and figures

| Configuration | HLS top function | PS build macros |
|---|---|---|
| (a) PS | - | `-DPS_ONLY=1 -DSW_O2M=1` |
| PS Inv. | - | `-DPS_ONLY=1 -DSW_INVIDX=1` |
| (b) pairwise | `cosine_pairwise` | none |
| (b') one element per beat | `cosine_o2m_w1` | `-DSIM_O2M_W1=1` |
| (c) top-$K$ on the PS | `cosine_o2m_wide` | `-DSIM_O2M_WIDE=1` |
| (d) proposed (PS+PL) | `cosine_o2m_topk` | `-DSIM_O2M_TOPK=1 -DTOPK_P=4` |

All PL configurations also use `k_anonymize`. Four-core builds add `-DPS_MULTICORE=1`, and energy measurements add `-DPOWER_MARK=1`.

| Paper | Configuration | Data |
|---|---|---|
| Table 4 | (d), MovieLens design | - |
| Fig. 4 | (d) and SERVER (dense), 1 core | MovieLens (runtime sample) |
| Fig. 5 | (d), 1 core | MovieLens, Book-Crossing, and Amazon (runtime sample) |
| Table 5 | PS software (PS-only path) and SERVER (`analysis/`) | MovieLens, Book-Crossing, and Amazon (validation splits 0..9) |
| Fig. 6 | (a), (d), SERVER (dense), SERVER one-to-many, 1 core | MovieLens (runtime sample) |
| Table 6 | (a), (b), (b'), (c), (d), 1 core | MovieLens, Book-Crossing, and Amazon (runtime sample) |
| Table 7 | PS, (d), PS Inv., the Raspberry Pi 5, and SERVER (time and energy) | MovieLens, Book-Crossing, and Amazon (runtime sample), 2,000 users, and dense block N = 568,670 |
| Table 8 | PS, (d), PS Inv., and the one-to-many and Inv. versions on SERVER and the Raspberry Pi 5, on 1 and 4 cores (dynamic energy) | MovieLens, Book-Crossing, and Amazon (runtime sample), and dense block N = 568,670 |
| Fig. 7(a) | PS and (d) with `-DEVAL_RATING_COUNT=N`, and SERVER with `--sample_count N` | dense block, N = 50,000 to 568,670 |
| Fig. 7(b) | PS and (d) with `-DEVAL_MODE=EVAL_MODE_USERS`, and SERVER with `--mode user_sweep` | MovieLens, users 1..U |
| Section V-D | (c) and (d) with `-DSIM_PROFILE=1`, and PS and (d) with `-DCOLOC=1` | MovieLens, Book-Crossing, and Amazon (runtime sample) |
| Section V-E | (d) with `-DPL_ONDEMAND=1 -DPOWER_MARK=1` | MovieLens (runtime sample) |
