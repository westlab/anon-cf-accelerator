// anon_icf.c: k-anonymization and item-based collaborative filtering on the Zynq PS

#include "platform.h"
#include "xparameters.h"
#include "xil_printf.h"
#include "xil_io.h"
#include "xil_cache.h"
#include "xaxidma.h"

#ifndef PS_ONLY
#define PS_ONLY 0
#endif
#ifndef SIM_O2M_W1
#define SIM_O2M_W1 0
#endif
#ifndef SIM_O2M_WIDE
#define SIM_O2M_WIDE 0
#endif
#ifndef SIM_O2M_TOPK
#define SIM_O2M_TOPK 0
#endif
#define SIM_O2M (SIM_O2M_W1 || SIM_O2M_WIDE || SIM_O2M_TOPK)
#if (SIM_O2M_W1 + SIM_O2M_WIDE + SIM_O2M_TOPK) > 1
#error "select one of SIM_O2M_W1, SIM_O2M_WIDE, SIM_O2M_TOPK"
#endif
#if !PS_ONLY && !SIM_O2M
#include "xcosine_pairwise.h"
#endif
#include "xiltimer.h"
#include "ff.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <limits.h>

#ifdef COLOC
#include "coloc.h"
#endif

#ifdef POWER_MARK
#define PM_ADDR 0x7FE00000UL
typedef struct {
    uint64_t ts;
    uint32_t id;
    uint32_t val;
} pm_ent_t;
static void pm_mark(uint32_t id, uint32_t val) {
    volatile uint32_t* hdr = (volatile uint32_t*)PM_ADDR;
    uint32_t n = hdr[1];
    if (n >= 250u) {
        return;
    }
    pm_ent_t* e = (pm_ent_t*)(PM_ADDR + 16u) + n;
    XTime t;
    XTime_GetTime(&t);
    e->ts = t;
    e->id = id;
    e->val = val;
    Xil_DCacheFlushRange((UINTPTR)e, sizeof(*e));
    hdr[1] = n + 1u;
    hdr[0] = 0x504D4B31u;
    Xil_DCacheFlushRange((UINTPTR)hdr, 16);
}
#define PMARK(id, val) pm_mark((id), (val))
#else
#define PMARK(id, val) \
    do { \
    } while (0)
#endif

#ifdef PL_ONDEMAND
#include "pl_ondemand.h"
#endif

#ifndef XPAR_CPU_TIMESTAMP_CLK_FREQ
#define XPAR_CPU_TIMESTAMP_CLK_FREQ XPAR_PSU_CORTEXA53_0_TIMESTAMP_CLK_FREQ
#endif
#define DMA_KANON_ID XPAR_AXI_DMA_4_DEVICE_ID
#define DMA_VEC1_0_ID XPAR_AXI_DMA_0_DEVICE_ID
#define DMA_VEC2_0_ID XPAR_AXI_DMA_1_DEVICE_ID
#define DMA_RES_0_ID XPAR_AXI_DMA_5_DEVICE_ID
#define IP_0_ID XPAR_COSINE_PAIRWISE_0_DEVICE_ID
#define DMA_VEC1_1_ID XPAR_AXI_DMA_2_DEVICE_ID
#define DMA_VEC2_1_ID XPAR_AXI_DMA_3_DEVICE_ID
#define DMA_RES_1_ID XPAR_AXI_DMA_6_DEVICE_ID
#define IP_1_ID XPAR_COSINE_PAIRWISE_1_DEVICE_ID

#define KANON_CTRL_BASE XPAR_K_ANONYMIZE_0_S_AXI_CTRL_BASEADDR

#ifndef TRAIN_CSV_PATH
#define TRAIN_CSV_PATH "0:/TRAINF.CSV"
#endif
#ifndef TEST_CSV_PATH
#define TEST_CSV_PATH "0:/TESTF.CSV"
#endif

#define REG_AP_CTRL 0x00u
#define REG_K_PARAM 0x10u

#ifndef N_CAP
#define N_CAP (300000U)
#endif
#ifndef MAX_ITEMS
#define MAX_ITEMS 10000
#endif
#ifndef MAX_USERS_PER_ITEM
#define MAX_USERS_PER_ITEM 610
#endif
#ifndef MAX_SIM_RESULTS
#define MAX_SIM_RESULTS 50000000
#endif

#ifndef KANON_UID_WIDTH
#define KANON_UID_WIDTH 10
#endif
#ifndef COSINE_UID_BITS
#define COSINE_UID_BITS 10
#endif
#ifndef COSINE_PKT_BYTES
#define COSINE_PKT_BYTES 2
#endif
#ifndef MAX_USERS_TOTAL
#define MAX_USERS_TOTAL 1024
#endif
#define MAX_PAIRS_PER_CALL 65536
#define ITEM_TOPK 50
#define ANON_K_SWEEP_MAX 20
#define SIM_THRESHOLD 0.1f
#define ALPHA 0.4f
#define MIN_RATINGS_FOR_SIM 0
#ifndef EVAL_RATING_COUNT
#define EVAL_RATING_COUNT 80000
#endif
#define EVAL_RANDOM_SEED 0x2a6f5b6bU
#define PRINT_PER_K 1

#define EVAL_MODE_SEARCH 1
#define EVAL_MODE_USERS 3

#ifndef EVAL_MODE
#define EVAL_MODE EVAL_MODE_SEARCH
#endif

#ifndef PAIRS_PER_CALL
#define PAIRS_PER_CALL 65536
#endif

#define USER_SWEEP_MIN 100
#ifndef USER_SWEEP_MAX
#define USER_SWEEP_MAX 600
#endif
#define USER_SWEEP_STEP 100
#ifndef SWEEP_TRIALS
#define SWEEP_TRIALS 3
#endif
#define OUTLIER_THRESH 0.15


#ifndef SW_O2M
#define SW_O2M 0
#endif
#if SIM_O2M && PS_ONLY
#error "SIM_O2M_W1, SIM_O2M_WIDE, and SIM_O2M_TOPK are PS+PL builds; use SW_O2M with PS_ONLY"
#endif
#if SW_O2M && !PS_ONLY
#error "SW_O2M requires PS_ONLY=1"
#endif
#ifndef SW_INVIDX
#define SW_INVIDX 0
#endif
#if SW_INVIDX && !PS_ONLY
#error "SW_INVIDX requires PS_ONLY=1"
#endif
#if SW_INVIDX && (SW_O2M || SIM_O2M)
#error "SW_INVIDX is exclusive with SW_O2M / SIM_O2M"
#endif
#ifndef SIM_PROFILE
#define SIM_PROFILE 0
#endif
#if SIM_PROFILE && !(SIM_O2M || SW_O2M || SW_INVIDX)
#error "SIM_PROFILE requires SIM_O2M, SW_O2M or SW_INVIDX"
#endif
#ifndef TOPK_P
#define TOPK_P 4
#endif
#if SIM_O2M_TOPK
#include "xcosine_o2m_topk_hw.h"
#undef SIM_O2M_WIDE
#define SIM_O2M_WIDE 1
#endif
#ifndef NBR_VERIFY
#define NBR_VERIFY 0
#endif
#if SIM_O2M
#ifndef O2M_DMA_ID
#define O2M_DMA_ID XPAR_AXI_DMA_0_DEVICE_ID
#endif
#if SIM_O2M_TOPK
#define O2M_IP_BASE 0xA0050000U
#elif SIM_O2M_WIDE
#define O2M_IP_BASE XPAR_COSINE_O2M_WIDE_0_S_AXI_CONTROL_BASEADDR
#else
#define O2M_IP_BASE XPAR_COSINE_O2M_W1_0_S_AXI_CONTROL_BASEADDR
#endif
#endif

typedef uint32_t pkt32_t;
#if COSINE_PKT_BYTES == 4
typedef uint32_t pkt16_t;
#else
typedef uint16_t pkt16_t;
#endif

typedef struct {
    uint32_t user_id;
    uint32_t item_id;
    float rating_f;
    uint8_t rating_q;
} raw_rec_t;

typedef struct {
    uint16_t uid_in;
    uint16_t iid;
    float rating_f;
    uint8_t last1;
} kanon_rec_t;

typedef struct {
    uint16_t uid;
    uint8_t rq;
} user_rq_t;
typedef struct {
    int item_id;
    user_rq_t* ratings;
    int num;
} item_vec_t;

typedef struct {
    uint32_t user_id;
    uint32_t item_id;
    float rating_f;
} test_rec_t;

typedef struct {
    int item_id;
    float rating;
} user_rating_t;

static user_rq_t ratings_buf[MAX_ITEMS][MAX_USERS_PER_ITEM];
static item_vec_t item_vecs[MAX_ITEMS];
static int num_items = 0;

#ifndef MAX_TEST_DATA
#define MAX_TEST_DATA 30000
#endif
static test_rec_t test_data[MAX_TEST_DATA];
static int num_test = 0;
static uint32_t sim_keys_unsorted[MAX_SIM_RESULTS];
static float sim_vals_unsorted[MAX_SIM_RESULTS];
static int num_sim_results = 0;

#define MAX_ITEM_ID14 (1 << 14)
static int item_id_to_index[MAX_ITEM_ID14];

typedef struct {
    uint64_t key;
    float sim;
} nbr_entry_t;

typedef struct {
    int count;
    nbr_entry_t heap[ITEM_TOPK];
} nbr_heap_t;

static nbr_heap_t item_topk_heaps[MAX_ITEMS];
static int item_topk_ready = 0;
static int item_topk_counts[MAX_ITEMS];
static int item_topk_ids[MAX_ITEMS][ITEM_TOPK];
static float item_topk_sims[MAX_ITEMS][ITEM_TOPK];


typedef struct {
    pkt16_t* data;
    int words;
} cached_vec_t;
static cached_vec_t cv_cache[MAX_ITEMS];
static pkt16_t packed_pool[MAX_ITEMS * MAX_USERS_PER_ITEM];

static uint16_t slot_of_arrival[MAX_ITEMS][MAX_USERS_PER_ITEM];
static int item_n[MAX_ITEMS];
static int arrival_cnt[MAX_ITEMS];
static int item_pool_offset[MAX_ITEMS];

static inline float q32_to_float(uint8_t q);
static inline uint8_t float_to_q32(float f);
static void build_topk_lists(void);
static int find_user_rating(const user_rating_t* ratings, int count, int item_id, float* out_rating);
static user_rating_t uidx_rating_pool[MAX_ITEMS * MAX_USERS_PER_ITEM];
static int uidx_offsets[MAX_USERS_TOTAL + 1];
static int inv_index_built = 0;

typedef struct {
    uint16_t mi;
    uint16_t slot;
} user_entry_t;
static user_entry_t uent_pool[MAX_ITEMS * MAX_USERS_PER_ITEM];
static int uent_offsets[MAX_USERS_TOTAL + 1];
static int uent_counts[MAX_USERS_TOTAL];
static int uent_built = 0;

static int cmp_uent_item(const void* a, const void* b) {
    const user_entry_t* x = (const user_entry_t*)a;
    const user_entry_t* y = (const user_entry_t*)b;
    int mx = item_vecs[x->mi].item_id;
    int my = item_vecs[y->mi].item_id;
    if (mx < my) {
        return -1;
    }
    if (mx > my) {
        return 1;
    }
    return 0;
}

static void build_uent_index(void) {
    memset(uent_counts, 0, sizeof(uent_counts));

    for (int i = 0; i < num_items; i++) {
        int n = item_n[i];
        user_rq_t* r = ratings_buf[i];
        for (int j = 0; j < n; j++) {
            uint16_t uid = r[j].uid & (MAX_USERS_TOTAL - 1);
            if (uid < MAX_USERS_TOTAL) {
                uent_counts[uid]++;
            }
        }
    }

    uent_offsets[0] = 0;
    for (int u = 0; u < MAX_USERS_TOTAL; u++) {
        uent_offsets[u + 1] = uent_offsets[u] + uent_counts[u];
        uent_counts[u] = 0;
    }

    for (int i = 0; i < num_items; i++) {
        int n = item_n[i];
        user_rq_t* r = ratings_buf[i];
        for (int j = 0; j < n; j++) {
            uint16_t uid = r[j].uid & (MAX_USERS_TOTAL - 1);
            if (uid >= MAX_USERS_TOTAL) {
                continue;
            }
            int base = uent_offsets[uid];
            int off = uent_counts[uid]++;
            uent_pool[base + off].mi = (uint16_t)i;
            uent_pool[base + off].slot = (uint16_t)j;
        }
    }

    for (int u = 0; u < MAX_USERS_TOTAL; u++) {
        int start = uent_offsets[u];
        int cnt = uent_offsets[u + 1] - start;
        if (cnt > 1) {
            qsort(&uent_pool[start], cnt, sizeof(user_entry_t), cmp_uent_item);
        }
    }

    uent_built = 1;
}

static void build_user_index(void) {
    int write = 0;
    for (int u = 0; u < MAX_USERS_TOTAL; u++) {
        uidx_offsets[u] = write;
        int start = uent_offsets[u];
        int end = uent_offsets[u + 1];
        for (int k = start; k < end; k++) {
            user_entry_t e = uent_pool[k];
            item_vec_t* mv = &item_vecs[e.mi];
            if (mv->num <= 0) {
                continue;
            }
            uidx_rating_pool[write].item_id = mv->item_id;
            uidx_rating_pool[write].rating = q32_to_float(mv->ratings[e.slot].rq);
            write++;
        }
    }
    uidx_offsets[MAX_USERS_TOTAL] = write;

    inv_index_built = 1;
}

#if !PS_ONLY
static pkt16_t vec1_buffer[MAX_PAIRS_PER_CALL * MAX_USERS_PER_ITEM] __attribute__((aligned(64)));
static pkt16_t vec2_buffer[MAX_PAIRS_PER_CALL * MAX_USERS_PER_ITEM] __attribute__((aligned(64)));
static float result_buffer[MAX_PAIRS_PER_CALL] __attribute__((aligned(64)));
static pkt16_t vec1_buffer_b[MAX_PAIRS_PER_CALL * MAX_USERS_PER_ITEM] __attribute__((aligned(64)));
static pkt16_t vec2_buffer_b[MAX_PAIRS_PER_CALL * MAX_USERS_PER_ITEM] __attribute__((aligned(64)));
static float result_buffer_b[MAX_PAIRS_PER_CALL] __attribute__((aligned(64)));
#endif
static int pairs_per_call = MAX_PAIRS_PER_CALL;

#if !PS_ONLY
static XAxiDma dma_kanon;
#if SIM_O2M
static XAxiDma dma_o2m;
#else
static XAxiDma dma_vec1[2];
static XAxiDma dma_vec2[2];
static XAxiDma dma_res[2];
static XCosine_pairwise pairwise_ip[2];
#endif
#endif
static int sim_hw_ready = 0;

static XTime kanon_start, kanon_end;
static double sort_time_total = 0.0;
static double kanon_time_total = 0.0;
static double cos_time_total = 0.0;
static double kanon_time_cur = 0.0;
static double cos_time_current = 0.0;

static double csv_load_time_total = 0.0;
static double dma_init_time_total = 0.0;
static double scatter_time_total = 0.0;
static double prep_time_total = 0.0;
static double scatter_time_cur = 0.0;
static double prep_time_cur = 0.0;
static double icf_time_total = 0.0;
static double rmse_time_total = 0.0;
static double icf_time_current = 0.0;
static double rmse_time_current = 0.0;
static double alloc_time_total = 0.0;

#define ANON_K_SWEEP_LEVELS 64
static double agg_apply_total = 0.0;
static double agg_cosine_total = 0.0;
static double agg_pred_total = 0.0;
static double agg_rmse_total = 0.0;
static double index_time_total = 0.0;
static double index_time_current = 0.0;
static int levels_done = 0;
static double agg_kanon_total = 0.0;
static double agg_scatter_total = 0.0;
static double agg_index_total = 0.0;
static double agg_prep_total = 0.0;
static double topk_time_current = 0.0;
static double topk_time_total = 0.0;
static double agg_topk_total = 0.0;

#define FORCE_INLINE static inline __attribute__((always_inline))

FORCE_INLINE double ticks_sec(XTime ticks) {
    return (double)ticks / XPAR_CPU_TIMESTAMP_CLK_FREQ;
}

FORCE_INLINE void stage_add(XTime t0, XTime t1, double* cur, double* total) {
    *cur = ticks_sec(t1 - t0);
    *total += *cur;
}

static void split_time4(double time_sec, int* int_part, int* frac_part) {
    if (time_sec < 0.0) {
        time_sec = 0.0;
    }
    int ip = (int)time_sec;
    double frac = time_sec - (double)ip;
    int fp = (int)(frac * 10000.0 + 0.5);
    if (fp >= 10000) {
        fp -= 10000;
        ip += 1;
    }
    *int_part = ip;
    *frac_part = fp;
}

static inline void kanon_wr(uint32_t off, uint32_t val) {
    Xil_Out32(KANON_CTRL_BASE + off, val);
}
static inline uint32_t kanon_rd(uint32_t off) {
    return Xil_In32(KANON_CTRL_BASE + off);
}

FORCE_INLINE uint32_t pair_key(int a, int b) {
    int id1 = (a < b) ? a : b;
    int id2 = (a < b) ? b : a;
    if (id1 > 0x3FFF) {
        id1 &= 0x3FFF;
    }
    if (id2 > 0x3FFF) {
        id2 &= 0x3FFF;
    }
    return ((uint32_t)id1 << 14) | (uint32_t)id2;
}

static inline uint8_t float_to_q32(float f) {
    if (f < 0.0f) {
        f = 0.0f;
    }
    if (f > 7.75f) {
        f = 7.75f;
    }
    float s = f * 4.0f;
    int q = (int)(s + 0.5f);
    if (q < 0) {
        q = 0;
    } else if (q > 31) {
        q = 31;
    }
    return (uint8_t)q;
}
static inline float q32_to_float(uint8_t q) {
    return (float)(q & 0x1F) / 4.0f;
}

static uint32_t eval_rand_state = EVAL_RANDOM_SEED;
static inline uint32_t eval_rand_next(void) {
    eval_rand_state = eval_rand_state * 1664525u + 1013904223u;
    return eval_rand_state;
}

#if (EVAL_MODE != EVAL_MODE_USERS)
static void shuffle_rawrecs(raw_rec_t* arr, size_t n) {
    if (!arr || n < 2) {
        return;
    }
    for (size_t i = n - 1; i > 0; --i) {
        size_t j = (size_t)(eval_rand_next() % (uint32_t)(i + 1));
        raw_rec_t tmp = arr[i];
        arr[i] = arr[j];
        arr[j] = tmp;
    }
}
#endif

#define KANON_IID_LSB (KANON_UID_WIDTH)
#define KANON_RQ_LSB (KANON_UID_WIDTH + 14)
#define KANON_LAST_BIT (KANON_UID_WIDTH + 19)
#define KANON_UID_MASK ((((uint32_t)1) << KANON_UID_WIDTH) - 1u)
static inline uint32_t pack_kanon32(uint16_t uid, uint16_t iid, uint8_t rq, uint8_t last1) {
    uint32_t d = 0;
    d |= ((uint32_t)uid & KANON_UID_MASK);
    d |= (uint32_t)(iid & 0x3FFFu) << KANON_IID_LSB;
    d |= (uint32_t)(rq & 0x1Fu) << KANON_RQ_LSB;
    d |= (uint32_t)(last1 ? 1u : 0u) << KANON_LAST_BIT;
    return d;
}
static inline void unpack_kanon32(uint32_t d, kanon_rec_t* o) {
    o->uid_in = (uint16_t)(d & KANON_UID_MASK);
    o->iid = (uint16_t)((d >> KANON_IID_LSB) & 0x3FFFu);
    o->rating_f = q32_to_float((uint8_t)((d >> KANON_RQ_LSB) & 0x1Fu));
    o->last1 = (uint8_t)((d >> KANON_LAST_BIT) & 0x1u);
}

#ifndef PACK16_UID_MAX
#define PACK16_UID_MAX 610
#endif
#define COSINE_UID_MASK ((pkt16_t)((((pkt16_t)1) << COSINE_UID_BITS) - 1))
static inline pkt16_t pack16_uid_rq(uint16_t uid_in, uint8_t rq, uint8_t last1) {
    uint16_t uid = uid_in ? uid_in : 1;
    if (uid > PACK16_UID_MAX) {
        uid = PACK16_UID_MAX;
    }
    return (pkt16_t)(((pkt16_t)(last1 ? 1u : 0u) << (5 + COSINE_UID_BITS)) |
        (pkt16_t)(((pkt16_t)uid & COSINE_UID_MASK) << 5) | (pkt16_t)(rq & 0x1Fu));
}

#if PS_ONLY
FORCE_INLINE void print_ps_banner(void) {
    xil_printf("========================================\r\n");
    xil_printf("PS-ONLY VERSION (No PL Hardware Acceleration)\r\n");
    xil_printf("========================================\r\n\r\n");
}
#endif

FORCE_INLINE pkt32_t* align64(void* p) {
    return (pkt32_t*)(((uintptr_t)p + 63u) & ~((uintptr_t)63u));
}

static int count_csv(const char* path, size_t* out_total) {
    FATFS fs;
    FIL fp;
    FRESULT fr;
    char line[256];
    *out_total = 0;
    fr = f_mount(&fs, "0:", 1);
    if (fr != FR_OK) {
        xil_printf("f_mount=%d\r\n", fr);
        return -1;
    }
    fr = f_open(&fp, path, FA_READ);
    if (fr != FR_OK) {
        xil_printf("f_open=%d\r\n", fr);
        return -1;
    }
    if (!f_gets(line, sizeof(line), &fp)) {
        f_close(&fp);
        return -1;
    }
    size_t n = 0;
    while (f_gets(line, sizeof(line), &fp)) {
        n++;
    }
    f_close(&fp);
    *out_total = n;
    return 0;
}

static int load_test_data(const char* path) {
    XTime test_load_start, test_load_end;
    XTime_GetTime(&test_load_start);

    FATFS fs;
    FIL fp;
    FRESULT fr;
    char line[256];
    fr = f_mount(&fs, "0:", 1);
    if (fr != FR_OK) {
        xil_printf("test f_mount=%d\r\n", fr);
        return -1;
    }
    fr = f_open(&fp, path, FA_READ);
    if (fr != FR_OK) {
        xil_printf("test f_open=%d\r\n", fr);
        return -1;
    }

    if (!f_gets(line, sizeof(line), &fp)) {
        f_close(&fp);
        return -1;
    }

    num_test = 0;
    while (num_test < MAX_TEST_DATA && f_gets(line, sizeof(line), &fp)) {
        char* p = line;
        char* e;
        long uid = strtol(p, &e, 10);
        if (*e != ',') {
            continue;
        }
        p = e + 1;
        long iid = strtol(p, &e, 10);
        if (*e != ',') {
            continue;
        }
        p = e + 1;
        float rf = strtof(p, &e);

        test_data[num_test].user_id = (uint32_t)uid;
        test_data[num_test].item_id = (uint32_t)iid;
        test_data[num_test].rating_f = rf;
        num_test++;
    }
    f_close(&fp);

    XTime_GetTime(&test_load_end);
    csv_load_time_total += ticks_sec(test_load_end - test_load_start);

    return 0;
}

static int load_train_data_raw(raw_rec_t** out_arr, size_t* out_N) {
    *out_arr = NULL;
    *out_N = 0;

    XTime csv_start, csv_end;
    XTime_GetTime(&csv_start);

    size_t total = 0;
    if (count_csv(TRAIN_CSV_PATH, &total) != 0 || total == 0) {
        xil_printf("Train CSV count failed\r\n");
        return -1;
    }
    size_t N = (total > N_CAP) ? N_CAP : total;
    raw_rec_t* arr = (raw_rec_t*)malloc(sizeof(raw_rec_t) * N);
    if (!arr) {
        xil_printf("malloc train arr %luB failed\r\n", (unsigned long)(sizeof(raw_rec_t) * N));
        return -1;
    }

    FATFS fs;
    FIL fp;
    FRESULT fr;
    char line[256];
    fr = f_mount(&fs, "0:", 1);
    if (fr != FR_OK) {
        xil_printf("train f_mount=%d\r\n", fr);
        free(arr);
        return -1;
    }
    fr = f_open(&fp, TRAIN_CSV_PATH, FA_READ);
    if (fr != FR_OK) {
        xil_printf("train f_open=%d\r\n", fr);
        free(arr);
        return -1;
    }

    if (!f_gets(line, sizeof(line), &fp)) {
        f_close(&fp);
        free(arr);
        return -1;
    }

    size_t n = 0;
    while (n < N && f_gets(line, sizeof(line), &fp)) {
        char* p = line;
        char* e;
        long uid = strtol(p, &e, 10);
        if (*e != ',') {
            continue;
        }
        p = e + 1;
        long iid = strtol(p, &e, 10);
        if (*e != ',') {
            continue;
        }
        p = e + 1;
        float rf = strtof(p, &e);
        arr[n].user_id = (uint32_t)uid;
        arr[n].item_id = (uint32_t)iid;
        arr[n].rating_f = rf;
        arr[n].rating_q = float_to_q32(rf);
        n++;
    }
    f_close(&fp);

    XTime_GetTime(&csv_end);
    csv_load_time_total += ticks_sec(csv_end - csv_start);

    *out_arr = arr;
    *out_N = n;
    return 0;
}

static int cmp_raw(const void* a, const void* b) {
    const raw_rec_t* x = (const raw_rec_t*)a;
    const raw_rec_t* y = (const raw_rec_t*)b;
    if (x->item_id != y->item_id) {
        return (x->item_id < y->item_id) ? -1 : 1;
    }
    if (x->rating_f != y->rating_f) {
        return (x->rating_f < y->rating_f) ? -1 : 1;
    }
    if (x->user_id != y->user_id) {
        return (x->user_id < y->user_id) ? -1 : 1;
    }
    return 0;
}

#if !PS_ONLY
FORCE_INLINE void dma_irq_off(XAxiDma* dma) {
    XAxiDma_IntrDisable(dma, XAXIDMA_IRQ_ALL_MASK, XAXIDMA_DMA_TO_DEVICE);
    XAxiDma_IntrDisable(dma, XAXIDMA_IRQ_ALL_MASK, XAXIDMA_DEVICE_TO_DMA);
}
#endif

static int init_dma_all(void) {
    XTime dma_start, dma_end;
    XTime_GetTime(&dma_start);

#if !PS_ONLY
    XAxiDma_Config* c;
    c = XAxiDma_LookupConfig(DMA_KANON_ID);
    if (!c) {
        return -1;
    }
    if (XAxiDma_CfgInitialize(&dma_kanon, c) != XST_SUCCESS) {
        return -1;
    }
    if (XAxiDma_HasSg(&dma_kanon)) {
        xil_printf("k-anonymization DMA is SG!\r\n");
        return -1;
    }

    dma_irq_off(&dma_kanon);
#endif

    XTime_GetTime(&dma_end);
    dma_init_time_total += ticks_sec(dma_end - dma_start);

    return 0;
}

static int init_sim_hw(void) {
    if (sim_hw_ready) {
        return 0;
    }

#if SIM_O2M
    {
        XAxiDma_Config* ocfg = XAxiDma_LookupConfig(O2M_DMA_ID);
        if (!ocfg) {
            xil_printf("DMA o2m cfg fail\r\n");
            return -1;
        }
        if (XAxiDma_CfgInitialize(&dma_o2m, ocfg) != XST_SUCCESS) {
            xil_printf("DMA o2m init fail\r\n");
            return -1;
        }
        if (XAxiDma_HasSg(&dma_o2m)) {
            xil_printf("o2m DMA is SG!\r\n");
            return -1;
        }
        dma_irq_off(&dma_o2m);
        Xil_Out32(O2M_IP_BASE + 0x04u, 0u);
        (void)Xil_In32(O2M_IP_BASE + 0x00u);
    }
#elif !PS_ONLY
    XAxiDma_Config* cfg;

    cfg = XAxiDma_LookupConfig(DMA_VEC1_0_ID);
    if (!cfg) {
        xil_printf("DMA v1_0 cfg fail\r\n");
        return -1;
    }
    if (XAxiDma_CfgInitialize(&dma_vec1[0], cfg) != XST_SUCCESS) {
        xil_printf("DMA v1_0 init fail\r\n");
        return -1;
    }

    cfg = XAxiDma_LookupConfig(DMA_VEC2_0_ID);
    if (!cfg) {
        xil_printf("DMA v2_0 cfg fail\r\n");
        return -1;
    }
    if (XAxiDma_CfgInitialize(&dma_vec2[0], cfg) != XST_SUCCESS) {
        xil_printf("DMA v2_0 init fail\r\n");
        return -1;
    }

    cfg = XAxiDma_LookupConfig(DMA_RES_0_ID);
    if (!cfg) {
        xil_printf("DMA r_0 cfg fail\r\n");
        return -1;
    }
    if (XAxiDma_CfgInitialize(&dma_res[0], cfg) != XST_SUCCESS) {
        xil_printf("DMA r_0 init fail\r\n");
        return -1;
    }

    cfg = XAxiDma_LookupConfig(DMA_VEC1_1_ID);
    if (!cfg) {
        xil_printf("DMA v1_1 cfg fail\r\n");
        return -1;
    }
    if (XAxiDma_CfgInitialize(&dma_vec1[1], cfg) != XST_SUCCESS) {
        xil_printf("DMA v1_1 init fail\r\n");
        return -1;
    }

    cfg = XAxiDma_LookupConfig(DMA_VEC2_1_ID);
    if (!cfg) {
        xil_printf("DMA v2_1 cfg fail\r\n");
        return -1;
    }
    if (XAxiDma_CfgInitialize(&dma_vec2[1], cfg) != XST_SUCCESS) {
        xil_printf("DMA v2_1 init fail\r\n");
        return -1;
    }

    cfg = XAxiDma_LookupConfig(DMA_RES_1_ID);
    if (!cfg) {
        xil_printf("DMA r_1 cfg fail\r\n");
        return -1;
    }
    if (XAxiDma_CfgInitialize(&dma_res[1], cfg) != XST_SUCCESS) {
        xil_printf("DMA r_1 init fail\r\n");
        return -1;
    }

    if (XCosine_pairwise_Initialize(&pairwise_ip[0], IP_0_ID) != XST_SUCCESS) {
        xil_printf("IP0 init fail\r\n");
        return -1;
    }
    if (XCosine_pairwise_Initialize(&pairwise_ip[1], IP_1_ID) != XST_SUCCESS) {
        xil_printf("IP1 init fail\r\n");
        return -1;
    }

    XAxiDma_IntrDisable(&dma_vec1[0], XAXIDMA_IRQ_ALL_MASK, XAXIDMA_DMA_TO_DEVICE);
    XAxiDma_IntrDisable(&dma_vec2[0], XAXIDMA_IRQ_ALL_MASK, XAXIDMA_DMA_TO_DEVICE);
    XAxiDma_IntrDisable(&dma_res[0], XAXIDMA_IRQ_ALL_MASK, XAXIDMA_DEVICE_TO_DMA);
    XAxiDma_IntrDisable(&dma_vec1[1], XAXIDMA_IRQ_ALL_MASK, XAXIDMA_DMA_TO_DEVICE);
    XAxiDma_IntrDisable(&dma_vec2[1], XAXIDMA_IRQ_ALL_MASK, XAXIDMA_DMA_TO_DEVICE);
    XAxiDma_IntrDisable(&dma_res[1], XAXIDMA_IRQ_ALL_MASK, XAXIDMA_DEVICE_TO_DMA);
#endif

    sim_hw_ready = 1;
    return 0;
}

static int kanon_tx_ready = 0;
#if PS_ONLY
FORCE_INLINE uint8_t block_rep(uint32_t r0, uint32_t r1) {
    return (uint8_t)((r0 + r1) >> 1);
}

FORCE_INLINE size_t kanon_emit(
    pkt32_t* rx32, size_t out, const raw_rec_t* src, size_t from, size_t n, uint16_t iid, uint8_t rep) {
    for (size_t k = 0; k < n; k++) {
        uint16_t uid = (uint16_t)(src[from + k].user_id & KANON_UID_MASK);
        rx32[out++] = pack_kanon32(uid, iid, rep, 0);
    }
    return out;
}
#endif

static int run_kanon(const raw_rec_t* src, size_t N, int anon_k, pkt32_t* tx32, pkt32_t* rx32) {
    XTime_GetTime(&kanon_start);

#if !PS_ONLY
    if (!kanon_tx_ready) {
        for (size_t i = 0; i < N; i++) {
            uint16_t uid_in = (uint16_t)(src[i].user_id & KANON_UID_MASK);
            uint16_t iid = (uint16_t)(src[i].item_id & 0x3FFFu);
            uint8_t rq = (uint8_t)(src[i].rating_q & 0x1Fu);
            uint8_t last = (i + 1 == N) ? 1 : 0;
            tx32[i] = pack_kanon32(uid_in, iid, rq, last);
        }
        Xil_DCacheFlushRange((UINTPTR)tx32, N * sizeof(pkt32_t));
        kanon_tx_ready = 1;
    }
    size_t rx_words = N + 1;

    Xil_DCacheInvalidateRange((UINTPTR)rx32, rx_words * sizeof(pkt32_t));

    int st;
    st = XAxiDma_SimpleTransfer(&dma_kanon, (UINTPTR)rx32, (u32)(rx_words * sizeof(pkt32_t)), XAXIDMA_DEVICE_TO_DMA);
    if (st != XST_SUCCESS) {
        xil_printf("k-anonymization S2MM start err=%d\r\n", st);
        return -1;
    }
    st = XAxiDma_SimpleTransfer(&dma_kanon, (UINTPTR)tx32, (u32)(N * sizeof(pkt32_t)), XAXIDMA_DMA_TO_DEVICE);
    if (st != XST_SUCCESS) {
        xil_printf("k-anonymization MM2S start err=%d\r\n", st);
        return -1;
    }

    kanon_wr(REG_K_PARAM, (uint32_t)anon_k);
    kanon_wr(REG_AP_CTRL, 0x01u);

    while (XAxiDma_Busy(&dma_kanon, XAXIDMA_DMA_TO_DEVICE)) {
    }
    while (XAxiDma_Busy(&dma_kanon, XAXIDMA_DEVICE_TO_DMA)) {
    }
    Xil_DCacheInvalidateRange((UINTPTR)rx32, rx_words * sizeof(pkt32_t));
#else
    (void)tx32;
    {
        size_t out = 0;
        size_t i = 0;
        while (i < N) {
            uint16_t iid = (uint16_t)(src[i].item_id & 0x3FFFu);
            size_t start = i;
            while (i < N && (uint16_t)(src[i].item_id & 0x3FFFu) == iid) {
                i++;
            }
            size_t n_m = i - start;

            size_t seg_start = 0, seg_len = 0;
            size_t pos = start;
            while (pos + (size_t)anon_k <= start + n_m) {
                if (seg_len > 0) {
                    uint32_t r0 = src[seg_start].rating_q;
                    uint32_t r1 = src[seg_start + seg_len - 1].rating_q;
                    uint8_t rep = block_rep(r0, r1);
                    out = kanon_emit(rx32, out, src, seg_start, seg_len, iid, rep);
                }
                seg_start = pos;
                seg_len = (size_t)anon_k;
                pos += (size_t)anon_k;
            }
            size_t rem = (start + n_m) - pos;
            if (seg_len > 0) {
                uint32_t r0 = src[seg_start].rating_q;
                uint32_t r1 = (rem > 0) ? src[pos + rem - 1].rating_q : src[seg_start + seg_len - 1].rating_q;
                uint8_t rep = block_rep(r0, r1);
                out = kanon_emit(rx32, out, src, seg_start, seg_len, iid, rep);
                out = kanon_emit(rx32, out, src, pos, rem, iid, rep);
            }
        }
        rx32[out] = pack_kanon32(0, 0, 0, 1);
    }
#endif

    XTime_GetTime(&kanon_end);
    stage_add(kanon_start, kanon_end, &kanon_time_cur, &kanon_time_total);

    return 0;
}

static int build_invariant(const raw_rec_t* recs, size_t N) {
    num_items = 0;
    memset(item_id_to_index, 0xFF, sizeof(item_id_to_index));

    static int cnt[MAX_USERS_TOTAL];
    static int pos[MAX_USERS_TOTAL];

    size_t idx = 0;
    int pool_cursor = 0;
    while (idx < N) {
        if (num_items >= MAX_ITEMS) {
            break;
        }

        uint16_t iid = (uint16_t)(recs[idx].item_id & 0x3FFFu);
        size_t start = idx;
        while (idx < N && (uint16_t)(recs[idx].item_id & 0x3FFFu) == iid) {
            idx++;
        }
        size_t n_m_full = idx - start;
        size_t n_m = (n_m_full > (size_t)MAX_USERS_PER_ITEM) ? (size_t)MAX_USERS_PER_ITEM : n_m_full;

        int mi = num_items++;
        item_vecs[mi].item_id = (int)iid;
        item_vecs[mi].ratings = ratings_buf[mi];
        item_vecs[mi].num = 0;
        item_id_to_index[iid] = mi;
        item_n[mi] = (int)n_m;
        item_pool_offset[mi] = pool_cursor;

        memset(cnt, 0, sizeof(cnt));
        for (size_t a = 0; a < n_m; a++) {
            uint16_t uid = (uint16_t)(recs[start + a].user_id & (MAX_USERS_TOTAL - 1));
            cnt[uid]++;
        }
        int s = 0;
        for (int u = 0; u < MAX_USERS_TOTAL; u++) {
            int c = cnt[u];
            pos[u] = s;
            s += c;
        }
        for (size_t a = 0; a < n_m; a++) {
            uint16_t uid = (uint16_t)(recs[start + a].user_id & (MAX_USERS_TOTAL - 1));
            int slot = pos[uid]++;
            slot_of_arrival[mi][a] = (uint16_t)slot;
            ratings_buf[mi][slot].uid = uid;
            ratings_buf[mi][slot].rq = 0;
        }

        for (size_t slot = 0; slot < n_m; slot++) {
            uint8_t last = (slot + 1 == n_m) ? 1 : 0;
            uint16_t uid = ratings_buf[mi][slot].uid;
            packed_pool[pool_cursor + (int)slot] = pack16_uid_rq(uid, 0, last);
        }
        cv_cache[mi].data = &packed_pool[pool_cursor];
        cv_cache[mi].words = (int)n_m;
        pool_cursor += (int)n_m;
    }

    return (N == 0) ? -1 : 0;
}

static int scatter_item_vecs(const pkt32_t* rx32, size_t N_plus1, int anon_k) {
    XTime scatter_start, scatter_end;
    XTime_GetTime(&scatter_start);

    (void)anon_k;

    for (int i = 0; i < num_items; i++) {
        arrival_cnt[i] = 0;
        item_vecs[i].num = 0;
    }

    for (size_t i = 0; i < N_plus1; i++) {
        uint32_t raw = rx32[i];
        kanon_rec_t o;
        unpack_kanon32(raw, &o);
        if (o.last1) {
            break;
        }
        int mi = (o.iid < MAX_ITEM_ID14) ? item_id_to_index[o.iid] : -1;
        if (mi < 0) {
            continue;
        }
        int t = arrival_cnt[mi]++;
        if (t >= item_n[mi]) {
            continue;
        }
        int slot = slot_of_arrival[mi][t];
        item_vecs[mi].ratings[slot].rq = (uint8_t)((raw >> KANON_RQ_LSB) & 0x1Fu);
        item_vecs[mi].num = arrival_cnt[mi];
    }

    XTime_GetTime(&scatter_end);
    stage_add(scatter_start, scatter_end, &scatter_time_cur, &scatter_time_total);

    return 0;
}

static void preprocess_items(void) {
    XTime preprocess_start, preprocess_end;
    XTime_GetTime(&preprocess_start);

    for (int i = 0; i < num_items; i++) {
        item_vec_t* mv = &item_vecs[i];
        if (mv->num <= 0) {
            continue;
        }
        pkt16_t* p = &packed_pool[item_pool_offset[i]];
        for (int j = 0; j < mv->num; j++) {
            p[j] = (pkt16_t)((p[j] & (pkt16_t) ~(pkt16_t)0x1Fu) | (pkt16_t)(mv->ratings[j].rq & 0x1Fu));
        }
    }

    XTime_GetTime(&preprocess_end);
    stage_add(preprocess_start, preprocess_end, &prep_time_cur, &prep_time_total);
}

#ifdef PS_MULTICORE
#define MC_NCORES 4
#define MC_MAGIC 0x4D43434Fu
#define MC_CB_ADDR 0x7DF00000UL
#define MC_STK_BASE 0x7E000000UL

typedef struct {
    volatile uint32_t magic;
    uint32_t pad0[15];
    volatile uint32_t seq;
    uint32_t pad1[15];
    void (*volatile fn)(int core, void* arg);
    void* volatile arg;
    uint32_t pad2[12];
    volatile uint32_t counter;
    uint32_t pad3[15];
    volatile uint32_t alive[MC_NCORES][16];
    volatile uint32_t done[MC_NCORES][16];
} mc_cb_t;
#define MC_CB ((mc_cb_t*)MC_CB_ADDR)

static int mc_ncores = 1;
static uint32_t mc_seq_local = 0;

__asm__(".section .text.mc_entry,\"ax\"\n"
        ".global mc_entry\n"
        "mc_entry:\n"
        "   msr   DAIFSet, #0xf\n"
        "   mrs   x19, MPIDR_EL1\n"
        "   and   x19, x19, #0xff\n"
        "   ldr   x1, =_vector_table\n"
        "   msr   VBAR_EL3, x1\n"
        "   msr   CPTR_EL3, xzr\n"
        "   mov   x1, #0xC0E\n"
        "   msr   SCR_EL3, x1\n"
        "   ldr   x0, =0x80CA000\n"
        "   msr   S3_1_C15_C2_0, x0\n"
        "   mrs   x0, S3_1_c15_c2_1\n"
        "   orr   x0, x0, #(1 << 6)\n"
        "   msr   S3_1_c15_c2_1, x0\n"
        "   isb\n"
        "   tlbi  ALLE3\n"
        "   ic    IALLU\n"
        "   msr   CSSELR_EL1, xzr\n"
        "   isb\n"
        "   mrs   x4, CCSIDR_EL1\n"
        "   ubfx  w3, w4, #0, #3\n"
        "   add   w3, w3, #4\n"
        "   ubfx  w5, w4, #13, #15\n"
        "   ubfx  w4, w4, #3, #10\n"
        "   clz   w6, w4\n"
        "1: mov   w8, w4\n"
        "2: lsl   w9, w8, w6\n"
        "   lsl   w10, w5, w3\n"
        "   orr   w9, w9, w10\n"
        "   dc    isw, x9\n"
        "   subs  w8, w8, #1\n"
        "   b.ge  2b\n"
        "   subs  w5, w5, #1\n"
        "   b.ge  1b\n"
        "   dsb   sy\n"
        "   isb\n"
        "   ldr   x1, =MMUTableL0\n"
        "   msr   TTBR0_EL3, x1\n"
        "   ldr   x1, =0x000000BB0400FF44\n"
        "   msr   MAIR_EL3, x1\n"
        "   ldr   x1, =0x80823518\n"
        "   msr   TCR_EL3, x1\n"
        "   isb\n"
        "   mov   x1, #0\n"
        "   orr   x1, x1, #(1 << 12)\n"
        "   orr   x1, x1, #(1 << 3)\n"
        "   orr   x1, x1, #(1 << 2)\n"
        "   orr   x1, x1, #(1 << 0)\n"
        "   msr   SCTLR_EL3, x1\n"
        "   dsb   sy\n"
        "   isb\n"
        "   ldr   x1, =0x7E000000\n"
        "   add   x2, x19, #1\n"
        "   lsl   x2, x2, #20\n"
        "   add   x1, x1, x2\n"
        "   mov   sp, x1\n"
        "   mov   x0, x19\n"
        "   bl    mc_worker_main\n"
        "3: wfe\n"
        "   b     3b\n"
        ".text\n");

__attribute__((used, noreturn)) void mc_worker_main(uint64_t core) {
    mc_cb_t* cb = MC_CB;
    uint32_t seen = 0;
    while (__atomic_load_n(&cb->magic, __ATOMIC_ACQUIRE) != MC_MAGIC) {
        __asm__ volatile("yield");
    }
    __atomic_store_n(&cb->alive[core][0], 1u, __ATOMIC_RELEASE);
    for (;;) {
        uint32_t s;
        while ((s = __atomic_load_n(&cb->seq, __ATOMIC_ACQUIRE)) == seen) {
            __asm__ volatile("yield");
        }
        seen = s;
        cb->fn((int)core, cb->arg);
        __atomic_store_n(&cb->done[core][0], s, __ATOMIC_RELEASE);
    }
}

static void mc_master_init(void) {
    mc_cb_t* cb = MC_CB;
    __atomic_store_n(&cb->magic, MC_MAGIC, __ATOMIC_RELEASE);
    XTime t0, t;
    XTime_GetTime(&t0);
    int alive = 1;
    for (;;) {
        alive = 1;
        for (int c = 1; c < MC_NCORES; c++) {
            if (__atomic_load_n(&cb->alive[c][0], __ATOMIC_ACQUIRE) == 1u) {
                alive++;
            }
        }
        if (alive == MC_NCORES) {
            break;
        }
        XTime_GetTime(&t);
        if (ticks_sec(t - t0) > 30.0) {
            break;
        }
    }
    mc_ncores = (alive == MC_NCORES) ? MC_NCORES : 1;
    xil_printf("MC: cores alive=%d, using %d core(s)\r\n", alive, mc_ncores);
}

static void mc_run(void (*fn)(int, void*), void* arg) {
    mc_cb_t* cb = MC_CB;
    if (mc_ncores == 1) {
        cb->counter = 0;
        fn(0, arg);
        return;
    }
    cb->fn = fn;
    cb->arg = arg;
    __atomic_store_n(&cb->counter, 0u, __ATOMIC_RELAXED);
    uint32_t s = ++mc_seq_local;
    __atomic_store_n(&cb->seq, s, __ATOMIC_RELEASE);
    fn(0, arg);
    for (int c = 1; c < mc_ncores; c++) {
        while (__atomic_load_n(&cb->done[c][0], __ATOMIC_ACQUIRE) != s) {
            __asm__ volatile("yield");
        }
    }
}
static inline uint32_t mc_take(uint32_t chunk) {
    return __atomic_fetch_add(&MC_CB->counter, chunk, __ATOMIC_RELAXED);
}
#endif

FORCE_INLINE void clear_topk_counts(void) {
    for (int i = 0; i < num_items; i++) {
        item_topk_counts[i] = 0;
    }
}

static inline void neighbor_heap_swap(nbr_entry_t* a, nbr_entry_t* b) {
    nbr_entry_t tmp = *a;
    *a = *b;
    *b = tmp;
}

static void neighbor_heap_push(nbr_heap_t* heap, int neighbor_id, float sim) {
    float abs_sim = fabsf(sim);
    if (abs_sim == 0.0f || !isfinite(sim)) {
        return;
    }
    uint32_t bits;
    memcpy(&bits, &abs_sim, sizeof(bits));
    const uint64_t key = ((uint64_t)bits << 32) | (uint64_t)(~(uint32_t)neighbor_id);

    if (heap->count < ITEM_TOPK) {
        int idx = heap->count++;
        heap->heap[idx].key = key;
        heap->heap[idx].sim = sim;
        while (idx > 0) {
            int parent = (idx - 1) >> 1;
            if (heap->heap[parent].key <= key) {
                break;
            }
            neighbor_heap_swap(&heap->heap[parent], &heap->heap[idx]);
            idx = parent;
        }
    } else if (key > heap->heap[0].key) {
        heap->heap[0].key = key;
        heap->heap[0].sim = sim;
        int idx = 0;
        while (1) {
            int left = (idx << 1) + 1;
            if (left >= heap->count) {
                break;
            }
            int right = left + 1;
            int smallest = left;
            if (right < heap->count && heap->heap[right].key < heap->heap[left].key) {
                smallest = right;
            }
            if (heap->heap[idx].key <= heap->heap[smallest].key) {
                break;
            }
            neighbor_heap_swap(&heap->heap[idx], &heap->heap[smallest]);
            idx = smallest;
        }
    }
}

static void heap_export_sorted(int i) {
    nbr_heap_t* heap = &item_topk_heaps[i];
    int n = heap->count;
    item_topk_counts[i] = n;
    nbr_entry_t* h = heap->heap;
    for (int j = n - 1; j >= 0; j--) {
        item_topk_ids[i][j] = (int)(~(uint32_t)h[0].key);
        item_topk_sims[i][j] = h[0].sim;
        nbr_entry_t last = h[--n];
        if (n == 0) {
            break;
        }
        int idx = 0;
        while (1) {
            int left = (idx << 1) + 1;
            if (left >= n) {
                break;
            }
            int right = left + 1;
            int smallest = left;
            if (right < n && h[right].key < h[left].key) {
                smallest = right;
            }
            if (last.key <= h[smallest].key) {
                break;
            }
            h[idx] = h[smallest];
            idx = smallest;
        }
        h[idx] = last;
    }
}

#if defined(PS_MULTICORE) && !SIM_O2M_TOPK && !SW_INVIDX
static void mc_topk_job(int core, void* arg) {
    (void)arg;
    const int n = num_items;
    const int nc = mc_ncores;
    const int lo = (int)(((long long)n * core) / nc);
    const int hi = (int)(((long long)n * (core + 1)) / nc);
    for (int idx = 0; idx < num_sim_results; idx++) {
        uint32_t key = sim_keys_unsorted[idx];
        int id1 = (int)((key >> 14) & 0x3FFFu);
        int id2 = (int)(key & 0x3FFFu);
        int m1 = item_id_to_index[id1];
        int m2 = item_id_to_index[id2];
        if (m1 >= lo && m1 < hi) {
            neighbor_heap_push(&item_topk_heaps[m1], id2, sim_vals_unsorted[idx]);
        }
        if (m2 >= lo && m2 < hi) {
            neighbor_heap_push(&item_topk_heaps[m2], id1, sim_vals_unsorted[idx]);
        }
    }
    for (int i = lo; i < hi; i++) {
        heap_export_sorted(i);
    }
}
#endif

static void build_topk_lists(void) {
#if SW_INVIDX || SIM_O2M_TOPK
    item_topk_ready = 1;
    return;
#else
    XTime topk_start, topk_end;
    XTime_GetTime(&topk_start);

    item_topk_ready = 0;
    for (int i = 0; i < num_items; i++) {
        item_topk_heaps[i].count = 0;
        item_topk_counts[i] = 0;
    }

#ifdef PS_MULTICORE
    mc_run(mc_topk_job, NULL);
#else
    for (int idx = 0; idx < num_sim_results; idx++) {
        uint32_t key = sim_keys_unsorted[idx];
        int id1 = (int)((key >> 14) & 0x3FFFu);
        int id2 = (int)(key & 0x3FFFu);
        float sim = sim_vals_unsorted[idx];

        int item_idx1 = (id1 >= 0 && id1 < MAX_ITEM_ID14) ? item_id_to_index[id1] : -1;
        int item_idx2 = (id2 >= 0 && id2 < MAX_ITEM_ID14) ? item_id_to_index[id2] : -1;

        if (item_idx1 >= 0) {
            neighbor_heap_push(&item_topk_heaps[item_idx1], id2, sim);
        }
        if (item_idx2 >= 0) {
            neighbor_heap_push(&item_topk_heaps[item_idx2], id1, sim);
        }
    }

    for (int i = 0; i < num_items; i++) {
        heap_export_sorted(i);
    }

#endif

    item_topk_ready = 1;

    XTime_GetTime(&topk_end);
    topk_time_current += ticks_sec(topk_end - topk_start);
    topk_time_total += ticks_sec(topk_end - topk_start);
#endif
}

typedef struct {
    int m1_idx, m2_idx, m1_id, m2_id;
} pair_info_t;


typedef struct {
    int idx;
    int count;
} item_count_t;
static int cmp_item_cnt_desc(const void* a, const void* b) {
    const item_count_t* x = (const item_count_t*)a;
    const item_count_t* y = (const item_count_t*)b;
    return y->count - x->count;
}

static void advance_pair(int* vi_p, int* vj_p, int num_valid) {
    int vi = *vi_p, vj = *vj_p;

    for (;;) {
        if (vi >= num_valid - 1) {
            *vi_p = num_valid;
            *vj_p = num_valid + 1;
            return;
        }

        vj++;
        if (vj < num_valid) {
            *vi_p = vi;
            *vj_p = vj;
            return;
        }
        vi++;
        vj = vi;
    }
}

#if !PS_ONLY
static pkt16_t prefetch_vec1[MAX_PAIRS_PER_CALL * MAX_USERS_PER_ITEM] __attribute__((aligned(64)));
static pkt16_t prefetch_vec2[MAX_PAIRS_PER_CALL * MAX_USERS_PER_ITEM] __attribute__((aligned(64)));
static pair_info_t prefetch_P[MAX_PAIRS_PER_CALL];
static int prefetch_total_v1 = 0;
static int prefetch_total_v2 = 0;
static int prefetch_take = 0;
#endif
static int prefetch_ready = 0;

#if !PS_ONLY
static void prepare_next_call(
    const int* valid_items, int num_valid, int* vi_cur, int* vj_cur, int total_pairs, int processed) {
    if (prefetch_ready) {
        return;
    }
    if (processed >= total_pairs) {
        return;
    }

    int remain = total_pairs - processed;
    int take = (remain > pairs_per_call) ? pairs_per_call : remain;

    int total_v1 = 0, total_v2 = 0;
    pkt16_t* v1 = prefetch_vec1;
    pkt16_t* v2 = prefetch_vec2;

    int vi = *vi_cur, vj = *vj_cur;
    for (int b = 0; b < take; b++) {
        int i = valid_items[vi], j = valid_items[vj];
        prefetch_P[b].m1_idx = i;
        prefetch_P[b].m2_idx = j;
        prefetch_P[b].m1_id = item_vecs[i].item_id;
        prefetch_P[b].m2_id = item_vecs[j].item_id;
        int w1 = cv_cache[i].words, w2 = cv_cache[j].words;
        memcpy(v1, cv_cache[i].data, sizeof(pkt16_t) * (size_t)w1);
        v1 += w1;
        total_v1 += w1;
        memcpy(v2, cv_cache[j].data, sizeof(pkt16_t) * (size_t)w2);
        v2 += w2;
        total_v2 += w2;
        advance_pair(&vi, &vj, num_valid);
    }

    Xil_DCacheFlushRange((UINTPTR)prefetch_vec1, total_v1 * sizeof(pkt16_t));
    Xil_DCacheFlushRange((UINTPTR)prefetch_vec2, total_v2 * sizeof(pkt16_t));

    *vi_cur = vi;
    *vj_cur = vj;
    prefetch_total_v1 = total_v1;
    prefetch_total_v2 = total_v2;
    prefetch_take = take;
    prefetch_ready = 1;
}
#endif

#if SIM_PROFILE
static int prof_anon_k = 0;
static XTime o2m_p_layout, o2m_p_submit, o2m_p_post, o2m_p_wait;
static long long o2m_p_calls, o2m_p_words;
#define O2M_PT(v) \
    XTime v; \
    XTime_GetTime(&v)
#define O2M_ACC(acc, a, b) ((acc) += (b) - (a))
static XTime prof_total_saved;
FORCE_INLINE void prof_reset(void) {
    o2m_p_layout = o2m_p_submit = o2m_p_post = o2m_p_wait = 0;
    o2m_p_calls = o2m_p_words = 0;
}
static void prof_print(XTime total) {
    int a, b, c, d, e, f, g, h, i2, j2;
    split_time4(ticks_sec(total), &a, &b);
    split_time4(ticks_sec(o2m_p_layout), &c, &d);
    split_time4(ticks_sec(o2m_p_submit), &e, &f);
    split_time4(ticks_sec(o2m_p_post), &g, &h);
    split_time4(ticks_sec(o2m_p_wait), &i2, &j2);
    xil_printf("SIMPROF k=%d total=%d.%04d layout=%d.%04d submit=%d.%04d post=%d.%04d wait=%d.%04d calls=%d words=%d "
               "results=%d\r\n",
        prof_anon_k, a, b, c, d, e, f, g, h, i2, j2, (int)o2m_p_calls, (int)o2m_p_words, num_sim_results);
}
#else
#define O2M_PT(v)
#define O2M_ACC(acc, a, b)
FORCE_INLINE void prof_reset(void) {
}
#endif

#if SIM_O2M || SW_O2M
static inline void o2m_store(int ma, int mb, float sim) {
    if (sim == 0.0f || num_sim_results >= MAX_SIM_RESULTS) {
        return;
    }
    sim_keys_unsorted[num_sim_results] = pair_key(ma, mb);
    sim_vals_unsorted[num_sim_results] = sim;
    num_sim_results++;
}
#endif

#if SIM_O2M
#if SIM_O2M_WIDE
#define WIDE_LANES ((int)(16 / sizeof(pkt16_t)))
#if SIM_O2M_TOPK
#define TOPK_RES_WORDS ((TOPK_P) * ((((MAX_USERS_PER_ITEM) + 16 + 15) / 16) * 16))
static pkt16_t o2m_pool_mem[TOPK_RES_WORDS + MAX_ITEMS * MAX_USERS_PER_ITEM + (16 / sizeof(pkt16_t) - 1) * MAX_ITEMS]
    __attribute__((aligned(64)));
static pkt16_t* const o2m_pool = o2m_pool_mem + TOPK_RES_WORDS;
#else
static pkt16_t o2m_pool[MAX_ITEMS * MAX_USERS_PER_ITEM + (16 / sizeof(pkt16_t) - 1) * MAX_ITEMS]
    __attribute__((aligned(64)));
#endif
#else
static pkt16_t o2m_pool[MAX_ITEMS * MAX_USERS_PER_ITEM + MAX_ITEMS] __attribute__((aligned(64)));
#endif
static int o2m_off[MAX_ITEMS + 1];
static float o2m_res[2][MAX_ITEMS] __attribute__((aligned(64)));

FORCE_INLINE void o2m_wait(void) {
    while (XAxiDma_Busy(&dma_o2m, XAXIDMA_DEVICE_TO_DMA) || XAxiDma_Busy(&dma_o2m, XAXIDMA_DMA_TO_DEVICE)) {
    }
    while ((Xil_In32(O2M_IP_BASE + 0x00u) & 0x2u) == 0u) {
    }
}

FORCE_INLINE void o2m_layout(const int* valid_items, int num_valid) {
    int cur = 0;
    for (int v = 0; v < num_valid; v++) {
        int m = valid_items[v];
        int w = cv_cache[m].words;
#if SIM_O2M_WIDE
        o2m_off[v] = cur;
        memcpy(&o2m_pool[cur], cv_cache[m].data, sizeof(pkt16_t) * (size_t)w);
        cur += w;
        while (cur & (WIDE_LANES - 1)) {
            o2m_pool[cur++] = (pkt16_t)0;
        }
#else
        if (((size_t)cur * sizeof(pkt16_t)) & 3u) {
            o2m_pool[cur++] = (pkt16_t)0;
        }
        o2m_off[v] = cur;
        memcpy(&o2m_pool[cur], cv_cache[m].data, sizeof(pkt16_t) * (size_t)w);
        cur += w;
#endif
    }
    o2m_off[num_valid] = cur;
    Xil_DCacheFlushRange((UINTPTR)o2m_pool, (u32)((size_t)cur * sizeof(pkt16_t)));
}

#if !SIM_O2M_TOPK
FORCE_INLINE void o2m_post(const int* valid_items, int num_valid, int vi, int buf) {
    const float* pr = o2m_res[buf];
    const int ma = item_vecs[valid_items[vi]].item_id;
    const int pn = num_valid - 1 - vi;
    for (int t = 0; t < pn; t++) {
        o2m_store(ma, item_vecs[valid_items[vi + 1 + t]].item_id, pr[t]);
    }
}

static int o2m_run(const int* valid_items, int num_valid) {
    prof_reset();
    if (num_valid < 2) {
        return 0;
    }

    O2M_PT(pt_l0);
    o2m_layout(valid_items, num_valid);
    O2M_PT(pt_l1);
    O2M_ACC(o2m_p_layout, pt_l0, pt_l1);

    int pend_vi = -1, pend_buf = 0;
    for (int vi = 0; vi < num_valid - 1; vi++) {
        const int buf = vi & 1;
        const int n_out = num_valid - 1 - vi;
        const int words = o2m_off[num_valid] - o2m_off[vi];
        float* rb = o2m_res[buf];
#if SIM_PROFILE
        o2m_p_calls++;
        o2m_p_words += words;
#endif
        O2M_PT(pt_s0);
        if (XAxiDma_SimpleTransfer(&dma_o2m, (UINTPTR)rb, (u32)(n_out * sizeof(float)), XAXIDMA_DEVICE_TO_DMA) !=
            XST_SUCCESS) {
            xil_printf("DMA o2m s2mm fail vi=%d\r\n", vi);
            return -1;
        }
        if (XAxiDma_SimpleTransfer(&dma_o2m, (UINTPTR)&o2m_pool[o2m_off[vi]], (u32)((size_t)words * sizeof(pkt16_t)),
                XAXIDMA_DMA_TO_DEVICE) != XST_SUCCESS) {
            xil_printf("DMA o2m mm2s fail vi=%d\r\n", vi);
            return -1;
        }
        Xil_Out32(O2M_IP_BASE + 0x00u, 1u);
        O2M_PT(pt_s1);
        O2M_ACC(o2m_p_submit, pt_s0, pt_s1);
        if (pend_vi >= 0) {
            o2m_post(valid_items, num_valid, pend_vi, pend_buf);
        }
        O2M_PT(pt_p1);
        O2M_ACC(o2m_p_post, pt_s1, pt_p1);
        o2m_wait();
        Xil_DCacheInvalidateRange((UINTPTR)rb, (u32)(n_out * sizeof(float)));
        O2M_PT(pt_w1);
        O2M_ACC(o2m_p_wait, pt_p1, pt_w1);
        pend_vi = vi;
        pend_buf = buf;
    }
    O2M_PT(pt_f0);
    if (pend_vi >= 0) {
        o2m_post(valid_items, num_valid, pend_vi, pend_buf);
    }
    O2M_PT(pt_f1);
    O2M_ACC(o2m_p_post, pt_f0, pt_f1);
    return 0;
}
#endif

#if SIM_O2M_TOPK
#define TOPK_REG_IPOS XCOSINE_O2M_TOPK_CONTROL_ADDR_I_POS0_DATA
#define TOPK_REG_JPOS0 XCOSINE_O2M_TOPK_CONTROL_ADDR_J_POS0_DATA
#define TOPK_REG_NI XCOSINE_O2M_TOPK_CONTROL_ADDR_N_I_DATA
#define TOPK_REG_CLR XCOSINE_O2M_TOPK_CONTROL_ADDR_CLR_ALL_DATA
#define TOPK_RES_BEATS ((((TOPK_P) * (ITEM_TOPK + 1) + 7) / 8) * 8)
#define TOPK_ID_TABLE_OFF XCOSINE_O2M_TOPK_CONTROL_ADDR_ID_TABLE_BASE
static uint64_t o2m_res64[2][TOPK_RES_BEATS] __attribute__((aligned(64)));
static XTime topk_recv;
static long long topk_cands, topk_err;
static int prof_anon_k_topk = 0;

static int topk_clr_pending = 1;
static int topk_clr_hw = 0;

static void topk_consume(const uint64_t* r, int nbeats, int vi, const int* valid_items) {
    if (nbeats < 1 || (r[nbeats - 1] >> 63) == 0 || (uint32_t)r[nbeats - 1] != (uint32_t)(nbeats - 1)) {
        topk_err++;
        return;
    }
    const int n = nbeats - 1;
    topk_cands += n;
    const int mi = valid_items[vi];
    int cnt = n;
    if (cnt > ITEM_TOPK) {
        topk_err++;
        cnt = ITEM_TOPK;
        topk_clr_pending = 1;
    }
    item_topk_counts[mi] = cnt;
    for (int t = 0; t < cnt; t++) {
        const uint64_t b = r[t];
        uint32_t sb = (uint32_t)b;
        float sim;
        memcpy(&sim, &sb, sizeof(sim));
        item_topk_ids[mi][t] = (int)((b >> 32) & 0x3FFFu);
        item_topk_sims[mi][t] = sim;
    }
}

static void topk_consume_p(const uint64_t* r, int nbeats, int vi0, int n, const int* valid_items) {
    int pos = 0;
    for (int p = 0; p < n; p++) {
        int q = pos;
        while (q < nbeats && (r[q] >> 63) == 0) {
            q++;
        }
        if (q >= nbeats || (int)((r[q] >> 48) & 0xFFu) != p || (uint32_t)r[q] != (uint32_t)(q - pos)) {
            topk_err++;
            topk_clr_pending = 1;
            return;
        }
        topk_consume(&r[pos], q - pos + 1, vi0 + p, valid_items);
        pos = q + 1;
    }
    if (pos != nbeats) {
        topk_err++;
        topk_clr_pending = 1;
    }
}

static int topk_run(const int* valid_items, int num_valid) {
    prof_reset();
    topk_recv = 0;
    topk_cands = 0;
    topk_err = 0;
    Xil_DCacheInvalidateRange((UINTPTR)o2m_res64, (u32)sizeof(o2m_res64));
    clear_topk_counts();
    if (num_valid < 2) {
        return 0;
    }

    O2M_PT(pt_l0);
    o2m_layout(valid_items, num_valid);
    for (int q = 0; q < num_valid; q += 2) {
        uint32_t lo = (uint32_t)item_vecs[valid_items[q]].item_id & 0x3FFFu;
        uint32_t hi = (q + 1 < num_valid) ? ((uint32_t)item_vecs[valid_items[q + 1]].item_id & 0x3FFFu) : 0u;
        Xil_Out32(O2M_IP_BASE + TOPK_ID_TABLE_OFF + 2u * (uint32_t)q, lo | (hi << 16));
    }
    O2M_PT(pt_l1);
    O2M_ACC(o2m_p_layout, pt_l0, pt_l1);

    const int ncalls = (num_valid + TOPK_P - 1) / TOPK_P;
    int pend_vi = -1, pend_buf = 0, pend_beats = 0;
    int pend_n = 0;
    for (int vi = 0; vi < ncalls; vi++) {
        const int buf = vi & 1;
        uint64_t* rb = o2m_res64[buf];
        const int vi0 = vi * TOPK_P;
        const int ntgt = (num_valid - vi0 < TOPK_P) ? (num_valid - vi0) : TOPK_P;
        const int max_beats = ntgt * (ITEM_TOPK + 1);
        const pkt16_t* src;
        int words;
#if SIM_PROFILE
        o2m_p_calls++;
#endif
        O2M_PT(pt_s0);
        {
            int wtot = 0;
            for (int p = 0; p < ntgt; p++) {
                const int wi = cv_cache[valid_items[vi0 + p]].words;
                wtot += (wi + WIDE_LANES - 1) & ~(WIDE_LANES - 1);
            }
            pkt16_t* dst = o2m_pool - wtot;
            int at = 0;
            for (int p = 0; p < ntgt; p++) {
                const int m = valid_items[vi0 + p];
                const int wi = cv_cache[m].words;
                const int wip = (wi + WIDE_LANES - 1) & ~(WIDE_LANES - 1);
                memcpy(&dst[at], cv_cache[m].data, sizeof(pkt16_t) * (size_t)wi);
                for (int k = wi; k < wip; k++) {
                    dst[at + k] = (pkt16_t)0;
                }
                at += wip;
            }
            Xil_DCacheFlushRange((UINTPTR)dst, (u32)((size_t)wtot * sizeof(pkt16_t)));
            src = dst;
            words = wtot + o2m_off[num_valid];
        }
#if SIM_PROFILE
        o2m_p_words += words;
#endif
        if (XAxiDma_SimpleTransfer(&dma_o2m, (UINTPTR)rb, (u32)((size_t)max_beats * 8u), XAXIDMA_DEVICE_TO_DMA) !=
            XST_SUCCESS) {
            topk_clr_pending = 1;
            xil_printf("DMA o2m s2mm fail vi=%d\r\n", vi);
            return -1;
        }
        if (XAxiDma_SimpleTransfer(
                &dma_o2m, (UINTPTR)src, (u32)((size_t)words * sizeof(pkt16_t)), XAXIDMA_DMA_TO_DEVICE) != XST_SUCCESS) {
            topk_clr_pending = 1;
            xil_printf("DMA o2m mm2s fail vi=%d\r\n", vi);
            return -1;
        }
        Xil_Out32(O2M_IP_BASE + TOPK_REG_IPOS, (uint32_t)vi0);
        Xil_Out32(O2M_IP_BASE + TOPK_REG_JPOS0, 0u);
        Xil_Out32(O2M_IP_BASE + TOPK_REG_NI, (uint32_t)ntgt);
        if (topk_clr_pending) {
            Xil_Out32(O2M_IP_BASE + TOPK_REG_CLR, 1u);
            topk_clr_pending = 0;
            topk_clr_hw = 1;
        } else if (topk_clr_hw) {
            Xil_Out32(O2M_IP_BASE + TOPK_REG_CLR, 0u);
            topk_clr_hw = 0;
        }
        Xil_Out32(O2M_IP_BASE + 0x00u, 1u);
        O2M_PT(pt_s1);
        O2M_ACC(o2m_p_submit, pt_s0, pt_s1);
        XTime pt_r0, pt_r1;
        XTime_GetTime(&pt_r0);
        if (pend_vi >= 0) {
            topk_consume_p(o2m_res64[pend_buf], pend_beats, pend_vi * TOPK_P, pend_n, valid_items);
        }
        XTime_GetTime(&pt_r1);
        topk_recv += pt_r1 - pt_r0;
        O2M_PT(pt_p1);
        O2M_ACC(o2m_p_post, pt_s1, pt_p1);
        o2m_wait();
        {
            const u32 rbytes = Xil_In32(((XAxiDma*)&dma_o2m)->RegBase + XAXIDMA_RX_OFFSET + XAXIDMA_BUFFLEN_OFFSET);
            Xil_DCacheInvalidateRange((UINTPTR)rb, (rbytes + 63u) & ~63u);
            pend_beats = (int)(rbytes / 8u);
        }
        O2M_PT(pt_w1);
        O2M_ACC(o2m_p_wait, pt_p1, pt_w1);
        pend_vi = vi;
        pend_buf = buf;
        pend_n = ntgt;
    }
    O2M_PT(pt_f0);
    {
        XTime pt_r0, pt_r1;
        XTime_GetTime(&pt_r0);
        if (pend_vi >= 0) {
            topk_consume_p(o2m_res64[pend_buf], pend_beats, pend_vi * TOPK_P, pend_n, valid_items);
        }
        XTime_GetTime(&pt_r1);
        topk_recv += pt_r1 - pt_r0;
    }
    O2M_PT(pt_f1);
    O2M_ACC(o2m_p_post, pt_f0, pt_f1);
    return 0;
}
#endif
#endif

#if SW_O2M || SW_INVIDX
FORCE_INLINE uint32_t vec_norm(const pkt16_t* d, int w) {
    uint32_t n = 0;
    for (int k = 0; k < w; k++) {
        uint32_t r = d[k] & 0x1Fu;
        n += r * r;
    }
    return n;
}
#endif

#if SW_O2M
static uint8_t sw_o2m_reg[(size_t)COSINE_UID_MASK + 1u];
static uint32_t sw_o2m_norm[MAX_ITEMS];

#ifdef PS_MULTICORE
typedef struct {
    const int* valid;
    int nv;
} mc_sw_arg_t;
static uint8_t mc_sw_reg[MC_NCORES][(size_t)COSINE_UID_MASK + 1u] __attribute__((aligned(64)));
static void mc_sw_o2m_job(int core, void* arg) {
    const mc_sw_arg_t* a = (const mc_sw_arg_t*)arg;
    const int* valid_items = a->valid;
    const int num_valid = a->nv;
    uint8_t* reg = mc_sw_reg[core];
    for (;;) {
        const int vi = (int)mc_take(1);
        if (vi >= num_valid - 1) {
            break;
        }
        const int i = valid_items[vi];
        const pkt16_t* di = cv_cache[i].data;
        const int wi = cv_cache[i].words;
        for (int k = 0; k < wi; k++) {
            reg[(di[k] >> 5) & COSINE_UID_MASK] = (uint8_t)(di[k] & 0x1Fu);
        }
        const uint32_t norm1 = sw_o2m_norm[vi];
        const int ma = item_vecs[i].item_id;
        long long pos = (long long)vi * (num_valid - 1) - (long long)vi * (vi - 1) / 2;

        for (int vj = vi + 1; vj < num_valid; vj++, pos++) {
            const int j = valid_items[vj];
            const pkt16_t* dj = cv_cache[j].data;
            const int wj = cv_cache[j].words;
            uint32_t dot = 0;
            for (int k = 0; k < wj; k++) {
                dot += (uint32_t)reg[(dj[k] >> 5) & COSINE_UID_MASK] * (uint32_t)(dj[k] & 0x1Fu);
            }
            const uint32_t norm2 = sw_o2m_norm[vj];

            float sim;
            if (norm1 == 0 || norm2 == 0) {
                sim = 0.0f;
            } else {
                float f_dot = (float)dot / 16.0f;
                float f_n1 = (float)norm1 / 16.0f;
                float f_n2 = (float)norm2 / 16.0f;
                float denom = sqrtf(f_n1) * sqrtf(f_n2);
                sim = f_dot / denom;
            }
            if (pos < MAX_SIM_RESULTS) {
                const int mb = item_vecs[j].item_id;
                sim_keys_unsorted[pos] = pair_key(ma, mb);
                sim_vals_unsorted[pos] = sim;
            }
        }
        for (int k = 0; k < wi; k++) {
            reg[(di[k] >> 5) & COSINE_UID_MASK] = 0;
        }
    }
}
#endif

static void sw_o2m_run(const int* valid_items, int num_valid) {
    prof_reset();
    O2M_PT(pt_n0);
    for (int v = 0; v < num_valid; v++) {
        sw_o2m_norm[v] = vec_norm(cv_cache[valid_items[v]].data, cv_cache[valid_items[v]].words);
    }
    O2M_PT(pt_n1);
    O2M_ACC(o2m_p_layout, pt_n0, pt_n1);
#ifdef PS_MULTICORE
    {
        mc_sw_arg_t sa = {valid_items, num_valid};
        mc_run(mc_sw_o2m_job, &sa);
        long long total = (long long)num_valid * (num_valid - 1) / 2;
        if (total > MAX_SIM_RESULTS) {
            total = MAX_SIM_RESULTS;
        }
        int w = 0;
        for (int r = 0; r < (int)total; r++) {
            float v = sim_vals_unsorted[r];
            if (v == 0.0f) {
                continue;
            }
            if (w != r) {
                sim_keys_unsorted[w] = sim_keys_unsorted[r];
                sim_vals_unsorted[w] = v;
            }
            w++;
        }
        num_sim_results = w;
    }
#else
    for (int vi = 0; vi < num_valid - 1; vi++) {
        const int i = valid_items[vi];
        const pkt16_t* di = cv_cache[i].data;
        const int wi = cv_cache[i].words;
        for (int k = 0; k < wi; k++) {
            sw_o2m_reg[(di[k] >> 5) & COSINE_UID_MASK] = (uint8_t)(di[k] & 0x1Fu);
        }
        const uint32_t norm1 = sw_o2m_norm[vi];
        const int ma = item_vecs[i].item_id;

        for (int vj = vi + 1; vj < num_valid; vj++) {
            const int j = valid_items[vj];
            const pkt16_t* dj = cv_cache[j].data;
            const int wj = cv_cache[j].words;
            uint32_t dot = 0;
            for (int k = 0; k < wj; k++) {
                dot += (uint32_t)sw_o2m_reg[(dj[k] >> 5) & COSINE_UID_MASK] * (uint32_t)(dj[k] & 0x1Fu);
            }
            const uint32_t norm2 = sw_o2m_norm[vj];

            float sim;
            if (norm1 == 0 || norm2 == 0) {
                sim = 0.0f;
            } else {
                float f_dot = (float)dot / 16.0f;
                float f_n1 = (float)norm1 / 16.0f;
                float f_n2 = (float)norm2 / 16.0f;
                float denom = sqrtf(f_n1) * sqrtf(f_n2);
                sim = f_dot / denom;
            }
            o2m_store(ma, item_vecs[j].item_id, sim);
        }
        for (int k = 0; k < wi; k++) {
            sw_o2m_reg[(di[k] >> 5) & COSINE_UID_MASK] = 0;
        }
    }
#endif
    O2M_PT(pt_n2);
    O2M_ACC(o2m_p_post, pt_n1, pt_n2);
#if SIM_PROFILE
    o2m_p_calls = (num_valid > 1) ? num_valid - 1 : 0;
#endif
}
#endif

#if SW_INVIDX
typedef struct {
    uint32_t acc[MAX_ITEMS];
    int touched[MAX_ITEMS];
    int cid[MAX_ITEMS];
    float csim[MAX_ITEMS];
    XTime tk;
} invidx_work_t;
#ifdef PS_MULTICORE
#define INVIDX_NCORES MC_NCORES
#else
#define INVIDX_NCORES 1
#endif
static invidx_work_t invidx_work[INVIDX_NCORES] __attribute__((aligned(64)));
static uint32_t invidx_norm[MAX_ITEMS];
static float invidx_sq[MAX_ITEMS];
static uint32_t invidx_off[(size_t)COSINE_UID_MASK + 2u];
static uint32_t invidx_cur[(size_t)COSINE_UID_MASK + 1u];
static uint32_t invidx_pool[(size_t)MAX_ITEMS * MAX_USERS_PER_ITEM];
static XTime invidx_topk_ticks;
#ifndef PS_MULTICORE
static uint32_t invidx_next;
#endif

typedef struct {
    const int* valid;
    int nv;
} invidx_arg_t;

static void invidx_job(int core, void* arg) {
    const invidx_arg_t* a = (const invidx_arg_t*)arg;
    const int* valid_items = a->valid;
    const int num_valid = a->nv;
    invidx_work_t* w = &invidx_work[core];
    uint32_t* acc = w->acc;
    int* touched = w->touched;
    w->tk = 0;
    for (;;) {
#ifdef PS_MULTICORE
        const int vi = (int)mc_take(1);
#else
        const int vi = (int)invidx_next++;
#endif
        if (vi >= num_valid) {
            break;
        }
        const int i = valid_items[vi];
        const pkt16_t* di = cv_cache[i].data;
        const int wi = cv_cache[i].words;
        int nt = 0;
        for (int k = 0; k < wi; k++) {
            const uint32_t ri = (uint32_t)(di[k] & 0x1Fu);
            if (ri == 0) {
                continue;
            }
            const uint32_t u = (uint32_t)((di[k] >> 5) & COSINE_UID_MASK);
            const uint32_t e1 = invidx_off[u + 1];
            for (uint32_t e = invidx_off[u]; e < e1; e++) {
                const uint32_t x = invidx_pool[e];
                const uint32_t vj = x >> 8;
                if (acc[vj] == 0) {
                    touched[nt++] = (int)vj;
                }
                acc[vj] += ri * (x & 0xFFu);
            }
        }
        int nc = 0;
        const float sqi = invidx_sq[vi];
        for (int t = 0; t < nt; t++) {
            const int vj = touched[t];
            const uint32_t dot = acc[vj];
            acc[vj] = 0;
            if (vj == vi) {
                continue;
            }
            const float f_dot = (float)dot / 16.0f;
            const float sim = f_dot / (sqi * invidx_sq[vj]);
            if (fabsf(sim) < SIM_THRESHOLD) {
                continue;
            }
            int id = item_vecs[valid_items[vj]].item_id;
            if (id > 0x3FFF) {
                id &= 0x3FFF;
            }
            w->cid[nc] = id;
            w->csim[nc] = sim;
            nc++;
        }
        XTime t0, t1;
        XTime_GetTime(&t0);
        item_topk_heaps[i].count = 0;
        for (int c = 0; c < nc; c++) {
            neighbor_heap_push(&item_topk_heaps[i], w->cid[c], w->csim[c]);
        }
        heap_export_sorted(i);
        XTime_GetTime(&t1);
        w->tk += t1 - t0;
    }
}

static void invidx_run(const int* valid_items, int num_valid) {
    prof_reset();
    invidx_topk_ticks = 0;
    clear_topk_counts();
    O2M_PT(pt_n0);
    for (int v = 0; v < num_valid; v++) {
        const uint32_t n = vec_norm(cv_cache[valid_items[v]].data, cv_cache[valid_items[v]].words);
        invidx_norm[v] = n;
        invidx_sq[v] = sqrtf((float)n / 16.0f);
    }
    const uint32_t nu = (uint32_t)COSINE_UID_MASK + 1u;
    for (uint32_t u = 0; u <= nu; u++) {
        invidx_off[u] = 0;
    }
    for (int v = 0; v < num_valid; v++) {
        const pkt16_t* d = cv_cache[valid_items[v]].data;
        const int w = cv_cache[valid_items[v]].words;
        for (int k = 0; k < w; k++) {
            if (d[k] & 0x1Fu) {
                invidx_off[((d[k] >> 5) & COSINE_UID_MASK) + 1u]++;
            }
        }
    }
    for (uint32_t u = 0; u < nu; u++) {
        invidx_off[u + 1] += invidx_off[u];
        invidx_cur[u] = invidx_off[u];
    }
    for (int v = 0; v < num_valid; v++) {
        const pkt16_t* d = cv_cache[valid_items[v]].data;
        const int w = cv_cache[valid_items[v]].words;
        for (int k = 0; k < w; k++) {
            const uint32_t r = d[k] & 0x1Fu;
            if (r) {
                invidx_pool[invidx_cur[(d[k] >> 5) & COSINE_UID_MASK]++] = ((uint32_t)v << 8) | r;
            }
        }
    }
    O2M_PT(pt_n1);
    O2M_ACC(o2m_p_layout, pt_n0, pt_n1);
    {
        invidx_arg_t sa = {valid_items, num_valid};
#ifdef PS_MULTICORE
        mc_run(invidx_job, &sa);
        {
            XTime sum = 0;
            const int nc = (mc_ncores > 0) ? mc_ncores : 1;
            for (int c = 0; c < nc; c++) {
                sum += invidx_work[c].tk;
            }
            invidx_topk_ticks = sum / (XTime)nc;
        }
#else
        invidx_next = 0;
        invidx_job(0, &sa);
        invidx_topk_ticks = invidx_work[0].tk;
#endif
    }
    O2M_PT(pt_n2);
    O2M_ACC(o2m_p_post, pt_n1, pt_n2);
#if SIM_PROFILE
    o2m_p_post -= invidx_topk_ticks;
    o2m_p_submit = invidx_topk_ticks;
    o2m_p_calls = (num_valid > 0) ? num_valid : 0;
#endif
}
#endif

static int run_similarity(void) {
    XTime cos_call_start, cos_call_end;
    XTime_GetTime(&cos_call_start);

    int M = num_items;
    if (M < 2) {
        xil_printf("Not enough items (M=%d)\r\n", M);
        return 0;
    }

    static item_count_t candidates[MAX_ITEMS];
    int num_candidates = 0;

    for (int i = 0; i < M; i++) {
        if (item_vecs[i].num > 0 && item_vecs[i].num >= MIN_RATINGS_FOR_SIM) {
            candidates[num_candidates].idx = i;
            candidates[num_candidates].count = item_vecs[i].num;
            num_candidates++;
        }
    }

    if (num_candidates > 1) {
        qsort(candidates, num_candidates, sizeof(item_count_t), cmp_item_cnt_desc);
    }

    static int valid_items[MAX_ITEMS];
    int num_valid = num_candidates;
    for (int i = 0; i < num_valid; i++) {
        valid_items[i] = candidates[i].idx;
    }


#if !PS_ONLY && !SIM_O2M
    long long M_ll = num_valid;
    int total_pairs = (int)(M_ll * (M_ll - 1) / 2);
    int processed = 0;
    int submitted = 0;
#endif

    num_sim_results = 0;
    prefetch_ready = 0;

    if (init_sim_hw() != 0) {
        xil_printf("cosine HW init fail\r\n");
        return -1;
    }

#if SIM_O2M_TOPK
    if (topk_run(valid_items, num_valid) != 0) {
        return -1;
    }
#elif SIM_O2M
    if (o2m_run(valid_items, num_valid) != 0) {
        return -1;
    }
#elif SW_INVIDX
    invidx_run(valid_items, num_valid);
#elif SW_O2M
    sw_o2m_run(valid_items, num_valid);
#elif !PS_ONLY
    XAxiDma* dma_v1_0 = &dma_vec1[0];
    XAxiDma* dma_v2_0 = &dma_vec2[0];
    XAxiDma* dma_r_0 = &dma_res[0];
    XAxiDma* dma_v1_1 = &dma_vec1[1];
    XAxiDma* dma_v2_1 = &dma_vec2[1];
    XAxiDma* dma_r_1 = &dma_res[1];
    XCosine_pairwise* ip0 = &pairwise_ip[0];
    XCosine_pairwise* ip1 = &pairwise_ip[1];

    int vi_cur = 0, vj_cur = 0;
    advance_pair(&vi_cur, &vj_cur, num_valid);

    int u0_busy = 0, u1_busy = 0;
    int u0_take = 0, u1_take = 0;
    static pair_info_t P0[MAX_PAIRS_PER_CALL], P1[MAX_PAIRS_PER_CALL];

    int prefetch_for_unit = 0;

    while (processed < total_pairs || u0_busy || u1_busy) {
        if ((u0_busy || u1_busy) && !prefetch_ready && submitted < total_pairs) {
            prepare_next_call(valid_items, num_valid, &vi_cur, &vj_cur, total_pairs, submitted);
        }

        if (!u0_busy && submitted < total_pairs) {
            int take, total_v1, total_v2;
            pkt16_t *src_v1, *src_v2;
            pair_info_t* src_P;

            if (prefetch_ready && prefetch_for_unit == 0) {
                take = prefetch_take;
                total_v1 = prefetch_total_v1;
                total_v2 = prefetch_total_v2;
                memcpy(vec1_buffer, prefetch_vec1, total_v1 * sizeof(pkt16_t));
                memcpy(vec2_buffer, prefetch_vec2, total_v2 * sizeof(pkt16_t));
                memcpy(P0, prefetch_P, take * sizeof(pair_info_t));
                Xil_DCacheFlushRange((UINTPTR)vec1_buffer, total_v1 * sizeof(pkt16_t));
                Xil_DCacheFlushRange((UINTPTR)vec2_buffer, total_v2 * sizeof(pkt16_t));
                prefetch_ready = 0;
                prefetch_for_unit = 1;
            } else {
                int remain = total_pairs - submitted;
                take = (remain > pairs_per_call) ? pairs_per_call : remain;
                total_v1 = 0;
                total_v2 = 0;
                pkt16_t* v1 = vec1_buffer;
                pkt16_t* v2 = vec2_buffer;
                for (int b = 0; b < take; b++) {
                    int i = valid_items[vi_cur], j = valid_items[vj_cur];
                    P0[b].m1_idx = i;
                    P0[b].m2_idx = j;
                    P0[b].m1_id = item_vecs[i].item_id;
                    P0[b].m2_id = item_vecs[j].item_id;
                    int w1 = cv_cache[i].words, w2 = cv_cache[j].words;
                    memcpy(v1, cv_cache[i].data, sizeof(pkt16_t) * (size_t)w1);
                    v1 += w1;
                    total_v1 += w1;
                    memcpy(v2, cv_cache[j].data, sizeof(pkt16_t) * (size_t)w2);
                    v2 += w2;
                    total_v2 += w2;
                    advance_pair(&vi_cur, &vj_cur, num_valid);
                }
                Xil_DCacheFlushRange((UINTPTR)vec1_buffer, total_v1 * sizeof(pkt16_t));
                Xil_DCacheFlushRange((UINTPTR)vec2_buffer, total_v2 * sizeof(pkt16_t));
                prefetch_for_unit = 1;
            }

            if (XAxiDma_SimpleTransfer(dma_r_0, (UINTPTR)result_buffer, (u32)(take * sizeof(float)),
                    XAXIDMA_DEVICE_TO_DMA) != XST_SUCCESS) {
                xil_printf("DMA r0 fail\r\n");
                return -1;
            }
            if (XAxiDma_SimpleTransfer(dma_v1_0, (UINTPTR)vec1_buffer, (u32)(total_v1 * sizeof(pkt16_t)),
                    XAXIDMA_DMA_TO_DEVICE) != XST_SUCCESS) {
                xil_printf("DMA v1_0 fail\r\n");
                return -1;
            }
            if (XAxiDma_SimpleTransfer(dma_v2_0, (UINTPTR)vec2_buffer, (u32)(total_v2 * sizeof(pkt16_t)),
                    XAXIDMA_DMA_TO_DEVICE) != XST_SUCCESS) {
                xil_printf("DMA v2_0 fail\r\n");
                return -1;
            }
            XCosine_pairwise_Start(ip0);
            u0_busy = 1;
            u0_take = take;
            submitted += take;
        }

        if (!u1_busy && submitted < total_pairs) {
            int take, total_v1, total_v2;

            if (prefetch_ready && prefetch_for_unit == 1) {
                take = prefetch_take;
                total_v1 = prefetch_total_v1;
                total_v2 = prefetch_total_v2;
                memcpy(vec1_buffer_b, prefetch_vec1, total_v1 * sizeof(pkt16_t));
                memcpy(vec2_buffer_b, prefetch_vec2, total_v2 * sizeof(pkt16_t));
                memcpy(P1, prefetch_P, take * sizeof(pair_info_t));
                Xil_DCacheFlushRange((UINTPTR)vec1_buffer_b, total_v1 * sizeof(pkt16_t));
                Xil_DCacheFlushRange((UINTPTR)vec2_buffer_b, total_v2 * sizeof(pkt16_t));
                prefetch_ready = 0;
                prefetch_for_unit = 0;
            } else {
                int remain = total_pairs - submitted;
                take = (remain > pairs_per_call) ? pairs_per_call : remain;
                total_v1 = 0;
                total_v2 = 0;
                pkt16_t* v1 = vec1_buffer_b;
                pkt16_t* v2 = vec2_buffer_b;
                for (int b = 0; b < take; b++) {
                    int i = valid_items[vi_cur], j = valid_items[vj_cur];
                    P1[b].m1_idx = i;
                    P1[b].m2_idx = j;
                    P1[b].m1_id = item_vecs[i].item_id;
                    P1[b].m2_id = item_vecs[j].item_id;
                    int w1 = cv_cache[i].words, w2 = cv_cache[j].words;
                    memcpy(v1, cv_cache[i].data, sizeof(pkt16_t) * (size_t)w1);
                    v1 += w1;
                    total_v1 += w1;
                    memcpy(v2, cv_cache[j].data, sizeof(pkt16_t) * (size_t)w2);
                    v2 += w2;
                    total_v2 += w2;
                    advance_pair(&vi_cur, &vj_cur, num_valid);
                }
                Xil_DCacheFlushRange((UINTPTR)vec1_buffer_b, total_v1 * sizeof(pkt16_t));
                Xil_DCacheFlushRange((UINTPTR)vec2_buffer_b, total_v2 * sizeof(pkt16_t));
                prefetch_for_unit = 0;
            }

            if (XAxiDma_SimpleTransfer(dma_r_1, (UINTPTR)result_buffer_b, (u32)(take * sizeof(float)),
                    XAXIDMA_DEVICE_TO_DMA) != XST_SUCCESS) {
                xil_printf("DMA r1 fail\r\n");
                return -1;
            }
            if (XAxiDma_SimpleTransfer(dma_v1_1, (UINTPTR)vec1_buffer_b, (u32)(total_v1 * sizeof(pkt16_t)),
                    XAXIDMA_DMA_TO_DEVICE) != XST_SUCCESS) {
                xil_printf("DMA v1_1 fail\r\n");
                return -1;
            }
            if (XAxiDma_SimpleTransfer(dma_v2_1, (UINTPTR)vec2_buffer_b, (u32)(total_v2 * sizeof(pkt16_t)),
                    XAXIDMA_DMA_TO_DEVICE) != XST_SUCCESS) {
                xil_printf("DMA v2_1 fail\r\n");
                return -1;
            }
            XCosine_pairwise_Start(ip1);
            u1_busy = 1;
            u1_take = take;
            submitted += take;
        }

        if (u0_busy && !XAxiDma_Busy(dma_v1_0, XAXIDMA_DMA_TO_DEVICE) &&
            !XAxiDma_Busy(dma_v2_0, XAXIDMA_DMA_TO_DEVICE) && !XAxiDma_Busy(dma_r_0, XAXIDMA_DEVICE_TO_DMA) &&
            XCosine_pairwise_IsDone(ip0)) {
            Xil_DCacheInvalidateRange((UINTPTR)result_buffer, u0_take * sizeof(float));
            for (int t = 0; t < u0_take; t++) {
                float sim = result_buffer[t];
                if (sim == 0.0f) {
                    continue;
                }
                if (num_sim_results < MAX_SIM_RESULTS) {
                    sim_keys_unsorted[num_sim_results] = pair_key(P0[t].m1_id, P0[t].m2_id);
                    sim_vals_unsorted[num_sim_results] = sim;
                    num_sim_results++;
                }
            }
            u0_busy = 0;
            processed += u0_take;
        }

        if (u1_busy && !XAxiDma_Busy(dma_v1_1, XAXIDMA_DMA_TO_DEVICE) &&
            !XAxiDma_Busy(dma_v2_1, XAXIDMA_DMA_TO_DEVICE) && !XAxiDma_Busy(dma_r_1, XAXIDMA_DEVICE_TO_DMA) &&
            XCosine_pairwise_IsDone(ip1)) {
            Xil_DCacheInvalidateRange((UINTPTR)result_buffer_b, u1_take * sizeof(float));
            for (int t = 0; t < u1_take; t++) {
                float sim = result_buffer_b[t];
                if (sim == 0.0f) {
                    continue;
                }
                if (num_sim_results < MAX_SIM_RESULTS) {
                    sim_keys_unsorted[num_sim_results] = pair_key(P1[t].m1_id, P1[t].m2_id);
                    sim_vals_unsorted[num_sim_results] = sim;
                    num_sim_results++;
                }
            }
            u1_busy = 0;
            processed += u1_take;
        }
    }
#endif

    XTime_GetTime(&cos_call_end);
#if SW_INVIDX
    {
        const double tk_sec = ticks_sec(invidx_topk_ticks);
        topk_time_current += tk_sec;
        topk_time_total += tk_sec;
        cos_call_end -= invidx_topk_ticks;
    }
#endif
    cos_time_current = ticks_sec(cos_call_end - cos_call_start);
    cos_time_total += cos_time_current;
#if SIM_PROFILE
    prof_total_saved = cos_call_end - cos_call_start;
#endif

    return 0;
}

static int user_ratings_cached(uint32_t user_id, user_rating_t** out_ratings) {
    uint32_t uid_in = (user_id & (uint32_t)(MAX_USERS_TOTAL - 1));
    if (uid_in < MAX_USERS_TOTAL) {
        int start = uidx_offsets[uid_in];
        int end = uidx_offsets[uid_in + 1];
        int cnt = end - start;
        *out_ratings = &uidx_rating_pool[start];
        return cnt;
    }
    static user_rating_t empty[1];
    *out_ratings = empty;
    return 0;
}

static int find_user_rating(const user_rating_t* ratings, int count, int item_id, float* out_rating) {
    if (count <= 0) {
        return 0;
    }
    int left = 0;
    int right = count - 1;
    while (left <= right) {
        int mid = (left + right) >> 1;
        int mid_id = ratings[mid].item_id;
        if (mid_id == item_id) {
            *out_rating = ratings[mid].rating;
            return 1;
        }
        if (mid_id < item_id) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }
    return 0;
}

static void calc_item_avgs(double* item_avg_out, double* global_avg_out) {
    static double item_sum[MAX_ITEM_ID14];
    static int item_cnt[MAX_ITEM_ID14];
    memset(item_sum, 0, sizeof(item_sum));
    memset(item_cnt, 0, sizeof(item_cnt));
    double g_sum = 0.0;
    int g_cnt = 0;

    for (int i = 0; i < num_items; i++) {
        item_vec_t* mv = &item_vecs[i];
        int iid = mv->item_id;
        if (iid < 0 || iid >= MAX_ITEM_ID14) {
            continue;
        }
        for (int j = 0; j < mv->num; j++) {
            float r = q32_to_float(mv->ratings[j].rq);
            item_sum[iid] += (double)r;
            item_cnt[iid]++;
            g_sum += (double)r;
            g_cnt++;
        }
    }

    for (int iid = 0; iid < MAX_ITEM_ID14; iid++) {
        item_avg_out[iid] = (item_cnt[iid] > 0) ? (item_sum[iid] / (double)item_cnt[iid]) : 0.0;
    }
    *global_avg_out = (g_cnt > 0) ? (g_sum / (double)g_cnt) : 0.0;
}

static float predict_hybrid(
    uint32_t user_id, uint32_t target_item_id, const double* item_avg, double global_avg, int* has_icf_pred) {
    if (has_icf_pred) {
        *has_icf_pred = 0;
    }

    float icf_pred = 0.0f;
    int has_icf = 0;

    user_rating_t* user_ratings;
    int num_user_ratings = user_ratings_cached(user_id, &user_ratings);

    if (num_user_ratings > 0) {
        int target_id = (int)(target_item_id & 0x3FFFu);
        if (target_id >= 0 && target_id < MAX_ITEM_ID14) {
            int item_idx = item_id_to_index[target_id];
            if (item_idx >= 0 && item_topk_ready) {
                float abs_sum = 0.0f;
                float weighted_sum = 0.0f;
                int neighbor_count = item_topk_counts[item_idx];

                for (int i = 0; i < neighbor_count; i++) {
                    int neighbor_id = item_topk_ids[item_idx][i];
                    float sim = item_topk_sims[item_idx][i];

                    if (fabsf(sim) < SIM_THRESHOLD) {
                        continue;
                    }

                    float rating_val;
                    if (find_user_rating(user_ratings, num_user_ratings, neighbor_id, &rating_val)) {
                        weighted_sum += sim * rating_val;
                        abs_sum += fabsf(sim);
                    }
                }

                if (abs_sum > 0.0f) {
                    icf_pred = weighted_sum / abs_sum;
                    has_icf = 1;
                    if (has_icf_pred) {
                        *has_icf_pred = 1;
                    }
                }
            }
        }
    }

    int target_id = (int)(target_item_id & 0x3FFFu);
    float item_avg_pred = (target_id >= 0 && target_id < MAX_ITEM_ID14 && item_avg[target_id] > 0.0)
        ? (float)item_avg[target_id]
        : (float)global_avg;

    if (has_icf) {
        return ALPHA * icf_pred + (1.0f - ALPHA) * item_avg_pred;
    } else {
        return item_avg_pred;
    }
}

#ifdef PS_MULTICORE
typedef struct {
    const int* order;
    int n;
    const double* item_avg;
    double g_avg;
    float* pred;
    float* act;
} mc_pred_arg_t;
static void mc_pred_job(int core, void* arg) {
    (void)core;
    const mc_pred_arg_t* a = (const mc_pred_arg_t*)arg;
    for (;;) {
        int k0 = (int)mc_take(256);
        if (k0 >= a->n) {
            break;
        }
        int k1 = k0 + 256;
        if (k1 > a->n) {
            k1 = a->n;
        }
        for (int k = k0; k < k1; k++) {
            int o = a->order[k];
            if (o & 0x40000000) {
                const test_rec_t* t = &test_data[o & 0x3FFFFFFF];
                a->pred[k] = (float)a->g_avg;
                a->act[k] = t->rating_f;
            } else {
                const test_rec_t* t = &test_data[o];
                int has_icf = 0;
                a->pred[k] = predict_hybrid(t->user_id, t->item_id, a->item_avg, a->g_avg, &has_icf);
                a->act[k] = t->rating_f;
            }
        }
    }
}
#endif

static float calculate_rmse_icf(void) {
    XTime icf_start, icf_end;
    XTime_GetTime(&icf_start);
    if (!item_topk_ready) {
        build_topk_lists();
    }

    static double item_avg[MAX_ITEM_ID14];
    double g_avg = 0.0;
    calc_item_avgs(item_avg, &g_avg);

    static float predictions[MAX_TEST_DATA];
    static float actuals[MAX_TEST_DATA];
    static int test_target_head[MAX_ITEM_ID14];
    static int test_target_next[MAX_TEST_DATA];

    memset(test_target_head, 0xFF, sizeof(test_target_head));
    int invalid_target_head = -1;
    for (int idx = num_test - 1; idx >= 0; idx--) {
        int iid = (int)(test_data[idx].item_id & 0x3FFFu);
        if (iid < 0 || iid >= MAX_ITEM_ID14) {
            test_target_next[idx] = invalid_target_head;
            invalid_target_head = idx;
            continue;
        }
        test_target_next[idx] = test_target_head[iid];
        test_target_head[iid] = idx;
    }

    int valid_predictions = 0;

#ifdef PS_MULTICORE
    static int mc_pred_order[MAX_TEST_DATA];
    for (int target_id = 0; target_id < MAX_ITEM_ID14; target_id++) {
        int idx = test_target_head[target_id];
        while (idx >= 0) {
            mc_pred_order[valid_predictions++] = idx;
            idx = test_target_next[idx];
        }
    }
    {
        int idx_invalid = invalid_target_head;
        while (idx_invalid >= 0) {
            mc_pred_order[valid_predictions++] = idx_invalid | 0x40000000;
            idx_invalid = test_target_next[idx_invalid];
        }
    }
    {
        mc_pred_arg_t pa = {mc_pred_order, valid_predictions, item_avg, g_avg, predictions, actuals};
        mc_run(mc_pred_job, &pa);
    }
#else
    for (int target_id = 0; target_id < MAX_ITEM_ID14; target_id++) {
        int idx = test_target_head[target_id];
        if (idx < 0) {
            continue;
        }

        while (idx >= 0) {
            test_rec_t* t = &test_data[idx];
            int has_icf = 0;
            float pred = predict_hybrid(t->user_id, t->item_id, item_avg, g_avg, &has_icf);
            predictions[valid_predictions] = pred;
            actuals[valid_predictions] = t->rating_f;
            valid_predictions++;
            idx = test_target_next[idx];
        }
    }

    int idx_invalid = invalid_target_head;
    while (idx_invalid >= 0) {
        test_rec_t* t = &test_data[idx_invalid];
        predictions[valid_predictions] = (float)g_avg;
        actuals[valid_predictions] = t->rating_f;
        valid_predictions++;
        idx_invalid = test_target_next[idx_invalid];
    }
#endif

    XTime_GetTime(&icf_end);
    stage_add(icf_start, icf_end, &icf_time_current, &icf_time_total);

    if (valid_predictions == 0) {
        return -1.0f;
    }

    XTime rmse_start, rmse_end;
    XTime_GetTime(&rmse_start);

    float sum_squared_error = 0.0f;
    for (int i = 0; i < valid_predictions; i++) {
        float error = predictions[i] - actuals[i];
        sum_squared_error += error * error;
    }

    float rmse = sqrtf(sum_squared_error / (float)valid_predictions);

    XTime_GetTime(&rmse_end);
    stage_add(rmse_start, rmse_end, &rmse_time_current, &rmse_time_total);

    return rmse;
}

static int run_anon_k_range(const raw_rec_t* recs, size_t N, pkt32_t* tx32, pkt32_t* rx32, double* total_time_out,
    double* apply_time_out, double* cosine_time_out, double* prediction_time_out, double* rmse_time_out,
    double* overhead_time_out, double* kanon_time_out, double* scatter_time_out, double* index_time_out,
    double* preprocess_time_out, double* topk_time_out) {
    agg_apply_total = 0.0;
    agg_cosine_total = 0.0;
    agg_pred_total = 0.0;
    agg_rmse_total = 0.0;
    levels_done = 0;
    index_time_total = 0.0;
    agg_kanon_total = 0.0;
    agg_scatter_total = 0.0;
    agg_index_total = 0.0;
    agg_prep_total = 0.0;
    agg_topk_total = 0.0;
    kanon_tx_ready = 0;

    for (int anon_k = 2; anon_k <= ANON_K_SWEEP_MAX; anon_k++) {
        XTime loop_start, loop_end;
        XTime_GetTime(&loop_start);
        PMARK(4, anon_k);

        item_topk_ready = 0;
        kanon_time_cur = 0.0;
        cos_time_current = 0.0;
        scatter_time_cur = 0.0;
        prep_time_cur = 0.0;
        icf_time_current = 0.0;
        rmse_time_current = 0.0;
        index_time_current = 0.0;
        topk_time_current = 0.0;

        if (run_kanon(recs, N, anon_k, tx32, rx32) != 0) {
            xil_printf("k_anonymize failed (k=%d)\r\n", anon_k);
            return -1;
        }
        if (scatter_item_vecs(rx32, N + 1, anon_k) != 0) {
            xil_printf("scatter vectors failed (k=%d)\r\n", anon_k);
            return -1;
        }

        inv_index_built = 0;
        XTime index_start, index_end;
        XTime_GetTime(&index_start);
        build_user_index();
        XTime_GetTime(&index_end);
        stage_add(index_start, index_end, &index_time_current, &index_time_total);

        preprocess_items();

#if SIM_PROFILE
        prof_anon_k = anon_k;
#endif
#if SIM_O2M_TOPK
        prof_anon_k_topk = anon_k;
#endif
        if (run_similarity() != 0) {
            xil_printf("cosine calls failed (k=%d)\r\n", anon_k);
            return -1;
        }
        build_topk_lists();

        float rmse_value = calculate_rmse_icf();
        if (rmse_value < 0.0f) {
            xil_printf("RMSE failed (k=%d)\r\n", anon_k);
            return -1;
        }

        double apply_time = kanon_time_cur + scatter_time_cur + index_time_current;
        double cosine_time = prep_time_cur + cos_time_current;
        double prediction_time = icf_time_current;
        double rmse_time = rmse_time_current;
        double total_time = apply_time + cosine_time + prediction_time + rmse_time;

        agg_apply_total += apply_time;
        agg_cosine_total += cosine_time;
        agg_pred_total += prediction_time;
        agg_rmse_total += rmse_time;
        levels_done++;

        agg_kanon_total += kanon_time_cur;
        agg_scatter_total += scatter_time_cur;
        agg_index_total += index_time_current;
        agg_prep_total += prep_time_cur;
        agg_topk_total += topk_time_current;

        XTime_GetTime(&loop_end);
        PMARK(5, anon_k);
        double loop_total = ticks_sec(loop_end - loop_start);
        double overhead = loop_total - total_time;
        if (overhead > 0.0) {
            apply_time += overhead;
            total_time += overhead;
            agg_apply_total += overhead;
        }

#if SIM_PROFILE
        prof_print(prof_total_saved);
#endif
#if SIM_O2M_TOPK
        {
            int ra, rb2;
            split_time4(ticks_sec(topk_recv), &ra, &rb2);
            xil_printf(
                "TOPK_RECV k=%d recv=%d.%04d cands=%d err=%d\r\n", anon_k, ra, rb2, (int)topk_cands, (int)topk_err);
        }
#endif
#if NBR_VERIFY
        {
            uint32_t h_all = 2166136261u, h_thr = 2166136261u;
            long long n_all = 0, n_thr = 0;
            for (int mi = 0; mi < num_items; mi++) {
                int c = item_topk_counts[mi];
                if (c <= 0) {
                    continue;
                }
                for (int t = 0; t < c; t++) {
                    uint32_t sb;
                    float sv = item_topk_sims[mi][t];
                    memcpy(&sb, &sv, sizeof(sb));
                    uint32_t w[3] = {(uint32_t)mi, (uint32_t)item_topk_ids[mi][t], sb};
                    for (int q = 0; q < 3; q++) {
                        h_all = (h_all ^ w[q]) * 16777619u;
                        if (!(fabsf(sv) < SIM_THRESHOLD)) {
                            h_thr = (h_thr ^ w[q]) * 16777619u;
                        }
                    }
                    n_all++;
                    if (!(fabsf(sv) < SIM_THRESHOLD)) {
                        n_thr++;
                    }
                }
            }
            uint32_t rb_bits;
            memcpy(&rb_bits, &rmse_value, sizeof(rb_bits));
            xil_printf("VERIFY k=%d rmse=%08x n_all=%d n_thr=%d h_all=%08x h_thr=%08x\r\n", anon_k, (unsigned)rb_bits,
                (int)n_all, (int)n_thr, (unsigned)h_all, (unsigned)h_thr);
        }
#endif
#if PRINT_PER_K
        int rmse_int, rmse_frac;
        split_time4((double)rmse_value, &rmse_int, &rmse_frac);
        xil_printf("k=%d RMSE=%d.%04d sim_results=%d\r\n", anon_k, rmse_int, rmse_frac, num_sim_results);
#endif

#if (EVAL_MODE == EVAL_MODE_SEARCH)
        {
            int t_int, t_frac, a_int, a_frac, c_int, c_frac, p_int, p_frac, r_int, r_frac, o_int, o_frac;
            split_time4(total_time, &t_int, &t_frac);
            split_time4(apply_time, &a_int, &a_frac);
            split_time4(cosine_time, &c_int, &c_frac);
            split_time4(prediction_time, &p_int, &p_frac);
            split_time4(rmse_time, &r_int, &r_frac);
            split_time4(overhead > 0.0 ? overhead : 0.0, &o_int, &o_frac);
            (void)t_int;
            (void)t_frac;
            xil_printf("  apply=%d.%04d s cosine=%d.%04d s prediction=%d.%04d s rmse=%d.%04d s overhead=%d.%04d s\r\n",
                a_int, a_frac, c_int, c_frac, p_int, p_frac, r_int, r_frac, o_int, o_frac);

            int kanonb_int, kanonb_frac, scatterb_int, scatterb_frac;
            int indexb_int, indexb_frac, preb_int, preb_frac, topkb_int, topkb_frac;
            split_time4(kanon_time_cur, &kanonb_int, &kanonb_frac);
            split_time4(scatter_time_cur, &scatterb_int, &scatterb_frac);
            split_time4(index_time_current, &indexb_int, &indexb_frac);
            split_time4(prep_time_cur, &preb_int, &preb_frac);
            split_time4(topk_time_current, &topkb_int, &topkb_frac);
            xil_printf("  apply breakdown: kanon=%d.%04d s scatter=%d.%04d s index=%d.%04d s topk=%d.%04d s "
                       "(preprocess=%d.%04d s in cosine)\r\n",
                kanonb_int, kanonb_frac, scatterb_int, scatterb_frac, indexb_int, indexb_frac, topkb_int, topkb_frac,
                preb_int, preb_frac);
        }
#endif
    }

    if (levels_done == 0) {
        return -1;
    }

    double total_time = agg_apply_total + agg_cosine_total + agg_pred_total + agg_rmse_total;

    if (total_time_out) {
        *total_time_out = total_time;
    }
    if (apply_time_out) {
        *apply_time_out = agg_apply_total;
    }
    if (cosine_time_out) {
        *cosine_time_out = agg_cosine_total;
    }
    if (prediction_time_out) {
        *prediction_time_out = agg_pred_total;
    }
    if (rmse_time_out) {
        *rmse_time_out = agg_rmse_total;
    }
    if (overhead_time_out) {
        *overhead_time_out = 0.0;
    }
    if (kanon_time_out) {
        *kanon_time_out = agg_kanon_total;
    }
    if (scatter_time_out) {
        *scatter_time_out = agg_scatter_total;
    }
    if (index_time_out) {
        *index_time_out = agg_index_total;
    }
    if (preprocess_time_out) {
        *preprocess_time_out = agg_prep_total;
    }
    if (topk_time_out) {
        *topk_time_out = agg_topk_total;
    }
    return 0;
}

#if (EVAL_MODE == EVAL_MODE_USERS)
static void sweep_stats(
    const double* vals, int n, uint8_t* kept_mask, double* mean_out, double* min_out, double* max_out, int* kept_out) {
    double sorted[SWEEP_TRIALS];
    for (int i = 0; i < n; i++) {
        sorted[i] = vals[i];
    }
    for (int i = 1; i < n; i++) {
        double v = sorted[i];
        int j = i - 1;
        while (j >= 0 && sorted[j] > v) {
            sorted[j + 1] = sorted[j];
            j--;
        }
        sorted[j + 1] = v;
    }
    double median = (n > 0) ? sorted[n / 2] : 0.0;
    if (n > 0 && (n % 2) == 0) {
        median = (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0;
    }

    int kept = 0;
    for (int i = 0; i < n; i++) {
        double dev = (median > 0.0) ? fabs(vals[i] - median) / median : 0.0;
        int is_kept = (dev <= OUTLIER_THRESH) || (n <= 1);
        kept_mask[i] = (uint8_t)is_kept;
        if (is_kept) {
            kept++;
        }
    }
    if (kept == 0) {
        for (int i = 0; i < n; i++) {
            kept_mask[i] = 1;
        }
        kept = n;
    }

    double sum = 0.0, mn = 0.0, mx = 0.0;
    int first = 1;
    for (int i = 0; i < n; i++) {
        if (!kept_mask[i]) {
            continue;
        }
        sum += vals[i];
        if (first) {
            mn = vals[i];
            mx = vals[i];
            first = 0;
        } else {
            if (vals[i] < mn) {
                mn = vals[i];
            }
            if (vals[i] > mx) {
                mx = vals[i];
            }
        }
    }
    *mean_out = (kept > 0) ? sum / (double)kept : 0.0;
    *min_out = mn;
    *max_out = mx;
    *kept_out = kept;
}

static double masked_mean(const double* vals, const uint8_t* mask, int n, int kept) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        if (mask[i]) {
            sum += vals[i];
        }
    }
    return (kept > 0) ? sum / (double)kept : 0.0;
}
#endif


#if (EVAL_MODE == EVAL_MODE_SEARCH)
static int run_search(void) {
    sort_time_total = 0.0;
    csv_load_time_total = 0.0;
    dma_init_time_total = 0.0;
    alloc_time_total = 0.0;

#ifdef PL_ONDEMAND
    if (pl_bitstream_check() != 0) {
        xil_printf("FATAL: bitstream in DDR is broken\r\n");
        return -1;
    }
#else
    if (init_dma_all() != 0) {
        xil_printf("FATAL: DMA init\r\n");
        return -1;
    }
#endif
    if (load_test_data(TEST_CSV_PATH) != 0) {
        xil_printf("FATAL: Test data load\r\n");
        return -1;
    }

    raw_rec_t* all_recs = NULL;
    size_t total_recs = 0;
    if (load_train_data_raw(&all_recs, &total_recs) != 0 || total_recs == 0) {
        xil_printf("FATAL: Train data load\r\n");
        return -1;
    }

    shuffle_rawrecs(all_recs, total_recs);

    size_t sample_count = (total_recs < (size_t)EVAL_RATING_COUNT) ? total_recs : (size_t)EVAL_RATING_COUNT;

    void* subset_raw = malloc(sample_count * sizeof(raw_rec_t) + 64);
    if (!subset_raw) {
        xil_printf("FATAL: malloc subset\r\n");
        free(all_recs);
        return -1;
    }
    raw_rec_t* subset = (raw_rec_t*)subset_raw;
    memcpy(subset, all_recs, sample_count * sizeof(raw_rec_t));

#ifdef PL_ONDEMAND
    {
        PMARK(8, 0);
        pl_t c = pl_configure(BS_ADDR, BS_SIZE);
        PMARK(9, 0);
        if (c.status != 0) {
            xil_printf("FATAL: pl_configure status=%u\r\n", (unsigned)c.status);
            return -1;
        }
        if (init_dma_all() != 0 || init_sim_hw() != 0) {
            xil_printf("FATAL: DMA/IP init after configure\r\n");
            return -1;
        }
        PMARK(10, 0);
        xil_printf("PL configured: total=%u us (pre=%u pcap=%u post=%u)\r\n", (unsigned)(c.t_total * 1e6),
            (unsigned)(c.t_pre * 1e6), (unsigned)(c.t_pcap * 1e6), (unsigned)(c.t_post * 1e6));
    }
#endif
    XTime sort_start_local, sort_end_local;
    PMARK(2, 0);
    XTime_GetTime(&sort_start_local);
    qsort(subset, sample_count, sizeof(raw_rec_t), cmp_raw);
    XTime_GetTime(&sort_end_local);
    sort_time_total = ticks_sec(sort_end_local - sort_start_local);

    XTime invariant_start, invariant_end;
    XTime_GetTime(&invariant_start);
    if (build_invariant(subset, sample_count) != 0) {
        xil_printf("FATAL: build_invariant\r\n");
        free(subset_raw);
        free(all_recs);
        return -1;
    }
    build_uent_index();
    XTime_GetTime(&invariant_end);
    double inv_build_time = ticks_sec(invariant_end - invariant_start);

    void* tx_raw = malloc(sample_count * sizeof(pkt32_t) + 64);
    void* rx_raw = malloc((sample_count + 1) * sizeof(pkt32_t) + 64);
    if (!tx_raw || !rx_raw) {
        xil_printf("FATAL: malloc tx/rx\r\n");
        if (tx_raw) {
            free(tx_raw);
        }
        if (rx_raw) {
            free(rx_raw);
        }
        free(subset_raw);
        free(all_recs);
        return -1;
    }
    pkt32_t* tx32 = align64(tx_raw);
    pkt32_t* rx32 = align64(rx_raw);

    pairs_per_call = PAIRS_PER_CALL;

#if PS_ONLY
    print_ps_banner();
#endif
    xil_printf("\r\n=== K Breakdown: apply/cosine/prediction/rmse per k (pairs per call=%d) ===\r\n", PAIRS_PER_CALL);
    int sort_int, sort_frac;
    split_time4(sort_time_total, &sort_int, &sort_frac);
    xil_printf("Ratings=%lu, sort_time=%d.%04d s\r\n", (unsigned long)sample_count, sort_int, sort_frac);
    {
        int inv_int, inv_frac;
        split_time4(inv_build_time, &inv_int, &inv_frac);
        xil_printf("Invariant structure build: %d.%04d s\r\n", inv_int, inv_frac);
    }

    double total_time = 0.0, apply_time = 0.0, cosine_time = 0.0, prediction_time = 0.0;
    double rmse_time = 0.0, overhead_time = 0.0;
    double kanon_breakdown = 0.0, scatter_breakdown = 0.0, index_breakdown = 0.0;
    double prep_breakdown = 0.0, topk_breakdown = 0.0;

    PMARK(3, 0);
#ifdef COLOC
    coloc_snap(0);
#endif
    int st = run_anon_k_range(subset, sample_count, tx32, rx32, &total_time, &apply_time, &cosine_time,
        &prediction_time, &rmse_time, &overhead_time, &kanon_breakdown, &scatter_breakdown, &index_breakdown,
        &prep_breakdown, &topk_breakdown);
    PMARK(6, 0);
#ifdef PL_ONDEMAND
    {
        PMARK(11, 0);
        pl_t u = pl_unload();
        PMARK(12, 0);
        xil_printf("PL unloaded: status=%u time=%u us\r\n", (unsigned)u.status, (unsigned)(u.t_unload * 1e6));
    }
#endif
#ifdef COLOC
    coloc_snap(1);
    coloc_report();
#endif
    if (st != 0) {
        xil_printf("EVAL failed for K breakdown\r\n");
    } else {
        double grand_total = total_time + sort_time_total;
        int total_int, total_frac;
        split_time4(grand_total, &total_int, &total_frac);
        xil_printf("=== K Breakdown Summary (k=2..%d total) ===\r\n", ANON_K_SWEEP_MAX);
        xil_printf("grand_total=%d.%04d s\r\n", total_int, total_frac);
    }

    free(all_recs);
    free(subset_raw);
    free(tx_raw);
    free(rx_raw);
    return 0;
}
#endif


#if (EVAL_MODE == EVAL_MODE_USERS)
static test_rec_t all_test_data[MAX_TEST_DATA];
static int num_all_test = 0;

static int run_user_sweep(void) {
    sort_time_total = 0.0;
    csv_load_time_total = 0.0;
    dma_init_time_total = 0.0;
    alloc_time_total = 0.0;

    if (init_dma_all() != 0) {
        xil_printf("FATAL: DMA init\r\n");
        return -1;
    }
    if (load_test_data(TEST_CSV_PATH) != 0) {
        xil_printf("FATAL: Test data load\r\n");
        return -1;
    }

    num_all_test = num_test;
    memcpy(all_test_data, test_data, sizeof(test_rec_t) * (size_t)num_test);

    raw_rec_t* all_recs = NULL;
    size_t total_recs = 0;
    if (load_train_data_raw(&all_recs, &total_recs) != 0 || total_recs == 0) {
        xil_printf("FATAL: Train data load\r\n");
        return -1;
    }

    void* subset_raw = malloc(total_recs * sizeof(raw_rec_t) + 64);
    void* tx_raw = malloc(total_recs * sizeof(pkt32_t) + 64);
    void* rx_raw = malloc((total_recs + 1) * sizeof(pkt32_t) + 64);
    if (!subset_raw || !tx_raw || !rx_raw) {
        xil_printf("FATAL: malloc (user sweep)\r\n");
        if (subset_raw) {
            free(subset_raw);
        }
        if (tx_raw) {
            free(tx_raw);
        }
        if (rx_raw) {
            free(rx_raw);
        }
        free(all_recs);
        return -1;
    }
    raw_rec_t* subset = (raw_rec_t*)subset_raw;
    pkt32_t* tx32 = align64(tx_raw);
    pkt32_t* rx32 = align64(rx_raw);

    pairs_per_call = PAIRS_PER_CALL;

#if PS_ONLY
    print_ps_banner();
    xil_printf("=== PS-ONLY User Count vs Total Time (k=2..%d) ===\r\n", ANON_K_SWEEP_MAX);
#else
    xil_printf("=== User Count vs Total Time (k=2..%d) ===\r\n", ANON_K_SWEEP_MAX);
#endif
    {
        uint8_t seen_user[MAX_USERS_TOTAL];
        memset(seen_user, 0, sizeof(seen_user));
        int distinct = 0;
        for (size_t i = 0; i < total_recs; i++) {
            uint32_t uid_in = all_recs[i].user_id & (uint32_t)(MAX_USERS_TOTAL - 1);
            if (uid_in < (uint32_t)MAX_USERS_TOTAL && !seen_user[uid_in]) {
                seen_user[uid_in] = 1;
                distinct++;
            }
        }
        xil_printf("Total users detected: %d\r\n", distinct);
    }
    xil_printf("Trials per size: %d, remove_outliers=1\r\n", SWEEP_TRIALS);

    for (int user_count = USER_SWEEP_MIN; user_count <= USER_SWEEP_MAX; user_count += USER_SWEEP_STEP) {
        size_t sample_count = 0;
        for (size_t i = 0; i < total_recs; i++) {
            uint32_t uid_in = all_recs[i].user_id & (uint32_t)(MAX_USERS_TOTAL - 1);
            if (uid_in >= 1 && uid_in <= (uint32_t)user_count) {
                subset[sample_count++] = all_recs[i];
            }
        }

        num_test = 0;
        for (int i = 0; i < num_all_test; i++) {
            uint32_t uid_in = all_test_data[i].user_id & (uint32_t)(MAX_USERS_TOTAL - 1);
            if (uid_in >= 1 && uid_in <= (uint32_t)user_count && num_test < MAX_TEST_DATA) {
                test_data[num_test++] = all_test_data[i];
            }
        }

        if (sample_count == 0 || num_test == 0) {
            xil_printf("users=%d skip (no data)\r\n", user_count);
            continue;
        }

        raw_rec_t* unsorted_subset = (raw_rec_t*)malloc(sample_count * sizeof(raw_rec_t) + 64);
        if (!unsorted_subset) {
            xil_printf("FATAL: malloc (user sweep unsorted)\r\n");
            break;
        }
        memcpy(unsorted_subset, subset, sample_count * sizeof(raw_rec_t));
        int point_failed = 0;

        double trial_total[SWEEP_TRIALS], trial_apply[SWEEP_TRIALS], trial_cosine[SWEEP_TRIALS];
        double trial_pred[SWEEP_TRIALS], trial_rmse[SWEEP_TRIALS], trial_overhead[SWEEP_TRIALS];
        double trial_kanon[SWEEP_TRIALS], trial_scatter[SWEEP_TRIALS], trial_index[SWEEP_TRIALS];
        double trial_preprocess[SWEEP_TRIALS], trial_topk[SWEEP_TRIALS];
        double trial_search[SWEEP_TRIALS], trial_build[SWEEP_TRIALS], trial_sort[SWEEP_TRIALS];

        for (int trial = 0; trial < SWEEP_TRIALS; trial++) {
            double total_time = 0.0, apply_time = 0.0, cosine_time = 0.0, prediction_time = 0.0;
            double rmse_time = 0.0, overhead_time = 0.0;
            double kanon_b = 0.0, scatter_b = 0.0, index_b = 0.0, preprocess_b = 0.0, topk_b = 0.0;

            memcpy(subset, unsorted_subset, sample_count * sizeof(raw_rec_t));
            XTime sort_start_local, sort_end_local, inv_start_local, inv_end_local;
            XTime_GetTime(&sort_start_local);
            qsort(subset, sample_count, sizeof(raw_rec_t), cmp_raw);
            XTime_GetTime(&sort_end_local);
            sort_time_total = ticks_sec(sort_end_local - sort_start_local);
            XTime_GetTime(&inv_start_local);
            if (build_invariant(subset, sample_count) != 0) {
                xil_printf("users=%d build_invariant failed\r\n", user_count);
                point_failed = 1;
                break;
            }
            build_uent_index();
            XTime_GetTime(&inv_end_local);
            double build_time = ticks_sec(inv_end_local - inv_start_local);

            int st = run_anon_k_range(subset, sample_count, tx32, rx32, &total_time, &apply_time, &cosine_time,
                &prediction_time, &rmse_time, &overhead_time, &kanon_b, &scatter_b, &index_b, &preprocess_b, &topk_b);
            if (st != 0) {
                xil_printf("users=%d trial=%d EVAL failed\r\n", user_count, trial + 1);
                total_time = 0.0;
                apply_time = 0.0;
                cosine_time = 0.0;
                prediction_time = 0.0;
                rmse_time = 0.0;
                overhead_time = 0.0;
                kanon_b = 0.0;
                scatter_b = 0.0;
                index_b = 0.0;
                preprocess_b = 0.0;
                topk_b = 0.0;
            }

            trial_total[trial] = total_time + sort_time_total;
            trial_search[trial] = total_time + sort_time_total + build_time;
            trial_build[trial] = build_time;
            trial_sort[trial] = sort_time_total;
            trial_apply[trial] = apply_time;
            trial_cosine[trial] = cosine_time;
            trial_pred[trial] = prediction_time;
            trial_rmse[trial] = rmse_time;
            trial_overhead[trial] = overhead_time;
            trial_kanon[trial] = kanon_b;
            trial_scatter[trial] = scatter_b;
            trial_index[trial] = index_b;
            trial_preprocess[trial] = preprocess_b;
            trial_topk[trial] = topk_b;

            int g_int, g_frac, s_int, s_frac, c_int, c_frac;
            split_time4(trial_total[trial], &g_int, &g_frac);
            split_time4(sort_time_total, &s_int, &s_frac);
            split_time4(total_time, &c_int, &c_frac);
            xil_printf("users=%d trial=%d total=%d.%04d s (sort %d.%04d s, core %d.%04d s)\r\n", user_count, trial + 1,
                g_int, g_frac, s_int, s_frac, c_int, c_frac);
            {
                int sr_i, sr_f, bd_i, bd_f;
                split_time4(trial_search[trial], &sr_i, &sr_f);
                split_time4(build_time, &bd_i, &bd_f);
                xil_printf(
                    "users=%d trial=%d search=%d.%04d s (sort %d.%04d s, build %d.%04d s, kstages %d.%04d s)\r\n",
                    user_count, trial + 1, sr_i, sr_f, s_int, s_frac, bd_i, bd_f, c_int, c_frac);
            }
        }

        free(unsorted_subset);
        if (point_failed) {
            continue;
        }

        uint8_t kept_mask[SWEEP_TRIALS];
        double mean_total, min_total, max_total;
        int kept;
        sweep_stats(trial_total, SWEEP_TRIALS, kept_mask, &mean_total, &min_total, &max_total, &kept);

        double mean_apply = masked_mean(trial_apply, kept_mask, SWEEP_TRIALS, kept);
        double mean_cosine = masked_mean(trial_cosine, kept_mask, SWEEP_TRIALS, kept);
        double mean_pred = masked_mean(trial_pred, kept_mask, SWEEP_TRIALS, kept);
        double mean_rmse = masked_mean(trial_rmse, kept_mask, SWEEP_TRIALS, kept);
        double mean_overhead = masked_mean(trial_overhead, kept_mask, SWEEP_TRIALS, kept);
        double mean_kanon = masked_mean(trial_kanon, kept_mask, SWEEP_TRIALS, kept);
        double mean_scatter = masked_mean(trial_scatter, kept_mask, SWEEP_TRIALS, kept);
        double mean_index = masked_mean(trial_index, kept_mask, SWEEP_TRIALS, kept);
        double mean_preprocess = masked_mean(trial_preprocess, kept_mask, SWEEP_TRIALS, kept);
        double mean_topk = masked_mean(trial_topk, kept_mask, SWEEP_TRIALS, kept);
        double mean_core = mean_total - sort_time_total;

        int mt_i, mt_f, sc_i, sc_f, mc_i, mc_f;
        split_time4(mean_total, &mt_i, &mt_f);
        split_time4(sort_time_total, &sc_i, &sc_f);
        split_time4(mean_core, &mc_i, &mc_f);
        xil_printf(
            "users=%d trials=%d kept=%d ratings=%lu tests=%d total_mean=%d.%04d s (sort %d.%04d s, core %d.%04d s)\r\n",
            user_count, SWEEP_TRIALS, kept, (unsigned long)sample_count, num_test, mt_i, mt_f, sc_i, sc_f, mc_i, mc_f);

        {
            uint8_t kept_mask_s[SWEEP_TRIALS];
            double mean_s, min_s, max_s;
            int kept_s;
            sweep_stats(trial_search, SWEEP_TRIALS, kept_mask_s, &mean_s, &min_s, &max_s, &kept_s);
            double mean_sort_s = masked_mean(trial_sort, kept_mask_s, SWEEP_TRIALS, kept_s);
            double mean_build_s = masked_mean(trial_build, kept_mask_s, SWEEP_TRIALS, kept_s);
            double mean_k_s = mean_s - mean_sort_s - mean_build_s;
            int ms_i, ms_f, so_i, so_f, bu_i, bu_f, ks_i, ks_f, mi_i, mi_f, ma_i, ma_f;
            split_time4(mean_s, &ms_i, &ms_f);
            split_time4(mean_sort_s, &so_i, &so_f);
            split_time4(mean_build_s, &bu_i, &bu_f);
            split_time4(mean_k_s, &ks_i, &ks_f);
            split_time4(min_s, &mi_i, &mi_f);
            split_time4(max_s, &ma_i, &ma_f);
            xil_printf("  search_mean=%d.%04d s kept=%d (sort %d.%04d s, build %d.%04d s, kstages %d.%04d s) "
                       "search_min=%d.%04d s search_max=%d.%04d s\r\n",
                ms_i, ms_f, kept_s, so_i, so_f, bu_i, bu_f, ks_i, ks_f, mi_i, mi_f, ma_i, ma_f);
        }

        int mn_i, mn_f, mx_i, mx_f;
        split_time4(min_total, &mn_i, &mn_f);
        split_time4(max_total, &mx_i, &mx_f);
        xil_printf("  total_min=%d.%04d s total_max=%d.%04d s\r\n", mn_i, mn_f, mx_i, mx_f);

        int a_i, a_f, c_i, c_f, p_i, p_f, r_i, r_f, o_i, o_f;
        split_time4(mean_apply, &a_i, &a_f);
        split_time4(mean_cosine, &c_i, &c_f);
        split_time4(mean_pred, &p_i, &p_f);
        split_time4(mean_rmse, &r_i, &r_f);
        split_time4(mean_overhead, &o_i, &o_f);
        xil_printf("  apply=%d.%04d s cosine=%d.%04d s prediction=%d.%04d s rmse=%d.%04d s overhead=%d.%04d s\r\n", a_i,
            a_f, c_i, c_f, p_i, p_f, r_i, r_f, o_i, o_f);

        int kanon_i, kanon_f, rb_i, rb_f, ix_i, ix_f, tk_i, tk_f, pp_i, pp_f;
        split_time4(mean_kanon, &kanon_i, &kanon_f);
        split_time4(mean_scatter, &rb_i, &rb_f);
        split_time4(mean_index, &ix_i, &ix_f);
        split_time4(mean_topk, &tk_i, &tk_f);
        split_time4(mean_preprocess, &pp_i, &pp_f);
        xil_printf("  apply breakdown: kanon=%d.%04d s scatter=%d.%04d s index=%d.%04d s topk=%d.%04d s "
                   "(preprocess=%d.%04d s in cosine)\r\n",
            kanon_i, kanon_f, rb_i, rb_f, ix_i, ix_f, tk_i, tk_f, pp_i, pp_f);
    }

    free(all_recs);
    free(subset_raw);
    free(tx_raw);
    free(rx_raw);
    return 0;
}
#endif


int main(void) {
    init_platform();
    PMARK(1, 0);
#ifdef COLOC
    coloc_start();
#endif

#ifdef PS_MULTICORE
    mc_master_init();
#endif


#if (EVAL_MODE == EVAL_MODE_SEARCH)
    run_search();
#elif (EVAL_MODE == EVAL_MODE_USERS)
    run_user_sweep();
#endif

    PMARK(7, 0);
    cleanup_platform();
    return 0;
}
