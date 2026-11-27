// coloc.h: co-location load on Cortex-A53 cores 1-3
#ifndef COLOC_H
#define COLOC_H
#include <stdint.h>
#include "xparameters.h"
#include "xil_printf.h"
#include "xiltimer.h"

#define CL_CB_ADDR 0x7DF00000UL
#define CL_STK_BASE 0x7E000000UL
#define CL_BUF_BASE 0x60000000UL
#define CL_BUF_SIZE 0x04000000UL
#define CL_CHUNK 0x10000UL
#define CL_MAGIC 0x434F4C31u

typedef struct {
    volatile uint32_t magic;
    volatile uint32_t mode;
    uint32_t pad0[14];
    volatile uint32_t cnt[4][16];
} cl_cb_t;
#define CL_CB ((cl_cb_t*)CL_CB_ADDR)

volatile uint32_t coloc_mode = 0xFFu;

__asm__(".section .text.coloc_entry,\"ax\"\n"
        ".global coloc_entry\n"
        "coloc_entry:\n"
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
        "   bl    coloc_worker_main\n"
        "3: wfe\n"
        "   b     3b\n"
        ".text\n");

static inline void cl_compute_unit(uint64_t* ia, double* fa) {
    uint64_t a = *ia;
    double f = *fa;
    for (int i = 0; i < 4096; i++) {
        a = a * 6364136223846793005ULL + 1442695040888963407ULL;
        f = f * 1.0000001 + 0.5;
        __asm__ volatile("" : "+r"(a), "+w"(f));
    }
    *ia = a;
    *fa = f;
}

static inline void cl_copy_unit(uint8_t* buf, uint64_t off) {
    const uint64_t half = CL_BUF_SIZE / 2;
    const uint64_t* s = (const uint64_t*)(buf + off);
    uint64_t* d = (uint64_t*)(buf + half + off);
    for (uint64_t i = 0; i < CL_CHUNK / 8; i += 4) {
        uint64_t a = s[i], b = s[i + 1], c = s[i + 2], e = s[i + 3];
        d[i] = a;
        d[i + 1] = b;
        d[i + 2] = c;
        d[i + 3] = e;
    }
}

static inline void cl_pub(volatile uint32_t* p, uint32_t v) {
    *p = v;
    __asm__ volatile("dc civac, %0\n dsb sy" ::"r"(p) : "memory");
}

__attribute__((used, noreturn)) void coloc_worker_main(uint64_t core) {
    cl_cb_t* cb = CL_CB;
    while (__atomic_load_n(&cb->magic, __ATOMIC_ACQUIRE) != CL_MAGIC) {
        __asm__ volatile("yield");
    }
    uint32_t mode = cb->mode;
    volatile uint32_t* cnt = &cb->cnt[core][0];
    uint32_t n = 0;
    if (mode == 1) {
        uint64_t a = 88172645463325252ULL + core;
        double f = 1.0 + core;
        for (;;) {
            cl_compute_unit(&a, &f);
            {
                ++n;
                if ((n & 63u) == 0) {
                    cl_pub(cnt, n);
                }
            }
        }
    } else {
        uint8_t* buf = (uint8_t*)(CL_BUF_BASE + core * CL_BUF_SIZE);
        uint64_t off = 0;
        for (uint64_t i = 0; i < CL_BUF_SIZE; i += 8) {
            *(volatile uint64_t*)(buf + i) = i;
        }
        for (;;) {
            cl_copy_unit(buf, off);
            off += CL_CHUNK;
            if (off >= CL_BUF_SIZE / 2) {
                off = 0;
            }
            {
                ++n;
                if ((n & 63u) == 0) {
                    cl_pub(cnt, n);
                }
            }
        }
    }
}

static uint64_t cl_t[2];
static uint32_t cl_c[2][4];
static inline void coloc_start(void) {
    cl_cb_t* cb = CL_CB;
    cb->mode = coloc_mode;
    __atomic_store_n(&cb->magic, CL_MAGIC, __ATOMIC_RELEASE);
}
static inline void coloc_snap(int w) {
    XTime t;
    XTime_GetTime(&t);
    cl_t[w] = t;
    for (int c = 1; c < 4; c++) {
        __asm__ volatile("dc civac, %0\n dsb sy" ::"r"(&CL_CB->cnt[c][0]) : "memory");
        cl_c[w][c] = __atomic_load_n(&CL_CB->cnt[c][0], __ATOMIC_RELAXED);
    }
}
static void coloc_report(void) {
    uint64_t d = cl_t[1] - cl_t[0];
    xil_printf("COLOC mode=%u ticks_hi=%u ticks_lo=%u freq=%u", (unsigned)coloc_mode, (unsigned)(d >> 32),
        (unsigned)(d & 0xFFFFFFFFu), (unsigned)XPAR_CPU_CORTEXA53_0_TIMESTAMP_CLK_FREQ);
    for (int c = 1; c < 4; c++) {
        xil_printf(" d%d=%u", c, (unsigned)(cl_c[1][c] - cl_c[0][c]));
    }
    xil_printf("\r\nCOLOC_END\r\n");
}
#endif
