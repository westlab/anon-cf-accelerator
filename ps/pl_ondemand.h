// pl_ondemand.h: configuration and unloading of the PL around a search
#ifndef PL_ONDEMAND_H
#define PL_ONDEMAND_H
#include <stdint.h>
#include "xil_io.h"
#include "xil_types.h"
#include "xparameters.h"
#include "xiltimer.h"
#include "xcsudma.h"
#include "sleep.h"
#include "xil_cache.h"

#define PLO_CSU_BASE 0xFFCA0000U
#define PLO_CSU_SSS_CFG (PLO_CSU_BASE + 0x008U)
#define PLO_PCAP_PROG (PLO_CSU_BASE + 0x3000U)
#define PLO_PCAP_RDWR (PLO_CSU_BASE + 0x3004U)
#define PLO_PCAP_CTRL (PLO_CSU_BASE + 0x3008U)
#define PLO_PCAP_STATUS (PLO_CSU_BASE + 0x3010U)
#define PLO_PCAP_RESET (PLO_CSU_BASE + 0x300CU)
#define PLO_ST_WR_IDLE 0x1U
#define PLO_ST_PL_INIT 0x4U
#define PLO_ST_PL_DONE 0x8U
#define PLO_PMU_BASE 0xFFD80000U
#define PLO_PWRUP_STATUS (PLO_PMU_BASE + 0x110U)
#define PLO_PWRUP_EN (PLO_PMU_BASE + 0x118U)
#define PLO_PWRUP_TRIG (PLO_PMU_BASE + 0x120U)
#define PLO_PWR_PL 0x800000U
#define PLO_ISO_STATUS (PLO_PMU_BASE + 0x310U)
#define PLO_ISO_INT_EN (PLO_PMU_BASE + 0x318U)
#define PLO_ISO_TRIG (PLO_PMU_BASE + 0x320U)
#define PLO_ISO_NONPCAP 0x4U
#define PLO_GPIO_DIRM_5 0xFF0A0344U
#define PLO_GPIO_OEN_5 0xFF0A0348U
#define PLO_GPIO_MASKDATA5M 0xFF0A002CU
#define PLO_PL_RESETN0_BIT 0x8000U
#define PLO_PCAP_CLK_CTRL 0xFF5E00A4U
#define PLO_PCAP_CLK_EN 0x01000000U
#define PLO_POLL 300000U
#ifndef BS_ADDR
#define BS_ADDR 0x40000000UL
#endif
#ifndef BS_SIZE
#define BS_SIZE 26510780U
#define BS_SUM 0xb815eff3U
#endif

typedef struct {
    double t_total, t_pcap, t_pre, t_post;
    double t_unload;
    uint32_t status;
} pl_t;

static XCsuDma plo_dma;
static int plo_dma_ready = 0;

#ifndef XPAR_CPU_TIMESTAMP_CLK_FREQ
#define XPAR_CPU_TIMESTAMP_CLK_FREQ XPAR_CPU_CORTEXA53_0_TIMESTAMP_CLK_FREQ
#endif
static inline double plo_now(void) {
    XTime t;
    XTime_GetTime(&t);
    return (double)t / (double)XPAR_CPU_TIMESTAMP_CLK_FREQ;
}

static int plo_wait(uintptr_t addr, uint32_t mask, uint32_t val) {
    for (uint32_t i = 0; i < PLO_POLL; i++) {
        if ((Xil_In32(addr) & mask) == val) {
            return 0;
        }
    }
    return -1;
}

static int plo_pl_powerup(void) {
    Xil_Out32(PLO_PWRUP_EN, PLO_PWR_PL);
    Xil_Out32(PLO_PWRUP_TRIG, PLO_PWR_PL);
    return plo_wait(PLO_PWRUP_STATUS, PLO_PWR_PL, 0);
}

static int plo_isolate(void) {
    Xil_Out32(PLO_ISO_INT_EN, PLO_ISO_NONPCAP);
    Xil_Out32(PLO_ISO_TRIG, PLO_ISO_NONPCAP);
    return plo_wait(PLO_ISO_STATUS, PLO_ISO_NONPCAP, 0);
}

static void plo_plreset(int release) {
    Xil_Out32(PLO_GPIO_DIRM_5, Xil_In32(PLO_GPIO_DIRM_5) | PLO_PL_RESETN0_BIT << 16);
    Xil_Out32(PLO_GPIO_OEN_5, Xil_In32(PLO_GPIO_OEN_5) | PLO_PL_RESETN0_BIT << 16);
    Xil_Out32(
        PLO_GPIO_MASKDATA5M, ((uint32_t)(~PLO_PL_RESETN0_BIT & 0xFFFFU) << 16) | (release ? PLO_PL_RESETN0_BIT : 0U));
}

static int plo_dma_init(void) {
    if (plo_dma_ready) {
        return 0;
    }
    XCsuDma_Config* c = XCsuDma_LookupConfig(0);
    if (!c) {
        return -1;
    }
    if (XCsuDma_CfgInitialize(&plo_dma, c, c->BaseAddress) != XST_SUCCESS) {
        return -1;
    }
    plo_dma_ready = 1;
    return 0;
}

static void plo_src_endian(uint32_t big) {
    uint32_t off = XCSUDMA_CTRL_OFFSET + (uint32_t)XCSUDMA_SRC_CHANNEL * XCSUDMA_OFFSET_DIFF;
    uint32_t v = XCsuDma_ReadReg(plo_dma.Config.BaseAddress, off);
    v = (v & ~(uint32_t)XCSUDMA_CTRL_ENDIAN_MASK) | ((big << XCSUDMA_CTRL_ENDIAN_SHIFT) & XCSUDMA_CTRL_ENDIAN_MASK);
    XCsuDma_WriteReg(plo_dma.Config.BaseAddress, off, v);
}

static int plo_prog_pulse(void) {
    Xil_Out32(PLO_PCAP_PROG, 0U);
    usleep(1);
    Xil_Out32(PLO_PCAP_PROG, 1U);
    return plo_wait(PLO_PCAP_STATUS, PLO_ST_PL_INIT, PLO_ST_PL_INIT);
}

static void plo_pcap_open(void) {
    Xil_Out32(PLO_PCAP_CLK_CTRL, Xil_In32(PLO_PCAP_CLK_CTRL) | PLO_PCAP_CLK_EN);
    Xil_Out32(PLO_PCAP_RESET, Xil_In32(PLO_PCAP_RESET) & ~1U);
    Xil_Out32(PLO_PCAP_CTRL, 1U);
    Xil_Out32(PLO_PCAP_RDWR, 0U);
}

static void plo_pcap_close(void) {
    Xil_Out32(PLO_PCAP_RESET, Xil_In32(PLO_PCAP_RESET) | 1U);
    (void)plo_wait(PLO_PCAP_RESET, 1U, 1U);
    Xil_Out32(PLO_PCAP_CLK_CTRL, Xil_In32(PLO_PCAP_CLK_CTRL) & ~PLO_PCAP_CLK_EN);
}

static pl_t pl_configure(uintptr_t addr, uint32_t size) {
    pl_t r = {0};
    double t0 = plo_now(), t1, t2, t3;
    if (plo_dma_init() != 0) {
        r.status = 1;
        return r;
    }
    plo_pcap_open();
    if (plo_pl_powerup() != 0) {
        r.status = 2;
        return r;
    }
    if (plo_isolate() != 0) {
        r.status = 3;
        return r;
    }
    if (plo_prog_pulse() != 0) {
        r.status = 4;
        return r;
    }
    t1 = plo_now();
    plo_src_endian(1U);
    Xil_Out32(PLO_CSU_SSS_CFG, 0x5U);
    Xil_Out32(PLO_PCAP_RDWR, 0U);
    XCsuDma_Transfer(&plo_dma, XCSUDMA_SRC_CHANNEL, addr, size / 4U, 0U);
    if (XCsuDma_WaitForDoneTimeout(&plo_dma, XCSUDMA_SRC_CHANNEL) != XST_SUCCESS) {
        r.status = 5;
        return r;
    }
    XCsuDma_IntrClear(&plo_dma, XCSUDMA_SRC_CHANNEL, XCSUDMA_IXR_DONE_MASK);
    if (plo_wait(PLO_PCAP_STATUS, PLO_ST_WR_IDLE, PLO_ST_WR_IDLE) != 0) {
        r.status = 6;
        return r;
    }
    if (plo_wait(PLO_PCAP_STATUS, PLO_ST_PL_DONE, PLO_ST_PL_DONE) != 0) {
        r.status = 7;
        return r;
    }
    t2 = plo_now();
    plo_pcap_close();
    plo_src_endian(0U);
    plo_plreset(0);
    usleep(1);
    if (plo_pl_powerup() != 0) {
        r.status = 8;
        return r;
    }
    plo_plreset(1);
    t3 = plo_now();
    r.t_pre = t1 - t0;
    r.t_pcap = t2 - t1;
    r.t_post = t3 - t2;
    r.t_total = t3 - t0;
    return r;
}

static int pl_bitstream_check(void) {
    uint32_t sum = 0;
    const volatile uint32_t* w = (const volatile uint32_t*)BS_ADDR;
    for (uint32_t i = 0; i < BS_SIZE / 4U; i++) {
        sum += w[i];
    }
    Xil_DCacheInvalidateRange((UINTPTR)BS_ADDR, BS_SIZE);
    return sum == BS_SUM ? 0 : -1;
}

static pl_t pl_unload(void) {
    pl_t r = {0};
    double t0 = plo_now();
    if (plo_dma_init() != 0) {
        r.status = 1;
        return r;
    }
    plo_plreset(0);
    if (plo_isolate() != 0) {
        r.status = 3;
        return r;
    }
    plo_pcap_open();
    if (plo_prog_pulse() != 0) {
        r.status = 4;
        return r;
    }
    if (Xil_In32(PLO_PCAP_STATUS) & PLO_ST_PL_DONE) {
        r.status = 9;
        return r;
    }
    plo_pcap_close();
    r.t_unload = plo_now() - t0;
    return r;
}
#endif
