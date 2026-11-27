// cosine_common.h: word format, size parameters, and arithmetic shared by the similarity accelerators
#ifndef COSINE_COMMON_H
#define COSINE_COMMON_H

#include <hls_stream.h>
#include <ap_axi_sdata.h>
#include <ap_int.h>
#include <hls_math.h>
#include <stdint.h>

#ifndef MAX_USERS
#define MAX_USERS 610
#endif
#ifndef UID_WIDTH
#define UID_WIDTH 10
#endif
#ifndef AXIS_WIDTH
#define AXIS_WIDTH 16
#endif
#ifndef WIDE_LANES
#define WIDE_LANES 8
#endif
#ifndef WIDE_WORD_BITS
#define WIDE_WORD_BITS 16
#endif

static const int RATING_BITS = 5;
static const int UID_LSB = RATING_BITS;
static const int UID_MSB = RATING_BITS + UID_WIDTH - 1;
static const int LAST_BIT = RATING_BITS + UID_WIDTH;

static inline ap_uint<WIDE_WORD_BITS> lane_word(const ap_uint<WIDE_LANES * WIDE_WORD_BITS>& beat, int k) {
#pragma HLS INLINE
    return beat((k + 1) * WIDE_WORD_BITS - 1, k * WIDE_WORD_BITS);
}

static inline ap_uint<10> sq5(ap_uint<5> r) {
#pragma HLS INLINE
    static const ap_uint<10> tbl[32] = {0, 1, 4, 9, 16, 25, 36, 49, 64, 81, 100, 121, 144, 169, 196, 225, 256, 289, 324,
        361, 400, 441, 484, 529, 576, 625, 676, 729, 784, 841, 900, 961};
    return tbl[r];
}

static inline float div16_exact(float x) {
#pragma HLS INLINE
    union {
        float f;
        uint32_t u;
    } c;
    c.f = x;
    if (c.u == 0) {
        return x;
    }
    c.u -= (4u << 23);
    return c.f;
}

template <typename R> static inline float cos_sim(const R& t) {
#pragma HLS INLINE
    float sim;
    if (t.ni == 0 || t.nj == 0) {
        sim = 0.0f;
    } else {
        const float f_dot = div16_exact((float)t.dot);
        const float f_n1 = div16_exact((float)t.ni);
        const float f_n2 = div16_exact((float)t.nj);
        const float denom = hls::sqrtf(f_n1) * hls::sqrtf(f_n2);
        sim = f_dot / denom;
    }
    return sim;
}

#endif
