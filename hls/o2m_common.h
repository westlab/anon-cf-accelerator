// o2m_common.h: stage record and similarity stage of cosine_o2m_w1 and cosine_o2m_wide
#ifndef O2M_COMMON_H
#define O2M_COMMON_H

#include "cosine_common.h"

struct o2m_rec_t {
    ap_uint<24> dot;
    ap_uint<24> ni;
    ap_uint<24> nj;
    bool last;
    bool valid;
};

static void sim_stage(hls::stream<o2m_rec_t>& rec_fifo, hls::stream<o2m_sim_t>& sim_out) {
#pragma HLS INLINE off
SIM_LOOP:
    while (true) {
#pragma HLS PIPELINE II = 1
        o2m_rec_t t = rec_fifo.read();
        if (!t.valid) {
            break;
        }

        const float sim = cos_sim(t);
        union {
            float f;
            uint32_t u;
        } cvt;
        cvt.f = sim;
        o2m_sim_t o;
        o.data = cvt.u;
        o.keep = -1;
        o.strb = -1;
        o.last = t.last ? 1 : 0;
        sim_out.write(o);
        if (t.last) {
            break;
        }
    }
}

#endif
