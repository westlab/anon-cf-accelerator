// cosine_o2m_w1.cpp: one-to-many similarity accelerator, one element per beat
#include "cosine_o2m_w1.h"
#include "o2m_common.h"

#define O2M_BANKS 8
static const int REG_SIZE = ((MAX_USERS + O2M_BANKS - 1) / O2M_BANKS) * O2M_BANKS;

static void dot_stage(hls::stream<o2m_elem_t>& in_strm, hls::stream<o2m_rec_t>& rec_fifo) {
#pragma HLS INLINE off
    ap_uint<5> reg_i[REG_SIZE];
#pragma HLS ARRAY_PARTITION variable = reg_i cyclic factor = O2M_BANKS dim = 1
#pragma HLS BIND_STORAGE variable = reg_i type = ram_s2p impl = lutram

CLEAR:
    for (int k = 0; k < REG_SIZE / O2M_BANKS; ++k) {
#pragma HLS PIPELINE II = 1
        for (int b = 0; b < O2M_BANKS; ++b) {
#pragma HLS UNROLL
            reg_i[k * O2M_BANKS + b] = 0;
        }
    }

    ap_uint<24> ni = 0;
    bool tlast_in_i = false;
LOAD_I:
    while (true) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = MAX_USERS avg = 10
        o2m_elem_t w = in_strm.read();
        const ap_uint<AXIS_WIDTH> d = w.data;
        const ap_uint<5> r = d(4, 0);
        const ap_uint<UID_WIDTH> u = d(UID_MSB, UID_LSB);
        const bool lb = d[LAST_BIT];
        if (u >= 1 && u <= MAX_USERS) {
            const ap_uint<UID_WIDTH> idx = u - 1;
            reg_i[idx] = r;
            ni += sq5(r);
        }
        if (w.last) {
            tlast_in_i = true;
            break;
        }
        if (lb) {
            break;
        }
    }

    if (tlast_in_i) {
        o2m_rec_t t;
        t.dot = 0;
        t.ni = ni;
        t.nj = 0;
        t.last = true;
        t.valid = false;
        rec_fifo.write(t);
        return;
    }

    ap_uint<24> dot = 0;
    ap_uint<24> nj = 0;
J_LOOP:
    while (true) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 100000 avg = 20000
        o2m_elem_t w = in_strm.read();
        const ap_uint<AXIS_WIDTH> d = w.data;
        const ap_uint<5> r = d(4, 0);
        const ap_uint<UID_WIDTH> u = d(UID_MSB, UID_LSB);
        const bool lb = d[LAST_BIT];
        ap_uint<5> ri = 0;
        ap_uint<10> s = 0;
        if (u >= 1 && u <= MAX_USERS) {
            const ap_uint<UID_WIDTH> idx = u - 1;
            ri = reg_i[idx];
            s = sq5(r);
        }
        ap_uint<10> prod = r * ri;
#pragma HLS BIND_OP variable = prod op = mul impl = fabric
        const ap_uint<24> ndot = dot + prod;
        const ap_uint<24> nnj = nj + s;
        const bool tl = w.last;
        if (lb || tl) {
            o2m_rec_t t;
            t.dot = ndot;
            t.ni = ni;
            t.nj = nnj;
            t.last = tl;
            t.valid = true;
            rec_fifo.write(t);
            dot = 0;
            nj = 0;
        } else {
            dot = ndot;
            nj = nnj;
        }
        if (tl) {
            break;
        }
    }
}

extern "C" {
void cosine_o2m_w1(hls::stream<o2m_elem_t>& in_strm, hls::stream<o2m_sim_t>& sim_out) {
#pragma HLS INTERFACE axis port = in_strm
#pragma HLS INTERFACE axis port = sim_out
#pragma HLS INTERFACE s_axilite port = return bundle = control
#pragma HLS DATAFLOW
    hls::stream<o2m_rec_t> rec_fifo;
#pragma HLS STREAM variable = rec_fifo depth = 32
    dot_stage(in_strm, rec_fifo);
    sim_stage(rec_fifo, sim_out);
}
}
