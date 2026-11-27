// cosine_o2m_wide.cpp: one-to-many similarity accelerator, several elements per beat
#include "cosine_o2m_wide.h"
#include "o2m_common.h"

static const int REG_SIZE = (1 << UID_WIDTH);

static void dot_stage(hls::stream<o2m_elem_t>& in_strm, hls::stream<o2m_rec_t>& rec_fifo) {
#pragma HLS INLINE off
    ap_uint<5> reg_i[WIDE_LANES][REG_SIZE];
#pragma HLS ARRAY_PARTITION variable = reg_i complete dim = 1
#pragma HLS BIND_STORAGE variable = reg_i type = ram_s2p impl = lutram

CLEAR:
    for (int a = 0; a <= MAX_USERS; ++a) {
#pragma HLS PIPELINE II = 1
        for (int b = 0; b < WIDE_LANES; ++b) {
#pragma HLS UNROLL
            reg_i[b][a] = 0;
        }
    }

    ap_uint<24> ni = 0;
    bool tlast_in_i = false;
LOAD_I:
    while (true) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 80 avg = 40
        o2m_elem_t w = in_strm.read();
        const ap_uint<WIDE_LANES * WIDE_WORD_BITS> beat = w.data;
        bool any_last = false;
    LOAD_I_WORD:
        for (int k = 0; k < WIDE_LANES; ++k) {
#pragma HLS PIPELINE II = 1
            const ap_uint<WIDE_WORD_BITS> d = lane_word(beat, k);
            const ap_uint<5> r = d(4, 0);
            const ap_uint<UID_WIDTH> u = d(UID_MSB, UID_LSB);
            if (u >= 1 && u <= MAX_USERS) {
                for (int b = 0; b < WIDE_LANES; ++b) {
#pragma HLS UNROLL
                    reg_i[b][u] = r;
                }
                ni += sq5(r);
            }
            if (d[LAST_BIT]) {
                any_last = true;
            }
        }
        if (w.last) {
            tlast_in_i = true;
            break;
        }
        if (any_last) {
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
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 13000 avg = 2500
        o2m_elem_t w = in_strm.read();
        const ap_uint<WIDE_LANES * WIDE_WORD_BITS> beat = w.data;
        ap_uint<14> psum = 0;
        ap_uint<14> ssum = 0;
        bool any_last = false;
        for (int k = 0; k < WIDE_LANES; ++k) {
#pragma HLS UNROLL
            const ap_uint<WIDE_WORD_BITS> d = lane_word(beat, k);
            const ap_uint<5> r = d(4, 0);
            const ap_uint<UID_WIDTH> u = d(UID_MSB, UID_LSB);
            const bool in_rng = (u >= 1 && u <= MAX_USERS);
            const ap_uint<5> ri = in_rng ? reg_i[k][u] : ap_uint<5>(0);
            ap_uint<10> prod = r * ri;
#pragma HLS BIND_OP variable = prod op = mul impl = fabric
            const ap_uint<10> s = in_rng ? sq5(r) : ap_uint<10>(0);
            psum += prod;
            ssum += s;
            if (d[LAST_BIT]) {
                any_last = true;
            }
        }
        const ap_uint<24> ndot = dot + psum;
        const ap_uint<24> nnj = nj + ssum;
        const bool tl = w.last;
        if (any_last || tl) {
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
void cosine_o2m_wide(hls::stream<o2m_elem_t>& in_strm, hls::stream<o2m_sim_t>& sim_out) {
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
