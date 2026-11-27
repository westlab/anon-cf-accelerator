// cosine_o2m_topk_ref.cpp: single-target reference model of cosine_o2m_topk
#include "topk_common.h"

void tref_select_stage(hls::stream<tref_srec_t>& srec_fifo, hls::stream<topk_out_t>& out) {
#pragma HLS INLINE off
    topk_key_t key[TOPK];
    ap_uint<1> sgn[TOPK];
#pragma HLS ARRAY_PARTITION variable = key complete
#pragma HLS ARRAY_PARTITION variable = sgn complete

INIT:
    for (int k = 0; k < TOPK; ++k) {
#pragma HLS UNROLL
        key[k] = 0;
        sgn[k] = 0;
    }

SELECT_LOOP:
    while (true) {
#pragma HLS PIPELINE II = 1
        tref_srec_t r = srec_fifo.read();
        const ap_uint<31> mag = r.sim(30, 0);
        const bool finite = (mag < ap_uint<31>(0x7F800000u));
        const bool nonzero = (mag != 0);
        const bool accept = r.valid && !r.skip && finite && nonzero;
        const topk_key_t nk = (mag, ap_uint<TOPK_ID_BITS>(ap_uint<TOPK_ID_BITS>(0x3FFF) - r.id));
        const ap_uint<1> ns = r.sim[31];

        bool gt[TOPK];
#pragma HLS ARRAY_PARTITION variable = gt complete
        for (int k = 0; k < TOPK; ++k) {
#pragma HLS UNROLL
            gt[k] = accept && (nk > key[k]);
        }
        for (int k = TOPK - 1; k >= 0; --k) {
#pragma HLS UNROLL
            if (gt[k]) {
                if (k == 0 || !gt[k - 1]) {
                    key[k] = nk;
                    sgn[k] = ns;
                } else {
                    key[k] = key[k - 1];
                    sgn[k] = sgn[k - 1];
                }
            }
        }
        if (r.last) {
            break;
        }
    }

    ap_uint<32> count = 0;
EMIT:
    for (int n = 0; n < TOPK; ++n) {
#pragma HLS PIPELINE II = 1
        if (key[0] == 0) {
            break;
        }
        const ap_uint<TOPK_ID_BITS> id = ap_uint<TOPK_ID_BITS>(0x3FFF) - key[0](TOPK_ID_BITS - 1, 0);
        ap_uint<64> d = 0;
        d(31, 0) = (sgn[0], key[0](31 + TOPK_ID_BITS - 1, TOPK_ID_BITS));
        d(45, 32) = id;
        topk_out_t o;
        o.data = d;
        o.keep = -1;
        o.strb = -1;
        o.last = 0;
        out.write(o);
        count++;
        for (int k = 0; k < TOPK - 1; ++k) {
#pragma HLS UNROLL
            key[k] = key[k + 1];
            sgn[k] = sgn[k + 1];
        }
        key[TOPK - 1] = 0;
        sgn[TOPK - 1] = 0;
    }
    topk_out_t t;
    ap_uint<64> d = 0;
    d(31, 0) = count;
    d[63] = 1;
    t.data = d;
    t.keep = -1;
    t.strb = -1;
    t.last = 1;
    out.write(t);
}

extern "C" {
void cosine_o2m_topk_ref(hls::stream<topk_in_t>& in_strm, hls::stream<topk_out_t>& out,
    ap_uint<16> id_table[TOPK_MAX_ITEMS], unsigned i_pos, unsigned j_pos0) {
#pragma HLS INTERFACE axis port = in_strm
#pragma HLS INTERFACE axis port = out
#pragma HLS INTERFACE s_axilite port = id_table bundle = control
#pragma HLS INTERFACE s_axilite port = i_pos bundle = control
#pragma HLS INTERFACE s_axilite port = j_pos0 bundle = control
#pragma HLS INTERFACE s_axilite port = return bundle = control
#pragma HLS DATAFLOW
    hls::stream<tref_rec_t> rec_fifo;
    hls::stream<tref_srec_t> srec_fifo;
#pragma HLS STREAM variable = rec_fifo depth = 32
#pragma HLS STREAM variable = srec_fifo depth = 32
    tref_dot_stage(in_strm, rec_fifo, id_table, i_pos, j_pos0, true);
    tref_sim_stage(rec_fifo, srec_fifo);
    tref_select_stage(srec_fifo, out);
}
}
