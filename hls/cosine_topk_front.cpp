// cosine_topk_front.cpp: dot and similarity stages of the reference model
#include "topk_common.h"

static const int REG_SIZE = (1 << UID_WIDTH);

void tref_dot_stage(hls::stream<topk_in_t>& in_strm, hls::stream<tref_rec_t>& rec_fifo,
    const ap_uint<16> id_table[TOPK_MAX_ITEMS], unsigned i_pos, unsigned j_pos0, bool skip_i) {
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
        topk_in_t w = in_strm.read();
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
        tref_rec_t t;
        t.dot = 0;
        t.ni = ni;
        t.nj = 0;
        t.id = 0;
        t.skip = false;
        t.last = true;
        t.valid = false;
        rec_fifo.write(t);
        return;
    }

    ap_uint<24> dot = 0;
    ap_uint<24> nj = 0;
    ap_uint<TOPK_ID_BITS> pos = j_pos0;
J_LOOP:
    while (true) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 13000 avg = 2500
        topk_in_t w = in_strm.read();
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
            tref_rec_t t;
            t.dot = ndot;
            t.ni = ni;
            t.nj = nnj;
            t.id = id_table[pos](TOPK_ID_BITS - 1, 0);
            t.skip = skip_i && (pos == i_pos);
            t.last = tl;
            t.valid = true;
            rec_fifo.write(t);
            dot = 0;
            nj = 0;
            pos = pos + 1;
        } else {
            dot = ndot;
            nj = nnj;
        }
        if (tl) {
            break;
        }
    }
}

void tref_sim_stage(hls::stream<tref_rec_t>& rec_fifo, hls::stream<tref_srec_t>& srec_fifo) {
#pragma HLS INLINE off
SIM_LOOP:
    while (true) {
#pragma HLS PIPELINE II = 1
        tref_rec_t t = rec_fifo.read();
        float sim = 0.0f;
        if (t.valid) {
            sim = cos_sim(t);
        }
        union {
            float f;
            uint32_t u;
        } cvt;
        cvt.f = sim;
        tref_srec_t o;
        o.sim = cvt.u;
        o.id = t.id;
        o.skip = t.skip;
        o.last = t.last;
        o.valid = t.valid;
        srec_fifo.write(o);
        if (t.last) {
            break;
        }
    }
}
