// cosine_o2m_topk.cpp: one-to-many similarity accelerator with top-K selection for P targets
#include "cosine_o2m_topk.h"

static const int REG_SIZE = (1 << UID_WIDTH);

static unsigned topk_clamp_n(unsigned n_i) {
#pragma HLS INLINE
    return (n_i > (unsigned)TOPK_P) ? (unsigned)TOPK_P : (n_i == 0 ? 1u : n_i);
}

#if defined(TOPK_TB_HOOK) && !defined(__SYNTHESIS__)
int g_topk_skip_undo = 0;
#endif

void topk_dot_stage(hls::stream<topk_in_t>& in_strm, hls::stream<topk_rec_t>& rec_fifo, hls::stream<bool>& undo_done,
    const ap_uint<16> id_table[TOPK_MAX_ITEMS], unsigned i_pos0, unsigned j_pos0, unsigned n_i, unsigned clr_all) {
#pragma HLS INLINE off
    static ap_uint<5> reg_i[TOPK_P][WIDE_LANES][REG_SIZE];
#pragma HLS ARRAY_PARTITION variable = reg_i complete dim = 1
#pragma HLS ARRAY_PARTITION variable = reg_i complete dim = 2
#pragma HLS BIND_STORAGE variable = reg_i type = ram_s2p impl = lutram

    ap_uint<UID_WIDTH> ulist[TOPK_P][MAX_USERS];
#pragma HLS ARRAY_PARTITION variable = ulist complete dim = 1
    ap_uint<24> ni[TOPK_P];
    ap_uint<12> cnt[TOPK_P];
    bool ovf[TOPK_P];
#pragma HLS ARRAY_PARTITION variable = ni complete
#pragma HLS ARRAY_PARTITION variable = cnt complete
#pragma HLS ARRAY_PARTITION variable = ovf complete

    const unsigned n = topk_clamp_n(n_i);
    for (int p = 0; p < TOPK_P; ++p) {
#pragma HLS UNROLL
        ni[p] = 0;
        cnt[p] = 0;
        ovf[p] = false;
    }

    if (clr_all != 0) {
    CLR_ALL:
        for (int a = 0; a <= MAX_USERS; ++a) {
#pragma HLS PIPELINE II = 1
            for (int p = 0; p < TOPK_P; ++p) {
#pragma HLS UNROLL
                for (int b = 0; b < WIDE_LANES; ++b) {
#pragma HLS UNROLL
                    reg_i[p][b][a] = 0;
                }
            }
        }
    }

    bool tlast_in_i = false;
LOAD_T:
    for (int p = 0; p < TOPK_P; ++p) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = TOPK_P
        if (p < (int)n && !tlast_in_i) {
            ap_uint<24> acc = 0;
            ap_uint<12> c = 0;
            bool ov = false;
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
                        for (int pp = 0; pp < TOPK_P; ++pp) {
#pragma HLS UNROLL
                            for (int b = 0; b < WIDE_LANES; ++b) {
#pragma HLS UNROLL
                                if (pp == p) {
                                    reg_i[pp][b][u] = r;
                                }
                            }
                        }
                        acc += sq5(r);
                        if (r != 0) {
                            if (c < MAX_USERS) {
                                ulist[p][c] = u;
                                c++;
                            } else {
                                ov = true;
                            }
                        }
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
            ni[p] = acc;
            cnt[p] = c;
            ovf[p] = ov;
        }
    }

    if (tlast_in_i) {
        topk_rec_t t;
        for (int p = 0; p < TOPK_P; ++p) {
#pragma HLS UNROLL
            t.dot[p] = 0;
            t.ni[p] = ni[p];
        }
        t.nj = 0;
        t.id = 0;
        t.skip = 0;
        t.last = true;
        t.valid = false;
        rec_fifo.write(t);
    } else {
        unsigned ipos[TOPK_P];
#pragma HLS ARRAY_PARTITION variable = ipos complete
        ap_uint<24> dot[TOPK_P];
#pragma HLS ARRAY_PARTITION variable = dot complete
        for (int p = 0; p < TOPK_P; ++p) {
#pragma HLS UNROLL
            ipos[p] = i_pos0 + (unsigned)p;
            dot[p] = 0;
        }
        ap_uint<24> nj = 0;
        ap_uint<TOPK_ID_BITS> pos = j_pos0;
    J_LOOP:
        while (true) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 13000 avg = 2500
            topk_in_t w = in_strm.read();
            const ap_uint<WIDE_LANES * WIDE_WORD_BITS> beat = w.data;
            ap_uint<14> psum[TOPK_P];
#pragma HLS ARRAY_PARTITION variable = psum complete
            ap_uint<14> ssum = 0;
            bool any_last = false;
            for (int p = 0; p < TOPK_P; ++p) {
#pragma HLS UNROLL
                psum[p] = 0;
            }
            for (int k = 0; k < WIDE_LANES; ++k) {
#pragma HLS UNROLL
                const ap_uint<WIDE_WORD_BITS> d = lane_word(beat, k);
                const ap_uint<5> r = d(4, 0);
                const ap_uint<UID_WIDTH> u = d(UID_MSB, UID_LSB);
                const bool in_rng = (u >= 1 && u <= MAX_USERS);
                for (int p = 0; p < TOPK_P; ++p) {
#pragma HLS UNROLL
                    const ap_uint<5> ri = in_rng ? reg_i[p][k][u] : ap_uint<5>(0);
                    ap_uint<10> prod = r * ri;
#pragma HLS BIND_OP variable = prod op = mul impl = fabric
                    psum[p] += prod;
                }
                const ap_uint<10> s = in_rng ? sq5(r) : ap_uint<10>(0);
                ssum += s;
                if (d[LAST_BIT]) {
                    any_last = true;
                }
            }
            const ap_uint<24> nnj = nj + ssum;
            const bool tl = w.last;
            if (any_last || tl) {
                topk_rec_t t;
                ap_uint<TOPK_P> sk = 0;
                for (int p = 0; p < TOPK_P; ++p) {
#pragma HLS UNROLL
                    t.dot[p] = dot[p] + psum[p];
                    t.ni[p] = ni[p];
                    sk[p] = (pos == ipos[p]);
                    dot[p] = 0;
                }
                t.nj = nnj;
                t.id = id_table[pos](TOPK_ID_BITS - 1, 0);
                t.skip = sk;
                t.last = tl;
                t.valid = true;
                rec_fifo.write(t);
                nj = 0;
                pos = pos + 1;
            } else {
                for (int p = 0; p < TOPK_P; ++p) {
#pragma HLS UNROLL
                    dot[p] = dot[p] + psum[p];
                }
                nj = nnj;
            }
            if (tl) {
                break;
            }
        }
    }

    ap_uint<12> maxc = 0;
    bool any_ovf = false;
    for (int p = 0; p < TOPK_P; ++p) {
#pragma HLS UNROLL
        if (cnt[p] > maxc) {
            maxc = cnt[p];
        }
        if (ovf[p]) {
            any_ovf = true;
        }
    }
#if defined(TOPK_TB_HOOK) && !defined(__SYNTHESIS__)
    if (g_topk_skip_undo) {
        maxc = 0;
        any_ovf = false;
    }
#endif
UNDO:
    for (int c = 0; c < (int)maxc; ++c) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 0 max = MAX_USERS avg = 40
        for (int p = 0; p < TOPK_P; ++p) {
#pragma HLS UNROLL
            if (c < (int)cnt[p]) {
                const ap_uint<UID_WIDTH> uid = ulist[p][c];
                for (int b = 0; b < WIDE_LANES; ++b) {
#pragma HLS UNROLL
                    reg_i[p][b][uid] = 0;
                }
            }
        }
    }
    if (any_ovf) {
    UNDO_FULL:
        for (int a = 0; a <= MAX_USERS; ++a) {
#pragma HLS PIPELINE II = 1
            for (int p = 0; p < TOPK_P; ++p) {
#pragma HLS UNROLL
                for (int b = 0; b < WIDE_LANES; ++b) {
#pragma HLS UNROLL
                    if (ovf[p]) {
                        reg_i[p][b][a] = 0;
                    }
                }
            }
        }
    }
    undo_done.write(true);
}

void topk_sim_stage(hls::stream<topk_rec_t>& rec_fifo, hls::stream<topk_srec_t>& srec_fifo) {
#pragma HLS INLINE off
SIM_LOOP:
    while (true) {
#pragma HLS PIPELINE II = 1
        topk_rec_t t = rec_fifo.read();
        topk_srec_t o;
        const float f_n2 = div16_exact((float)t.nj);
        const float sq_n2 = hls::sqrtf(f_n2);
        for (int p = 0; p < TOPK_P; ++p) {
#pragma HLS UNROLL
            float sim = 0.0f;
            if (t.valid) {
                if (t.ni[p] == 0 || t.nj == 0) {
                    sim = 0.0f;
                } else {
                    const float f_dot = div16_exact((float)t.dot[p]);
                    const float f_n1 = div16_exact((float)t.ni[p]);
                    const float denom = hls::sqrtf(f_n1) * sq_n2;
                    sim = f_dot / denom;
                }
            }
            union {
                float f;
                uint32_t u;
            } cvt;
            cvt.f = sim;
            topk_pack_key(cvt.u, t.id, t.skip[p], t.valid, o.key[p], o.sgn[p]);
        }
        o.last = t.last;
        srec_fifo.write(o);
        if (t.last) {
            break;
        }
    }
}

static void topk_insert(topk_key_t key[TOPK], ap_uint<1> sgn[TOPK], topk_key_t nk, ap_uint<1> ns) {
#pragma HLS INLINE
    bool gt[TOPK];
#pragma HLS ARRAY_PARTITION variable = gt complete
    for (int k = 0; k < TOPK; ++k) {
#pragma HLS UNROLL
        gt[k] = (nk > key[k]);
    }
    topk_key_t nkey[TOPK];
    ap_uint<1> nsgn[TOPK];
#pragma HLS ARRAY_PARTITION variable = nkey complete
#pragma HLS ARRAY_PARTITION variable = nsgn complete
    for (int k = 0; k < TOPK; ++k) {
#pragma HLS UNROLL
        const bool shift = (k == 0) ? false : gt[k - 1];
        const bool first = gt[k] && !shift;
        const topk_key_t pk = (k == 0) ? topk_key_t(0) : key[k - 1];
        const ap_uint<1> ps = (k == 0) ? ap_uint<1>(0) : sgn[k - 1];
        nkey[k] = shift ? pk : (first ? nk : key[k]);
        nsgn[k] = shift ? ps : (first ? ns : sgn[k]);
    }
    for (int k = 0; k < TOPK; ++k) {
#pragma HLS UNROLL
        key[k] = nkey[k];
        sgn[k] = nsgn[k];
    }
}

static void topk_emit_one(hls::stream<topk_out_t>& out, hls::stream<bool>& undo_done, topk_key_t key[TOPK],
    ap_uint<1> sgn[TOPK], int p, bool last_target) {
#pragma HLS INLINE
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
    if (last_target) {
        (void)undo_done.read();
    }
    topk_out_t t;
    ap_uint<64> d = 0;
    d(31, 0) = count;
    d(55, 48) = p;
    d[63] = 1;
    t.data = d;
    t.keep = -1;
    t.strb = -1;
    t.last = last_target;
    out.write(t);
}

template <int P> struct topk_sel_t {
    static void run(const topk_srec_t& r, topk_key_t key[TOPK_P][TOPK], ap_uint<1> sgn[TOPK_P][TOPK]) {
#pragma HLS INLINE
        topk_insert(key[P], sgn[P], r.key[P], r.sgn[P]);
        topk_sel_t<P + 1>::run(r, key, sgn);
    }
};
template <> struct topk_sel_t<TOPK_P> {
    static void run(const topk_srec_t&, topk_key_t[TOPK_P][TOPK], ap_uint<1>[TOPK_P][TOPK]) {
#pragma HLS INLINE
    }
};

void topk_select_stage(
    hls::stream<topk_srec_t>& srec_fifo, hls::stream<bool>& undo_done, hls::stream<topk_out_t>& out, unsigned n_i) {
#pragma HLS INLINE off
    topk_key_t key[TOPK_P][TOPK];
    ap_uint<1> sgn[TOPK_P][TOPK];
#pragma HLS ARRAY_PARTITION variable = key complete dim = 0
#pragma HLS ARRAY_PARTITION variable = sgn complete dim = 0

    const unsigned n = topk_clamp_n(n_i);
INIT:
    for (int p = 0; p < TOPK_P; ++p) {
#pragma HLS UNROLL
        for (int k = 0; k < TOPK; ++k) {
#pragma HLS UNROLL
            key[p][k] = 0;
            sgn[p][k] = 0;
        }
    }

SELECT_LOOP:
    while (true) {
#pragma HLS PIPELINE II = 1
        topk_srec_t r = srec_fifo.read();
        topk_sel_t<0>::run(r, key, sgn);
        if (r.last) {
            break;
        }
    }

EMIT_T:
    for (int p = 0; p < TOPK_P; ++p) {
#pragma HLS UNROLL
        if (p < (int)n) {
            topk_emit_one(out, undo_done, key[p], sgn[p], p, p == (int)n - 1);
        }
    }
}

extern "C" {
void cosine_o2m_topk(hls::stream<topk_in_t>& in_strm, hls::stream<topk_out_t>& out,
    ap_uint<16> id_table[TOPK_MAX_ITEMS], unsigned i_pos0, unsigned j_pos0, unsigned n_i, unsigned clr_all) {
#pragma HLS INTERFACE axis port = in_strm
#pragma HLS INTERFACE axis port = out
#pragma HLS INTERFACE s_axilite port = id_table bundle = control
#pragma HLS INTERFACE s_axilite port = i_pos0 bundle = control
#pragma HLS INTERFACE s_axilite port = j_pos0 bundle = control
#pragma HLS INTERFACE s_axilite port = n_i bundle = control
#pragma HLS INTERFACE s_axilite port = clr_all bundle = control
#pragma HLS INTERFACE s_axilite port = return bundle = control
#pragma HLS DATAFLOW
    hls::stream<topk_rec_t> rec_fifo;
    hls::stream<topk_srec_t> srec_fifo;
    hls::stream<bool> undo_done;
#pragma HLS STREAM variable = rec_fifo depth = 32
#pragma HLS STREAM variable = srec_fifo depth = 32
#pragma HLS STREAM variable = undo_done depth = 2
    topk_dot_stage(in_strm, rec_fifo, undo_done, id_table, i_pos0, j_pos0, n_i, clr_all);
    topk_sim_stage(rec_fifo, srec_fifo);
    topk_select_stage(srec_fifo, undo_done, out, n_i);
}
}
