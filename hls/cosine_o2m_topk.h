// cosine_o2m_topk.h: interface of the similarity accelerator with top-K selection
#ifndef COSINE_O2M_TOPK_H
#define COSINE_O2M_TOPK_H

#include "topk_common.h"

#ifndef TOPK_P
#define TOPK_P 4
#endif

struct topk_rec_t {
    ap_uint<24> dot[TOPK_P];
    ap_uint<24> ni[TOPK_P];
    ap_uint<24> nj;
    ap_uint<TOPK_ID_BITS> id;
    ap_uint<TOPK_P> skip;
    bool last;
    bool valid;
};

struct topk_srec_t {
    topk_key_t key[TOPK_P];
    ap_uint<1> sgn[TOPK_P];
    bool last;
};

inline void topk_pack_key(
    ap_uint<32> sim, ap_uint<TOPK_ID_BITS> id, bool skip, bool valid, topk_key_t& key, ap_uint<1>& sgn) {
#pragma HLS INLINE
    const ap_uint<31> mag = sim(30, 0);
    const bool accept = valid && !skip && (mag < ap_uint<31>(0x7F800000u)) && (mag != 0);
    const topk_key_t nk = (mag, ap_uint<TOPK_ID_BITS>(ap_uint<TOPK_ID_BITS>(0x3FFF) - id));
    key = accept ? nk : topk_key_t(0);
    sgn = sim[31];
}

void topk_dot_stage(hls::stream<topk_in_t>& in_strm, hls::stream<topk_rec_t>& rec_fifo, hls::stream<bool>& undo_done,
    const ap_uint<16> id_table[TOPK_MAX_ITEMS], unsigned i_pos0, unsigned j_pos0, unsigned n_i, unsigned clr_all);
void topk_sim_stage(hls::stream<topk_rec_t>& rec_fifo, hls::stream<topk_srec_t>& srec_fifo);
void topk_select_stage(
    hls::stream<topk_srec_t>& srec_fifo, hls::stream<bool>& undo_done, hls::stream<topk_out_t>& out, unsigned n_i);

#if defined(TOPK_TB_HOOK) && !defined(__SYNTHESIS__)
extern int g_topk_skip_undo;
#endif

extern "C" {
void cosine_o2m_topk(hls::stream<topk_in_t>& in_strm, hls::stream<topk_out_t>& out,
    ap_uint<16> id_table[TOPK_MAX_ITEMS], unsigned i_pos0, unsigned j_pos0, unsigned n_i, unsigned clr_all);
}

#endif
