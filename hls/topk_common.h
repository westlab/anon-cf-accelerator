// topk_common.h: definitions shared by cosine_o2m_topk and its reference model
#ifndef TOPK_COMMON_H
#define TOPK_COMMON_H

#include "cosine_common.h"

#ifndef TOPK_MAX_ITEMS
#define TOPK_MAX_ITEMS 10000
#endif
#define TOPK 50
#define TOPK_ID_BITS 14

typedef ap_axiu<WIDE_LANES * WIDE_WORD_BITS, 0, 0, 0> topk_in_t;
typedef ap_axiu<64, 0, 0, 0> topk_out_t;

typedef ap_uint<31 + TOPK_ID_BITS> topk_key_t;

struct tref_rec_t {
    ap_uint<24> dot;
    ap_uint<24> ni;
    ap_uint<24> nj;
    ap_uint<TOPK_ID_BITS> id;
    bool skip;
    bool last;
    bool valid;
};

struct tref_srec_t {
    ap_uint<32> sim;
    ap_uint<TOPK_ID_BITS> id;
    bool skip;
    bool last;
    bool valid;
};

void tref_dot_stage(hls::stream<topk_in_t>& in_strm, hls::stream<tref_rec_t>& rec_fifo,
    const ap_uint<16> id_table[TOPK_MAX_ITEMS], unsigned i_pos, unsigned j_pos0, bool skip_i);
void tref_sim_stage(hls::stream<tref_rec_t>& rec_fifo, hls::stream<tref_srec_t>& srec_fifo);
void tref_select_stage(hls::stream<tref_srec_t>& srec_fifo, hls::stream<topk_out_t>& out);

extern "C" {
void cosine_o2m_topk_ref(hls::stream<topk_in_t>& in_strm, hls::stream<topk_out_t>& out,
    ap_uint<16> id_table[TOPK_MAX_ITEMS], unsigned i_pos, unsigned j_pos0);
}

#endif
