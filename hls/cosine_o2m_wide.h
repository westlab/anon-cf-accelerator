// cosine_o2m_wide.h: interface of the one-to-many similarity accelerator, several elements per beat
#ifndef COSINE_O2M_WIDE_H
#define COSINE_O2M_WIDE_H

#include "cosine_common.h"

typedef ap_axiu<WIDE_LANES * WIDE_WORD_BITS, 0, 0, 0> o2m_elem_t;
typedef ap_axiu<32, 0, 0, 0> o2m_sim_t;

extern "C" {
void cosine_o2m_wide(hls::stream<o2m_elem_t>& in_strm, hls::stream<o2m_sim_t>& sim_out);
}

#endif
