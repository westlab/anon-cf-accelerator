// cosine_o2m_w1.h: interface of the one-to-many similarity accelerator, one element per beat
#ifndef COSINE_O2M_W1_H
#define COSINE_O2M_W1_H

#include "cosine_common.h"

typedef ap_axiu<AXIS_WIDTH, 0, 0, 0> o2m_elem_t;
typedef ap_axiu<32, 0, 0, 0> o2m_sim_t;

extern "C" {
void cosine_o2m_w1(hls::stream<o2m_elem_t>& in_strm, hls::stream<o2m_sim_t>& sim_out);
}

#endif
