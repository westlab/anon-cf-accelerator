// cosine_pairwise.h: interface of the pairwise similarity accelerator
#ifndef COSINE_PAIRWISE_H
#define COSINE_PAIRWISE_H

#include "cosine_common.h"

typedef ap_axiu<AXIS_WIDTH, 0, 0, 0> axis_elem_in_t;
typedef ap_axiu<32, 0, 0, 0> axis_sim_t;

extern "C" {
void cosine_pairwise(
    hls::stream<axis_elem_in_t>& vec1_in, hls::stream<axis_elem_in_t>& vec2_in, hls::stream<axis_sim_t>& sim_out);
}

#endif
