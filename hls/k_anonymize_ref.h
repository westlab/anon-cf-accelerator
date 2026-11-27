// k_anonymize_ref.h: interface of the reference model of the k-anonymization accelerator
#ifndef K_ANONYMIZE_REF_H
#define K_ANONYMIZE_REF_H

#include "k_anonymize.h"

extern "C" {
void ref_k_anonymize(hls::stream<packet_t>& in_strm, hls::stream<packet_t>& out_strm, int k);
}

#endif
