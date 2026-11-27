// k_anonymize.h: interface of the k-anonymization accelerator
#ifndef K_ANONYMIZE_H
#define K_ANONYMIZE_H

#include <ap_int.h>
#include <hls_stream.h>
#include <ap_axi_sdata.h>

#define MAX_ANON_K 100

#ifndef UID_WIDTH
#define UID_WIDTH 10
#endif

struct record_t {
    ap_uint<UID_WIDTH> user_id;
    ap_uint<14> item_id;
    ap_uint<5> rating;
    bool last;
};

typedef ap_axiu<32, 1, 1, 1> packet_t;

static const int REC_UID_LSB = 0;
static const int REC_UID_MSB = UID_WIDTH - 1;
static const int REC_IID_LSB = UID_WIDTH;
static const int REC_IID_MSB = UID_WIDTH + 13;
static const int REC_RQ_LSB = UID_WIDTH + 14;
static const int REC_RQ_MSB = UID_WIDTH + 18;
static const int REC_LAST_BIT = UID_WIDTH + 19;

inline ap_uint<32> pack_record(const record_t& r) {
#pragma HLS INLINE
    ap_uint<32> d = 0;
    d.range(REC_UID_MSB, REC_UID_LSB) = r.user_id;
    d.range(REC_IID_MSB, REC_IID_LSB) = r.item_id;
    d.range(REC_RQ_MSB, REC_RQ_LSB) = r.rating;
    d[REC_LAST_BIT] = r.last ? 1 : 0;
    return d;
}

inline record_t unpack_record(const ap_uint<32>& d) {
#pragma HLS INLINE
    record_t r;
    r.user_id = d.range(REC_UID_MSB, REC_UID_LSB);
    r.item_id = d.range(REC_IID_MSB, REC_IID_LSB);
    r.rating = d.range(REC_RQ_MSB, REC_RQ_LSB);
    r.last = d[REC_LAST_BIT];
    return r;
}

extern "C" {
void k_anonymize(hls::stream<packet_t>& in_strm, hls::stream<packet_t>& out_strm, int k);
}

#endif
