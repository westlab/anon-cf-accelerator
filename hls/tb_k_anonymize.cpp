// tb_k_anonymize.cpp: testbench of the k-anonymization accelerator, hand-made case
#include "tb_kanon_common.h"
#include <hls_stream.h>
#include <ap_int.h>
#include <iostream>

ap_uint<5> float_to_q32(float f) {
    if (f < 0.0f) {
        f = 0.0f;
    }
    if (f > 7.75f) {
        f = 7.75f;
    }
    return (ap_uint<5>)(f * 4.0f);
}

float q32_to_float(ap_uint<5> q) {
    return (float)q / 4.0f;
}

void push_record(
    hls::stream<packet_t>& strm, ap_uint<UID_WIDTH> uid, ap_uint<14> iid, ap_uint<5> rating, bool last_flag) {
    record_t rr;
    rr.user_id = uid;
    rr.item_id = iid;
    rr.rating = rating;
    rr.last = last_flag;
    strm.write(make_pkt(pack_record(rr), last_flag));
}

void scenario_manual(hls::stream<packet_t>& in_strm, int anon_k) {
    std::vector<record_t> recs = {{5, 10, float_to_q32(1.0f), false}, {10, 20, float_to_q32(2.0f), false},
        {11, 20, float_to_q32(3.0f), false}, {20, 30, float_to_q32(1.0f), false}, {21, 30, float_to_q32(2.0f), false},
        {22, 30, float_to_q32(3.0f), false}, {23, 30, float_to_q32(4.0f), false}, {24, 30, float_to_q32(5.0f), false}};
    for (auto& r : recs) {
        push_record(in_strm, r.user_id, r.item_id, r.rating, false);
    }
    push_record(in_strm, 0, 0, 0, true);
    std::cout << "[SCENARIO MANUAL k=" << anon_k << "] injected\n";
}

void read_and_print(hls::stream<packet_t>& out_strm) {
    std::cout << "  -> results:\n";
    while (true) {
        packet_t p = out_strm.read();
        ap_uint<32> d = p.data;
        bool last = p.last;
        record_t rr = unpack_record(d);
        ap_uint<UID_WIDTH> uid = rr.user_id;
        ap_uint<14> iid = rr.item_id;
        float rating = q32_to_float(rr.rating);
        if (last) {
            break;
        }
        std::cout << "    user=" << uid << " item=" << iid << " rating=" << rating << "\n";
    }
    std::cout << "-----\n";
}

int main() {
    hls::stream<packet_t> in_strm("in"), out_strm("out");

    scenario_manual(in_strm, 2);
    k_anonymize(in_strm, out_strm, 2);
    read_and_print(out_strm);

    return 0;
}
