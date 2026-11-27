// k_anonymize.cpp: k-anonymization accelerator
#include "k_anonymize.h"

struct cmd_t {
    ap_uint<8> cm1;
    bool one;
    ap_uint<5> rep;
    bool drop;
    bool end;
};

static void annotate(
    hls::stream<packet_t>& in_strm, hls::stream<record_t>& rec_strm, hls::stream<cmd_t>& cmd_strm, int anon_k) {
    ap_uint<8> k = (ap_uint<8>)anon_k;
    ap_uint<8> km1 = k - 1;
    ap_uint<8> cnt = 0;
    bool has_seg = false;
    ap_uint<5> seg_first = 0, seg_last = 0, next_first = 0, prev = 0;
    ap_uint<14> cur_mid = 0;
    bool first = true;
    packet_t pkt;
    do {
#pragma HLS PIPELINE II = 1
        pkt = in_strm.read();
        record_t cur = unpack_record(pkt.data);
        rec_strm.write(cur);

        cmd_t c;
        c.end = false;
        c.drop = false;
        c.cm1 = 0;
        c.one = false;
        c.rep = 0;
        bool emit = false;
        bool newgrp = (!first && cur.item_id != cur_mid);
        if (newgrp) {
            if (has_seg) {
                ap_uint<5> tail = (cnt > 0) ? prev : seg_last;
                c.cm1 = km1 + cnt;
                c.one = (k == 1 && cnt == 0);
                c.rep = (ap_uint<6>(seg_first) + ap_uint<6>(tail)) >> 1;
                emit = true;
            } else if (cnt > 0) {
                c.cm1 = cnt - 1;
                c.one = (cnt == 1);
                c.drop = true;
                emit = true;
            }
        }
        ap_uint<8> cnt0 = newgrp ? ap_uint<8>(0) : cnt;
        bool seg0 = newgrp ? false : has_seg;
        ap_uint<5> nf = (cnt0 == 0) ? cur.rating : next_first;
        ap_uint<8> cnt1 = cnt0 + 1;
        if (cnt0 == km1) {
            if (seg0) {
                c.cm1 = km1;
                c.one = (k == 1);
                c.rep = (ap_uint<6>(seg_first) + ap_uint<6>(seg_last)) >> 1;
                emit = true;
            }
            seg_first = nf;
            seg_last = cur.rating;
            has_seg = true;
            cnt = 0;
        } else {
            has_seg = seg0;
            cnt = cnt1;
        }
        next_first = nf;
        prev = cur.rating;
        cur_mid = cur.item_id;
        first = false;
        if (emit) {
            cmd_strm.write(c);
        }
    } while (!pkt.last);

    cmd_t c;
    c.end = false;
    c.drop = false;
    c.cm1 = 0;
    c.one = false;
    c.rep = 0;
    if (has_seg) {
        ap_uint<5> tail = (cnt > 0) ? prev : seg_last;
        c.cm1 = km1 + cnt;
        c.one = (k == 1 && cnt == 0);
        c.rep = (ap_uint<6>(seg_first) + ap_uint<6>(tail)) >> 1;
        cmd_strm.write(c);
    } else if (cnt > 0) {
        c.cm1 = cnt - 1;
        c.one = (cnt == 1);
        c.drop = true;
        cmd_strm.write(c);
    }
    cmd_t e;
    e.end = true;
    e.drop = false;
    e.cm1 = 0;
    e.one = false;
    e.rep = 0;
    cmd_strm.write(e);
}

static void apply_cmd(hls::stream<record_t>& rec_strm, hls::stream<cmd_t>& cmd_strm, hls::stream<packet_t>& out_strm) {
    ap_uint<8> remaining = 0;
    bool need = true;
    ap_uint<5> rep = 0;
    bool drop = false;
    bool done = false;
    do {
#pragma HLS PIPELINE II = 1
        if (need) {
            cmd_t c = cmd_strm.read();
            done = c.end;
            rep = c.rep;
            drop = c.drop;
            remaining = c.cm1;
            need = c.one;
        } else {
            need = (remaining == 1);
            remaining = remaining - 1;
        }
        packet_t p;
        p.keep = 0xF;
        p.strb = 0xF;
        p.dest = 0;
        p.id = 0;
        p.user = 0;
        if (done) {
            record_t e;
            e.user_id = 0;
            e.item_id = 0;
            e.rating = 0;
            e.last = true;
            p.data = pack_record(e);
            p.last = 1;
            out_strm.write(p);
        } else {
            record_t r = rec_strm.read();
            r.rating = rep;
            r.last = false;
            p.data = pack_record(r);
            p.last = 0;
            if (!drop) {
                out_strm.write(p);
            }
        }
    } while (!done);
}

extern "C" {
void k_anonymize(hls::stream<packet_t>& in_strm, hls::stream<packet_t>& out_strm, int k) {
#pragma HLS INTERFACE mode = axis register both port = in_strm
#pragma HLS INTERFACE mode = axis register both port = out_strm
#pragma HLS INTERFACE mode = s_axilite port = k bundle = CTRL
#pragma HLS INTERFACE mode = s_axilite port = return bundle = CTRL
#pragma HLS INTERFACE ap_ctrl_hs

#pragma HLS DATAFLOW
    static hls::stream<record_t> rec_strm("rec");
    static hls::stream<cmd_t> cmd_strm("cmd");
#pragma HLS STREAM variable = rec_strm depth = 1024
#pragma HLS STREAM variable = cmd_strm depth = 1024

    annotate(in_strm, rec_strm, cmd_strm, k);
    apply_cmd(rec_strm, cmd_strm, out_strm);
}
}
