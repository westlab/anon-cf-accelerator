// k_anonymize_ref.cpp: reference model of the k-anonymization accelerator
#include "k_anonymize_ref.h"

static void read_data(hls::stream<packet_t>& in_strm, hls::stream<record_t>& rec_strm) {
    packet_t pkt;
    do {
#pragma HLS PIPELINE II = 1
        pkt = in_strm.read();
        record_t r = unpack_record(pkt.data);
        rec_strm.write(r);
    } while (!pkt.last);
}

static void process_data(hls::stream<record_t>& rec_strm, hls::stream<record_t>& anon_strm, int anon_k) {
#pragma HLS INLINE off
    static record_t seg_buf[MAX_ANON_K];
    static record_t next_buf[MAX_ANON_K];
#pragma HLS bind_storage variable = seg_buf type = ram_1p impl = bram
#pragma HLS bind_storage variable = next_buf type = ram_1p impl = bram

    int seg_cnt = 0;
    int next_cnt = 0;
    ap_uint<14> cur_mid = 0;
    bool first = true;
    record_t cur;

    do {
#pragma HLS PIPELINE II = 1
        cur = rec_strm.read();
        if (first || cur.item_id != cur_mid) {
            if (!first && seg_cnt > 0) {
                ap_uint<5> rep = (next_cnt > 0 ? (seg_buf[0].rating + next_buf[next_cnt - 1].rating) >> 1
                                               : (seg_buf[0].rating + seg_buf[seg_cnt - 1].rating) >> 1);
                for (int i = 0; i < seg_cnt; i++) {
                    record_t o = seg_buf[i];
                    o.rating = rep;
                    o.last = false;
                    anon_strm.write(o);
                }
                for (int i = 0; i < next_cnt; i++) {
                    record_t o = next_buf[i];
                    o.rating = rep;
                    o.last = false;
                    anon_strm.write(o);
                }
            }
            seg_cnt = 0;
            next_cnt = 0;
            cur_mid = cur.item_id;
            first = false;
        }
        next_buf[next_cnt++] = cur;
        if (next_cnt == anon_k) {
            if (seg_cnt > 0) {
                ap_uint<5> rep_prev = (seg_buf[0].rating + seg_buf[seg_cnt - 1].rating) >> 1;
                for (int i = 0; i < seg_cnt; i++) {
                    record_t o = seg_buf[i];
                    o.rating = rep_prev;
                    o.last = false;
                    anon_strm.write(o);
                }
            }
            for (int i = 0; i < anon_k; i++) {
                seg_buf[i] = next_buf[i];
            }
            seg_cnt = anon_k;
            next_cnt = 0;
        }
    } while (!cur.last);

    if (seg_cnt > 0) {
        ap_uint<5> rep = (next_cnt > 0 ? (seg_buf[0].rating + next_buf[next_cnt - 1].rating) >> 1
                                       : (seg_buf[0].rating + seg_buf[seg_cnt - 1].rating) >> 1);
        for (int i = 0; i < seg_cnt; i++) {
            record_t o = seg_buf[i];
            o.rating = rep;
            o.last = false;
            anon_strm.write(o);
        }
        for (int i = 0; i < next_cnt; i++) {
            record_t o = next_buf[i];
            o.rating = rep;
            o.last = false;
            anon_strm.write(o);
        }
    }
    record_t end_rec;
    end_rec.user_id = 0;
    end_rec.item_id = 0;
    end_rec.rating = 0;
    end_rec.last = true;
    anon_strm.write(end_rec);
}

static void write_data(hls::stream<record_t>& anon_strm, hls::stream<packet_t>& out_strm) {
    record_t r;
    do {
#pragma HLS PIPELINE II = 1
        r = anon_strm.read();
        packet_t p;
        p.data = pack_record(r);
        p.keep = 0xF;
        p.strb = 0xF;
        p.last = r.last;
        p.dest = 0;
        p.id = 0;
        p.user = 0;
        out_strm.write(p);
    } while (!r.last);
}

extern "C" {
void ref_k_anonymize(hls::stream<packet_t>& in_strm, hls::stream<packet_t>& out_strm, int k) {
#pragma HLS INTERFACE mode = axis register both port = in_strm
#pragma HLS INTERFACE mode = axis register both port = out_strm
#pragma HLS INTERFACE mode = s_axilite port = k bundle = CTRL
#pragma HLS INTERFACE mode = s_axilite port = return bundle = CTRL
#pragma HLS INTERFACE ap_ctrl_hs

#pragma HLS DATAFLOW
    static hls::stream<record_t> rec_strm("rec");
    static hls::stream<record_t> anon_strm("anon");
#pragma HLS STREAM variable = rec_strm depth = 1024
#pragma HLS STREAM variable = anon_strm depth = 1024

    read_data(in_strm, rec_strm);
    process_data(rec_strm, anon_strm, k);
    write_data(anon_strm, out_strm);
}
}
