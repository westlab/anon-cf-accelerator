// cosine_pairwise.cpp: pairwise similarity accelerator
#include "cosine_pairwise.h"

#define WINDOW_SIZE 32
static const int MAX_WINDOWS = (MAX_USERS + WINDOW_SIZE - 1) / WINDOW_SIZE;

struct merge_result_t {
    ap_uint<24> dot;
    ap_uint<24> norm1;
    ap_uint<24> norm2;
    bool end_of_call;
    bool stream_end;
};

void compute_window(ap_uint<5> vec1_ratings[MAX_USERS], ap_uint<5> vec2_ratings[MAX_USERS], bool vec1_valid[MAX_USERS],
    bool vec2_valid[MAX_USERS], int window_id, bool end_of_call, hls::stream<merge_result_t>& merge_fifo) {
#pragma HLS INLINE off

    const int base = window_id * WINDOW_SIZE;

    ap_uint<24> total_dot = 0;
    ap_uint<24> total_norm1 = 0;
    ap_uint<24> total_norm2 = 0;

WINDOW_CALC:
    for (int j = 0; j < WINDOW_SIZE; ++j) {
#pragma HLS UNROLL
        const int idx = base + j;
        if (idx >= MAX_USERS) {
            continue;
        }
        const ap_uint<UID_WIDTH> idxu = (ap_uint<UID_WIDTH>)idx;

        const bool both_valid = vec1_valid[idxu] && vec2_valid[idxu];
        const ap_uint<5> r1 = vec1_ratings[idxu];
        const ap_uint<5> r2 = vec2_ratings[idxu];

        if (both_valid) {
            total_dot += r1 * r2;
            total_norm1 += r1 * r1;
            total_norm2 += r2 * r2;
        } else if (vec1_valid[idxu]) {
            total_norm1 += r1 * r1;
        } else if (vec2_valid[idxu]) {
            total_norm2 += r2 * r2;
        }
    }

    merge_result_t out{};
    out.dot = total_dot;
    out.norm1 = total_norm1;
    out.norm2 = total_norm2;
    out.end_of_call = end_of_call;
    out.stream_end = false;
    merge_fifo.write(out);
}

void merge_stage(hls::stream<axis_elem_in_t>& vec1_in, hls::stream<axis_elem_in_t>& vec2_in,
    hls::stream<merge_result_t>& merge_fifo) {
#pragma HLS INLINE off

    ap_uint<5> vec1_ratings[MAX_USERS];
    ap_uint<5> vec2_ratings[MAX_USERS];
    bool vec1_valid[MAX_USERS];
    bool vec2_valid[MAX_USERS];
#pragma HLS ARRAY_PARTITION variable = vec1_ratings complete
#pragma HLS ARRAY_PARTITION variable = vec2_ratings complete
#pragma HLS ARRAY_PARTITION variable = vec1_valid complete
#pragma HLS ARRAY_PARTITION variable = vec2_valid complete

    bool window_active[MAX_WINDOWS];
#pragma HLS ARRAY_PARTITION variable = window_active complete

    bool vec1_stream_ended = false;
    bool vec2_stream_ended = false;

MAIN_ITEM_LOOP:
    while (true) {
    INIT_VALID:
        for (int i = 0; i < MAX_USERS; ++i) {
#pragma HLS UNROLL
            vec1_valid[i] = false;
            vec2_valid[i] = false;
        }
    INIT_WIN:
        for (int w = 0; w < MAX_WINDOWS; ++w) {
#pragma HLS UNROLL
            window_active[w] = false;
        }
        int max1 = -1;
        int max2 = -1;
        int next_window_end = WINDOW_SIZE;

        bool vec1_done = false;
        bool vec2_done = false;

    READ_LOOP:
        while (!vec1_done || !vec2_done) {
#pragma HLS PIPELINE II = 1

            if (!vec1_done) {
                axis_elem_in_t in1 = vec1_in.read();

                const ap_uint<AXIS_WIDTH> d1 = in1.data;
                const ap_uint<5> rating1 = d1(4, 0);
                const ap_uint<UID_WIDTH> user1raw = d1(UID_MSB, UID_LSB);
                const int idx1 = int(user1raw) - 1;
                const bool last1 = d1[LAST_BIT];
                const ap_uint<UID_WIDTH> idx1u = (ap_uint<UID_WIDTH>)user1raw - 1;

                if (idx1 >= 0 && idx1 < MAX_USERS) {
                    vec1_ratings[idx1u] = rating1;
                    vec1_valid[idx1u] = true;
                    const int win1 = idx1 / WINDOW_SIZE;
                    window_active[win1] = true;

                    if (idx1 > max1) {
                        max1 = idx1;
                    }
                }
                vec1_done = last1;
                if (in1.last) {
                    vec1_stream_ended = true;
                }
            }

            if (!vec2_done) {
                axis_elem_in_t in2 = vec2_in.read();

                const ap_uint<AXIS_WIDTH> d2 = in2.data;
                const ap_uint<5> rating2 = d2(4, 0);
                const ap_uint<UID_WIDTH> user2raw = d2(UID_MSB, UID_LSB);
                const int idx2 = int(user2raw) - 1;
                const bool last2 = d2[LAST_BIT];
                const ap_uint<UID_WIDTH> idx2u = (ap_uint<UID_WIDTH>)user2raw - 1;

                if (idx2 >= 0 && idx2 < MAX_USERS) {
                    vec2_ratings[idx2u] = rating2;
                    vec2_valid[idx2u] = true;
                    const int win2 = idx2 / WINDOW_SIZE;
                    window_active[win2] = true;

                    if (idx2 > max2) {
                        max2 = idx2;
                    }
                }
                vec2_done = last2;
                if (in2.last) {
                    vec2_stream_ended = true;
                }
            }

            const int eff1 = vec1_done ? MAX_USERS : max1;
            const int eff2 = vec2_done ? MAX_USERS : max2;
            const int safe_max_user = (eff1 < eff2) ? eff1 : eff2;

            if (safe_max_user >= next_window_end) {
                const int finished_w = (next_window_end / WINDOW_SIZE) - 1;
                if (window_active[finished_w]) {
                    compute_window(vec1_ratings, vec2_ratings, vec1_valid, vec2_valid, finished_w, false, merge_fifo);
                    window_active[finished_w] = false;
                }
                next_window_end += WINDOW_SIZE;
            }
        }

    FLUSH_LOOP:
        for (int w = 0; w < MAX_WINDOWS; ++w) {
#pragma HLS LOOP_TRIPCOUNT min = MAX_WINDOWS max = MAX_WINDOWS
            if (window_active[w]) {
                compute_window(vec1_ratings, vec2_ratings, vec1_valid, vec2_valid, w, false, merge_fifo);
                window_active[w] = false;
            }
        }

        merge_result_t term{};
        term.dot = 0;
        term.norm1 = 0;
        term.norm2 = 0;
        term.end_of_call = true;
        term.stream_end = (vec1_stream_ended && vec2_stream_ended);
        merge_fifo.write(term);

        if (term.stream_end) {
            break;
        }
    }
}

void similarity_stage(hls::stream<merge_result_t>& merge_fifo, hls::stream<axis_sim_t>& sim_out) {
#pragma HLS INLINE off

    ap_uint<32 + 12> acc_dot = 0;
    ap_uint<32 + 12> acc_norm1 = 0;
    ap_uint<32 + 12> acc_norm2 = 0;

SIM_LOOP:
    while (true) {
#pragma HLS PIPELINE II = 5
        merge_result_t part = merge_fifo.read();

        acc_dot += part.dot;
        acc_norm1 += part.norm1;
        acc_norm2 += part.norm2;

        if (!part.end_of_call) {
            continue;
        }

        axis_sim_t out_pkt{};
        if (acc_norm1 == 0 || acc_norm2 == 0) {
            float zero = 0.0f;
            out_pkt.data = *reinterpret_cast<ap_uint<32>*>(&zero);
        } else {
            const float f_dot = float(acc_dot) / 16.0f;
            const float f_n1 = float(acc_norm1) / 16.0f;
            const float f_n2 = float(acc_norm2) / 16.0f;

            float denom = hls::sqrtf(f_n1) * hls::sqrtf(f_n2);
            float sim = f_dot / denom;

            union {
                float f;
                uint32_t u;
            } cvt;
            cvt.f = sim;
            out_pkt.data = cvt.u;
        }

        out_pkt.keep = -1;
        out_pkt.strb = -1;
        out_pkt.last = part.stream_end ? 1 : 0;
        sim_out.write(out_pkt);

        acc_dot = 0;
        acc_norm1 = 0;
        acc_norm2 = 0;

        if (part.stream_end) {
            break;
        }
    }
}

extern "C" {
void cosine_pairwise(
    hls::stream<axis_elem_in_t>& vec1_in, hls::stream<axis_elem_in_t>& vec2_in, hls::stream<axis_sim_t>& sim_out) {
#pragma HLS INTERFACE axis port = vec1_in
#pragma HLS INTERFACE axis port = vec2_in
#pragma HLS INTERFACE axis port = sim_out
#pragma HLS INTERFACE s_axilite port = return bundle = control
#pragma HLS DATAFLOW

    hls::stream<merge_result_t> merge_fifo;
#pragma HLS STREAM variable = merge_fifo depth = 2048

    merge_stage(vec1_in, vec2_in, merge_fifo);
    similarity_stage(merge_fifo, sim_out);
}
}
