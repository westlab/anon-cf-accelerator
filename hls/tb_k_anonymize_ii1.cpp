// tb_k_anonymize_ii1.cpp: testbench of the k-anonymization accelerator against the reference model
#ifndef CSV_PATH
#define CSV_PATH "train_data.csv"
#endif
#include "k_anonymize_ref.h"
#include "tb_kanon_common.h"
#include <algorithm>
#include <iostream>
#include <cstdlib>
static long errors = 0;
static void run(const std::vector<rec_t>& buf, int k, const char* tag, bool verbose) {
    hls::stream<packet_t> in("in"), out("out"), rin("rin"), rout("rout");
    size_t N = buf.size();
    for (size_t i = 0; i < N; i++) {
        record_t rr;
        rr.user_id = buf[i].uid;
        rr.item_id = buf[i].iid;
        rr.rating = buf[i].rq;
        rr.last = (i + 1 == N);
        packet_t p = make_pkt(pack_record(rr), rr.last);
        in.write(p);
        rin.write(p);
    }
    k_anonymize(in, out, k);
    ref_k_anonymize(rin, rout, k);
    size_t n = 0;
    long bad = 0;
    while (!out.empty() && !rout.empty()) {
        packet_t a = out.read(), b = rout.read();
        n++;
        if (a.data != b.data || a.last != b.last || a.keep != b.keep) {
            bad++;
        }
    }
    if (!out.empty() || !rout.empty()) {
        bad++;
        while (!out.empty()) {
            out.read();
        }
        while (!rout.empty()) {
            rout.read();
        }
    }
    errors += bad;
    if (verbose || bad) {
        std::cout << tag << " k=" << k << " in=" << N << " out=" << n << " mismatch=" << bad << "\n";
    }
}
int main() {
    std::vector<rec_t> buf;
    if (!load_csv(CSV_PATH, buf)) {
        std::cerr << "CSV open failed\n";
        return 1;
    }
    std::sort(buf.begin(), buf.end(), rec_less);
#ifdef COSIM_SHORT
    int ks[3] = {2, 10, 20};
    for (int t = 0; t < 3; t++) {
        run(buf, ks[t], "ML", true);
    }
#else
    for (int k = 2; k <= 20; k++) {
        run(buf, k, "ML", true);
    }
    srand(1);
    long cases = 0;
    for (int t = 0; t < 3000; t++) {
        int k = (t % 7 == 0) ? 1 + rand() % 100 : 1 + rand() % 8;
        int groups = 1 + rand() % 6;
        std::vector<rec_t> v;
        for (int g = 0; g < groups; g++) {
            int n = (rand() % 4 == 0) ? 1 + rand() % (3 * k + 2) : 1 + rand() % (k + 3);
            for (int i = 0; i < n; i++) {
                v.push_back(
                    {(unsigned)rand() & ((1u << UID_WIDTH) - 1), (unsigned)(g * 5 + 1), (unsigned)rand() & 0x1F});
            }
        }
        std::sort(v.begin(), v.end(), rec_less);
        run(v, k, "RND", false);
        cases++;
    }
    std::cout << "random cases=" << cases << "\n";
#endif
    std::cout << "TOTAL mismatch=" << errors << "\n";
    return errors ? 1 : 0;
}
