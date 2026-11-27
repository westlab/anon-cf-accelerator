// tb_k_anonymize_bnd.cpp: testbench of the k-anonymization accelerator with the boundary vectors
#ifndef CSV_PATH
#define CSV_PATH "train_data.csv"
#endif
#ifndef VEC_DIR_DEFAULT
#define VEC_DIR_DEFAULT "testvectors/kanon"
#endif
#include "k_anonymize_ref.h"
#include "tb_kanon_common.h"
#include <set>
#include <algorithm>
#include <iostream>
#include <cstdio>
#include <cstdlib>

static std::string vec_dir() {
    const char* e = getenv("KANON_VEC_DIR");
    return e ? e : VEC_DIR_DEFAULT;
}

#define W UID_WIDTH
static const unsigned UID_MAX = (1u << UID_WIDTH) - 1u;
static const unsigned IID_MAX = 16383u;

static uint32_t pk(unsigned uid, unsigned iid, unsigned rq, unsigned last) {
    return (uint32_t)(uid & UID_MAX) | ((uint32_t)(iid & 0x3FFFu) << W) | ((uint32_t)(rq & 0x1Fu) << (W + 14)) |
        ((uint32_t)(last & 1u) << (W + 19));
}
static std::vector<uint32_t> in_words(const std::vector<rec_t>& v) {
    std::vector<uint32_t> w;
    for (size_t i = 0; i < v.size(); i++) {
        w.push_back(pk(v[i].uid, v[i].iid, v[i].rq, i + 1 == v.size()));
    }
    return w;
}

static std::vector<uint32_t> ref_alg1(const std::vector<rec_t>& v, int k) {
    std::vector<uint32_t> out;
    size_t i = 0, N = v.size();
    while (i < N) {
        size_t j = i;
        while (j < N && v[j].iid == v[i].iid) {
            j++;
        }
        size_t n = j - i;
        if (n >= (size_t)k) {
            size_t nb = n / k;
            for (size_t b = 0; b < nb; b++) {
                size_t s = i + b * k;
                size_t e = (b + 1 == nb) ? j : s + k;
                unsigned rep = (v[s].rq + v[e - 1].rq) / 2;
                for (size_t t = s; t < e; t++) {
                    out.push_back(pk(v[t].uid, v[t].iid, rep, 0));
                }
            }
        }
        i = j;
    }
    out.push_back(pk(0, 0, 0, 1));
    return out;
}

static std::vector<uint32_t> ps_port(const std::vector<rec_t>& v, int anon_k) {
    std::vector<uint32_t> rx;
    size_t N = v.size(), i = 0;
    while (i < N) {
        unsigned iid = v[i].iid & 0x3FFFu;
        size_t start = i;
        while (i < N && (v[i].iid & 0x3FFFu) == iid) {
            i++;
        }
        size_t n_m = i - start;
        size_t seg_start = 0, seg_len = 0, pos = start;
        while (pos + (size_t)anon_k <= start + n_m) {
            if (seg_len > 0) {
                unsigned rep = (v[seg_start].rq + v[seg_start + seg_len - 1].rq) >> 1;
                for (size_t k = 0; k < seg_len; k++) {
                    rx.push_back(pk(v[seg_start + k].uid, iid, rep, 0));
                }
            }
            seg_start = pos;
            seg_len = (size_t)anon_k;
            pos += (size_t)anon_k;
        }
        size_t rem = (start + n_m) - pos;
        if (seg_len > 0) {
            unsigned r0 = v[seg_start].rq;
            unsigned r1 = (rem > 0) ? v[pos + rem - 1].rq : v[seg_start + seg_len - 1].rq;
            unsigned rep = (r0 + r1) >> 1;
            for (size_t k = 0; k < seg_len; k++) {
                rx.push_back(pk(v[seg_start + k].uid, iid, rep, 0));
            }
            for (size_t k = 0; k < rem; k++) {
                rx.push_back(pk(v[pos + k].uid, iid, rep, 0));
            }
        }
    }
    rx.push_back(pk(0, 0, 0, 1));
    return rx;
}

struct case_t {
    std::string name;
    int k;
    std::vector<rec_t> recs;
};
static std::vector<case_t> cases;

static void add_item(std::vector<rec_t>& v, unsigned iid, int n) {
    for (int i = 0; i < n; i++) {
        unsigned rq = (n == 1) ? 15 : (unsigned)((i * 31) / (n - 1));
        v.push_back({(unsigned)((i * 37 + iid * 11 + 5) & UID_MAX), iid, rq});
    }
}
static void add_list(
    std::vector<rec_t>& v, unsigned iid, const std::vector<unsigned>& rq, const std::vector<unsigned>& uid) {
    for (size_t i = 0; i < rq.size(); i++) {
        v.push_back({uid[i] & UID_MAX, iid, rq[i]});
    }
}
static void add_case(const std::string& nm, int k, const std::vector<rec_t>& v) {
    cases.push_back({nm, k, v});
}
static std::string nm(const char* pre, int k, int n) {
    char b[64];
    if (n >= 0) {
        sprintf(b, "%s_k%03d_n%04d", pre, k, n);
    } else {
        sprintf(b, "%s_k%03d", pre, k);
    }
    return b;
}

static void build_cases() {
    const int Ks[7] = {1, 2, 3, 10, 50, 99, 100};
    for (int a = 0; a < 7; a++) {
        int k = Ks[a];
        std::set<int> ns;
        for (int m = 1; m <= 3; m++) {
            ns.insert(m * k - 1);
            ns.insert(m * k);
            ns.insert(m * k + 1);
        }
        for (std::set<int>::iterator it = ns.begin(); it != ns.end(); ++it) {
            if (*it < 1) {
                continue;
            }
            std::vector<rec_t> v;
            add_item(v, 100, *it);
            add_case(nm("blk", k, *it), k, v);
        }
    }
    for (int a = 0; a < 7; a++) {
        int k = Ks[a];
        std::set<int> ns;
        for (int m = 1; m <= 3; m++) {
            ns.insert(m * k - 1);
            ns.insert(m * k);
            ns.insert(m * k + 1);
        }
        for (std::set<int>::iterator it = ns.begin(); it != ns.end(); ++it) {
            if (*it < 1) {
                continue;
            }
            std::vector<rec_t> v;
            add_item(v, 7, k);
            add_item(v, 300, *it);
            if (k > 1) {
                add_item(v, 301, k - 1);
            }
            add_item(v, 1000, 2 * k + 1);
            add_case(nm("ctx", k, *it), k, v);
        }
    }
    {
        std::vector<rec_t> v;
        for (int i = 0; i < 4; i++) {
            add_item(v, 10 + i, i + 1);
        }
        add_case("sup_all_k005", 5, v);
    }
    {
        std::vector<rec_t> v;
        add_item(v, 10, 1);
        add_item(v, 11, 50);
        add_item(v, 12, 99);
        add_case("sup_all_k100", 100, v);
    }
    {
        std::vector<rec_t> v;
        add_item(v, 10, 1);
        add_case("sup_all_one_rec_k002", 2, v);
    }
    {
        std::vector<rec_t> v;
        for (int i = 0; i < 6; i++) {
            add_item(v, 20 + i, 1);
        }
        add_case("sup_all_singletons_k002", 2, v);
    }
    const int Ka[5] = {2, 3, 10, 50, 100};
    for (int a = 0; a < 5; a++) {
        int k = Ka[a];
        int kept[5] = {k, k + 1, 2 * k - 1, 2 * k, 2 * k + 1};
        for (int first = 0; first < 2; first++) {
            std::vector<rec_t> v;
            for (int i = 0; i < 10; i++) {
                bool keep = ((i + first) % 2 == 1);
                add_item(v, 50 + 3 * i, keep ? kept[(i / 2) % 5] : k - 1);
            }
            add_case(nm(first ? "alt_keptfirst" : "alt_suppfirst", k, -1), k, v);
        }
    }
    {
        std::vector<rec_t> v;
        add_list(v, 1, {0, 31}, {1, 2});
        add_list(v, 2, {31, 31}, {3, 4});
        add_list(v, 3, {0, 0}, {5, 6});
        add_list(v, 4, {30, 31}, {7, 8});
        add_list(v, 5, {0, 1}, {9, 10});
        add_list(v, 6, {1, 2}, {11, 12});
        add_list(v, 7, {29, 30}, {13, 14});
        add_case("val_rating_pairs_k002", 2, v);
    }
    {
        std::vector<rec_t> v;
        for (int i = 0; i < 25; i++) {
            v.push_back({(unsigned)(i + 1), 40, 17});
        }
        add_case("val_rating_same17_k010", 10, v);
    }
    {
        std::vector<rec_t> v;
        for (int i = 0; i < 8; i++) {
            v.push_back({(unsigned)(i + 1), 41, 31});
        }
        add_case("val_rating_all31_k003", 3, v);
    }
    {
        std::vector<rec_t> v;
        for (int i = 0; i < 8; i++) {
            v.push_back({(unsigned)(i + 1), 42, 0});
        }
        add_case("val_rating_all0_k003", 3, v);
    }
    {
        std::vector<rec_t> v;
        add_list(v, 43, {0, 31, 31, 31, 0, 0, 0, 31, 7, 8, 9}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});
        add_case("val_rating_unsorted_k004", 4, v);
    }
    {
        std::vector<rec_t> v;
        add_list(v, 0, {0, 1, 30, 31}, {0, UID_MAX, UID_MAX, 0});
        add_list(v, IID_MAX, {31, 31, 0, 5}, {UID_MAX, 0, 1, UID_MAX - 1});
        add_case("val_uid_mid_edges_k002", 2, v);
    }
    {
        std::vector<rec_t> v;
        add_list(v, IID_MAX, {31}, {UID_MAX});
        add_case("val_allones_word_k001", 1, v);
    }
    {
        std::vector<rec_t> v;
        add_list(v, 0, {0, 31, 31}, {UID_MAX, UID_MAX, UID_MAX});
        add_list(v, 1, {31, 31, 31}, {0, 0, 0});
        add_list(v, IID_MAX - 1, {0, 0, 31}, {0, UID_MAX, 0});
        add_list(v, IID_MAX, {31, 31, 31}, {UID_MAX, UID_MAX, UID_MAX});
        add_case("val_mid_edges_k003", 3, v);
    }
    {
        std::vector<rec_t> v;
        add_item(v, 9, 1);
        add_case("str_one_rec_k001", 1, v);
    }
    {
        std::vector<rec_t> v;
        add_item(v, 9, 1);
        add_case("str_one_rec_k100", 100, v);
    }
    for (int a = 0; a < 5; a++) {
        int k = Ka[a];
        {
            std::vector<rec_t> v;
            add_item(v, 5, 2 * k);
            add_item(v, 6, k);
            add_case(nm("tail_exact", k, -1), k, v);
        }
        {
            std::vector<rec_t> v;
            add_item(v, 5, 2 * k);
            add_item(v, 6, k - 1);
            add_case(nm("tail_short", k, -1), k, v);
        }
        {
            std::vector<rec_t> v;
            add_item(v, 5, k - 1);
            add_item(v, 6, k);
            add_case(nm("head_short", k, -1), k, v);
        }
    }
#ifndef NO_LONG
    {
        std::vector<rec_t> v;
        add_item(v, 77, 5000);
        add_case("long_k100_n5000", 100, v);
    }
    {
        std::vector<rec_t> v;
        add_item(v, 77, 5000);
        add_case("long_k099_n5000", 99, v);
    }
    {
        std::vector<rec_t> v;
        add_item(v, 77, 5000);
        add_case("long_k001_n5000", 1, v);
    }
    {
        std::vector<rec_t> v;
        add_item(v, 77, 5000);
        add_case("long_k003_n5000", 3, v);
    }
    {
        std::vector<rec_t> v;
        add_item(v, 77, 5050);
        add_case("long_k100_n5050", 100, v);
    }
    {
        std::vector<rec_t> v;
        add_item(v, 77, 5099);
        add_case("long_k100_n5099", 100, v);
    }
    {
        std::vector<rec_t> v;
        add_item(v, 77, 1024);
        add_case("long_k010_n1024", 10, v);
    }
    {
        std::vector<rec_t> v;
        add_item(v, 77, 1025);
        add_case("long_k010_n1025", 10, v);
    }
    {
        std::vector<rec_t> v;
        add_item(v, 1, 1500);
        add_item(v, 2, 1099);
        add_item(v, 3, 1500);
        add_case("long_multi_k100", 100, v);
    }
#endif
}

static std::string base(const case_t& c) {
    return vec_dir() + "/u" + std::to_string(UID_WIDTH) + "/" + c.name;
}
static void write_file(const std::string& path, const case_t& c, const std::vector<uint32_t>& w) {
    FILE* f = fopen(path.c_str(), "w");
    if (!f) {
        std::cerr << "cannot write " << path << "\n";
        exit(2);
    }
    fprintf(f, "# k=%d uid_width=%d words=%zu\n", c.k, UID_WIDTH, w.size());
    for (size_t i = 0; i < w.size(); i++) {
        fprintf(f, "%08x\n", (unsigned)w[i]);
    }
    fclose(f);
}
static bool read_file(const std::string& path, int& k, int& uw, std::vector<uint32_t>& w) {
    std::ifstream f(path.c_str());
    if (!f) {
        return false;
    }
    std::string line;
    size_t cnt = 0;
    if (!std::getline(f, line)) {
        return false;
    }
    if (sscanf(line.c_str(), "# k=%d uid_width=%d words=%zu", &k, &uw, &cnt) != 3) {
        return false;
    }
    w.clear();
    while (std::getline(f, line)) {
        if (line.empty()) {
            continue;
        }
        w.push_back((uint32_t)strtoul(line.c_str(), 0, 16));
    }
    return w.size() == cnt;
}

static long errors = 0, words_checked = 0, cases_run = 0;

static void check(
    const std::string& tag, int k, const std::vector<uint32_t>& in, const std::vector<uint32_t>& exp, bool verbose) {
    hls::stream<packet_t> s_in("in"), s_out("out"), r_in("rin"), r_out("rout");
    for (size_t i = 0; i < in.size(); i++) {
        packet_t p = make_pkt(in[i], i + 1 == in.size());
        s_in.write(p);
        r_in.write(p);
    }
    k_anonymize(s_in, s_out, k);
    ref_k_anonymize(r_in, r_out, k);
    long bad = 0;
    size_t n = 0;
    for (size_t i = 0; i < exp.size(); i++) {
        if (s_out.empty()) {
            bad++;
            break;
        }
        packet_t a = s_out.read();
        n++;
        bool islast = (i + 1 == exp.size());
        if ((uint32_t)a.data != exp[i] || (bool)a.last != islast || (unsigned)a.keep != 0xF) {
            if (bad < 3) {
                printf("  MISMATCH %s word %zu: got %08x last=%d keep=%x, exp %08x last=%d\n", tag.c_str(), i,
                    (unsigned)(uint32_t)a.data, (int)a.last, (unsigned)a.keep, (unsigned)exp[i], (int)islast);
            }
            bad++;
        }
    }
    if (!s_out.empty()) {
        bad++;
        printf("  EXTRA output words in %s\n", tag.c_str());
        while (!s_out.empty()) {
            s_out.read();
        }
    }
    size_t m = 0;
    while (!r_out.empty()) {
        packet_t b = r_out.read();
        if (m >= exp.size() || (uint32_t)b.data != exp[m]) {
            bad++;
            if (m < exp.size() && bad < 4) {
                printf("  ref MISMATCH %s word %zu\n", tag.c_str(), m);
            }
        }
        m++;
    }
    if (m != exp.size()) {
        bad++;
    }
    errors += bad;
    words_checked += exp.size();
    cases_run++;
    if (verbose || bad) {
        printf(
            "%s %-34s k=%3d in=%5zu out=%5zu mismatch=%ld\n", bad ? "FAIL" : "ok  ", tag.c_str(), k, in.size(), n, bad);
    }
}

int main() {
    build_cases();
    {
        std::string cmd = std::string("mkdir -p ") + vec_dir() + "/u" + std::to_string(UID_WIDTH);
        if (system(cmd.c_str())) {
            return 2;
        }
    }
    long file_cases = 0, model_diff = 0;
    for (size_t ci = 0; ci < cases.size(); ci++) {
        const case_t& c = cases[ci];
        std::vector<uint32_t> in = in_words(c.recs);
        std::vector<uint32_t> exp = ref_alg1(c.recs, c.k);
        if (exp != ps_port(c.recs, c.k)) {
            model_diff++;
            printf("MODEL DIFF (Algorithm 1 vs PS port): %s\n", c.name.c_str());
        }
        write_file(base(c) + ".in.txt", c, in);
        write_file(base(c) + ".exp.txt", c, exp);
        int k1, w1, k2, w2;
        std::vector<uint32_t> fin, fexp;
        if (!read_file(base(c) + ".in.txt", k1, w1, fin) || !read_file(base(c) + ".exp.txt", k2, w2, fexp)) {
            printf("FAIL cannot read vector files of %s\n", c.name.c_str());
            errors++;
            continue;
        }
        if (k1 != c.k || k2 != c.k || w1 != UID_WIDTH || w2 != UID_WIDTH || fin != in || fexp != exp) {
            printf("FAIL vector files differ from the generated case: %s\n", c.name.c_str());
            errors++;
            continue;
        }
        file_cases++;
        check(c.name, k1, fin, fexp, true);
    }
    printf("boundary cases=%zu (from files=%ld) model_diff=%ld\n", cases.size(), file_cases, model_diff);
    errors += model_diff;

#ifndef NO_REAL_DATA
    {
        std::vector<rec_t> buf;
        if (!load_csv(CSV_PATH, buf)) {
            std::cerr << "CSV open failed\n";
            return 1;
        }
        std::sort(buf.begin(), buf.end(), rec_less);
        std::vector<uint32_t> in = in_words(buf);
        long rd = 0;
        for (int k = 2; k <= 20; k++) {
            std::vector<uint32_t> exp = ref_alg1(buf, k);
            if (exp != ps_port(buf, k)) {
                rd++;
                printf("REAL MODEL DIFF k=%d\n", k);
            }
            char t[32];
            sprintf(t, "real_ML_k%02d", k);
            check(t, k, in, exp, false);
        }
        printf("real data: records=%zu k=2..20, Algorithm1-vs-PS-port diffs=%ld\n", buf.size(), rd);
        errors += rd;
    }
#endif
    printf("TOTAL cases=%ld words=%ld mismatch=%ld\n", cases_run, words_checked, errors);
    return errors ? 1 : 0;
}
