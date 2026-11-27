// tb_cosine_o2m_topk.cpp: testbench of cosine_o2m_topk
#ifndef TOPK_TB_UNIT
#define TOPK_TB_UNIT 1
#endif
#include "cosine_o2m_topk.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <map>
#include <string>
#include <algorithm>

static const int LANES = WIDE_LANES;
typedef std::vector<uint32_t> words_t;
typedef ap_uint<LANES * WIDE_WORD_BITS> beat_t;

static ap_uint<16> g_id_table[TOPK_MAX_ITEMS];
static bool g_lite = false;

struct vec_t {
    uint32_t id;
    words_t w;
};

static uint32_t pack(unsigned uid, unsigned rq, bool last) {
    return ((uint32_t)(last ? 1u : 0u) << (5 + UID_WIDTH)) | ((uint32_t)(uid & ((1u << UID_WIDTH) - 1)) << 5) |
        (rq & 0x1Fu);
}
static void vec_beats(const words_t& w, std::vector<beat_t>& beats) {
    words_t p = w;
    while (p.size() % LANES) {
        p.push_back(0);
    }
    for (size_t b = 0; b < p.size() / LANES; b++) {
        beat_t d = 0;
        for (int k = 0; k < LANES; k++) {
            d((k + 1) * WIDE_WORD_BITS - 1, k * WIDE_WORD_BITS) = p[b * LANES + k];
        }
        beats.push_back(d);
    }
}
static vec_t make_vec(uint32_t id, const std::vector<std::pair<unsigned, unsigned>>& ur) {
    vec_t v;
    v.id = id;
    for (size_t k = 0; k < ur.size(); k++) {
        v.w.push_back(pack(ur[k].first, ur[k].second, k + 1 == ur.size()));
    }
    return v;
}
static void set_table(const std::vector<vec_t>& vs) {
    for (int k = 0; k < TOPK_MAX_ITEMS; k++) {
        g_id_table[k] = 0;
    }
    for (size_t v = 0; v < vs.size(); v++) {
        g_id_table[v] = vs[v].id;
    }
}
static void push_in(hls::stream<topk_in_t>& in, const std::vector<beat_t>& beats) {
    for (size_t b = 0; b < beats.size(); b++) {
        topk_in_t e;
        e.data = beats[b];
        e.keep = -1;
        e.strb = -1;
        e.last = (b + 1 == beats.size());
        in.write(e);
    }
}

static int g_errors = 0;
static bool g_expect_fail = false;
static long g_unit_cases = 0;
static long g_calls = 0, g_targets = 0, g_beats = 0, g_cut_calls = 0, g_clr_calls = 0, g_full_targets = 0;
static long g_seen = 0, g_from = 1, g_to = 1000000000;
static bool g_trace = false;
#define FAIL(...) \
    do { \
        if (g_errors < 30 && !g_expect_fail) { \
            printf("ERROR: " __VA_ARGS__); \
            printf("\n"); \
        } \
        g_errors++; \
    } while (0)

struct beat64_t {
    uint64_t data;
    bool last;
};
static std::vector<beat64_t> drain_all(hls::stream<topk_out_t>& out) {
    std::vector<beat64_t> v;
    while (!out.empty()) {
        topk_out_t o = out.read();
        beat64_t b;
        b.data = (uint64_t)o.data;
        b.last = o.last;
        v.push_back(b);
    }
    return v;
}

static void compare(
    const std::vector<beat64_t>& got, const std::vector<std::vector<beat64_t>>& want, const char* name, long where) {
    size_t g = 0;
    for (size_t p = 0; p < want.size(); p++) {
        const std::vector<beat64_t>& w = want[p];
        for (size_t k = 0; k < w.size(); k++, g++) {
            bool is_term = (k + 1 == w.size());
            uint64_t exp = w[k].data;
            if (is_term) {
                exp |= ((uint64_t)p << 48);
            }
            bool exp_last = is_term && (p + 1 == want.size());
            if (g >= got.size() || got[g].data != exp || got[g].last != exp_last) {
                FAIL("%s (%ld): target %zu beat %zu: got %016llx%s want %016llx%s", name, where, p, k,
                    g < got.size() ? (unsigned long long)got[g].data : 0ull, g < got.size() && got[g].last ? "(L)" : "",
                    (unsigned long long)exp, exp_last ? "(L)" : "");
                return;
            }
        }
    }
    if (g != got.size()) {
        FAIL("%s (%ld): %zu extra beats", name, where, got.size() - g);
    }
    g_beats += (long)got.size();
}

static unsigned clampn(unsigned n) {
    return n > (unsigned)TOPK_P ? (unsigned)TOPK_P : (n == 0 ? 1u : n);
}
static unsigned g_clr = 0;

static std::vector<beat64_t> model_gen(
    const std::vector<beat_t>& ib, const std::vector<beat_t>& jb, size_t cutj, unsigned ipos, unsigned jpos0) {
    hls::stream<topk_in_t> in;
    hls::stream<topk_out_t> out;
    std::vector<beat_t> beats(ib);
    size_t nj = std::min(cutj, jb.size());
    beats.insert(beats.end(), jb.begin(), jb.begin() + nj);
    push_in(in, beats);
    cosine_o2m_topk_ref(in, out, g_id_table, ipos, jpos0);
    return drain_all(out);
}

static void check_call(const std::vector<words_t>& tg, const std::vector<words_t>& jv, unsigned i_pos0, unsigned j_pos0,
    unsigned n_i, size_t cut, unsigned clr, const char* name) {
    if (++g_seen < g_from || g_seen > g_to) {
        return;
    }
    const unsigned n = clampn(n_i);
    if (tg.size() < n) {
        FAIL("%s: internal: %zu targets for n=%u", name, tg.size(), n);
        return;
    }
    if (g_trace) {
        printf("call %ld: %s i_pos0=%u j_pos0=%u n_i=%u cut=%zd clr=%u\n", g_calls + 1, name, i_pos0, j_pos0, n_i,
            (ssize_t)cut, clr);
    }
    std::vector<beat_t> all, jb;
    std::vector<std::vector<beat_t>> tb(n);
    size_t isec = 0;
    for (unsigned t = 0; t < n; t++) {
        vec_beats(tg[t], tb[t]);
        all.insert(all.end(), tb[t].begin(), tb[t].end());
        isec += tb[t].size();
    }
    for (size_t v = 0; v < jv.size(); v++) {
        vec_beats(jv[v], jb);
    }
    all.insert(all.end(), jb.begin(), jb.end());
    hls::stream<topk_in_t> in;
    hls::stream<topk_out_t> out;
    std::vector<beat_t> sent(all);
    if (cut != (size_t)-1 && cut < sent.size()) {
        sent.resize(cut);
    }
    push_in(in, sent);
    cosine_o2m_topk(in, out, g_id_table, i_pos0, j_pos0, n_i, clr);
    if (!in.empty()) {
        FAIL("%s: input not fully consumed", name);
        while (!in.empty()) {
            in.read();
        }
    }
    std::vector<beat64_t> got = drain_all(out);
    const bool cut_in_i = (cut != (size_t)-1 && cut <= isec) || (cut == (size_t)-1 && jb.empty());
    std::vector<std::vector<beat64_t>> want;
    for (unsigned t = 0; t < n; t++) {
        if (cut_in_i) {
            beat64_t x;
            x.data = 1ull << 63;
            x.last = true;
            want.push_back(std::vector<beat64_t>(1, x));
        } else {
            size_t cutj = (cut == (size_t)-1) ? (size_t)-1 : cut - isec;
            want.push_back(model_gen(tb[t], jb, cutj, i_pos0 + t, j_pos0));
        }
        if (want.back().empty() || !want.back().back().last) {
            FAIL("%s: bad reference", name);
            return;
        }
    }
    compare(got, want, name, (long)i_pos0);
    g_calls++;
    g_targets += n;
    if (cut_in_i) {
        g_cut_calls++;
    }
    if (clr) {
        g_clr_calls++;
    }
    for (size_t t = 0; t < want.size(); t++) {
        if (want[t].size() - 1 == (size_t)TOPK) {
            g_full_targets++;
        }
    }
}

static void call_cmp(const std::vector<vec_t>& vs, int p0, int n, const char* name) {
    std::vector<words_t> tg, jv;
    for (int t = 0; t < n; t++) {
        tg.push_back(vs[p0 + t].w);
    }
    for (size_t v = 0; v < vs.size(); v++) {
        jv.push_back(vs[v].w);
    }
    check_call(tg, jv, (unsigned)p0, 0, (unsigned)n, (size_t)-1, g_clr, name);
}
static void call_cut(const std::vector<vec_t>& vs, int p0, int n, size_t cut_beats, const char* name) {
    std::vector<words_t> tg, jv;
    for (int t = 0; t < n; t++) {
        tg.push_back(vs[p0 + t].w);
    }
    for (size_t v = 0; v < vs.size(); v++) {
        jv.push_back(vs[v].w);
    }
    check_call(tg, jv, (unsigned)p0, 0, (unsigned)n, cut_beats, g_clr, name);
}

static unsigned long long rng_state = 88172645463325252ull;
static unsigned rnd() {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (unsigned)(rng_state >> 11);
}

typedef std::vector<std::pair<unsigned, unsigned>> user_rq_t;

static void check_set(const std::vector<vec_t>& vs, const char* name) {
    set_table(vs);
    int nv = (int)vs.size();
    for (int p0 = 0; p0 < nv; p0++) {
        int nmax = std::min(TOPK_P, nv - p0);
        call_cmp(vs, p0, nmax, name);
        if (nmax > 1 && (!g_lite || p0 == 0)) {
            call_cmp(vs, p0, 1, name);
        }
        if (nmax > 2 && !g_lite) {
            call_cmp(vs, p0, nmax - 1, name);
        }
        if (g_lite && p0 >= 2) {
            break;
        }
    }
    if (nv > 0) {
        call_cmp(vs, nv - 1, 1, name);
    }
}

static void run_synthetic() {
    int e0 = g_errors;
    {
        std::vector<vec_t> vs;
        vs.push_back(make_vec(500, {{1, 10}, {2, 12}, {3, 8}}));
        for (int j = 0; j < 12; j++) {
            vs.push_back(make_vec(100 + (j * 37) % 90, {{100u + j % 6, 9}, {101, 4}}));
        }
        check_set(vs, "no candidate");
        std::vector<vec_t> v2;
        v2.push_back(make_vec(7, {{5, 0}}));
        v2.push_back(make_vec(8, {{5, 12}}));
        v2.push_back(make_vec(9, {{5, 0}, {6, 3}}));
        v2.push_back(make_vec(10, {{5, 31}, {6, 3}}));
        v2.push_back(make_vec(11, {{5, 5}, {6, 3}}));
        check_set(v2, "zero norm");
        std::vector<vec_t> v1(1, v2[1]);
        check_set(v1, "single vector");
        printf("synthetic: no-candidate / zero norm / single vector done\n");
    }
    {
        std::vector<vec_t> vs;
        vs.push_back(make_vec(900, {{1, 10}, {2, 12}, {3, 8}, {4, 20}}));
        for (int j = 0; j < 30; j++) {
            user_rq_t ur;
            for (unsigned u = 1; u <= 4; u++) {
                if ((j + u) % 3 != 0) {
                    ur.push_back({u, (unsigned)(1 + (j * 7 + u * 3) % 31)});
                }
            }
            if (ur.empty()) {
                ur.push_back({1, 5});
            }
            vs.push_back(make_vec(800 - 7 * j, ur));
        }
        check_set(vs, "fewer than 50");
        printf("synthetic: fewer than 50, decreasing IDs done\n");
    }
    {
        std::vector<vec_t> vs;
        for (int t = 0; t < 8; t++) {
            vs.push_back(make_vec(12000 + t, {{10, 12}}));
        }
        std::vector<uint32_t> ids;
        for (int k = 0; k < 90; k++) {
            ids.push_back(100 + 3 * k);
        }
        for (int k = (int)ids.size() - 1; k > 0; k--) {
            std::swap(ids[k], ids[rnd() % (k + 1)]);
        }
        for (int k = 0; k < 90; k++) {
            if (k < 8) {
                vs.push_back(make_vec(ids[k], {{10, 31}}));
            } else if (k < 80) {
                vs.push_back(make_vec(ids[k], {{10, 12}, {11, 12}}));
            } else {
                vs.push_back(make_vec(ids[k], {{10, 4}, {20 + (unsigned)k, 31}}));
            }
        }
        check_set(vs, "tie at 50/51");
        std::vector<vec_t> pv;
        pv.push_back(make_vec(40,
            {{1, 7}, {2, 9}, {3, 11}, {4, 13}, {5, 15}, {6, 17}, {7, 19}, {8, 21}, {9, 23}, {10, 25}, {11, 27},
                {12, 29}, {13, 31}, {14, 5}, {15, 6}, {16, 3}, {17, 2}}));
        int lens[] = {1, 7, 8, 9, 15, 16, 17, 2, 3, 4, 5, 6};
        for (size_t t = 0; t < sizeof(lens) / sizeof(lens[0]); t++) {
            user_rq_t ur;
            for (int u = 0; u < lens[t]; u++) {
                ur.push_back({(unsigned)(1 + u), (unsigned)(1 + (u * 5 + t) % 31)});
            }
            pv.push_back(make_vec(30 + (unsigned)t * 5, ur));
        }
        check_set(pv, "padding");
        std::vector<vec_t> ev;
        ev.push_back(make_vec(1, {{1, 31}, {MAX_USERS, 31}}));
        ev.push_back(make_vec(2, {{1, 31}}));
        ev.push_back(make_vec(3, {{MAX_USERS, 17}}));
        ev.push_back(make_vec(4, {{1, 3}, {MAX_USERS, 9}}));
        ev.push_back(make_vec(5, {{0, 31}, {1, 7}, {MAX_USERS + 1, 31}, {(1u << UID_WIDTH) - 1, 31}}));
        ev.push_back(make_vec(6, {{MAX_USERS + 1, 31}}));
        check_set(ev, "uid range ends");
        std::vector<vec_t> iv;
        iv.push_back(make_vec(16383, {{5, 20}, {6, 11}}));
        const unsigned idl[] = {16383, 0, 1, 16382, 8192, 8191, 255, 256, 16381};
        for (size_t k = 0; k < sizeof(idl) / sizeof(idl[0]); k++) {
            iv.push_back(make_vec(idl[k], {{5, 20}, {6, 11}}));
        }
        iv.push_back(make_vec(0, {{5, 31}}));
        iv.push_back(make_vec(16383, {{5, 31}}));
        check_set(iv, "id ends");
        printf("synthetic: 50/51 tie, padding lengths, uid range ends, id ends done\n");
    }
    {
        user_rq_t all, all_lo, rep, rep0;
        for (unsigned u = 1; u <= (unsigned)MAX_USERS; u++) {
            all.push_back({u, 31});
            all_lo.push_back({u, 1 + (u % 31)});
        }
        {
            unsigned H = MAX_USERS / 2;
            for (unsigned r = 0; r < 2; r++) {
                for (unsigned u = 1; u <= H; u++) {
                    rep.push_back({u, 17 + r});
                }
            }
            for (unsigned u = H + 1; u <= (unsigned)MAX_USERS; u++) {
                rep.push_back({u, 29});
            }
        }
        rep0 = all;
        for (unsigned u = 1; u <= 10; u++) {
            rep0.push_back({u, 0});
        }
        std::vector<vec_t> vs;
        vs.push_back(make_vec(21, {{0, 0}}));
        vs.push_back(make_vec(22, all));
        vs.push_back(make_vec(23, all_lo));
        vs.push_back(make_vec(24, {{1, 31}}));
        vs.push_back(make_vec(25, rep));
        vs.push_back(make_vec(26, rep0));
        vs.push_back(make_vec(27, {{MAX_USERS, 9}, {5, 3}}));
        vs.push_back(make_vec(28, {{0, 0}}));
        vs.push_back(make_vec(29, all));
        set_table(vs);
        int nv = (int)vs.size();
        for (int p0 = 0; p0 + 1 <= nv; p0++) {
            call_cmp(vs, p0, std::min(TOPK_P, nv - p0), "dense/empty/overflow");
            if (g_lite && p0 >= 5) {
                break;
            }
        }
        printf("synthetic: empty i, MAX_USERS-word i, repeated uids (list overflow) done\n");
        std::vector<vec_t> sq;
        for (int t = 0; t < TOPK_P; t++) {
            sq.push_back(make_vec(40 + t, all));
        }
        for (int t = 0; t < TOPK_P; t++) {
            sq.push_back(make_vec(60 + t, {{(unsigned)(1 + t), 7}}));
        }
        sq.push_back(make_vec(80, all_lo));
        sq.push_back(make_vec(81, all));
        sq.push_back(make_vec(82, rep));
        set_table(sq);
        for (int round = 0; round < (g_lite ? 1 : 3); round++) {
            call_cmp(sq, 0, TOPK_P, "seq A dense");
            call_cmp(sq, 0, 1, "seq B n=1");
            call_cmp(sq, TOPK_P, TOPK_P, "seq C sparse");
            call_cmp(sq, 2 * TOPK_P + 2, 1, "seq D overflow target");
            call_cmp(sq, TOPK_P, TOPK_P, "seq E sparse after overflow");
        }
        printf("synthetic: back-to-back calls on the same instance (no residue of a former i) done\n");
        {
            std::vector<vec_t> tv;
            for (int t = 0; t < TOPK_P; t++) {
                tv.push_back(make_vec(90 + t, all_lo));
            }
            for (int t = 0; t < 4; t++) {
                tv.push_back(make_vec(100 + t, {{1u + t, 9}, {7, 3}}));
            }
            set_table(tv);
            size_t ib = 0;
            {
                std::vector<beat_t> b;
                vec_beats(tv[0].w, b);
                ib = b.size();
            }
            size_t cuts[] = {1, 2, ib / 2 + 1, ib, ib + 1, 2 * ib - 1, 2 * ib, 2 * ib + 1, (size_t)TOPK_P * ib - 1,
                (size_t)TOPK_P * ib};
            for (size_t c = 0; c < sizeof(cuts) / sizeof(cuts[0]); c++) {
                if (cuts[c] == 0) {
                    continue;
                }
                call_cut(tv, 0, TOPK_P, cuts[c], "TLAST in i");
                call_cut(tv, 0, 1, cuts[c], "TLAST in i (n=1)");
                call_cmp(tv, 0, TOPK_P, "normal after cut");
                call_cmp(tv, TOPK_P, std::min(TOPK_P, (int)tv.size() - TOPK_P), "sparse after cut");
                if (g_lite && c >= 3) {
                    break;
                }
            }
            printf("synthetic: TLAST inside the i section (early exit) and a normal call after it done\n");
        }
    }
    {
        int ncase = g_lite ? 4 : 40;
        for (int t = 0; t < ncase; t++) {
            std::vector<vec_t> vs;
            int nvec = 5 + rnd() % 30;
            for (int v = 0; v < nvec; v++) {
                std::map<unsigned, unsigned> m;
                unsigned len = 1 + rnd() % 25;
                for (unsigned k = 0; k < len; k++) {
                    m[1 + rnd() % std::min<unsigned>(MAX_USERS, 60)] = rnd() % 32;
                }
                user_rq_t ur;
                for (auto& e : m) {
                    ur.push_back({e.first, e.second});
                }
                vs.push_back(make_vec((rnd() % 16384), ur));
            }
            set_table(vs);
            int p0 = rnd() % nvec;
            int n = 1 + rnd() % std::min(TOPK_P, nvec - p0);
            call_cmp(vs, p0, n, "random");
        }
        printf("synthetic: random sets done\n");
    }
    printf("synthetic tests: %s\n", g_errors == e0 ? "ok" : "ERRORS");
}

static unsigned R(unsigned n) {
    return rnd() % n;
}
static uint32_t packj(unsigned uid, unsigned r, bool last, uint32_t junk = 0) {
    uint32_t w = (r & 31u) | ((uid & ((1u << UID_WIDTH) - 1)) << 5) | ((last ? 1u : 0u) << (5 + UID_WIDTH));
    if (WIDE_WORD_BITS > 6 + UID_WIDTH) {
        w |= (junk << (6 + UID_WIDTH));
    }
    return w;
}
struct gen_t {
    unsigned upool;
    bool dirty;
    unsigned rvals;
    unsigned maxlen;
};
static words_t gen_vec(const gen_t& g) {
    words_t w;
    unsigned len = 1 + R(g.maxlen);
    if (!g.dirty) {
        std::map<unsigned, int> s;
        unsigned pool = std::min<unsigned>(g.upool, MAX_USERS);
        if (len > pool) {
            len = pool;
        }
        while (s.size() < len) {
            s[1 + R(pool)] = 1;
        }
        std::vector<unsigned> u;
        for (std::map<unsigned, int>::iterator it = s.begin(); it != s.end(); ++it) {
            u.push_back(it->first);
        }
        if (R(2)) {
            for (size_t k = u.size(); k > 1; k--) {
                std::swap(u[k - 1], u[R((unsigned)k)]);
            }
        }
        for (size_t k = 0; k < u.size(); k++) {
            unsigned r = g.rvals ? 1 + R(g.rvals) : R(32);
            w.push_back(packj(u[k], r, k + 1 == u.size()));
        }
    } else {
        for (unsigned k = 0; k < len; k++) {
            unsigned u;
            switch (R(6)) {
            case 0:
                u = 0;
                break;
            case 1:
                u = MAX_USERS + 1 + R((1u << UID_WIDTH) - MAX_USERS - 1);
                break;
            case 2:
                u = MAX_USERS;
                break;
            default:
                u = 1 + R(std::min<unsigned>(g.upool, MAX_USERS));
                break;
            }
            unsigned r = R(4) == 0 ? 0 : (g.rvals ? 1 + R(g.rvals) : R(32));
            w.push_back(packj(u, r, k + 1 == len, (uint32_t)rnd()));
        }
        if (R(3) == 0) {
            while (w.size() % LANES) {
                w.push_back(packj(1 + R(MAX_USERS), R(32), R(4) == 0, (uint32_t)rnd()));
            }
        }
    }
    return w;
}
static void fill_table(bool small_ids) {
    for (int k = 0; k < TOPK_MAX_ITEMS; k++) {
        g_id_table[k] = small_ids ? (ap_uint<16>)(R(12) | (R(4) << 14)) : (ap_uint<16>)R(65536);
    }
}

static void run_stress() {
    int e0 = g_errors;
    const int nA = g_lite ? 6 : 1500, nB = g_lite ? 6 : 1500;
    for (int it = 0; it < nA; it++) {
        gen_t g;
        g.dirty = false;
        g.upool = (it % 3 == 0) ? 4 : (it % 3 == 1 ? 12 : MAX_USERS);
        g.rvals = (it % 4 == 0) ? 1 : (it % 4 == 1 ? 2 : 0);
        g.maxlen = (it % 7 == 0) ? MAX_USERS : 20;
        fill_table(it % 2 == 0);
        unsigned n = 1 + R(TOPK_P);
        unsigned nj = (it % 5 == 0) ? R(8) : 40 + R(120);
        if (g.maxlen == (unsigned)MAX_USERS) {
            nj = 5 + R(20);
        }
        std::vector<words_t> tg, jv;
        for (unsigned v = 0; v < n; v++) {
            tg.push_back(gen_vec(g));
        }
        for (unsigned v = 0; v < nj; v++) {
            jv.push_back(gen_vec(g));
        }
        unsigned j_pos0 = R(3) ? 0 : R(TOPK_MAX_ITEMS - 200);
        unsigned i_pos0;
        if (R(2) && nj >= n) {
            unsigned off = R(nj - n + 1);
            for (unsigned t = 0; t < n; t++) {
                jv[off + t] = tg[t];
            }
            i_pos0 = j_pos0 + off;
        } else {
            i_pos0 = R(4) ? j_pos0 + R(nj + 3) : R(1u << 31) * 2 + R(2);
        }
        check_call(tg, jv, i_pos0, j_pos0, n, (size_t)-1, 0, "A clean");
    }
    printf("stress A (clean, random n_i/positions): done\n");
    for (int it = 0; it < nB; it++) {
        gen_t g;
        g.dirty = true;
        g.upool = (it % 2) ? 6 : MAX_USERS;
        g.rvals = (it % 3 == 0) ? 2 : 0;
        g.maxlen = (it % 9 == 0) ? 3 * MAX_USERS : 30;
        fill_table(it % 2 == 0);
        unsigned nvec = 1 + R(TOPK_P + 60);
        if (g.maxlen > 30) {
            nvec = 1 + R(TOPK_P + 6);
        }
        std::vector<words_t> vs;
        for (unsigned v = 0; v < nvec; v++) {
            vs.push_back(gen_vec(g));
        }
        static const unsigned odd[] = {
            0, (unsigned)TOPK_P + 1, 255, 256, 0x80000000u, 0xFFFFFFFFu, (unsigned)TOPK_P, 1};
        unsigned n_i = R(3) ? 1 + R(TOPK_P) : odd[R(8)];
        unsigned n = clampn(n_i);
        while (vs.size() < n) {
            vs.push_back(gen_vec(g));
        }
        unsigned j_pos0 = R(2) ? 0 : R(TOPK_MAX_ITEMS - 200);
        check_call(vs, vs, j_pos0 + R(nvec + 2), j_pos0, n_i, (size_t)-1, 0, "B dirty");
        if (it % 4 == 0) {
            gen_t c;
            c.dirty = false;
            c.upool = MAX_USERS;
            c.rvals = 0;
            c.maxlen = MAX_USERS;
            std::vector<words_t> v2;
            for (unsigned v = 0; v < (unsigned)TOPK_P + 6; v++) {
                v2.push_back(gen_vec(c));
            }
            check_call(v2, v2, 0, 0, TOPK_P, (size_t)-1, 0, "B clean after dirty");
        }
    }
    printf("stress B (dirty, n_i out of range, clean call after): done\n");
    {
        const int nC = g_lite ? 2 : 60;
        for (int it = 0; it < nC; it++) {
            gen_t g;
            g.dirty = (it % 2);
            g.upool = MAX_USERS;
            g.rvals = 0;
            g.maxlen = (it % 3 == 0) ? MAX_USERS + 40 : 25;
            fill_table(false);
            unsigned n = (it % 4 == 0) ? 1 + R(TOPK_P) : TOPK_P;
            std::vector<words_t> vs;
            for (unsigned v = 0; v < n + 5; v++) {
                vs.push_back(gen_vec(g));
            }
            std::vector<size_t> bnd;
            size_t tot = 0, isec = 0;
            for (size_t v = 0; v < vs.size(); v++) {
                std::vector<beat_t> b;
                vec_beats(vs[v], b);
                tot += b.size();
                if (v < n) {
                    isec += b.size();
                }
                bnd.push_back(tot);
            }
            std::vector<size_t> cuts;
            if (!g_lite) {
                for (size_t c = 1; c <= tot; c++) {
                    if (c > 40 && c + 40 < isec && c % 17) {
                        continue;
                    }
                    cuts.push_back(c);
                }
            } else {
                for (size_t v = 0; v < n; v++) {
                    cuts.push_back(bnd[v]);
                    cuts.push_back(bnd[v] > 1 ? bnd[v] - 1 : 1);
                }
                cuts.push_back(isec / 2 + 1);
                cuts.push_back(isec + 1);
                cuts.push_back(tot);
            }
            gen_t d;
            d.dirty = false;
            d.upool = MAX_USERS;
            d.rvals = 0;
            d.maxlen = MAX_USERS;
            std::vector<words_t> dense, sparse;
            for (unsigned t = 0; t < (unsigned)TOPK_P; t++) {
                sparse.push_back(words_t(1, packj(1 + t, 7, true)));
            }
            for (unsigned v = 0; v < 6; v++) {
                dense.push_back(gen_vec(d));
            }
            for (size_t k = 0; k < cuts.size(); k++) {
                check_call(vs, vs, R(8), 0, n, cuts[k], 0, "C cut");
                check_call(sparse, dense, 0, 0, TOPK_P, (size_t)-1, 0, "C sparse after cut");
            }
        }
    }
    printf("stress C (TLAST at every kind of position, non-overwriting call after each): done\n");
    {
        fill_table(false);
        words_t full, fullp1, zfull;
        for (unsigned u = 1; u <= (unsigned)MAX_USERS; u++) {
            full.push_back(packj(u, 1 + u % 31, u == (unsigned)MAX_USERS));
        }
        fullp1 = full;
        fullp1.back() &= ~(1u << (5 + UID_WIDTH));
        fullp1.push_back(packj(7, 3, true));
        for (unsigned u = 1; u <= (unsigned)MAX_USERS; u++) {
            zfull.push_back(packj(u, 0, false));
        }
        zfull.insert(zfull.end(), full.begin(), full.end());
        gen_t c;
        c.dirty = false;
        c.upool = MAX_USERS;
        c.rvals = 0;
        c.maxlen = MAX_USERS;
        for (int rep = 0; rep < (g_lite ? 1 : 3); rep++) {
            std::vector<words_t> vs;
            for (int t = 0; t < TOPK_P; t++) {
                vs.push_back(full);
            }
            for (int j = 0; j < 8; j++) {
                vs.push_back(gen_vec(c));
            }
            check_call(vs, vs, 0, 0, TOPK_P, (size_t)-1, 0, "D full list");
            for (int t = 0; t < TOPK_P; t++) {
                vs[t] = zfull;
            }
            check_call(vs, vs, 0, 0, TOPK_P, (size_t)-1, 0, "D zeros then full list");
            vs[TOPK_P - 1] = fullp1;
            check_call(vs, vs, 0, 0, TOPK_P, (size_t)-1, 0, "D list overflow by one");
            for (int t = 0; t < TOPK_P; t++) {
                vs[t] = gen_vec(c);
            }
            check_call(vs, vs, 0, 0, TOPK_P, (size_t)-1, 0, "D clean after overflow");
        }
    }
    printf("stress D (uid list boundary, overflow): done\n");
    printf("stress tests: %s\n", g_errors == e0 ? "ok" : "ERRORS");
}

static void run_params() {
    int e0 = g_errors;
    gen_t g;
    g.dirty = false;
    g.upool = 12;
    g.rvals = 2;
    g.maxlen = 10;
    fill_table(true);
    std::vector<words_t> vs;
    for (int v = 0; v < TOPK_P + 25; v++) {
        vs.push_back(gen_vec(g));
    }
    static const unsigned nis[] = {0, 1, (unsigned)TOPK_P, (unsigned)TOPK_P + 1, 255, 0xFFFFFFFFu};
    for (size_t k = 0; k < sizeof(nis) / sizeof(nis[0]); k++) {
        check_call(vs, vs, 0, 0, nis[k], (size_t)-1, 0, "n_i out of range");
        if (g_lite && k >= 3) {
            break;
        }
    }
    check_call(vs, vs, 3, 40, 2, (size_t)-1, 0, "j_pos0 != 0, targets not in J");
    {
        std::vector<words_t> tg, jv;
        for (int v = 0; v < 30; v++) {
            jv.push_back(gen_vec(g));
        }
        unsigned off = 5;
        for (int t = 0; t < TOPK_P; t++) {
            tg.push_back(jv[off + t]);
        }
        check_call(tg, jv, 100 + off, 100, TOPK_P, (size_t)-1, 0, "j_pos0 = 100, targets inside J");
    }
    check_call(vs, vs, 0xFFFFFFFFu, 0, TOPK_P, (size_t)-1, 0, "i_pos0 = 2^32-1 (targets never skipped)");
    {
        std::vector<words_t> tg, jv;
        words_t w = gen_vec(g);
        words_t t0 = w;
        for (int t = 0; t < TOPK_P; t++) {
            tg.push_back(t0);
        }
        for (int v = 0; v < 12; v++) {
            jv.push_back(w);
        }
        for (int k = 0; k < TOPK_MAX_ITEMS; k++) {
            g_id_table[k] = 5;
        }
        check_call(tg, jv, 100, 0, TOPK_P, (size_t)-1, 0, "equal keys (same |sim|, same ID)");
        for (int k = 0; k < TOPK_MAX_ITEMS; k++) {
            g_id_table[k] = (ap_uint<16>)(7 + (k % 2));
        }
        check_call(tg, jv, 100, 0, TOPK_P, (size_t)-1, 0, "equal |sim|, two IDs");
        fill_table(true);
    }
    check_call(vs, vs, 0, 0, TOPK_P, (size_t)-1, 1, "clr_all = 1 on a clean state");
    printf("parameter tests: %s\n", g_errors == e0 ? "ok" : "ERRORS");
}

static void run_clr() {
    int e0 = g_errors;
    gen_t d;
    d.dirty = false;
    d.upool = MAX_USERS;
    d.rvals = 0;
    d.maxlen = MAX_USERS;
    fill_table(false);
    std::vector<words_t> dense, sparse;
    for (int v = 0; v < TOPK_P; v++) {
        words_t w;
        for (unsigned u = 1; u <= (unsigned)MAX_USERS; u++) {
            w.push_back(packj(u, 1 + (u + v) % 31, u == (unsigned)MAX_USERS));
        }
        dense.push_back(w);
    }
    for (int t = 0; t < TOPK_P; t++) {
        sparse.push_back(words_t(1, packj(1 + t, 7, true)));
    }
    std::vector<words_t> jv;
    for (int v = 0; v < 10; v++) {
        jv.push_back(dense[v % TOPK_P]);
    }
    for (int v = 0; v < 10; v++) {
        jv.push_back(gen_vec(d));
    }
#ifdef TOPK_TB_HOOK
    g_topk_skip_undo = 1;
    check_call(dense, jv, 0, 0, TOPK_P, (size_t)-1, 0, "clr: call that leaves a residue");
    g_topk_skip_undo = 0;
    long err_before = g_errors;
    int saved = g_errors;
    g_expect_fail = true;
    check_call(sparse, jv, 0, 0, TOPK_P, (size_t)-1, 0, "clr: residue, clr_all = 0 (must differ)");
    g_expect_fail = false;
    const bool differs = (g_errors != saved);
    g_errors = saved;
    (void)err_before;
    if (!differs) {
        FAIL("clr: a residue in reg_i did not change the result with clr_all = 0 (test is blind)");
    } else {
        printf("clr: with clr_all = 0 the residue gives wrong results (as expected)\n");
    }
    g_topk_skip_undo = 1;
    check_call(dense, jv, 0, 0, TOPK_P, (size_t)-1, 0, "clr: call that leaves a residue again");
    g_topk_skip_undo = 0;
    check_call(sparse, jv, 0, 0, TOPK_P, (size_t)-1, 1, "clr: clr_all = 1 removes the residue");
    check_call(sparse, jv, 0, 0, TOPK_P, (size_t)-1, 0, "clr: clr_all = 0 afterwards is correct");
    check_call(dense, jv, 0, 0, TOPK_P, (size_t)-1, 0, "clr: dense after clean");
    g_topk_skip_undo = 1;
    {
        std::vector<beat_t> b;
        vec_beats(dense[0], b);
        check_call(dense, jv, 0, 0, TOPK_P, b.size() + 2, 0, "clr: early exit that leaves a residue");
    }
    g_topk_skip_undo = 0;
    check_call(sparse, jv, 0, 0, TOPK_P, (size_t)-1, 1, "clr: clr_all = 1 after the early exit");
    check_call(sparse, jv, 0, 0, TOPK_P, (size_t)-1, 0, "clr: clr_all = 0 afterwards is correct (2)");
#else
    check_call(dense, jv, 0, 0, TOPK_P, (size_t)-1, 0, "clr: dense");
    check_call(sparse, jv, 0, 0, TOPK_P, (size_t)-1, 1, "clr: sparse with clr_all = 1");
    check_call(sparse, jv, 0, 0, TOPK_P, (size_t)-1, 0, "clr: sparse with clr_all = 0");
    {
        std::vector<beat_t> b;
        vec_beats(dense[0], b);
        check_call(dense, jv, 0, 0, TOPK_P, b.size() + 2, 0, "clr: early exit");
    }
    check_call(sparse, jv, 0, 0, TOPK_P, (size_t)-1, 1, "clr: sparse with clr_all = 1 after the early exit");
#endif
    printf("clr_all tests: %s\n", g_errors == e0 ? "ok" : "ERRORS");
}

#if TOPK_TB_UNIT
static uint32_t rnd_sim(int mode) {
    static const uint32_t sp[] = {0u, 0x80000000u, 0x7F800000u, 0xFF800000u, 0x7FC00000u, 0xFFC00001u, 0x7F7FFFFFu,
        0xFF7FFFFFu, 1u, 0x80000001u, 0x3F800000u, 0xBF800000u, 0x3F7FFFFFu, 0xBF7FFFFFu, 0x007FFFFFu, 0x00800000u,
        0x7F800001u};
    if (mode == 0) {
        return (uint32_t)rnd();
    }
    if (mode == 1) {
        return sp[R(sizeof(sp) / sizeof(sp[0]))];
    }
    return (0x3F000000u + R(3)) | (R(2) << 31);
}
static void run_unit() {
    int e0 = g_errors;
    long cases = 0, full = 0;
    for (int it = 0; it < 4000; it++) {
        int mode = it % 3;
        unsigned len = 1 + R(it % 5 == 0 ? 10 : 400);
        unsigned idr = (it % 2) ? 8 : 16384;
        std::vector<tref_srec_t> rs(len * TOPK_P);
        std::vector<topk_srec_t> rc(len);
        for (unsigned k = 0; k < len; k++) {
            ap_uint<TOPK_ID_BITS> id = R(idr);
            ap_uint<TOPK_P> skip = R(8) ? 0 : R(1u << TOPK_P);
            bool valid = (R(40) != 0);
            if (it % 50 == 0 && k == 0) {
                len = 1;
                valid = false;
            }
            for (int p = 0; p < TOPK_P; p++) {
                tref_srec_t& r = rs[k * TOPK_P + p];
                r.sim = rnd_sim(mode);
                r.id = id;
                r.skip = skip[p];
                r.valid = valid;
                r.last = (k + 1 == len);
                topk_pack_key(r.sim, r.id, r.skip, r.valid, rc[k].key[p], rc[k].sgn[p]);
            }
            rc[k].last = (k + 1 == len);
        }
        unsigned n_i = (it % 11 == 0) ? R(TOPK_P + 3) : 1 + R(TOPK_P);
        unsigned n = clampn(n_i);
        hls::stream<topk_srec_t> f;
        hls::stream<bool> ud;
        hls::stream<topk_out_t> out;
        for (unsigned k = 0; k < len; k++) {
            f.write(rc[k]);
        }
        ud.write(true);
        topk_select_stage(f, ud, out, n_i);
        if (!ud.empty()) {
            FAIL("select: undo token not consumed");
            ud.read();
        }
        std::vector<beat64_t> got = drain_all(out);
        std::vector<std::vector<beat64_t>> want;
        for (unsigned p = 0; p < n; p++) {
            hls::stream<tref_srec_t> f2;
            hls::stream<topk_out_t> o2;
            for (unsigned k = 0; k < len; k++) {
                f2.write(rs[k * TOPK_P + p]);
            }
            tref_select_stage(f2, o2);
            want.push_back(drain_all(o2));
            if (want.back().size() - 1 == (size_t)TOPK) {
                full++;
            }
        }
        compare(got, want, "select stage vs ref select stage", it);
        cases++;
    }
    long recs = 0;
    for (int it = 0; it < 300; it++) {
        unsigned len = 1 + R(300);
        hls::stream<topk_rec_t> f;
        hls::stream<topk_srec_t> o;
        std::vector<topk_rec_t> rs(len);
        for (unsigned k = 0; k < len; k++) {
            topk_rec_t& t = rs[k];
            int m = R(4);
            for (int p = 0; p < TOPK_P; p++) {
                t.dot[p] = m == 0 ? R(1u << 24) : R(4) == 0 ? 0 : R(2000);
                t.ni[p] = m == 0 ? R(1u << 24) : R(5) == 0 ? 0 : 1 + R(3000);
            }
            t.nj = m == 0 ? R(1u << 24) : R(5) == 0 ? 0 : 1 + R(3000);
            t.id = R(16384);
            t.skip = R(1u << TOPK_P);
            t.valid = R(20) != 0;
            t.last = (k + 1 == len);
            f.write(t);
        }
        topk_sim_stage(f, o);
        std::vector<topk_srec_t> got;
        while (!o.empty()) {
            got.push_back(o.read());
        }
        if (got.size() != len) {
            FAIL("sim stage: %zu records for %u", got.size(), len);
            continue;
        }
        for (int p = 0; p < TOPK_P; p++) {
            hls::stream<tref_rec_t> f2;
            hls::stream<tref_srec_t> o2;
            for (unsigned k = 0; k < len; k++) {
                tref_rec_t t;
                t.dot = rs[k].dot[p];
                t.ni = rs[k].ni[p];
                t.nj = rs[k].nj;
                t.id = rs[k].id;
                t.skip = rs[k].skip[p];
                t.valid = rs[k].valid;
                t.last = rs[k].last;
                f2.write(t);
            }
            tref_sim_stage(f2, o2);
            for (unsigned k = 0; k < len; k++) {
                tref_srec_t a = o2.read();
                topk_key_t key;
                ap_uint<1> sg;
                topk_pack_key(a.sim, a.id, a.skip, a.valid, key, sg);
                if (key != got[k].key[p] || sg != got[k].sgn[p] || got[k].last != (bool)a.last) {
                    FAIL("sim stage: record %u target %d", k, p);
                    break;
                }
            }
        }
        recs += len;
    }
    g_unit_cases = cases + recs;
    printf(
        "unit tests: select stage %ld cases (%ld targets with K candidates), sim stage %ld records x %d targets: %s\n",
        cases, full, recs, TOPK_P, g_errors == e0 ? "ok" : "ERRORS");
}
#endif

static int run_real(const char* path, int stride) {
    FILE* fp = fopen(path, "rb");
    if (!fp) {
        printf("cannot open %s\n", path);
        return 1;
    }
    uint32_t nv;
    if (fread(&nv, 4, 1, fp) != 1) {
        return 1;
    }
    std::vector<vec_t> vs(nv);
    for (uint32_t v = 0; v < nv; v++) {
        uint32_t hdr[3];
        if (fread(hdr, 4, 3, fp) != 3) {
            return 1;
        }
        vs[v].id = hdr[0];
        vs[v].w.resize(hdr[2]);
        if (hdr[2] && fread(&vs[v].w[0], 4, hdr[2], fp) != hdr[2]) {
            return 1;
        }
    }
    fclose(fp);
    if (nv > (uint32_t)TOPK_MAX_ITEMS) {
        printf("nv=%u exceeds TOPK_MAX_ITEMS\n", nv);
        return 1;
    }
    printf("data=%s nv=%u MAX_USERS=%d UID_WIDTH=%d LANES=%d WORD_BITS=%d stride=%d P=%d\n", path, nv, MAX_USERS,
        UID_WIDTH, LANES, WIDE_WORD_BITS, stride, TOPK_P);
    set_table(vs);
    int nblocks = ((int)nv + TOPK_P - 1) / TOPK_P;
    long calls = 0, targets = 0;
    for (int b = 0; b < nblocks; b++) {
        if (!(b % stride == 0 || b < 3 || b >= nblocks - 1)) {
            continue;
        }
        int p0 = b * TOPK_P;
        int n = std::min(TOPK_P, (int)nv - p0);
        if (calls % 3 == 2 && n > 1) {
            n = 1 + (int)((calls * 7) % n);
        }
        call_cmp(vs, p0, n, "real");
        calls++;
        targets += n;
        if (g_errors > 25) {
            return 1;
        }
    }
    printf("real data: calls=%ld targets=%ld\n", calls, targets);
    return 0;
}

static long g_bnd_cases = 0, g_bnd_calls = 0, g_bnd_file_beats = 0, g_bnd_skipped = 0, g_bnd_in_beats = 0;
static const char* bnd_cfg() {
    return MAX_USERS == 610 ? "ml" : (MAX_USERS == 1295 ? "bx" : (MAX_USERS == 1524 ? "az" : "x"));
}
static std::string bnd_dir() {
    const char* e = getenv("TOPK_VEC_DIR");
    return std::string(e ? e : "testvectors/topk") + "/" + bnd_cfg();
}
static const char* const BND_CASES[] = {"max_rating_i0", "max_rating_i3", "max_rating_last", "uid_ends_i0",
    "uid_ends_i4", "uid_ends_i5", "uid_ends_i9", "uid_out_of_range_i", "id_ends_i0", "id_ends_i1", "id_ends_i2",
    "max_items_i0", "max_items_imid", "max_items_ilast"};

struct nb_t {
    uint32_t id;
    uint32_t sim;
};
static uint32_t f2u(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}
static float u2f(uint32_t u) {
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static bool nb_before(const nb_t& a, const nb_t& b) {
    float fa = fabsf(u2f(a.sim)), fb = fabsf(u2f(b.sim));
    if (fa != fb) {
        return fa > fb;
    }
    return a.id < b.id;
}
static std::vector<nb_t> ref_top(const std::vector<nb_t>& adj) {
    std::vector<nb_t> v;
    for (size_t k = 0; k < adj.size(); k++) {
        float s = u2f(adj[k].sim);
        if (s == 0.0f || !std::isfinite(s)) {
            continue;
        }
        v.push_back(adj[k]);
    }
    std::sort(v.begin(), v.end(), nb_before);
    if ((int)v.size() > TOPK) {
        v.resize(TOPK);
    }
    return v;
}
static uint32_t ref_ps(const vec_t& a, const vec_t& b) {
    std::map<unsigned, unsigned> ma, mb;
    for (size_t k = 0; k < a.w.size(); k++) {
        unsigned u = (a.w[k] >> 5) & ((1u << UID_WIDTH) - 1);
        if (u >= 1 && u <= (unsigned)MAX_USERS) {
            ma[u] = a.w[k] & 0x1F;
        }
    }
    for (size_t k = 0; k < b.w.size(); k++) {
        unsigned u = (b.w[k] >> 5) & ((1u << UID_WIDTH) - 1);
        if (u >= 1 && u <= (unsigned)MAX_USERS) {
            mb[u] = b.w[k] & 0x1F;
        }
    }
    uint32_t dot = 0, n1 = 0, n2 = 0;
    for (auto& e : ma) {
        n1 += e.second * e.second;
        auto f = mb.find(e.first);
        if (f != mb.end()) {
            dot += e.second * f->second;
        }
    }
    for (auto& e : mb) {
        n2 += e.second * e.second;
    }
    if (n1 == 0 || n2 == 0) {
        return 0;
    }
    float fd = (float)dot / 16.0f, f1 = (float)n1 / 16.0f, f2 = (float)n2 / 16.0f;
    float den = sqrtf(f1) * sqrtf(f2);
    return f2u(fd / den);
}

static std::string hexw(uint64_t v, int digits) {
    char b[32];
    snprintf(b, sizeof b, "%0*llx", digits, (unsigned long long)v);
    return b;
}

static void bnd_write(const char* name, const std::vector<vec_t>& vs, int p) {
    std::vector<beat_t> beats;
    vec_beats(vs[p].w, beats);
    for (size_t v = 0; v < vs.size(); v++) {
        vec_beats(vs[v].w, beats);
    }
    std::vector<nb_t> adj;
    for (size_t j = 0; j < vs.size(); j++) {
        if ((int)j != p) {
            adj.push_back(nb_t{vs[j].id, ref_ps(vs[p], vs[j])});
        }
    }
    std::vector<nb_t> top = ref_top(adj);
    std::vector<uint64_t> exp;
    for (size_t k = 0; k < top.size(); k++) {
        exp.push_back(((uint64_t)top[k].id << 32) | top[k].sim);
    }
    exp.push_back((1ull << 63) | (uint64_t)top.size());
    std::string base = bnd_dir() + "/" + name;
    std::string cmd = "mkdir -p " + bnd_dir();
    if (system(cmd.c_str())) {
        FAIL("mkdir");
        return;
    }
    FILE* f = fopen((base + ".in.txt").c_str(), "w");
    if (!f) {
        FAIL("cannot write %s.in.txt", base.c_str());
        return;
    }
    fprintf(f, "# cfg=%s max_users=%d uid_width=%d lanes=%d word_bits=%d i_pos=%d j_pos0=0 beats=%zu nv=%zu\n",
        bnd_cfg(), MAX_USERS, UID_WIDTH, LANES, WIDE_WORD_BITS, p, beats.size(), vs.size());
    for (size_t b = 0; b < beats.size(); b++) {
        std::string l;
        for (int k = LANES - 1; k >= 0; k--) {
            l += hexw((uint64_t)beats[b]((k + 1) * WIDE_WORD_BITS - 1, k * WIDE_WORD_BITS), WIDE_WORD_BITS / 4);
        }
        fprintf(f, "%s\n", l.c_str());
    }
    fclose(f);
    f = fopen((base + ".ids.txt").c_str(), "w");
    fprintf(f, "# id_table, one 14-bit ID (hex) per vector position, nv=%zu\n", vs.size());
    for (size_t v = 0; v < vs.size(); v++) {
        fprintf(f, "%04x\n", (unsigned)vs[v].id);
    }
    fclose(f);
    f = fopen((base + ".exp.txt").c_str(), "w");
    fprintf(f,
        "# expected 64-bit output beats (candidate: sim bits [31:0], ID [45:32]; last line: terminator, bit 63 set, "
        "count in [31:0]) beats=%zu\n",
        exp.size());
    for (size_t k = 0; k < exp.size(); k++) {
        fprintf(f, "%016llx\n", (unsigned long long)exp[k]);
    }
    fclose(f);
}

static void bnd_generate() {
    const unsigned UMAX = (1u << UID_WIDTH) - 1;
    typedef std::vector<std::pair<unsigned, unsigned>> UR;
    {
        UR all, half, one_hi, one_lo;
        for (unsigned u = 1; u <= (unsigned)MAX_USERS; u++) {
            all.push_back({u, 31});
            if (u <= (unsigned)MAX_USERS / 2) {
                half.push_back({u, 31});
            }
        }
        one_hi.push_back({(unsigned)MAX_USERS, 31});
        one_lo.push_back({1, 31});
        std::vector<vec_t> vs;
        vs.push_back(make_vec(11, all));
        vs.push_back(make_vec(12, all));
        vs.push_back(make_vec(13, half));
        vs.push_back(make_vec(14, one_hi));
        vs.push_back(make_vec(15, one_lo));
        UR a2 = all;
        for (size_t k = 0; k < a2.size(); k++) {
            a2[k].second = (k % 2) ? 31 : 30;
        }
        vs.push_back(make_vec(16, a2));
        UR a3 = all;
        for (size_t k = 0; k < a3.size(); k++) {
            a3[k].second = 1;
        }
        vs.push_back(make_vec(17, a3));
        bnd_write("max_rating_i0", vs, 0);
        bnd_write("max_rating_i3", vs, 3);
        bnd_write("max_rating_last", vs, (int)vs.size() - 1);
    }
    {
        std::vector<vec_t> vs;
        vs.push_back(make_vec(21, {{1, 31}, {(unsigned)MAX_USERS, 31}}));
        vs.push_back(make_vec(22, {{1, 31}, {(unsigned)MAX_USERS, 31}}));
        vs.push_back(make_vec(23, {{1, 10}}));
        vs.push_back(make_vec(24, {{(unsigned)MAX_USERS, 10}}));
        vs.push_back(make_vec(25, {{0, 31}, {1, 7}, {(unsigned)MAX_USERS + 1, 31}, {UMAX, 31}}));
        vs.push_back(make_vec(26, {{(unsigned)MAX_USERS + 1, 31}}));
        vs.push_back(make_vec(27, {{UMAX, 31}}));
        vs.push_back(make_vec(28, {{0, 31}}));
        vs.push_back(make_vec(29, {{1, 31}, {UMAX, 5}}));
        vs.push_back(make_vec(30, {{(unsigned)MAX_USERS - 1, 31}, {(unsigned)MAX_USERS, 29}}));
        bnd_write("uid_ends_i0", vs, 0);
        bnd_write("uid_ends_i4", vs, 4);
        bnd_write("uid_ends_i5", vs, 5);
        bnd_write("uid_ends_i9", vs, 9);
        std::vector<vec_t> v1;
        v1.push_back(make_vec(31, {{UMAX, 31}}));
        v1.push_back(make_vec(32, {{1, 31}}));
        bnd_write("uid_out_of_range_i", v1, 0);
    }
    {
        std::vector<vec_t> vs;
        vs.push_back(make_vec(16383, {{5, 20}, {6, 11}}));
        const unsigned ids[] = {16383, 0, 1, 16382, 8192, 8191, 255, 256, 16384 - 3};
        for (size_t k = 0; k < sizeof(ids) / sizeof(ids[0]); k++) {
            vs.push_back(make_vec(ids[k], {{5, 20}, {6, 11}}));
        }
        vs.push_back(make_vec(0, {{5, 31}}));
        vs.push_back(make_vec(16383, {{5, 31}}));
        bnd_write("id_ends_i0", vs, 0);
        bnd_write("id_ends_i1", vs, 1);
        bnd_write("id_ends_i2", vs, 2);
    }
    {
        std::vector<vec_t> vs;
        for (int v = 0; v < TOPK_MAX_ITEMS; v++) {
            UR ur;
            ur.push_back({(unsigned)(1 + (v % 3)), (unsigned)(1 + (v * 7) % 31)});
            if (v % 5 == 0) {
                ur.push_back({(unsigned)(4 + v % 4), (unsigned)(1 + (v * 3) % 31)});
            }
            vs.push_back(make_vec((uint32_t)(v & 0x3FFF), ur));
        }
        bnd_write("max_items_i0", vs, 0);
        bnd_write("max_items_ilast", vs, TOPK_MAX_ITEMS - 1);
        bnd_write("max_items_imid", vs, TOPK_MAX_ITEMS / 2);
    }
}

static bool bnd_load(const std::string& base, std::vector<vec_t>& vs, int& fp, std::vector<uint64_t>& fexp) {
    char line[512];
    std::vector<words_t> parsed;
    words_t wall;
    size_t nb_ = 0, nv_ = 0;
    size_t nbeats = 0;
    FILE* f = fopen((base + ".in.txt").c_str(), "r");
    if (!f) {
        FAIL("cannot read %s.in.txt", base.c_str());
        return false;
    }
    if (!fgets(line, sizeof line, f)) {
        fclose(f);
        FAIL("empty file");
        return false;
    }
    char cfgs[16];
    int mu, uw, ln, wb, jp;
    if (sscanf(line, "# cfg=%15s max_users=%d uid_width=%d lanes=%d word_bits=%d i_pos=%d j_pos0=%d beats=%zu nv=%zu",
            cfgs, &mu, &uw, &ln, &wb, &fp, &jp, &nb_, &nv_) != 9 ||
        mu != MAX_USERS || uw != UID_WIDTH || ln != LANES || wb != WIDE_WORD_BITS || jp != 0) {
        fclose(f);
        FAIL("bad header in %s.in.txt", base.c_str());
        return false;
    }
    const int dg = WIDE_WORD_BITS / 4;
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#' || line[0] == '\n') {
            continue;
        }
        words_t bw(LANES);
        for (int k = LANES - 1; k >= 0; k--) {
            char tmp[16];
            memcpy(tmp, line + (LANES - 1 - k) * dg, dg);
            tmp[dg] = 0;
            bw[k] = (uint32_t)strtoull(tmp, 0, 16);
        }
        wall.insert(wall.end(), bw.begin(), bw.end());
        nbeats++;
    }
    fclose(f);
    if (nbeats != nb_) {
        FAIL("beat count mismatch in %s", base.c_str());
        return false;
    }
    size_t pos = 0;
    while (pos < wall.size()) {
        words_t w;
        for (;;) {
            if (pos >= wall.size()) {
                FAIL("%s: vector without last flag", base.c_str());
                return false;
            }
            uint32_t x = wall[pos++];
            w.push_back(x);
            if ((x >> (5 + UID_WIDTH)) & 1u) {
                break;
            }
        }
        while (pos % LANES) {
            if (wall[pos] != 0) {
                FAIL("%s: nonzero padding", base.c_str());
                return false;
            }
            pos++;
        }
        parsed.push_back(w);
    }
    if (parsed.size() != nv_ + 1) {
        FAIL("%s: %zu vectors, header says nv=%zu", base.c_str(), parsed.size(), nv_);
        return false;
    }
    vs.clear();
    for (size_t v = 0; v < nv_; v++) {
        vec_t x;
        x.id = 0;
        x.w = parsed[v + 1];
        vs.push_back(x);
    }
    if (fp < 0 || (size_t)fp >= nv_ || parsed[0] != vs[fp].w) {
        FAIL("%s: i is not the vector at i_pos", base.c_str());
        return false;
    }
    f = fopen((base + ".ids.txt").c_str(), "r");
    if (!f) {
        FAIL("cannot read ids");
        return false;
    }
    size_t nid = 0;
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#' || line[0] == '\n') {
            continue;
        }
        if (nid < vs.size()) {
            vs[nid].id = (uint32_t)strtoul(line, 0, 16);
        }
        nid++;
    }
    fclose(f);
    if (nid != nv_) {
        FAIL("id count mismatch in %s", base.c_str());
        return false;
    }
    fexp.clear();
    f = fopen((base + ".exp.txt").c_str(), "r");
    if (!f) {
        FAIL("cannot read exp");
        return false;
    }
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#' || line[0] == '\n') {
            continue;
        }
        fexp.push_back((uint64_t)strtoull(line, 0, 16));
    }
    fclose(f);
    if (fexp.empty() || !(fexp.back() >> 63) || ((fexp.back() >> 48) & 0xFF) != 0) {
        FAIL("%s: bad terminator in exp", base.c_str());
        return false;
    }
    for (size_t k = 0; k + 1 < fexp.size(); k++) {
        if (fexp[k] >> 63) {
            FAIL("%s: terminator inside exp", base.c_str());
            return false;
        }
    }
    g_bnd_in_beats += (long)nbeats;
    return true;
}

static void bnd_call(const char* name, const std::vector<vec_t>& vs, const std::vector<uint64_t>& fexp, int start,
    int q, bool copies, int n, unsigned clr, int fp) {
    std::vector<words_t> tg;
    for (int p = 0; p < n; p++) {
        tg.push_back(copies ? vs[fp].w : vs[start + p].w);
    }
    std::vector<beat_t> all, jb;
    std::vector<std::vector<beat_t>> tb(n);
    for (int p = 0; p < n; p++) {
        vec_beats(tg[p], tb[p]);
        all.insert(all.end(), tb[p].begin(), tb[p].end());
    }
    for (size_t v = 0; v < vs.size(); v++) {
        vec_beats(vs[v].w, jb);
    }
    all.insert(all.end(), jb.begin(), jb.end());
    hls::stream<topk_in_t> in;
    hls::stream<topk_out_t> out;
    push_in(in, all);
    cosine_o2m_topk(in, out, g_id_table, (unsigned)start, 0, (unsigned)n, clr);
    if (!in.empty()) {
        FAIL("%s: input not fully consumed", name);
        while (!in.empty()) {
            in.read();
        }
    }
    std::vector<beat64_t> got = drain_all(out);
    std::vector<std::vector<beat64_t>> want;
    for (int p = 0; p < n; p++) {
        if (p == q) {
            std::vector<beat64_t> w;
            for (size_t k = 0; k < fexp.size(); k++) {
                beat64_t b;
                b.data = fexp[k];
                b.last = (k + 1 == fexp.size());
                w.push_back(b);
            }
            want.push_back(w);
        } else {
            want.push_back(model_gen(tb[p], jb, (size_t)-1, (unsigned)(start + p), 0));
        }
    }
    compare(got, want, name, start);
    g_bnd_calls++;
    g_bnd_file_beats += (long)fexp.size();
}

static void run_bnd_files() {
    const int e0 = g_errors;
    long beats0 = g_beats;
    for (size_t c = 0; c < sizeof(BND_CASES) / sizeof(BND_CASES[0]); c++) {
        const std::string name = BND_CASES[c];
        std::vector<vec_t> vs;
        int fp = -1;
        std::vector<uint64_t> fexp;
        if (!bnd_load(bnd_dir() + "/" + name, vs, fp, fexp)) {
            return;
        }
        set_table(vs);
        const long calls0 = g_bnd_calls;
        const int ce0 = g_errors;
        const int nv = (int)vs.size();
        unsigned clr = (g_bnd_calls == 0) ? 1u : 0u;
        std::string tag = name + " n1";
        bnd_call(tag.c_str(), vs, fexp, fp, 0, false, 1, clr, fp);
        if (TOPK_P > 1) {
            for (int q = 0; q < TOPK_P; q++) {
                if (fp < q) {
                    g_bnd_skipped += 2;
                    continue;
                }
                const int start = fp - q;
                const int n = std::min(TOPK_P, nv - start);
                char t1[96], t2[96];
                snprintf(t1, sizeof t1, "%s nbr q%d n%d", name.c_str(), q, n);
                snprintf(t2, sizeof t2, "%s copy q%d n%d", name.c_str(), q, n);
                bnd_call(t1, vs, fexp, start, q, false, n, 0, fp);
                bnd_call(t2, vs, fexp, start, q, true, n, 0, fp);
            }
        }
        g_bnd_cases++;
        printf("%s bnd %-20s nv=%5d i_pos=%5d calls=%ld exp_beats=%zu\n", g_errors == ce0 ? "ok  " : "FAIL",
            name.c_str(), nv, fp, g_bnd_calls - calls0, fexp.size());
    }
    printf("bnd tests (topk, P=%d, cfg=%s): cases=%ld calls=%ld skipped_placements=%ld expected-file beats "
           "compared=%ld all output beats compared=%ld input beats read=%ld  %s\n",
        TOPK_P, bnd_cfg(), g_bnd_cases, g_bnd_calls, g_bnd_skipped, g_bnd_file_beats, g_beats - beats0, g_bnd_in_beats,
        g_errors == e0 ? "ok" : "ERRORS");
}

int main() {
    const char* data = getenv("TOPK_TB_DATA") ? getenv("TOPK_TB_DATA") : "";
    int stride = getenv("TOPK_TB_STRIDE") ? atoi(getenv("TOPK_TB_STRIDE")) : 1;
    if (stride < 1) {
        stride = 1;
    }
    bool syn = getenv("TOPK_TB_SYN") ? atoi(getenv("TOPK_TB_SYN")) != 0 : true;
    if (getenv("TOPK_TB_FROM")) {
        g_from = atol(getenv("TOPK_TB_FROM"));
    }
    if (getenv("TOPK_TB_TO")) {
        g_to = atol(getenv("TOPK_TB_TO"));
    }
    const bool partial = (g_from > 1 || g_to < 1000000000L);
    g_trace = getenv("TOPK_TB_TRACE") ? atoi(getenv("TOPK_TB_TRACE")) != 0 : false;
    g_lite = getenv("TOPK_TB_LITE") ? atoi(getenv("TOPK_TB_LITE")) != 0 : false;
    printf("P=%d%s\n", TOPK_P, g_lite ? " (lite mode)" : "");
    if (syn) {
        run_synthetic();
        run_stress();
        run_params();
        run_clr();
#if TOPK_TB_UNIT
        if (!partial) {
            run_unit();
        }
#endif
    }
    if (getenv("TOPK_TB_BND") && atoi(getenv("TOPK_TB_BND")) != 0) {
        bnd_generate();
        run_bnd_files();
    }
    if (data[0]) {
        if (run_real(data, stride)) {
            g_errors++;
        }
    }
    printf("total: topk calls=%ld (cut inside the i section: %ld, clr_all=1: %ld, targets with 50 candidates: %ld) "
           "targets compared=%ld "
           "output beats compared=%ld unit cases=%ld mismatching cases=%d\n",
        g_calls, g_cut_calls, g_clr_calls, g_full_targets, g_targets, g_beats, g_unit_cases, g_errors);
    if ((g_calls == 0 || g_targets == 0) && g_bnd_calls == 0) {
        printf("TEST FAILED: no comparison was made\n");
        return 1;
    }
    if (g_errors) {
        printf("TEST FAILED (%d errors)\n", g_errors);
        return 1;
    }
    if (partial) {
        printf("PARTIAL RUN (calls %ld..%ld only): no verdict, this is not a pass of the test\n", g_from, g_to);
        return 0;
    }
    printf("TEST PASSED\n");
    return 0;
}
