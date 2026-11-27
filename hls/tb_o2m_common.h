// tb_o2m_common.h: test procedure shared by the testbenches of cosine_o2m_w1 and cosine_o2m_wide
#ifndef TB_O2M_COMMON_H
#define TB_O2M_COMMON_H

#include "cosine_pairwise.h"
#include <hls_stream.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <map>
#include <algorithm>

#ifndef O2M_TB_CSV
#define O2M_TB_CSV "train.csv"
#endif
#ifndef O2M_TB_NITEMS
#define O2M_TB_NITEMS 400
#endif
#ifndef O2M_TB_TOP
#define O2M_TB_TOP 100
#endif
#ifndef O2M_TB_SMALL
#define O2M_TB_SMALL 0
#endif

struct elem_t {
    unsigned uid;
    unsigned rq;
};
typedef std::vector<elem_t> vec_t;

typedef std::vector<uint32_t> (*run_fn_t)(const vec_t& vi, const std::vector<const vec_t*>& js);

static uint8_t float_to_q32(float f) {
    if (f < 0.0f) {
        f = 0.0f;
    }
    if (f > 7.75f) {
        f = 7.75f;
    }
    float s = f * 4.0f;
    int q = (int)(s + 0.5f);
    if (q < 0) {
        q = 0;
    } else if (q > 31) {
        q = 31;
    }
    return (uint8_t)q;
}

static uint32_t pack(unsigned uid, unsigned rq, bool last) {
    return ((uint32_t)(last ? 1u : 0u) << (5 + UID_WIDTH)) | ((uint32_t)(uid & ((1u << UID_WIDTH) - 1)) << 5) |
        (rq & 0x1Fu);
}

static uint32_t f2u(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

static float ref_ps(const vec_t& a, const vec_t& b) {
    uint32_t dot = 0, n1 = 0, n2 = 0;
    size_t x = 0, y = 0;
    while (x < a.size() && y < b.size()) {
        if (a[x].uid == b[y].uid) {
            dot += a[x].rq * b[y].rq;
            n1 += a[x].rq * a[x].rq;
            n2 += b[y].rq * b[y].rq;
            x++;
            y++;
        } else if (a[x].uid < b[y].uid) {
            n1 += a[x].rq * a[x].rq;
            x++;
        } else {
            n2 += b[y].rq * b[y].rq;
            y++;
        }
    }
    for (; x < a.size(); x++) {
        n1 += a[x].rq * a[x].rq;
    }
    for (; y < b.size(); y++) {
        n2 += b[y].rq * b[y].rq;
    }
    if (n1 == 0 || n2 == 0) {
        return 0.0f;
    }
    float fd = (float)dot / 16.0f, f1 = (float)n1 / 16.0f, f2 = (float)n2 / 16.0f;
    float den = sqrtf(f1) * sqrtf(f2);
    return fd / den;
}

static std::vector<uint32_t> run_old(const std::vector<std::pair<const vec_t*, const vec_t*>>& prs) {
    hls::stream<axis_elem_in_t> v1, v2;
    hls::stream<axis_sim_t> out;
    for (size_t p = 0; p < prs.size(); p++) {
        const vec_t& a = *prs[p].first;
        const vec_t& b = *prs[p].second;
        bool lastpair = (p + 1 == prs.size());
        for (size_t k = 0; k < a.size(); k++) {
            axis_elem_in_t e;
            e.data = pack(a[k].uid, a[k].rq, k + 1 == a.size());
            e.keep = -1;
            e.strb = -1;
            e.last = lastpair && (k + 1 == a.size());
            v1.write(e);
        }
        for (size_t k = 0; k < b.size(); k++) {
            axis_elem_in_t e;
            e.data = pack(b[k].uid, b[k].rq, k + 1 == b.size());
            e.keep = -1;
            e.strb = -1;
            e.last = lastpair && (k + 1 == b.size());
            v2.write(e);
        }
    }
    cosine_pairwise(v1, v2, out);
    std::vector<uint32_t> res;
    while (!out.empty()) {
        res.push_back((uint32_t)out.read().data);
    }
    return res;
}

#if !O2M_TB_SMALL
static int check_div16(void) {
    for (uint32_t n = 0; n < (1u << 24); n++) {
        float x = (float)n;
        float want = x / 16.0f;
        if (f2u(div16_exact(x)) != f2u(want)) {
            printf("div16 mismatch at %u\n", n);
            return 1;
        }
    }
    printf("div16_exact: 0..2^24-1 all bit-exact\n");
    return 0;
}
#endif

static int o2m_tb_main(const char* csv_path, int errors, run_fn_t run_new) {
    FILE* fp = fopen(csv_path, "r");
    if (!fp) {
        printf("cannot open %s\n", csv_path);
        return 1;
    }
    char line[256];
    fgets(line, sizeof line, fp);
    std::map<unsigned, std::map<unsigned, unsigned>> mv;
    while (fgets(line, sizeof line, fp)) {
        unsigned u, m;
        float r;
        if (sscanf(line, "%u,%u,%f", &u, &m, &r) != 3) {
            continue;
        }
        if (u < 1 || u > MAX_USERS) {
            continue;
        }
        mv[m][u] = float_to_q32(r);
    }
    fclose(fp);

    std::vector<std::pair<int, unsigned>> order;
    for (auto& kv : mv) {
        order.push_back(std::make_pair(-(int)kv.second.size(), kv.first));
    }
    std::sort(order.begin(), order.end());
    std::vector<vec_t> vecs;
    int nitems = O2M_TB_NITEMS;
    int top = O2M_TB_TOP < nitems ? O2M_TB_TOP : nitems;
    int rest = (int)order.size() - top;
    int want_rest = nitems - top;
    for (int k = 0; k < top; k++) {
        vec_t v;
        for (auto& e : mv[order[k].second]) {
            v.push_back(elem_t{e.first, e.second});
        }
        vecs.push_back(v);
    }
    for (int k = 0; k < want_rest && rest > 0; k++) {
        int idx = top + (int)((long long)k * rest / want_rest);
        vec_t v;
        for (auto& e : mv[order[idx].second]) {
            v.push_back(elem_t{e.first, e.second});
        }
        vecs.push_back(v);
    }
#if !O2M_TB_SMALL
    {
        vec_t v;
        v.push_back(elem_t{1, 31});
        v.push_back(elem_t{MAX_USERS, 31});
        vecs.push_back(v);
    }
    {
        vec_t v;
        v.push_back(elem_t{MAX_USERS, 0});
        vecs.push_back(v);
    }
    {
        vec_t v;
        v.push_back(elem_t{1, 0});
        v.push_back(elem_t{2, 0});
        vecs.push_back(v);
    }
    {
        vec_t v;
        for (unsigned u = 1; u <= MAX_USERS; u++) {
            v.push_back(elem_t{u, 31});
        }
        vecs.insert(vecs.begin(), v);
    }
#endif
    printf("items=%zu (from %zu in CSV)\n", vecs.size(), order.size());

    long long pairs = 0, mism_pw = 0, mism_ref = 0, nonzero = 0;
    for (size_t i = 0; i + 1 < vecs.size(); i++) {
        std::vector<const vec_t*> js;
        std::vector<std::pair<const vec_t*, const vec_t*>> prs;
        for (size_t j = i + 1; j < vecs.size(); j++) {
            js.push_back(&vecs[j]);
            prs.push_back(std::make_pair(&vecs[i], &vecs[j]));
        }
        std::vector<uint32_t> rn = run_new(vecs[i], js);
        std::vector<uint32_t> ro = run_old(prs);
        if (rn.size() != js.size() || ro.size() != js.size()) {
            printf("ERROR: size mismatch i=%zu o2m=%zu pairwise=%zu want=%zu\n", i, rn.size(), ro.size(), js.size());
            return 1;
        }
        for (size_t t = 0; t < js.size(); t++) {
            uint32_t rr = f2u(ref_ps(vecs[i], *js[t]));
            if (rn[t] != ro[t]) {
                if (mism_pw < 10) {
                    printf("MISMATCH(pairwise) i=%zu j=%zu o2m=%08x pairwise=%08x\n", i, i + 1 + t, rn[t], ro[t]);
                }
                mism_pw++;
            }
            if (rn[t] != rr) {
                if (mism_ref < 10) {
                    printf("MISMATCH(ps)  i=%zu j=%zu o2m=%08x ps=%08x\n", i, i + 1 + t, rn[t], rr);
                }
                mism_ref++;
            }
            if (rn[t] != 0) {
                nonzero++;
            }
            pairs++;
        }
    }
#if !O2M_TB_SMALL
    {
        std::vector<const vec_t*> none;
        std::vector<uint32_t> rn = run_new(vecs[3], none);
        if (!rn.empty()) {
            printf("ERROR: zero-j call produced output\n");
            errors++;
        } else {
            printf("zero-j call: OK (no output)\n");
        }
    }
    {
        vec_t a;
        a.push_back(elem_t{0, 20});
        a.push_back(elem_t{5, 8});
        a.push_back(elem_t{MAX_USERS + 1, 12});
        vec_t b;
        b.push_back(elem_t{0, 16});
        b.push_back(elem_t{5, 4});
        b.push_back(elem_t{MAX_USERS + 1, 4});
        std::vector<const vec_t*> js(1, &b);
        std::vector<std::pair<const vec_t*, const vec_t*>> prs(1, std::make_pair((const vec_t*)&a, (const vec_t*)&b));
        std::vector<uint32_t> rn = run_new(a, js), ro = run_old(prs);
        if (rn[0] != ro[0]) {
            printf("ERROR: out-of-range uid handling differs o2m=%08x pairwise=%08x\n", rn[0], ro[0]);
            errors++;
        } else {
            printf("out-of-range uid: OK (o2m == pairwise = %08x)\n", rn[0]);
        }
    }
#endif
    printf("pairs=%lld nonzero=%lld mism_vs_pairwise=%lld mismatch_vs_ps=%lld\n", pairs, nonzero, mism_pw, mism_ref);
    errors += (int)(mism_pw + mism_ref);
    printf(errors ? "TEST FAILED\n" : "TEST PASSED\n");
    return errors ? 1 : 0;
}

#endif
