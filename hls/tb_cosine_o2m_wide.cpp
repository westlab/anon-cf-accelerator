// tb_cosine_o2m_wide.cpp: testbench of cosine_o2m_wide
#include "cosine_o2m_wide.h"
#include "tb_o2m_common.h"

static std::vector<uint32_t> run_new(const vec_t& vi, const std::vector<const vec_t*>& js) {
    hls::stream<o2m_elem_t> in;
    hls::stream<o2m_sim_t> out;
    std::vector<uint32_t> words;
    auto put = [&](const vec_t& v) {
        for (size_t k = 0; k < v.size(); k++) {
            words.push_back(pack(v[k].uid, v[k].rq, k + 1 == v.size()));
        }
        while (words.size() % WIDE_LANES) {
            words.push_back(0);
        }
    };
    put(vi);
    for (size_t t = 0; t < js.size(); t++) {
        put(*js[t]);
    }
    size_t nb = words.size() / WIDE_LANES;
    for (size_t b = 0; b < nb; b++) {
        o2m_elem_t e;
        ap_uint<WIDE_LANES * WIDE_WORD_BITS> d = 0;
        for (int k = 0; k < WIDE_LANES; k++) {
            d(WIDE_WORD_BITS * k + WIDE_WORD_BITS - 1, WIDE_WORD_BITS * k) = words[b * WIDE_LANES + k];
        }
        e.data = d;
        e.keep = -1;
        e.strb = -1;
        e.last = (b + 1 == nb);
        in.write(e);
    }
    cosine_o2m_wide(in, out);
    std::vector<uint32_t> res;
    while (!out.empty()) {
        o2m_sim_t o = out.read();
        res.push_back((uint32_t)o.data);
        if ((bool)o.last != (res.size() == js.size())) {
            printf("ERROR: TLAST position wrong (got %d at %zu of %zu)\n", (int)o.last, res.size(), js.size());
            exit(1);
        }
    }
    if (!in.empty()) {
        printf("ERROR: input not fully consumed\n");
        exit(1);
    }
    return res;
}

int main() {
    int errors = 0;
#if !O2M_TB_SMALL
    errors += check_div16();
#endif

    const char* csv_path = getenv("O2M_TB_CSV") ? getenv("O2M_TB_CSV") : O2M_TB_CSV;
    printf("csv=%s MAX_USERS=%d UID_WIDTH=%d LANES=%d WORD_BITS=%d\n", csv_path, MAX_USERS, UID_WIDTH, WIDE_LANES,
        WIDE_WORD_BITS);
    return o2m_tb_main(csv_path, errors, run_new);
}
