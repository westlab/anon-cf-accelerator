// tb_cosine_o2m_w1.cpp: testbench of cosine_o2m_w1
#include "cosine_o2m_w1.h"
#include "tb_o2m_common.h"

static std::vector<uint32_t> run_new(const vec_t& vi, const std::vector<const vec_t*>& js) {
    hls::stream<o2m_elem_t> in;
    hls::stream<o2m_sim_t> out;
    std::vector<uint32_t> words;
    for (size_t k = 0; k < vi.size(); k++) {
        words.push_back(pack(vi[k].uid, vi[k].rq, k + 1 == vi.size()));
    }
    for (size_t t = 0; t < js.size(); t++) {
        for (size_t k = 0; k < js[t]->size(); k++) {
            words.push_back(pack((*js[t])[k].uid, (*js[t])[k].rq, k + 1 == js[t]->size()));
        }
    }
    for (size_t k = 0; k < words.size(); k++) {
        o2m_elem_t e;
        e.data = words[k];
        e.keep = -1;
        e.strb = -1;
        e.last = (k + 1 == words.size());
        in.write(e);
    }
    cosine_o2m_w1(in, out);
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
    printf("csv=%s MAX_USERS=%d UID_WIDTH=%d AXIS_WIDTH=%d\n", csv_path, MAX_USERS, UID_WIDTH, AXIS_WIDTH);
    return o2m_tb_main(csv_path, errors, run_new);
}
