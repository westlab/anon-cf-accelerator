// tb_kanon_common.h: input records and packets shared by the testbenches of the k-anonymization accelerator
#ifndef TB_KANON_COMMON_H
#define TB_KANON_COMMON_H

#include "k_anonymize.h"
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <stdint.h>

struct rec_t {
    unsigned uid, iid, rq;
};

static inline bool rec_less(const rec_t& a, const rec_t& b) {
    if (a.iid != b.iid) {
        return a.iid < b.iid;
    }
    if (a.rq != b.rq) {
        return a.rq < b.rq;
    }
    return a.uid < b.uid;
}

static inline bool load_csv(const char* path, std::vector<rec_t>& buf) {
    std::ifstream fin(path);
    if (!fin) {
        return false;
    }
    std::string line;
    std::getline(fin, line);
    while (std::getline(fin, line)) {
        std::stringstream ss(line);
        int uid, iid;
        float r;
        char ch;
        ss >> uid >> ch >> iid >> ch >> r;
        buf.push_back({(unsigned)uid & ((1u << UID_WIDTH) - 1), (unsigned)iid & 0x3FFFu, (unsigned)(r * 4.0f) & 0x1Fu});
    }
    return true;
}

static inline packet_t make_pkt(uint32_t data, bool last) {
    packet_t p;
    p.data = data;
    p.keep = 0xF;
    p.strb = 0xF;
    p.last = last;
    p.dest = 0;
    p.id = 0;
    p.user = 0;
    return p;
}

#endif
