// main_icf.cpp: SERVER implementation of the search (k-anonymization and ICF)

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <algorithm>
#include <unordered_map>
#include <memory>
#include <fstream>
#include <sstream>
#include <iostream>
#if defined(SW_INVIDX) && !defined(SW_O2M)
#define SW_O2M
#endif

#include <chrono>
#include <sys/stat.h>
#include <sys/types.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define ALWAYS_INLINE inline __attribute__((always_inline))

static int g_threads = 1;

static inline bool use_threads() {
#ifdef _OPENMP
    return g_threads > 1;
#else
    return false;
#endif
}

using Clock = std::chrono::steady_clock;
static double now_s() {
    return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

static bool read_u64_file(const std::string& path, uint64_t& v) {
    std::ifstream f(path);
    return (bool)(f >> v);
}
struct search_window_t {
    std::string rapl_path;
    uint64_t rapl_max = 0;
    bool have_rapl = false;
    uint64_t e0 = 0, e1 = 0;
    double t0 = 0.0, t1 = 0.0;
    void prepare() {
        const char* e = std::getenv("SEARCH_RAPL_UJ");
        if (!e || !*e) {
            return;
        }
        rapl_path = e;
        std::string dir = rapl_path.substr(0, rapl_path.find_last_of('/') + 1);
        uint64_t tmp;
        have_rapl = read_u64_file(rapl_path, tmp);
        if (!read_u64_file(dir + "max_energy_range_uj", rapl_max)) {
            rapl_max = 0;
        }
    }
    void begin() {
        if (have_rapl) {
            read_u64_file(rapl_path, e0);
        }
        t0 = now_s();
    }
    void end() {
        t1 = now_s();
        if (have_rapl) {
            read_u64_file(rapl_path, e1);
        }
    }
    double energy_uj() const {
        if (!have_rapl) {
            return -1.0;
        }
        if (e1 >= e0) {
            return (double)(e1 - e0);
        }
        return rapl_max ? (double)(e1 + rapl_max - e0) : -1.0;
    }
};

struct rec_t {
    int user;
    int item;
    double rating;
};

struct options_t {
    int max_anon_k = 20;
    std::string train_path;
    std::string test_path;
    std::string output_dir = "out";
    double alpha = 0.4;
    double theta = 0.1;
    int topk = 50;
    bool baselines = false;
    bool debug = true;
    long sample_count = 80000;
    uint32_t seed = 0x2a6f5b6bU;
    std::string dump_sample_path;

    std::string mode = "k_wise";
    std::string anon_mode = "full";
    int sweep_min = 100;
    int sweep_max = 600;
    int sweep_step = 100;
    int sweep_trials = 3;
    double outlier_thresh = 0.15;
    std::string sweep_log_path;
};

static std::vector<rec_t> load_csv(const std::string& path) {
    std::ifstream f(path);
    if (!f) {
        std::cerr << "ERROR: cannot open " << path << "\n";
        std::exit(1);
    }
    std::vector<rec_t> out;
    std::string line;
    std::getline(f, line);
    out.reserve(200000);
    while (std::getline(f, line)) {
        if (line.empty()) {
            continue;
        }
        size_t p1 = line.find(',');
        size_t p2 = line.find(',', p1 + 1);
        if (p1 == std::string::npos || p2 == std::string::npos) {
            continue;
        }
        int user = std::atoi(line.substr(0, p1).c_str());
        int item = std::atoi(line.substr(p1 + 1, p2 - p1 - 1).c_str());
        double rating = std::atof(line.substr(p2 + 1).c_str());
        out.push_back({user, item, rating});
    }
    return out;
}

struct lcg_t {
    uint32_t state;
    explicit lcg_t(uint32_t seed) : state(seed) {
    }
    uint32_t next() {
        state = state * 1664525u + 1013904223u;
        return state;
    }
};

static void shuffle_recs(std::vector<rec_t>& arr, uint32_t seed) {
    lcg_t rng(seed);
    size_t n = arr.size();
    if (n < 2) {
        return;
    }
    for (size_t i = n - 1; i > 0; --i) {
        size_t j = (size_t)(rng.next() % (uint32_t)(i + 1));
        std::swap(arr[i], arr[j]);
    }
}

static std::vector<rec_t> sample_train_data(std::vector<rec_t> all_recs, long sample_count, uint32_t seed) {
    shuffle_recs(all_recs, seed);
    size_t n = all_recs.size();
    size_t sc = (sample_count <= 0 || (size_t)sample_count >= n) ? n : (size_t)sample_count;
    all_recs.resize(sc);
    return all_recs;
}

static int g_anon_mode = 0;

static void sort_for_kanon(std::vector<rec_t>& s) {
    std::sort(s.begin(), s.end(), [](const rec_t& a, const rec_t& b) {
        if (a.item != b.item) {
            return a.item < b.item;
        }
        if (a.rating != b.rating) {
            return a.rating < b.rating;
        }
        return a.user < b.user;
    });
}

static inline double mid_range(double first, double last) {
    return (first + last) / 2.0;
}

static std::vector<rec_t> kanon_presorted(const std::vector<rec_t>& s, int anon_k) {
    std::vector<rec_t> out;
    out.reserve(s.size());

    size_t i = 0;
    const size_t N = s.size();
    while (i < N) {
        int iid = s[i].item;
        size_t start = i;
        while (i < N && s[i].item == iid) {
            i++;
        }
        size_t n_m = i - start;
        if (n_m < (size_t)anon_k) {
            if (g_anon_mode == 2 && n_m > 0) {
                double rep = mid_range(s[start].rating, s[start + n_m - 1].rating);
                for (size_t k = 0; k < n_m; k++) {
                    out.push_back({s[start + k].user, iid, rep});
                }
            }
            continue;
        }
        if (g_anon_mode == 1) {
            for (size_t k = 0; k < n_m; k++) {
                out.push_back(s[start + k]);
            }
            continue;
        }

        size_t seg_start = 0, seg_len = 0;
        size_t pos = start;
        while (pos + (size_t)anon_k <= start + n_m) {
            if (seg_len > 0) {
                double r0 = s[seg_start].rating;
                double r1 = s[seg_start + seg_len - 1].rating;
                double rep = mid_range(r0, r1);
                for (size_t k = 0; k < seg_len; k++) {
                    out.push_back({s[seg_start + k].user, iid, rep});
                }
            }
            seg_start = pos;
            seg_len = (size_t)anon_k;
            pos += (size_t)anon_k;
        }
        size_t rem = (start + n_m) - pos;
        if (seg_len > 0) {
            double r0 = s[seg_start].rating;
            double r1 = (rem > 0) ? s[pos + rem - 1].rating : s[seg_start + seg_len - 1].rating;
            double rep = mid_range(r0, r1);
            for (size_t k = 0; k < seg_len; k++) {
                out.push_back({s[seg_start + k].user, iid, rep});
            }
            for (size_t k = 0; k < rem; k++) {
                out.push_back({s[pos + k].user, iid, rep});
            }
        }
    }
    return out;
}

static std::vector<rec_t> apply_kanon(const std::vector<rec_t>& src, int anon_k) {
    std::vector<rec_t> s = src;
    sort_for_kanon(s);
    return kanon_presorted(s, anon_k);
}

struct item_matrix_t {
    std::vector<int> item_ids;
    std::unordered_map<int, int> item_index;
    std::vector<std::vector<double>> dense;
    std::vector<std::vector<std::pair<int, double>>> obs;
    int num_users = 0;
};

static item_matrix_t build_matrix(const std::vector<rec_t>& sorted_by_item, int num_users, bool want_dense = true) {
    item_matrix_t mm;
    mm.num_users = num_users;
    size_t i = 0, N = sorted_by_item.size();
    while (i < N) {
        int iid = sorted_by_item[i].item;
        int idx = (int)mm.item_ids.size();
        mm.item_ids.push_back(iid);
        mm.item_index[iid] = idx;
        std::vector<double> row;
        if (want_dense) {
            row.assign(num_users + 1, 0.0);
        }
        std::vector<std::pair<int, double>> ob;
        while (i < N && sorted_by_item[i].item == iid) {
            if (want_dense) {
                row[sorted_by_item[i].user] = sorted_by_item[i].rating;
            }
            ob.push_back({sorted_by_item[i].user, sorted_by_item[i].rating});
            i++;
        }
        std::sort(ob.begin(), ob.end());
        if (want_dense) {
            mm.dense.push_back(std::move(row));
        }
        mm.obs.push_back(std::move(ob));
    }
    return mm;
}

struct nbr_entry_t {
    double key;
    double sim;
    int neighbor_id;
};


struct nbr_heap_t {
    std::vector<nbr_entry_t> h;
    int cap;
    explicit nbr_heap_t(int capacity) : cap(capacity) {
        h.reserve(capacity);
    }
    static bool worse(const nbr_entry_t& a, const nbr_entry_t& b) {
        return a.key < b.key || (a.key == b.key && a.neighbor_id > b.neighbor_id);
    }
    void push(double key, double sim, int neighbor_id) {
        const nbr_entry_t e{key, sim, neighbor_id};
        auto cmp = [](const nbr_entry_t& a, const nbr_entry_t& b) { return worse(b, a); };
        if ((int)h.size() < cap) {
            h.push_back(e);
            std::push_heap(h.begin(), h.end(), cmp);
        } else if (worse(h.front(), e)) {
            std::pop_heap(h.begin(), h.end(), cmp);
            h.back() = e;
            std::push_heap(h.begin(), h.end(), cmp);
        }
    }
    void finalize() {
        std::sort(h.begin(), h.end(), [](const nbr_entry_t& a, const nbr_entry_t& b) { return worse(b, a); });
    }
};

static std::string fmt_double(double v) {
    char buf[64];
    snprintf(buf, sizeof(buf), "%.17g", v);
    std::string s(buf);
    if (s.find("nan") != std::string::npos || s.find("inf") != std::string::npos) {
        return "0";
    }
    return s;
}

static bool make_dir(const std::string& path) {
    std::string cur;
    for (size_t i = 0; i <= path.size(); i++) {
        if (i == path.size() || path[i] == '/') {
            if (!cur.empty()) {
                mkdir(cur.c_str(), 0755);
            }
            if (i < path.size()) {
                cur += path[i];
            }
        } else {
            cur += path[i];
        }
    }
    return true;
}

struct sim_range_t {
    double lo = 1e300, hi = -1e300;
    bool any = false;
    void add(double sim) {
        if (sim != 0.0) {
            any = true;
            if (sim < lo) {
                lo = sim;
            }
            if (sim > hi) {
                hi = sim;
            }
        }
    }
    void merge(const sim_range_t& o) {
        if (o.any) {
            any = true;
            if (o.lo < lo) {
                lo = o.lo;
            }
            if (o.hi > hi) {
                hi = o.hi;
            }
        }
    }
};

static ALWAYS_INLINE double item_norm(const item_matrix_t& mm, int i) {
    double s = 0.0;
#ifdef SW_O2M
    for (const auto& p : mm.obs[i]) {
        s += p.second * p.second;
    }
#else
    const double* row = mm.dense[i].data();
    for (int u = 1; u <= mm.num_users; u++) {
        s += row[u] * row[u];
    }
#endif
    return std::sqrt(s);
}

static ALWAYS_INLINE double cos_sim(double dot, double norm_i, double norm_j) {
    double denom = norm_i * norm_j;
    return dot / denom;
}

#ifndef SW_INVIDX
#ifdef SW_O2M
struct row_dot_t {
    const item_matrix_t& mm;
    std::vector<double> reg;
    explicit row_dot_t(const item_matrix_t& m) : mm(m), reg(m.num_users + 1, 0.0) {
    }
    void load(int i) {
        for (const auto& p : mm.obs[i]) {
            reg[p.first] = p.second;
        }
    }
    void clear(int i) {
        for (const auto& p : mm.obs[i]) {
            reg[p.first] = 0.0;
        }
    }
    double dot(int j) const {
        double s = 0.0;
        for (const auto& p : mm.obs[j]) {
            s += p.second * reg[p.first];
        }
        return s;
    }
};
#else
struct row_dot_t {
    const item_matrix_t& mm;
    const int num_users;
    const double* ai = nullptr;
    explicit row_dot_t(const item_matrix_t& m) : mm(m), num_users(m.num_users) {
    }
    void load(int i) {
        ai = mm.dense[i].data();
    }
    void clear(int) {
    }
    double dot(int j) const {
        const double* aj = mm.dense[j].data();
        double s = 0.0;
        for (int u = 1; u <= num_users; u++) {
            s += ai[u] * aj[u];
        }
        return s;
    }
};
#endif

static ALWAYS_INLINE void sim_serial(const item_matrix_t& mm, const std::vector<double>& norm,
    std::vector<nbr_heap_t>& heaps, const options_t& opt, sim_range_t& range) {
    const int M = (int)mm.obs.size();
    row_dot_t row(mm);
    for (int i = 0; i < M; i++) {
        if (norm[i] == 0.0) {
            continue;
        }
        row.load(i);
        for (int j = i + 1; j < M; j++) {
            if (norm[j] == 0.0) {
                continue;
            }
            double sim = cos_sim(row.dot(j), norm[i], norm[j]);
            if (!std::isfinite(sim)) {
                continue;
            }
            range.add(sim);

            if (sim >= opt.theta) {
                heaps[i].push(sim, sim, mm.item_ids[j]);
                heaps[j].push(sim, sim, mm.item_ids[i]);
            }
        }
        row.clear(i);
    }
}

#ifdef _OPENMP
static ALWAYS_INLINE void sim_parallel(const item_matrix_t& mm, const std::vector<double>& norm,
    std::vector<nbr_heap_t>& heaps, const options_t& opt, sim_range_t& range) {
    const int M = (int)mm.obs.size();
    const int T = g_threads;
    const size_t NP = (size_t)M * (M - 1) / 2;
    std::unique_ptr<double[]> simbuf(new double[NP ? NP : 1]);
    auto row_start = [&](int i) -> size_t { return (size_t)i * (size_t)(M - 1) - (size_t)i * (size_t)(i - 1) / 2; };
    auto pair_idx = [&](int i, int j) -> size_t { return row_start(i) + (size_t)(j - i - 1); };
    double* sb = simbuf.get();
    const double nan_v = NAN;
#pragma omp parallel num_threads(T)
    {
        row_dot_t row(mm);
        sim_range_t tr;
#pragma omp for schedule(dynamic, 1) nowait
        for (int i = 0; i < M; i++) {
            double* out = sb + row_start(i);
            if (norm[i] == 0.0) {
                for (int j = i + 1; j < M; j++) {
                    out[j - i - 1] = nan_v;
                }
                continue;
            }
            row.load(i);
            for (int j = i + 1; j < M; j++) {
                if (norm[j] == 0.0) {
                    out[j - i - 1] = nan_v;
                    continue;
                }
                double sim = cos_sim(row.dot(j), norm[i], norm[j]);
                out[j - i - 1] = sim;
                if (std::isfinite(sim)) {
                    tr.add(sim);
                }
            }
            row.clear(i);
        }
#pragma omp critical
        range.merge(tr);
#pragma omp barrier
        auto consider = [&](nbr_heap_t& hp, double sim, int nid) {
            if (!std::isfinite(sim)) {
                return;
            }
            if (sim >= opt.theta) {
                hp.push(sim, sim, nid);
            }
        };
#pragma omp for schedule(static)
        for (int pi = 0; pi < M; pi++) {
            nbr_heap_t& hp = heaps[pi];
            for (int i = 0; i < pi; i++) {
                consider(hp, sb[pair_idx(i, pi)], mm.item_ids[i]);
            }
            for (int j = pi + 1; j < M; j++) {
                consider(hp, sb[pair_idx(pi, j)], mm.item_ids[j]);
            }
        }
    }
}
#endif
#else
struct inv_work_t {
    std::vector<double> acc;
    std::vector<char> seen;
    std::vector<int> touched;
    explicit inv_work_t(int M) : acc(M, 0.0), seen(M, 0) {
        touched.reserve(M);
    }
};

static ALWAYS_INLINE void sim_invidx(const item_matrix_t& mm, const std::vector<double>& norm,
    std::vector<nbr_heap_t>& heaps, const options_t& opt, sim_range_t& range) {
    const int M = (int)mm.obs.size();
    const int num_users = mm.num_users;
    std::vector<size_t> uoff((size_t)num_users + 2, 0);
    size_t total = 0;
    for (int i = 0; i < M; i++) {
        for (const auto& p : mm.obs[i]) {
            uoff[(size_t)p.first + 1]++;
            total++;
        }
    }
    for (int u = 0; u <= num_users; u++) {
        uoff[(size_t)u + 1] += uoff[u];
    }
    std::vector<int> pool_item(total ? total : 1);
    std::vector<double> pool_r(total ? total : 1);
    {
        std::vector<size_t> pos(uoff.begin(), uoff.end() - 1);
        for (int i = 0; i < M; i++) {
            for (const auto& p : mm.obs[i]) {
                size_t q = pos[p.first]++;
                pool_item[q] = i;
                pool_r[q] = p.second;
            }
        }
    }
    auto row_job = [&](int i, inv_work_t& w, sim_range_t& r) {
        if (norm[i] == 0.0) {
            return;
        }
        w.touched.clear();
        for (const auto& pi : mm.obs[i]) {
            const double ri = pi.second;
            for (size_t q = uoff[pi.first]; q < uoff[(size_t)pi.first + 1]; q++) {
                const int j = pool_item[q];
                if (!w.seen[j]) {
                    w.seen[j] = 1;
                    w.touched.push_back(j);
                    w.acc[j] = 0.0;
                }
                w.acc[j] += ri * pool_r[q];
            }
        }
        for (int j : w.touched) {
            w.seen[j] = 0;
            if (j == i || norm[j] == 0.0) {
                continue;
            }
            double sim = cos_sim(w.acc[j], norm[i], norm[j]);
            if (!std::isfinite(sim)) {
                continue;
            }
            r.add(sim);
            if (sim >= opt.theta) {
                heaps[i].push(sim, sim, mm.item_ids[j]);
            }
        }
    };
    if (!use_threads()) {
        inv_work_t w(M);
        for (int i = 0; i < M; i++) {
            row_job(i, w, range);
        }
    }
#ifdef _OPENMP
    else {
#pragma omp parallel num_threads(g_threads)
        {
            inv_work_t w(M);
            sim_range_t tr;
#pragma omp for schedule(dynamic, 1) nowait
            for (int i = 0; i < M; i++) {
                row_job(i, w, tr);
            }
#pragma omp critical
            range.merge(tr);
        }
    }
#endif
}
#endif

struct level_result_t {
    int anon_k;
    double rmse;
    double t_apply, t_cosine, t_pred, t_rmse, t_total;
    int M;
};

struct stage_sums_t {
    double apply = 0.0, cosine = 0.0, pred = 0.0, rmse = 0.0;
    void add(const level_result_t& r) {
        apply += r.t_apply;
        cosine += r.t_cosine;
        pred += r.t_pred;
        rmse += r.t_rmse;
    }
    double core() const {
        return apply + cosine + pred + rmse;
    }
};

static ALWAYS_INLINE bool find_rating(const std::vector<std::pair<int, double>>& obs, int user, double& rating) {
    int lo = 0, hi = (int)obs.size() - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (obs[mid].first == user) {
            rating = obs[mid].second;
            return true;
        } else if (obs[mid].first < user) {
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return false;
}

static level_result_t evaluate_one(const std::vector<rec_t>& kanon_out, const std::vector<rec_t>& test, int num_users,
    const options_t& opt, double t_apply, int anon_k_label) {
    level_result_t res{};
    res.anon_k = anon_k_label;
    res.t_apply = t_apply;

#ifdef SW_O2M
    item_matrix_t mm = build_matrix(kanon_out, num_users, false);
#else
    item_matrix_t mm = build_matrix(kanon_out, num_users);
#endif
    int M = (int)mm.obs.size();
    res.M = M;

    std::vector<double> item_avg(M, 0.0);
    double g_sum = 0.0;
    long g_cnt = 0;
    for (int i = 0; i < M; i++) {
        double sum = 0.0;
        int cnt = 0;
        for (auto& p : mm.obs[i]) {
            sum += p.second;
            cnt++;
            g_sum += p.second;
            g_cnt++;
        }
        item_avg[i] = (cnt > 0) ? sum / cnt : 0.0;
    }
    double global_avg = (g_cnt > 0) ? g_sum / (double)g_cnt : 0.0;

    std::vector<double> norm(M, 0.0);
#ifndef SW_O2M
    for (int i = 0; i < M; i++) {
        norm[i] = item_norm(mm, i);
    }
#endif

    std::vector<nbr_heap_t> heaps;
    heaps.reserve(M);
    for (int i = 0; i < M; i++) {
        heaps.emplace_back(opt.topk);
    }

    sim_range_t range;

    double t1 = now_s();
#ifdef SW_O2M
    for (int i = 0; i < M; i++) {
        norm[i] = item_norm(mm, i);
    }
#endif
#ifdef SW_INVIDX
    sim_invidx(mm, norm, heaps, opt, range);
#else
    if (!use_threads()) {
        sim_serial(mm, norm, heaps, opt, range);
    }
#ifdef _OPENMP
    else {
        sim_parallel(mm, norm, heaps, opt, range);
    }
#endif
#endif
    for (int i = 0; i < M; i++) {
        heaps[i].finalize();
    }
    double t2 = now_s();
    res.t_cosine = t2 - t1;

    if (opt.debug) {
        std::cerr << "[debug] k=" << anon_k_label << " M=" << M << " cosine finite=" << (range.any ? "true" : "false")
                  << " min=" << (range.any ? range.lo : 0.0) << " max=" << (range.any ? range.hi : 0.0) << "\n";
    }

    double t3 = now_s();
    double sse = 0.0;
    long n_pred = 0;
    auto predict_one = [&](const rec_t& t) -> double {
        auto it = mm.item_index.find(t.item);
        double pred;
        if (it == mm.item_index.end()) {
            pred = global_avg;
        } else {
            int mi = it->second;
            double item_avg_pred = (item_avg[mi] > 0.0) ? item_avg[mi] : global_avg;

            double weighted_sum = 0.0, abs_sum = 0.0;
            bool has_icf = false;
            auto& heap = heaps[mi].h;
            for (auto& ne : heap) {
                auto jt = mm.item_index.find(ne.neighbor_id);
                if (jt == mm.item_index.end()) {
                    continue;
                }
                double rating_val;
                if (find_rating(mm.obs[jt->second], t.user, rating_val)) {
                    weighted_sum += ne.sim * rating_val;
                    abs_sum += std::fabs(ne.sim);
                }
            }
            double icf_pred = 0.0;
            if (abs_sum > 0.0) {
                icf_pred = weighted_sum / abs_sum;
                has_icf = true;
            }

            if (has_icf) {
                pred = opt.alpha * icf_pred + (1.0 - opt.alpha) * item_avg_pred;
            } else {
                pred = item_avg_pred;
            }
        }
        return pred;
    };
    auto sq_err = [&](const rec_t& t) -> double {
        double err = predict_one(t) - t.rating;
        return err * err;
    };
#ifdef _OPENMP
    if (use_threads()) {
        std::vector<double> err2(test.size());
        const long NT = (long)test.size();
#pragma omp parallel for schedule(dynamic, 256) num_threads(g_threads)
        for (long ti = 0; ti < NT; ti++) {
            err2[ti] = sq_err(test[ti]);
        }
        for (long ti = 0; ti < NT; ti++) {
            sse += err2[ti];
            n_pred++;
        }
    } else
#endif
    {
        for (const auto& t : test) {
            sse += sq_err(t);
            n_pred++;
        }
    }
    double t4 = now_s();
    res.t_pred = t4 - t3;
    {
        long miss = 0;
        for (const auto& t : test) {
            if (mm.item_index.find(t.item) == mm.item_index.end()) {
                miss++;
            }
        }
        std::cerr << "[abl] k=" << anon_k_label << " M=" << M << " test=" << test.size() << " global_avg_pred=" << miss
                  << "\n";
    }

    res.rmse = (n_pred > 0) ? std::sqrt(sse / (double)n_pred) : -1.0;
    double t5 = now_s();
    res.t_rmse = t5 - t4;
    res.t_total = res.t_apply + res.t_cosine + res.t_pred + res.t_rmse;
    return res;
}


struct logger_t {
    std::ofstream file;
    explicit logger_t(const std::string& path) {
        if (!path.empty()) {
            file.open(path);
        }
    }
    void line(const std::string& s) {
        std::cout << s << "\n";
        if (file.is_open()) {
            file << s << "\n";
        }
    }
};

static std::string fmt4(double v) {
    char buf[32];
    if (v < 0) {
        v = 0;
    }
    snprintf(buf, sizeof(buf), "%.4f", v);
    return std::string(buf);
}

static void sweep_stats(const std::vector<double>& vals, std::vector<uint8_t>& kept_mask, double& mean_out,
    double& min_out, double& max_out, int& kept_out, double outlier_thresh) {
    int n = (int)vals.size();
    std::vector<double> sorted = vals;
    std::sort(sorted.begin(), sorted.end());
    double median = (n > 0) ? sorted[n / 2] : 0.0;
    if (n > 0 && (n % 2) == 0) {
        median = (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0;
    }

    kept_mask.assign(n, 0);
    int kept = 0;
    for (int i = 0; i < n; i++) {
        double dev = (median > 0.0) ? std::fabs(vals[i] - median) / median : 0.0;
        bool is_kept = (dev <= outlier_thresh) || (n <= 1);
        kept_mask[i] = is_kept ? 1 : 0;
        if (is_kept) {
            kept++;
        }
    }
    if (kept == 0) {
        for (int i = 0; i < n; i++) {
            kept_mask[i] = 1;
        }
        kept = n;
    }

    double sum = 0.0, mn = 0.0, mx = 0.0;
    bool first = true;
    for (int i = 0; i < n; i++) {
        if (!kept_mask[i]) {
            continue;
        }
        sum += vals[i];
        if (first) {
            mn = vals[i];
            mx = vals[i];
            first = false;
        } else {
            mn = std::min(mn, vals[i]);
            mx = std::max(mx, vals[i]);
        }
    }
    mean_out = (kept > 0) ? sum / (double)kept : 0.0;
    min_out = mn;
    max_out = mx;
    kept_out = kept;
}

static double masked_mean(const std::vector<double>& vals, const std::vector<uint8_t>& mask, int kept) {
    double sum = 0.0;
    for (size_t i = 0; i < vals.size(); i++) {
        if (mask[i]) {
            sum += vals[i];
        }
    }
    return (kept > 0) ? sum / (double)kept : 0.0;
}

struct sweep_agg_t {
    int trials = 0, kept = 0;
    double sort_s = 0.0;
    double mean_total = 0.0, min_total = 0.0, max_total = 0.0;
    double mean_apply = 0.0, mean_cosine = 0.0, mean_pred = 0.0, mean_rmse = 0.0, mean_overhead = 0.0;
    double mean_core = 0.0;
    double mean_search = 0.0, min_search = 0.0, max_search = 0.0, mean_search_sort = 0.0;
    int kept_search = 0;
};

static sweep_agg_t run_sweep_point(std::vector<rec_t> subset, const std::vector<rec_t>& test, int num_users,
    const options_t& opt, logger_t& log, const char* prefix, long point_value) {
    const std::vector<rec_t> unsorted_subset = subset;
    double ts0 = now_s();
    sort_for_kanon(subset);
    double sort_s = now_s() - ts0;

    int trials = opt.sweep_trials;
    std::vector<double> trial_total(trials), trial_apply(trials), trial_cosine(trials), trial_pred(trials),
        trial_rmse(trials), trial_search(trials), trial_search_sort(trials);

    for (int trial = 0; trial < trials; trial++) {
        std::vector<rec_t> work = unsorted_subset;
        double tw0 = now_s();
        sort_for_kanon(work);
        double sort_w = now_s() - tw0;
        stage_sums_t sum;
        for (int anon_k = 2; anon_k <= opt.max_anon_k; anon_k++) {
            double ta0 = now_s();
            std::vector<rec_t> kanon_out = kanon_presorted(work, anon_k);
            double t_apply = now_s() - ta0;
            sum.add(evaluate_one(kanon_out, test, num_users, opt, t_apply, anon_k));
        }
        double search_end = now_s();
        trial_search[trial] = search_end - tw0;
        trial_search_sort[trial] = sort_w;
        double core_total = sum.core();
        trial_total[trial] = core_total + sort_s;
        trial_apply[trial] = sum.apply;
        trial_cosine[trial] = sum.cosine;
        trial_pred[trial] = sum.pred;
        trial_rmse[trial] = sum.rmse;

        const std::string tag =
            std::string(prefix) + "=" + std::to_string(point_value) + " trial=" + std::to_string(trial + 1);
        log.line(tag + " total=" + fmt4(trial_total[trial]) + " s (sort " + fmt4(sort_s) + " s, core " +
            fmt4(core_total) + " s)");
        log.line(tag + " search=" + fmt4(trial_search[trial]) + " s (sort " + fmt4(sort_w) + " s, kstages " +
            fmt4(trial_search[trial] - sort_w) + " s)");
    }

    sweep_agg_t agg;
    agg.trials = trials;
    agg.sort_s = sort_s;
    std::vector<uint8_t> mask;
    sweep_stats(trial_total, mask, agg.mean_total, agg.min_total, agg.max_total, agg.kept, opt.outlier_thresh);
    agg.mean_apply = masked_mean(trial_apply, mask, agg.kept);
    agg.mean_cosine = masked_mean(trial_cosine, mask, agg.kept);
    agg.mean_pred = masked_mean(trial_pred, mask, agg.kept);
    agg.mean_rmse = masked_mean(trial_rmse, mask, agg.kept);
    agg.mean_core = agg.mean_total - sort_s;
    {
        std::vector<uint8_t> mask_s;
        sweep_stats(
            trial_search, mask_s, agg.mean_search, agg.min_search, agg.max_search, agg.kept_search, opt.outlier_thresh);
        agg.mean_search_sort = masked_mean(trial_search_sort, mask_s, agg.kept_search);
    }
    agg.mean_overhead = agg.mean_core - (agg.mean_apply + agg.mean_cosine + agg.mean_pred + agg.mean_rmse);
    return agg;
}

static void print_stage_lines(logger_t& log, const sweep_agg_t& agg) {
    log.line("  total_min=" + fmt4(agg.min_total) + " s total_max=" + fmt4(agg.max_total) + " s");
    log.line("  search_mean=" + fmt4(agg.mean_search) + " s kept=" + std::to_string(agg.kept_search) + " (sort " +
        fmt4(agg.mean_search_sort) + " s, kstages " + fmt4(agg.mean_search - agg.mean_search_sort) +
        " s) search_min=" + fmt4(agg.min_search) + " s search_max=" + fmt4(agg.max_search) + " s");
    log.line("  apply=" + fmt4(agg.mean_apply) + " s cosine=" + fmt4(agg.mean_cosine) + " s prediction=" +
        fmt4(agg.mean_pred) + " s rmse=" + fmt4(agg.mean_rmse) + " s overhead=" + fmt4(agg.mean_overhead) + " s");
}

static inline uint32_t user_slot(const rec_t& r) {
    return (uint32_t)r.user & 1023u;
}

static std::vector<rec_t> first_users(const std::vector<rec_t>& recs, int user_count) {
    std::vector<rec_t> out;
    for (auto& r : recs) {
        uint32_t uid_in = user_slot(r);
        if (uid_in >= 1 && uid_in <= (uint32_t)user_count) {
            out.push_back(r);
        }
    }
    return out;
}

static void run_user_sweep(const std::vector<rec_t>& train_all, const std::vector<rec_t>& test_all, options_t& opt) {
    for (const auto* v : {&train_all, &test_all}) {
        for (const auto& r : *v) {
            if (r.user < 1 || r.user > 1023) {
                std::cerr << "--mode user_sweep requires user IDs in 1..1023 (found " << r.user << ")\n";
                std::exit(1);
            }
        }
    }
    logger_t log(opt.sweep_log_path);
    log.line("=== User Count vs Total Time (k=2.." + std::to_string(opt.max_anon_k) + ") ===");
    {
        std::vector<uint8_t> seen(1024, 0);
        int distinct = 0;
        for (auto& r : train_all) {
            uint32_t uid_in = user_slot(r);
            if (!seen[uid_in]) {
                seen[uid_in] = 1;
                distinct++;
            }
        }
        log.line("Total users detected: " + std::to_string(distinct));
    }
    log.line("Trials per size: " + std::to_string(opt.sweep_trials) + ", remove_outliers=1");

    std::ofstream jf(opt.output_dir + "/user_sweep.json");
    jf << "{\n  \"config\": {\n"
       << "    \"max_k\": " << opt.max_anon_k << ",\n"
       << "    \"num_trials\": " << opt.sweep_trials << ",\n"
       << "    \"remove_outliers\": true,\n"
       << "    \"min_users\": " << opt.sweep_min << ",\n"
       << "    \"max_users\": " << opt.sweep_max << ",\n"
       << "    \"user_step\": " << opt.sweep_step << ",\n"
       << "    \"train_dataset\": \"" << opt.train_path << "\",\n"
       << "    \"test_dataset\": \"" << opt.test_path << "\"\n  },\n  \"results\": [\n";

    bool first_row = true;
    for (int user_count = opt.sweep_min; user_count <= opt.sweep_max; user_count += opt.sweep_step) {
        std::vector<rec_t> subset = first_users(train_all, user_count);
        std::vector<rec_t> test_f = first_users(test_all, user_count);
        if (subset.empty() || test_f.empty()) {
            log.line("users=" + std::to_string(user_count) + " skip (no data)");
            continue;
        }

        sweep_agg_t agg = run_sweep_point(subset, test_f, user_count, opt, log, "users", user_count);

        log.line("users=" + std::to_string(user_count) + " trials=" + std::to_string(agg.trials) +
            " kept=" + std::to_string(agg.kept) + " ratings=" + std::to_string(subset.size()) +
            " tests=" + std::to_string(test_f.size()) + " total_mean=" + fmt4(agg.mean_total) + " s (sort " +
            fmt4(agg.sort_s) + " s, core " + fmt4(agg.mean_core) + " s)");
        print_stage_lines(log, agg);

        if (!first_row) {
            jf << ",\n";
        }
        first_row = false;
        jf << "    {\n"
           << "      \"user_count\": " << user_count << ", \"trials\": " << agg.trials << ", \"kept\": " << agg.kept
           << ",\n"
           << "      \"avg_ratings\": " << subset.size() << ", \"avg_tests\": " << test_f.size() << ",\n"
           << "      \"total_mean_sec\": " << fmt_double(agg.mean_total)
           << ", \"total_min_sec\": " << fmt_double(agg.min_total)
           << ", \"total_max_sec\": " << fmt_double(agg.max_total) << ",\n"
           << "      \"sort_mean_sec\": " << fmt_double(agg.sort_s)
           << ", \"core_mean_sec\": " << fmt_double(agg.mean_core) << ",\n"
           << "      \"apply_mean_sec\": " << fmt_double(agg.mean_apply)
           << ", \"cosine_mean_sec\": " << fmt_double(agg.mean_cosine)
           << ", \"prediction_mean_sec\": " << fmt_double(agg.mean_pred)
           << ", \"rmse_mean_sec\": " << fmt_double(agg.mean_rmse)
           << ", \"overhead_mean_sec\": " << fmt_double(agg.mean_overhead) << ",\n"
           << "      \"search_mean_sec\": " << fmt_double(agg.mean_search)
           << ", \"search_min_sec\": " << fmt_double(agg.min_search)
           << ", \"search_max_sec\": " << fmt_double(agg.max_search)
           << ", \"search_sort_sec\": " << fmt_double(agg.mean_search_sort) << ", \"search_kept\": " << agg.kept_search
           << "\n"
           << "    }";
    }
    jf << "\n  ]\n}\n";
}

static int max_user(const std::vector<rec_t>& a, const std::vector<rec_t>& b) {
    int m = 0;
    for (auto& r : a) {
        m = std::max(m, r.user);
    }
    for (auto& r : b) {
        m = std::max(m, r.user);
    }
    return m;
}

int main(int argc, char** argv) {
    options_t opt;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "missing value for " << name << "\n";
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--max_k") {
            opt.max_anon_k = std::atoi(next("--max_k").c_str());
        } else if (a == "--train_dataset") {
            opt.train_path = next("--train_dataset");
        } else if (a == "--test_dataset") {
            opt.test_path = next("--test_dataset");
        } else if (a == "--output_dir") {
            opt.output_dir = next("--output_dir");
        } else if (a == "--alpha") {
            opt.alpha = std::atof(next("--alpha").c_str());
        } else if (a == "--theta") {
            opt.theta = std::atof(next("--theta").c_str());
        } else if (a == "--topk") {
            opt.topk = std::atoi(next("--topk").c_str());
        } else if (a == "--sample_count") {
            opt.sample_count = std::atol(next("--sample_count").c_str());
        } else if (a == "--seed") {
            opt.seed = (uint32_t)std::strtoul(next("--seed").c_str(), nullptr, 0);
        } else if (a == "--dump_sample") {
            opt.dump_sample_path = next("--dump_sample");
        } else if (a == "--mode") {
            opt.mode = next("--mode");
        } else if (a == "--anon_mode") {
            opt.anon_mode = next("--anon_mode");
            if (opt.anon_mode == "full") {
                g_anon_mode = 0;
            } else if (opt.anon_mode == "suppress") {
                g_anon_mode = 1;
            } else if (opt.anon_mode == "replace") {
                g_anon_mode = 2;
            } else {
                std::cerr << "invalid --anon_mode: " << opt.anon_mode << "\n";
                return 1;
            }
        } else if (a == "--sweep_min") {
            opt.sweep_min = std::atoi(next("--sweep_min").c_str());
        } else if (a == "--sweep_max") {
            opt.sweep_max = std::atoi(next("--sweep_max").c_str());
        } else if (a == "--sweep_step") {
            opt.sweep_step = std::atoi(next("--sweep_step").c_str());
        } else if (a == "--sweep_trials") {
            opt.sweep_trials = std::atoi(next("--sweep_trials").c_str());
        } else if (a == "--outlier_thresh") {
            opt.outlier_thresh = std::atof(next("--outlier_thresh").c_str());
        } else if (a == "--sweep_log") {
            opt.sweep_log_path = next("--sweep_log");
        } else if (a == "--baselines") {
            opt.baselines = true;
        } else if (a == "--no_debug") {
            opt.debug = false;
        } else if (a == "--threads") {
            g_threads = std::atoi(next("--threads").c_str());
            if (g_threads < 1) {
                std::cerr << "invalid --threads\n";
                return 1;
            }
#ifndef _OPENMP
            if (g_threads > 1) {
                std::cerr << "--threads > 1 requires a build with -fopenmp\n";
                return 1;
            }
#endif
        } else {
            std::cerr << "unknown option: " << a << "\n";
            return 1;
        }
    }
    if (opt.train_path.empty() || opt.test_path.empty()) {
        std::cerr << "--train_dataset and --test_dataset are required\n";
        return 1;
    }
    if (opt.mode != "k_wise" && opt.mode != "user_sweep") {
        std::cerr << "invalid --mode: " << opt.mode << "\n";
        return 1;
    }

    double prog_start = now_s();

    double t_load0 = now_s();
    std::vector<rec_t> train_all = load_csv(opt.train_path);
    std::vector<rec_t> test = load_csv(opt.test_path);
    double t_load1 = now_s();
    double load_time_common = t_load1 - t_load0;

    int num_users_global = max_user(train_all, test);

    make_dir(opt.output_dir);

    if (opt.mode == "user_sweep") {
        std::cerr << "[info] mode=user_sweep train_total=" << train_all.size() << " test=" << test.size()
                  << " num_users=" << num_users_global << " sweep=[" << opt.sweep_min << ".." << opt.sweep_max
                  << " step " << opt.sweep_step << "] trials=" << opt.sweep_trials << " alpha=" << opt.alpha << "\n";
        run_user_sweep(train_all, test, opt);
        return 0;
    }

    double t_sample0 = now_s();
    std::vector<rec_t> train_raw = sample_train_data(train_all, opt.sample_count, opt.seed);
    double file_loading_time = load_time_common + (now_s() - t_sample0);

    if (!opt.dump_sample_path.empty()) {
        std::ofstream df(opt.dump_sample_path);
        for (auto& r : train_raw) {
            df << r.user << "," << r.item << "," << r.rating << "\n";
        }
    }

    int num_users = max_user(train_raw, test);

    std::cerr << "[info] train_total=" << train_all.size() << " train_sampled=" << train_raw.size()
              << " sample_count_opt=" << opt.sample_count << " seed=0x" << std::hex << opt.seed << std::dec
              << " test=" << test.size() << " num_users=" << num_users << " alpha=" << opt.alpha
              << " theta=" << opt.theta << " topk=" << opt.topk << "\n";

    std::vector<level_result_t> results;
    stage_sums_t totals;

    search_window_t search_win;
    search_win.prepare();
    search_win.begin();
    for (int anon_k = 2; anon_k <= opt.max_anon_k; anon_k++) {
        double ta0 = now_s();
        std::vector<rec_t> kanon_out = apply_kanon(train_raw, anon_k);
        double ta1 = now_s();
        double t_apply = ta1 - ta0;

        level_result_t r = evaluate_one(kanon_out, test, num_users, opt, t_apply, anon_k);
        results.push_back(r);

        totals.add(r);

        printf("icf k=%d RMSE=%.4f | timing (apply=%.4fs, cosine=%.4fs, "
               "prediction=%.4fs, rmse=%.4fs, total=%.4fs)\n",
            r.anon_k, r.rmse, r.t_apply, r.t_cosine, r.t_pred, r.t_rmse, r.t_total);
        fflush(stdout);
    }
    search_win.end();
    if (const char* mf = std::getenv("SEARCH_MARK_FILE")) {
        if (*mf) {
            std::ofstream mfs(mf, std::ios::app);
            char buf[160];
            std::snprintf(buf, sizeof(buf), "%.9f %.9f %.9f %.0f\n", search_win.t0, search_win.t1,
                search_win.t1 - search_win.t0, search_win.energy_uj());
            mfs << buf;
        }
    }

    double baseline_elapsed = 0.0;
    double base_nonanon_rmse = -1.0, base_itemavg_rmse = -1.0;
    if (opt.baselines) {
        double tb0 = now_s();
        std::vector<rec_t> raw_sorted = train_raw;
        sort_for_kanon(raw_sorted);
        level_result_t rb = evaluate_one(raw_sorted, test, num_users, opt, 0.0, 1);
        base_nonanon_rmse = rb.rmse;
        std::cerr << "[baseline] no-anonymization (k=1 equivalent, raw ratings) RMSE=" << base_nonanon_rmse
                  << " M=" << rb.M << " cosine=" << rb.t_cosine << "s\n";

        std::unordered_map<int, std::pair<double, int>> item_sum_cnt;
        double g_sum = 0.0;
        long g_cnt = 0;
        for (auto& r : train_raw) {
            auto& e = item_sum_cnt[r.item];
            e.first += r.rating;
            e.second += 1;
            g_sum += r.rating;
            g_cnt++;
        }
        double global_avg = (g_cnt > 0) ? g_sum / g_cnt : 0.0;
        double sse = 0.0;
        long n = 0;
        for (auto& t : test) {
            double pred = global_avg;
            auto it = item_sum_cnt.find(t.item);
            if (it != item_sum_cnt.end() && it->second.second > 0) {
                pred = it->second.first / it->second.second;
            }
            double err = pred - t.rating;
            sse += err * err;
            n++;
        }
        base_itemavg_rmse = (n > 0) ? std::sqrt(sse / n) : -1.0;
        std::cerr << "[baseline] item-average-only RMSE=" << base_itemavg_rmse << "\n";
        baseline_elapsed = now_s() - tb0;
    }

    double t_save0 = now_s();
    make_dir(opt.output_dir);

    {
        std::ofstream f(opt.output_dir + "/results.json");
        f << "{\n  \"icf\": [\n";
        for (size_t i = 0; i < results.size(); i++) {
            f << "    [\n      " << results[i].anon_k << ",\n      " << fmt_double(results[i].rmse) << "\n    ]";
            if (i + 1 < results.size()) {
                f << ",";
            }
            f << "\n";
        }
        f << "  ]\n}\n";
    }

    if (opt.baselines) {
        std::ofstream f(opt.output_dir + "/baseline.json");
        f << "{\n";
        f << "  \"nonanon_rmse\": " << fmt_double(base_nonanon_rmse) << ",\n";
        f << "  \"itemavg_rmse\": " << fmt_double(base_itemavg_rmse) << "\n";
        f << "}\n";
    }

    double output_save_time = now_s() - t_save0;
    const double component_sum =
        file_loading_time + totals.apply + totals.cosine + totals.pred + totals.rmse + output_save_time;

    {
        std::ofstream f(opt.output_dir + "/timing_results.json");
        f << "{\n";
        auto dump_array = [&](const char* name, auto value) {
            f << "  \"" << name << "\": [\n";
            for (size_t i = 0; i < results.size(); i++) {
                f << "    " << value(results[i]);
                if (i + 1 < results.size()) {
                    f << ",";
                }
                f << "\n";
            }
            f << "  ],\n";
        };
        dump_array("k_levels", [](const level_result_t& r) { return r.anon_k; });
        dump_array("apply_times", [](const level_result_t& r) { return fmt_double(r.t_apply); });
        dump_array("cosine_times", [](const level_result_t& r) { return fmt_double(r.t_cosine); });
        dump_array("prediction_times", [](const level_result_t& r) { return fmt_double(r.t_pred); });
        dump_array("rmse_times", [](const level_result_t& r) { return fmt_double(r.t_rmse); });
        dump_array("total_times", [](const level_result_t& r) { return fmt_double(r.t_total); });

        f << "  \"totals\": {\n";
        f << "    \"file_loading_time\": " << fmt_double(file_loading_time) << ",\n";
        f << "    \"apply_total\": " << fmt_double(totals.apply) << ",\n";
        f << "    \"cosine_total\": " << fmt_double(totals.cosine) << ",\n";
        f << "    \"prediction_total\": " << fmt_double(totals.pred) << ",\n";
        f << "    \"rmse_total\": " << fmt_double(totals.rmse) << ",\n";
        f << "    \"output_save_time\": " << fmt_double(output_save_time) << "\n";
        f << "  },\n";

        f << "  \"component_sum_total\": " << fmt_double(component_sum) << ",\n";
        double total_time = (now_s() - prog_start) - baseline_elapsed;
        f << "  \"total_time\": " << fmt_double(total_time) << ",\n";
        f << "  \"search_time\": " << fmt_double(search_win.t1 - search_win.t0) << ",\n";
        f << "  \"search_begin_mono_s\": " << fmt_double(search_win.t0) << ",\n";
        f << "  \"search_end_mono_s\": " << fmt_double(search_win.t1);
        if (search_win.energy_uj() >= 0.0) {
            f << ",\n  \"search_energy_uj\": " << fmt_double(search_win.energy_uj());
        }
        f << "\n}\n";
    }

    auto pct = [&](double v) { return 100.0 * v / component_sum; };
    printf("\n===== PROCESSING TIME SUMMARY (icf) =====\n");
    printf("1. File Loading:         %.4f s  (%.4f%%)\n", file_loading_time, pct(file_loading_time));
    printf("2. apply:    %.4f s  (%.4f%%)\n", totals.apply, pct(totals.apply));
    printf("3. cosine_similarity:    %.4f s  (%.4f%%)\n", totals.cosine, pct(totals.cosine));
    printf("4. prediction:           %.4f s  (%.4f%%)\n", totals.pred, pct(totals.pred));
    printf("5. RMSE:                 %.4f s  (%.4f%%)\n", totals.rmse, pct(totals.rmse));
    printf("6. Output Save:          %.4f s  (%.4f%%)\n", output_save_time, pct(output_save_time));
    printf("====================================================\n");
    printf("Total time:              %.4f s  (100.0%%)\n", component_sum);
    printf("Saved outputs in %s\n", opt.output_dir.c_str());

    return 0;
}
