// tb_cosine_pairwise.cpp: testbench of the pairwise similarity accelerator
#include "cosine_pairwise.h"
#include <hls_stream.h>
#include <ap_axi_sdata.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>

struct test_item_t {
    std::vector<std::pair<unsigned, float>> ratings;
    bool is_last_in_call;
};

class test_bench_t {
  private:
    hls::stream<axis_elem_in_t> vec1, vec2;
    hls::stream<axis_sim_t> sim_out;

    axis_elem_in_t pack(float r, unsigned u, bool dl, bool tlast) {
        axis_elem_in_t pkt;
        ap_uint<AXIS_WIDTH> d = 0;

        ap_uint<5> fixed_r = (ap_uint<5>)(r * 4.0f);
        d.range(4, 0) = fixed_r;
        d.range(4 + UID_WIDTH, 5) = u;
        d[5 + UID_WIDTH] = dl;
        pkt.data = d;
        pkt.keep = -1;
        pkt.strb = -1;
        pkt.last = tlast;
        return pkt;
    }

    void send_item_data(const std::vector<test_item_t>& items1, const std::vector<test_item_t>& items2) {
        for (size_t i = 0; i < items1.size(); i++) {
            const auto& item1 = items1[i];
            const auto& item2 = items2[i];

            for (size_t j = 0; j < item1.ratings.size(); j++) {
                bool is_data_last = (j == item1.ratings.size() - 1);
                bool is_tlast = is_data_last && item1.is_last_in_call;

                vec1.write(pack(item1.ratings[j].second, item1.ratings[j].first, is_data_last, is_tlast));
            }

            for (size_t j = 0; j < item2.ratings.size(); j++) {
                bool is_data_last = (j == item2.ratings.size() - 1);
                bool is_tlast = is_data_last && item2.is_last_in_call;

                vec2.write(pack(item2.ratings[j].second, item2.ratings[j].first, is_data_last, is_tlast));
            }
        }
    }

    float expected_sim(
        const std::vector<std::pair<unsigned, float>>& vec1, const std::vector<std::pair<unsigned, float>>& vec2) {
        float dot = 0.0f, norm1 = 0.0f, norm2 = 0.0f;

        size_t i = 0, j = 0;
        while (i < vec1.size() && j < vec2.size()) {
            if (vec1[i].first == vec2[j].first) {
                float r1 = round(vec1[i].second * 4.0f) / 4.0f;
                float r2 = round(vec2[j].second * 4.0f) / 4.0f;

                dot += r1 * r2;
                norm1 += r1 * r1;
                norm2 += r2 * r2;
                i++;
                j++;
            } else if (vec1[i].first < vec2[j].first) {
                float r1 = round(vec1[i].second * 4.0f) / 4.0f;
                norm1 += r1 * r1;
                i++;
            } else {
                float r2 = round(vec2[j].second * 4.0f) / 4.0f;
                norm2 += r2 * r2;
                j++;
            }
        }

        while (i < vec1.size()) {
            float r1 = round(vec1[i].second * 4.0f) / 4.0f;
            norm1 += r1 * r1;
            i++;
        }
        while (j < vec2.size()) {
            float r2 = round(vec2[j].second * 4.0f) / 4.0f;
            norm2 += r2 * r2;
            j++;
        }

        if (norm1 == 0.0f || norm2 == 0.0f) {
            return 0.0f;
        }
        return dot / (sqrt(norm1) * sqrt(norm2));
    }

  public:
    bool verify_results(const std::vector<test_item_t>& items1, const std::vector<test_item_t>& items2) {
        bool all_passed = true;

        for (size_t i = 0; i < items1.size(); i++) {
            if (sim_out.empty()) {
                std::cout << "ERROR: Expected result for item " << i << " but stream is empty" << std::endl;
                return false;
            }

            axis_sim_t o = sim_out.read();
            float hw_sim = *reinterpret_cast<float*>(&o.data);

            float expected = expected_sim(items1[i].ratings, items2[i].ratings);

            bool tlast_correct = (o.last == (items1[i].is_last_in_call ? 1 : 0));
            bool sim_correct = std::abs(hw_sim - expected) < 1e-4f;

            std::cout << "Item " << i << ": HW=" << std::fixed << std::setprecision(6) << hw_sim
                      << " Expected=" << expected << " tlast=" << (int)o.last
                      << " (expected=" << (items1[i].is_last_in_call ? "1" : "0") << ")"
                      << " " << (sim_correct && tlast_correct ? "PASS" : "FAIL") << std::endl;

            if (!sim_correct || !tlast_correct) {
                all_passed = false;
                if (!sim_correct) {
                    std::cout << "  -> Similarity mismatch: diff=" << std::abs(hw_sim - expected) << std::endl;
                }
                if (!tlast_correct) {
                    std::cout << "  -> TLAST mismatch: got=" << (int)o.last
                              << " expected=" << (items1[i].is_last_in_call ? 1 : 0) << std::endl;
                }
            }
        }

        return all_passed;
    }

    bool test_basic() {
        std::cout << "\n=== Test 1: Basic Functionality ===" << std::endl;

        std::vector<test_item_t> items1 = {{{{1, 3.0f}, {2, 4.0f}, {3, 5.0f}}, false}, {{{1, 1.0f}, {2, 2.0f}}, true}};

        std::vector<test_item_t> items2 = {{{{1, 2.0f}, {2, 4.0f}, {3, 4.0f}}, false}, {{{1, 1.5f}, {2, 2.5f}}, true}};

        send_item_data(items1, items2);
        cosine_pairwise(vec1, vec2, sim_out);
        return verify_results(items1, items2);
    }

    bool test_asym_vectors() {
        std::cout << "\n=== Test 2: Asymmetric Vectors ===" << std::endl;

        std::vector<test_item_t> items1 = {{{{1, 3.0f}, {3, 5.0f}, {5, 2.0f}}, false}, {{{2, 4.0f}, {4, 3.0f}}, true}};

        std::vector<test_item_t> items2 = {{{{2, 4.0f}, {3, 2.0f}, {4, 1.0f}}, false}, {{{1, 2.0f}, {3, 5.0f}}, true}};

        send_item_data(items1, items2);
        cosine_pairwise(vec1, vec2, sim_out);
        return verify_results(items1, items2);
    }

    bool test_zero_vectors() {
        std::cout << "\n=== Test 3: Zero Vectors ===" << std::endl;

        std::vector<test_item_t> items1 = {{{{1, 0.0f}, {2, 0.0f}}, false}, {{{5, 3.0f}, {6, 4.0f}}, true}};

        std::vector<test_item_t> items2 = {{{{3, 2.0f}, {4, 1.0f}}, false}, {{{1, 2.0f}, {2, 3.0f}}, true}};

        send_item_data(items1, items2);
        cosine_pairwise(vec1, vec2, sim_out);
        return verify_results(items1, items2);
    }

    bool test_large_call() {
        std::cout << "\n=== Test 4: Large Call Processing ===" << std::endl;

        std::vector<test_item_t> items1, items2;

        for (int i = 0; i < 10; i++) {
            test_item_t m1, m2;

            int num_ratings = 3 + (i % 5);
            for (int j = 1; j <= num_ratings; j++) {
                float rating1 = 0.5f + ((i * 17 + j * 23) % 37) * 4.5f / 36.0f;
                float rating2 = 0.5f + ((i * 19 + j * 29) % 37) * 4.5f / 36.0f;

                rating1 = round(rating1 * 4.0f) / 4.0f;
                rating2 = round(rating2 * 4.0f) / 4.0f;

                m1.ratings.push_back({(unsigned)j, rating1});
                m2.ratings.push_back({(unsigned)j, rating2});
            }

            m1.is_last_in_call = (i == 9);
            m2.is_last_in_call = (i == 9);

            items1.push_back(m1);
            items2.push_back(m2);
        }

        std::cout << "Call size: " << items1.size() << " item pairs" << std::endl;
        send_item_data(items1, items2);
        cosine_pairwise(vec1, vec2, sim_out);
        return verify_results(items1, items2);
    }

    bool test_edge_cases() {
        std::cout << "\n=== Test 5: Edge Cases ===" << std::endl;

        std::vector<test_item_t> items1 = {
            {{{1, 7.75f}}, false}, {{{MAX_USERS, 0.25f}}, false}, {{{1, 3.0f}, {2, 2.0f}}, true}};

        std::vector<test_item_t> items2 = {
            {{{1, 7.75f}}, false}, {{{200, 1.0f}}, false}, {{{1, 3.0f}, {2, 2.0f}}, true}};

        std::cout << "Testing edge values: rating range [0.25, 7.75], user_id range [1, 610]" << std::endl;
        send_item_data(items1, items2);
        cosine_pairwise(vec1, vec2, sim_out);
        return verify_results(items1, items2);
    }

    bool test_calls() {
        std::cout << "\n=== Test 6: Call Processing Details ===" << std::endl;

        std::vector<test_item_t> items1 = {
            {{{5, 3.0f}, {100, 4.5f}}, false}, {{{10, 2.0f}, {200, 3.5f}}, false}, {{{50, 4.0f}}, true}};

        std::vector<test_item_t> items2 = {
            {{{5, 1.0f}, {100, 4.0f}}, false}, {{{10, 2.5f}, {150, 1.5f}}, false}, {{{50, 3.0f}}, true}};

        std::cout << "Testing 3-pair call with detailed verification..." << std::endl;

        for (size_t i = 0; i < items1.size(); i++) {
            float expected = expected_sim(items1[i].ratings, items2[i].ratings);
            std::cout << "Expected similarity for pair " << i << ": " << expected << std::endl;
        }

        send_item_data(items1, items2);
        cosine_pairwise(vec1, vec2, sim_out);
        return verify_results(items1, items2);
    }
    bool test_window_a() {
        std::cout << "\n=== Test 7: Window double count (pattern A) ===" << std::endl;

        std::vector<test_item_t> items1 = {{{{1, 3.0f}, {2, 2.0f}, {3, 4.0f}, {100, 5.0f}}, true}};
        std::vector<test_item_t> items2 = {{{{100, 4.0f}}, true}};

        std::cout << "vec1: users {1,2,3,100} (same window 0-2, then window3)" << std::endl;
        std::cout << "vec2: user {100} only (jumps directly into window3)" << std::endl;

        send_item_data(items1, items2);
        cosine_pairwise(vec1, vec2, sim_out);
        return verify_results(items1, items2);
    }

    bool test_window_b() {
        std::cout << "\n=== Test 8: Window double count (pattern B) ===" << std::endl;

        test_item_t m1, m2;
        for (unsigned u = 1; u <= 50; ++u) {
            float r1 = 0.25f + (u % 8) * 0.5f;
            r1 = round(r1 * 4.0f) / 4.0f;
            m1.ratings.push_back({u, r1});
        }
        m1.is_last_in_call = true;

        m2.ratings.push_back({1, 3.0f});
        m2.ratings.push_back({50, 4.5f});
        m2.is_last_in_call = true;

        std::vector<test_item_t> items1 = {m1};
        std::vector<test_item_t> items2 = {m2};

        std::cout << "vec1: 50 users (1..50, spans window0 and window1)" << std::endl;
        std::cout << "vec2: users {1, 50} only (2 elements, window0 then window1)" << std::endl;

        send_item_data(items1, items2);
        cosine_pairwise(vec1, vec2, sim_out);
        return verify_results(items1, items2);
    }
};

int main() {
    test_bench_t tb;
    std::cout << "=== Cosine Similarity HLS Comprehensive Test Suite ===" << std::endl;
    std::cout << "Testing with user_id range: 1-610, Rating range: 0.25-7.75 (Q3.2 format)" << std::endl;

    bool all_tests_passed = true;

    all_tests_passed &= tb.test_basic();
    all_tests_passed &= tb.test_asym_vectors();
    all_tests_passed &= tb.test_zero_vectors();
    all_tests_passed &= tb.test_large_call();
    all_tests_passed &= tb.test_edge_cases();
    all_tests_passed &= tb.test_calls();
    all_tests_passed &= tb.test_window_a();
    all_tests_passed &= tb.test_window_b();

    std::cout << "\n=== Test Summary ===" << std::endl;
    if (all_tests_passed) {
        std::cout << "ALL TESTS PASSED!" << std::endl;
        std::cout << "The HLS implementation correctly handles:" << std::endl;
        std::cout << "  - Basic cosine similarity calculation" << std::endl;
        std::cout << "  - Asymmetric sparse vectors" << std::endl;
        std::cout << "  - Zero vector edge cases" << std::endl;
        std::cout << "  - Large call processing" << std::endl;
        std::cout << "  - Edge value ranges" << std::endl;
        std::cout << "  - Call TLAST signal handling" << std::endl;
        return 0;
    } else {
        std::cout << "SOME TESTS FAILED!" << std::endl;
        std::cout << "Please check the implementation for issues." << std::endl;
        return 1;
    }
}
