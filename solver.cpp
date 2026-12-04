#include <iostream>
#include <vector>
#include <array>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <random>
#include <thread>
#include <mutex>
#include <atomic>
#include <string>
#include <unordered_set>

using namespace std;

constexpr int MAX_R = 16;
constexpr int MAX_C = 24;
constexpr int MAX_N = 256; // Fits in 4 x uint64_t

int R = 9, C = 18, N = 162;
uint8_t init_grid[MAX_R][MAX_C];

struct Mask {
    uint64_t w[4];
    bool operator==(const Mask& o) const {
        return w[0] == o.w[0] && w[1] == o.w[1] && w[2] == o.w[2] && w[3] == o.w[3];
    }
};

struct MaskHash {
    size_t operator()(const Mask& m) const {
        uint64_t h = m.w[0] * 0x9e3779b97f4a7c15ULL;
        h ^= (m.w[1] + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
        h ^= (m.w[2] + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
        h ^= (m.w[3] + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
        h ^= (h >> 30);
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= (h >> 27);
        return h;
    }
};

inline uint64_t hash_mask(const Mask& m) {
    return MaskHash{}(m);
}

inline bool get_bit(const Mask& m, int idx) {
    return (m.w[idx >> 6] >> (idx & 63)) & 1ULL;
}

inline void clear_bit(Mask& m, int idx) {
    m.w[idx >> 6] &= ~(1ULL << (idx & 63));
}

inline Mask full_mask() {
    Mask m = {{0, 0, 0, 0}};
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            if (init_grid[r][c] > 0) {
                int idx = r * C + c;
                m.w[idx >> 6] |= (1ULL << (idx & 63));
            }
        }
    }
    return m;
}

struct Move {
    uint8_t r1, c1, r2, c2;
    uint8_t tiles;
};

struct Solution {
    int cleared = 0;
    vector<Move> moves;
    Mask final_mask = {{0, 0, 0, 0}};
};

// Extract all canonical (tight bounding box) rectangles summing to 10
void get_moves(const Mask& m, vector<Move>& moves) {
    moves.clear();
    uint8_t g[MAX_R][MAX_C];
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            g[r][c] = get_bit(m, r * C + c) ? init_grid[r][c] : 0;
        }
    }

    int col_sum[MAX_C], col_cnt[MAX_C], top_cnt[MAX_C], bot_cnt[MAX_C];
    for (int r1 = 0; r1 < R; ++r1) {
        for (int c = 0; c < C; ++c) {
            col_sum[c] = 0;
            col_cnt[c] = 0;
            top_cnt[c] = g[r1][c] > 0;
        }
        for (int r2 = r1; r2 < R; ++r2) {
            for (int c = 0; c < C; ++c) {
                if (g[r2][c]) {
                    col_sum[c] += g[r2][c];
                    col_cnt[c]++;
                }
                bot_cnt[c] = g[r2][c] > 0;
            }
            int c1 = 0, cur_sum = 0, cur_cnt = 0, cur_top = 0, cur_bot = 0;
            for (int c2 = 0; c2 < C; ++c2) {
                cur_sum += col_sum[c2];
                cur_cnt += col_cnt[c2];
                cur_top += top_cnt[c2];
                cur_bot += bot_cnt[c2];
                while (cur_sum > 10 && c1 <= c2) {
                    cur_sum -= col_sum[c1];
                    cur_cnt -= col_cnt[c1];
                    cur_top -= top_cnt[c1];
                    cur_bot -= bot_cnt[c1];
                    c1++;
                }
                if (cur_sum == 10 && col_cnt[c2] > 0) {
                    int tc1 = c1, t_top = cur_top, t_bot = cur_bot;
                    while (tc1 < c2 && col_cnt[tc1] == 0) {
                        t_top -= top_cnt[tc1];
                        t_bot -= bot_cnt[tc1];
                        tc1++;
                    }
                    if (t_top > 0 && t_bot > 0 && col_cnt[tc1] > 0) {
                        moves.push_back({(uint8_t)r1, (uint8_t)tc1, (uint8_t)r2, (uint8_t)c2, (uint8_t)cur_cnt});
                    }
                }
            }
        }
    }
}

// Compute geometry-free upper bound on clearable tiles (strictly ignoring rectangle constraints)
int compute_theoretical_max(const Mask& m) {
    int cnt[10] = {0};
    int alive = 0, sum = 0;
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            if (get_bit(m, r * C + c)) {
                int v = init_grid[r][c];
                cnt[v]++;
                alive++;
                sum += v;
            }
        }
    }
    // High digits >= 6 each need a distinct move.
    // Every 9 needs a 1; every 8 needs 2 or 1+1; every 7 needs 3 or 2+1 or 1+1+1;
    // every 6 needs sum 4 from {1..4}.
    // Maximize total paired high digits + remaining low-digit moves (ignoring geometry):
    int s1 = cnt[1], s2 = cnt[2], s3 = cnt[3], s4 = cnt[4];
    int un9 = max(0, cnt[9] - s1); s1 = max(0, s1 - cnt[9]);
    int m82 = min(cnt[8], s2); int r8 = cnt[8] - m82; s2 -= m82;
    int m81 = min(r8, s1 / 2); int un8 = r8 - m81; s1 -= m81 * 2;
    int m73 = min(cnt[7], s3); int r7 = cnt[7] - m73; s3 -= m73;
    int m721 = min(r7, min(s2, s1)); r7 -= m721; s2 -= m721; s1 -= m721;
    int m71 = min(r7, s1 / 3); int un7 = r7 - m71; s1 -= m71 * 3;
    int avail6 = s1 + s2 * 2 + s3 * 3 + s4 * 4;
    int un6 = max(0, cnt[6] - avail6 / 4);
    int rem_for_5 = max(0, avail6 - cnt[6] * 4);
    int un5 = ((cnt[5] % 2 == 1) && rem_for_5 < 5) ? 1 : 0;

    int min_left = un9 + un8 + un7 + un6 + un5;
    if (min_left == 0 && (sum % 10 != 0)) {
        // Must leave at least 1 tile whose value == sum % 10 (or >= 2 tiles if that digit doesn't exist)
        min_left = (cnt[sum % 10] > 0) ? 1 : 2;
    }
    return max(0, alive - min_left);
}

struct HeuristicParams {
    float w_rem;
    float w_def9, w_def8, w_def7, w_def6;
    float w_cnt9, w_cnt8, w_cnt7, w_cnt6;
    float w_los, w_los_high;
    float w_center;
    float w_empty_adj;
    float noise;
};

float eval_depth_state(const Mask& m, int total_alive_init, int cleared, const HeuristicParams& p, float rand_val) {
    int cnt[10] = {0};
    uint8_t g[MAX_R][MAX_C];
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            if (get_bit(m, r * C + c)) {
                int v = init_grid[r][c];
                g[r][c] = v;
                cnt[v]++;
            } else {
                g[r][c] = 0;
            }
        }
    }

    int s1 = cnt[1], s2 = cnt[2], s3 = cnt[3], s4 = cnt[4];
    int un9 = max(0, cnt[9] - s1); s1 = max(0, s1 - cnt[9]);
    int m82 = min(cnt[8], s2); int r8 = cnt[8] - m82; s2 -= m82;
    int m81 = min(r8, s1 / 2); int un8 = r8 - m81; s1 -= m81 * 2;
    int m73 = min(cnt[7], s3); int r7 = cnt[7] - m73; s3 -= m73;
    int m721 = min(r7, min(s2, s1)); r7 -= m721; s2 -= m721; s1 -= m721;
    int m71 = min(r7, s1 / 3); int un7 = r7 - m71; s1 -= m71 * 3;
    int avail6 = s1 + s2 * 2 + s3 * 3 + s4 * 4;
    int un6 = max(0, cnt[6] - avail6 / 4);

    int los_pairs = 0, los_high = 0;
    for (int r = 0; r < R; ++r) {
        int prev = 0;
        for (int c = 0; c < C; ++c) {
            int v = g[r][c];
            if (v) {
                if (prev && prev + v == 10) {
                    los_pairs++;
                    if (prev >= 8 || v >= 8) los_high++;
                }
                prev = v;
            }
        }
    }
    for (int c = 0; c < C; ++c) {
        int prev = 0;
        for (int r = 0; r < R; ++r) {
            int v = g[r][c];
            if (v) {
                if (prev && prev + v == 10) {
                    los_pairs++;
                    if (prev >= 8 || v >= 8) los_high++;
                }
                prev = v;
            }
        }
    }

    int center_empty = 0, empty_adj = 0;
    if (p.w_center != 0.0f || p.w_empty_adj != 0.0f) {
        for (int r = 0; r < R; ++r) {
            for (int c = 0; c < C; ++c) {
                if (g[r][c] == 0) {
                    if (r > 0 && r < R - 1 && c > 0 && c < C - 1) center_empty++;
                    if (r + 1 < R && g[r + 1][c] == 0) empty_adj++;
                    if (c + 1 < C && g[r][c + 1] == 0) empty_adj++;
                }
            }
        }
    }

    int rem = total_alive_init - cleared;
    return p.w_rem * rem
         - (un9 * p.w_def9 + un8 * p.w_def8 + un7 * p.w_def7 + un6 * p.w_def6)
         - (cnt[9] * p.w_cnt9 + cnt[8] * p.w_cnt8 + cnt[7] * p.w_cnt7 + cnt[6] * p.w_cnt6)
         + p.w_los * los_pairs + p.w_los_high * los_high
         + p.w_center * center_empty
         + p.w_empty_adj * empty_adj
         + rand_val;
}

struct BeamNode {
    Mask mask;
    uint64_t h;
    int parent_idx;
    Move move;
    uint16_t cleared;
    float score;
};

Solution depth_beam_search(
    const Mask& start_mask,
    int total_alive_init,
    int start_cleared,
    int width,
    const HeuristicParams& hp,
    uint32_t seed,
    int target_cleared,
    chrono::steady_clock::time_point deadline,
    const atomic<bool>& stop_flag
) {
    mt19937 rng(seed);
    uniform_real_distribution<float> dist(-hp.noise, hp.noise);

    vector<vector<BeamNode>> layers;
    layers.reserve(128);
    layers.push_back({{start_mask, hash_mask(start_mask), -1, {0, 0, 0, 0, 0}, (uint16_t)start_cleared, 0.0f}});

    int best_cleared = start_cleared;
    int best_depth = 0;
    int best_idx = 0;

    vector<Move> moves;
    vector<BeamNode> cands;
    int cur_width = width;
    int est_total_depth = max(20, total_alive_init / 2);

    for (int depth = 0; depth < 130; ++depth) {
        auto step_start = chrono::steady_clock::now();
        if (stop_flag.load(memory_order_relaxed) || step_start >= deadline) break;
        const auto& cur = layers[depth];
        if (cur.empty()) break;

        cands.clear();
        cands.reserve(cur.size() * 16);

        for (int i = 0; i < (int)cur.size(); ++i) {
            get_moves(cur[i].mask, moves);
            for (const auto& mv : moves) {
                Mask nm = cur[i].mask;
                for (int r = mv.r1; r <= mv.r2; ++r)
                    for (int c = mv.c1; c <= mv.c2; ++c)
                        clear_bit(nm, r * C + c);
                uint64_t nh = hash_mask(nm);
                int nc = cur[i].cleared + mv.tiles;
                float sc = eval_depth_state(nm, total_alive_init, nc, hp, hp.noise > 0 ? dist(rng) : 0.0f);
                cands.push_back({nm, nh, i, mv, (uint16_t)nc, sc});
            }
        }

        if (cands.empty()) break;

        sort(cands.begin(), cands.end(), [](const BeamNode& a, const BeamNode& b) {
            if (a.h != b.h) return a.h < b.h;
            return a.score > b.score;
        });
        size_t out = 0;
        for (size_t i = 0; i < cands.size(); ++i) {
            if (out == 0 || !(cands[i].mask == cands[out - 1].mask)) {
                cands[out++] = cands[i];
            }
        }
        cands.resize(out);

        // Adaptive width control: ensure we comfortably finish all remaining depths before deadline
        auto step_end = chrono::steady_clock::now();
        double step_ms = chrono::duration<double, milli>(step_end - step_start).count();
        double rem_ms = chrono::duration<double, milli>(deadline - step_end).count();
        int rem_depths = max(8, est_total_depth - depth);
        if (step_ms > 2.0 && rem_ms > 1.0 && (int)cur.size() >= 64) {
            double target_step_ms = rem_ms / rem_depths;
            double ratio = target_step_ms / step_ms;
            if (ratio < 0.85) {
                cur_width = max(64, (int)(cur.size() * max(0.35, ratio * 0.9)));
            } else if (ratio > 1.5 && cur_width < width) {
                cur_width = min(width, (int)(cur_width * 1.25));
            }
        }

        // Check if any candidate hit target_cleared before pruning!
        int hit_idx = -1;
        for (int i = 0; i < (int)cands.size(); ++i) {
            if (cands[i].cleared >= target_cleared) {
                hit_idx = i;
                break;
            }
        }

        if (hit_idx == -1 && (int)cands.size() > cur_width) {
            nth_element(cands.begin(), cands.begin() + cur_width, cands.end(),
                        [](const BeamNode& a, const BeamNode& b) { return a.score > b.score; });
            cands.resize(cur_width);
        }

        for (int i = 0; i < (int)cands.size(); ++i) {
            if (cands[i].cleared > best_cleared) {
                best_cleared = cands[i].cleared;
                best_depth = depth + 1;
                best_idx = i;
            }
        }

        layers.push_back(std::move(cands));
        if (best_cleared >= target_cleared) break;
    }

    Solution sol;
    sol.cleared = best_cleared;
    sol.final_mask = layers[best_depth][best_idx].mask;
    int d = best_depth, idx = best_idx;
    while (d > 0) {
        sol.moves.push_back(layers[d][idx].move);
        idx = layers[d][idx].parent_idx;
        d--;
    }
    reverse(sol.moves.begin(), sol.moves.end());
    return sol;
}

struct CNode {
    Mask mask;
    uint64_t h;
    int parent_layer;
    int parent_idx;
    Move move;
    uint16_t rem_sum;
    float score;
};

float eval_cleared_state(const Mask& m, int rem_sum, int variant, float noise) {
    int cnt[10] = {0};
    uint8_t g[MAX_R][MAX_C];
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            if (get_bit(m, r * C + c)) {
                int v = init_grid[r][c];
                g[r][c] = v;
                cnt[v]++;
            } else {
                g[r][c] = 0;
            }
        }
    }
    int s1 = cnt[1], s2 = cnt[2], s3 = cnt[3], s4 = cnt[4];
    int un9 = max(0, cnt[9] - s1); s1 = max(0, s1 - cnt[9]);
    int m82 = min(cnt[8], s2); int r8 = cnt[8] - m82; s2 -= m82;
    int m81 = min(r8, s1 / 2); int un8 = r8 - m81; s1 -= m81 * 2;
    int m73 = min(cnt[7], s3); int r7 = cnt[7] - m73; s3 -= m73;
    int m721 = min(r7, min(s2, s1)); r7 -= m721; s2 -= m721; s1 -= m721;
    int m71 = min(r7, s1 / 3); int un7 = r7 - m71; s1 -= m71 * 3;
    int avail6 = s1 + s2 * 2 + s3 * 3 + s4 * 4;
    int un6 = max(0, cnt[6] - avail6 / 4);

    int los = 0, los_hi = 0;
    for (int r = 0; r < R; ++r) {
        int prev = 0;
        for (int c = 0; c < C; ++c) {
            int v = g[r][c];
            if (v) {
                if (prev && prev + v == 10) { los++; if (prev >= 8 || v >= 8) los_hi++; }
                prev = v;
            }
        }
    }
    for (int c = 0; c < C; ++c) {
        int prev = 0;
        for (int r = 0; r < R; ++r) {
            int v = g[r][c];
            if (v) {
                if (prev && prev + v == 10) { los++; if (prev >= 8 || v >= 8) los_hi++; }
                prev = v;
            }
        }
    }

    float def_pen = un9 * 450.0f + un8 * 300.0f + un7 * 180.0f + un6 * 100.0f;
    if (variant == 0) {
        return -rem_sum * 10.0f - def_pen + los * 3.0f + los_hi * 4.0f + noise;
    } else if (variant == 1) {
        return -rem_sum * 14.0f - def_pen * 1.2f - cnt[9] * 25.0f - cnt[8] * 15.0f + los * 3.0f + noise;
    } else {
        return -rem_sum * 8.0f - def_pen * 1.6f - cnt[9] * 30.0f - cnt[8] * 18.0f - cnt[7] * 8.0f + los * 2.5f + noise;
    }
}

Solution cleared_beam_search(
    const Mask& start_mask,
    int total_alive_init,
    int width,
    int variant,
    float noise_amp,
    uint32_t seed,
    int target_cleared,
    chrono::steady_clock::time_point deadline,
    const atomic<bool>& stop_flag
) {
    int init_sum = 0;
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c)
            if (get_bit(start_mask, r * C + c)) init_sum += init_grid[r][c];

    mt19937 rng(seed);
    uniform_real_distribution<float> dist(-noise_amp, noise_amp);

    vector<vector<CNode>> buckets(total_alive_init + 1);
    buckets[0].push_back({start_mask, hash_mask(start_mask), -1, -1, {0, 0, 0, 0, 0}, (uint16_t)init_sum, 0.0f});

    int best_k = 0, best_idx = 0;
    vector<Move> moves;
    int cur_width = width;

    for (int k = 0; k <= total_alive_init; ++k) {
        auto step_start = chrono::steady_clock::now();
        if (stop_flag.load(memory_order_relaxed) || step_start >= deadline) break;
        auto& cur = buckets[k];
        if (cur.empty()) continue;

        if (cur.size() > 1) {
            sort(cur.begin(), cur.end(), [](const CNode& a, const CNode& b) {
                if (a.h != b.h) return a.h < b.h;
                return a.score > b.score;
            });
            size_t out = 0;
            for (size_t i = 0; i < cur.size(); ++i)
                if (out == 0 || !(cur[i].mask == cur[out - 1].mask))
                    cur[out++] = cur[i];
            cur.resize(out);
            if ((int)cur.size() > cur_width) {
                nth_element(cur.begin(), cur.begin() + cur_width, cur.end(),
                            [](const CNode& a, const CNode& b) { return a.score > b.score; });
                cur.resize(cur_width);
            }
        }

        if (k > best_k) {
            best_k = k;
            best_idx = 0;
        }
        if (best_k >= target_cleared) break;
        if (k == total_alive_init) break;

        for (int i = 0; i < (int)cur.size(); ++i) {
            get_moves(cur[i].mask, moves);
            for (const auto& mv : moves) {
                int nk = k + mv.tiles;
                if (nk > total_alive_init) continue;
                Mask nm = cur[i].mask;
                for (int r = mv.r1; r <= mv.r2; ++r)
                    for (int c = mv.c1; c <= mv.c2; ++c)
                        clear_bit(nm, r * C + c);
                int nsum = cur[i].rem_sum - 10;
                float sc = eval_cleared_state(nm, nsum, variant, noise_amp > 0 ? dist(rng) : 0.0f);
                buckets[nk].push_back({nm, hash_mask(nm), k, i, mv, (uint16_t)nsum, sc});
            }
        }

        auto step_end = chrono::steady_clock::now();
        double step_ms = chrono::duration<double, milli>(step_end - step_start).count();
        double rem_ms = chrono::duration<double, milli>(deadline - step_end).count();
        int rem_buckets = max(10, (total_alive_init - k) / 2);
        if (step_ms > 2.0 && rem_ms > 1.0 && (int)cur.size() >= 64) {
            double ratio = (rem_ms / rem_buckets) / step_ms;
            if (ratio < 0.85) {
                cur_width = max(64, (int)(cur.size() * max(0.35, ratio * 0.9)));
            } else if (ratio > 1.5 && cur_width < width) {
                cur_width = min(width, (int)(cur_width * 1.25));
            }
        }
    }

    // Check if any bucket > best_k wasn't pruned yet (e.g. if deadline hit mid-loop)
    for (int k = total_alive_init; k > best_k; --k) {
        if (!buckets[k].empty()) {
            best_k = k;
            best_idx = 0;
            break;
        }
    }

    Solution sol;
    sol.cleared = best_k;
    sol.final_mask = buckets[best_k][best_idx].mask;
    int k = best_k, idx = best_idx;
    while (k > 0) {
        const auto& nd = buckets[k][idx];
        sol.moves.push_back(nd.move);
        k = nd.parent_layer;
        idx = nd.parent_idx;
    }
    reverse(sol.moves.begin(), sol.moves.end());
    return sol;
}

int check_move_valid(const Mask& m, const Move& mv) {
    int sum = 0, cnt = 0;
    for (int r = mv.r1; r <= mv.r2; ++r) {
        for (int c = mv.c1; c <= mv.c2; ++c) {
            if (get_bit(m, r * C + c)) {
                sum += init_grid[r][c];
                cnt++;
                if (sum > 10) return 0;
            }
        }
    }
    return (sum == 10 && cnt >= 2) ? cnt : 0;
}

// Check if move wasted a 1 (contains 1 without 9) or wasted a 2 (contains 2 without 8)
bool is_small_waster(const Mask& m, const Move& mv) {
    bool has1 = false, has9 = false, has2 = false, has8 = false;
    for (int r = mv.r1; r <= mv.r2; ++r) {
        for (int c = mv.c1; c <= mv.c2; ++c) {
            if (get_bit(m, r * C + c)) {
                int v = init_grid[r][c];
                if (v == 1) has1 = true;
                else if (v == 9) has9 = true;
                else if (v == 2) has2 = true;
                else if (v == 8) has8 = true;
            }
        }
    }
    return (has1 && !has9) || (has2 && !has8);
}

// Exact bounded DFS for endgame polish
struct EndgameDFS {
    int best_cleared;
    vector<Move> best_tail;
    Mask best_mask;
    vector<Move> cur_tail;
    unordered_set<Mask, MaskHash> visited;
    int node_limit;
    int nodes;
    int target_cleared;

    void dfs(const Mask& m, int cleared) {
        if (nodes >= node_limit || best_cleared >= target_cleared) return;
        nodes++;
        if (cleared > best_cleared) {
            best_cleared = cleared;
            best_tail = cur_tail;
            best_mask = m;
            if (best_cleared >= target_cleared) return;
        }
        if (!visited.insert(m).second) return;
        vector<Move> moves;
        get_moves(m, moves);
        if (moves.empty()) return;
        // Order by fewer tiles (2-tile high pairs first)
        sort(moves.begin(), moves.end(), [](const Move& a, const Move& b) {
            return a.tiles < b.tiles;
        });
        for (const auto& mv : moves) {
            Mask nm = m;
            for (int r = mv.r1; r <= mv.r2; ++r)
                for (int c = mv.c1; c <= mv.c2; ++c)
                    clear_bit(nm, r * C + c);
            cur_tail.push_back(mv);
            dfs(nm, cleared + mv.tiles);
            cur_tail.pop_back();
            if (nodes >= node_limit || best_cleared >= target_cleared) return;
        }
    }
};

// Re-canonicalize a move on mask m (shrink bounding box to tightest enclosing box of alive cells)
Move canonicalize_move(const Mask& m, const Move& mv) {
    uint8_t r1 = 255, c1 = 255, r2 = 0, c2 = 0, cnt = 0;
    for (int r = mv.r1; r <= mv.r2; ++r) {
        for (int c = mv.c1; c <= mv.c2; ++c) {
            if (get_bit(m, r * C + c)) {
                r1 = min(r1, (uint8_t)r);
                c1 = min(c1, (uint8_t)c);
                r2 = max(r2, (uint8_t)r);
                c2 = max(c2, (uint8_t)c);
                cnt++;
            }
        }
    }
    return {r1, c1, r2, c2, cnt};
}

int main(int argc, char** argv) {
    int time_budget_ms = 6000;
    for (int i = 1; i < argc; ++i) {
        if (string(argv[i]) == "--time" && i + 1 < argc) {
            time_budget_ms = max(500, min(28000, stoi(argv[++i])));
        }
    }

    if (!(cin >> R >> C)) {
        cerr << "Failed to read R C\n";
        return 1;
    }
    if (R <= 0 || R > MAX_R || C <= 0 || C > MAX_C || R * C > MAX_N) {
        cerr << "Invalid grid size " << R << "x" << C << "\n";
        return 1;
    }
    N = R * C;
    int total_alive = 0, total_sum = 0;
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            int v;
            cin >> v;
            init_grid[r][c] = (uint8_t)max(0, min(9, v));
            if (init_grid[r][c] > 0) {
                total_alive++;
                total_sum += init_grid[r][c];
            }
        }
    }

    auto t0 = chrono::steady_clock::now();
    auto total_deadline = t0 + chrono::milliseconds(time_budget_ms);
    auto phase0_deadline = t0 + chrono::milliseconds(min(400, time_budget_ms / 5));
    auto phase1_deadline = t0 + chrono::milliseconds((int)(time_budget_ms * 0.72));

    Mask root = full_mask();
    int theoretical_max = compute_theoretical_max(root);

    int num_threads = max(2, min(12, (int)thread::hardware_concurrency()));

    vector<HeuristicParams> params = {
        {18.0f, 500, 350, 200, 120, 25, 15,  8, 3, 2.5f, 4.0f, 0.0f, 0.0f,  0.0f},
        {22.0f, 800, 500, 300, 150, 30, 20, 10, 4, 2.0f, 5.0f, 1.0f, 0.5f,  0.0f},
        {25.0f,1200, 700, 400, 200, 35, 22, 12, 5, 3.0f, 6.0f, 0.0f, 0.5f,  0.0f},
        {15.0f, 600, 400, 250, 120, 20, 12,  6, 2, 4.0f, 6.0f, 2.0f, 0.5f,  0.0f},
        {30.0f,1000, 600, 350, 180, 18, 12,  6, 2, 2.0f, 3.0f, 1.5f, 0.0f,  0.0f},
        {20.0f, 700, 450, 250, 120, 25, 15,  8, 3, 2.5f, 4.0f, 0.5f, 0.5f, 14.0f},
        {24.0f, 900, 550, 320, 160, 28, 18, 10, 4, 2.0f, 5.0f, 1.0f, 0.0f, 18.0f},
        {12.0f, 900, 550, 300, 150, 40, 28, 16, 8, 2.0f, 5.0f, 1.0f, 1.0f, 10.0f},
        {28.0f, 800, 500, 280, 140, 22, 14,  8, 3, 3.0f, 5.0f, 2.0f, 0.5f, 16.0f},
    };

    // Scale beam width so Phase 1 completes full depth comfortably within 72% of budget
    int p1_depth_width = max(1200, min(6000, (int)(time_budget_ms * 0.48)));
    int p1_clear_width = max(800, min(2500, (int)(time_budget_ms * 0.24)));

    atomic<bool> stop_flag{false};
    mutex mtx;
    Solution best;
    best.cleared = 0;
    best.final_mask = root;

    // Phase 0: Ultra-fast narrow-beam warmup (~100-300ms) — immediately clears easy/100%-solvable boards!
    {
        vector<thread> ths;
        int w0_threads = min(4, num_threads);
        for (int tid = 0; tid < w0_threads; ++tid) {
            ths.emplace_back([&, tid]() {
                Solution s = depth_beam_search(root, total_alive, 0, 180, params[tid],
                                               313 + tid * 71, theoretical_max, phase0_deadline, stop_flag);
                lock_guard<mutex> lk(mtx);
                if (s.cleared > best.cleared ||
                    (s.cleared == best.cleared && s.moves.size() < best.moves.size())) {
                    best = std::move(s);
                    if (best.cleared >= theoretical_max) {
                        stop_flag.store(true, memory_order_relaxed);
                    }
                }
            });
        }
        for (auto& t : ths) t.join();
    }

    // Phase 1: Parallel Diverse Adaptive Depth-Beam + Cleared-Beam
    if (!stop_flag.load() && chrono::steady_clock::now() < phase1_deadline) {
        vector<thread> ths;
        for (int tid = 0; tid < num_threads; ++tid) {
            ths.emplace_back([&, tid]() {
                Solution s;
                if (tid < num_threads - 3 || num_threads <= 3) {
                    const auto& hp = params[tid % params.size()];
                    s = depth_beam_search(root, total_alive, 0, p1_depth_width, hp,
                                          1009 + tid * 131, theoretical_max, phase1_deadline, stop_flag);
                } else {
                    int var = (tid - (num_threads - 3)) % 3;
                    s = cleared_beam_search(root, total_alive, p1_clear_width, var,
                                            (var == 2) ? 14.0f : 0.0f, 5003 + tid * 97,
                                            theoretical_max, phase1_deadline, stop_flag);
                }
                lock_guard<mutex> lk(mtx);
                if (s.cleared > best.cleared ||
                    (s.cleared == best.cleared && s.moves.size() < best.moves.size())) {
                    best = std::move(s);
                    if (best.cleared >= theoretical_max) {
                        stop_flag.store(true, memory_order_relaxed);
                    }
                }
            });
        }
        for (auto& t : ths) t.join();
    }

    // Phase 2: Parallel Smart LNS (Ruin & Recreate) until ~92% of deadline
    auto phase2_deadline = t0 + chrono::milliseconds((int)(time_budget_ms * 0.92));
    if (!stop_flag.load() && chrono::steady_clock::now() < phase2_deadline && best.moves.size() >= 6) {
        vector<thread> ths;
        for (int tid = 0; tid < num_threads; ++tid) {
            ths.emplace_back([&, tid]() {
                mt19937 rng(918273 + tid * 2654435761U);
                while (!stop_flag.load(memory_order_relaxed) && chrono::steady_clock::now() < phase2_deadline) {
                    Solution cur_best;
                    {
                        lock_guard<mutex> lk(mtx);
                        cur_best = best;
                    }
                    int L = (int)cur_best.moves.size();
                    if (L < 6) break;

                    int strat = rng() % 4;
                    Mask m = root;
                    int cleared = 0;
                    vector<Move> kept;
                    kept.reserve(L);

                    if (strat == 0) {
                        // Prefix rewind
                        int undo = 10 + (rng() % min(35, max(12, L / 2)));
                        int keep_k = max(0, L - undo);
                        for (int i = 0; i < keep_k; ++i) {
                            const auto& mv = cur_best.moves[i];
                            int c = check_move_valid(m, mv);
                            if (c) {
                                Move cmv = canonicalize_move(m, mv);
                                for (int r = cmv.r1; r <= cmv.r2; ++r)
                                    for (int col = cmv.c1; col <= cmv.c2; ++col)
                                        clear_bit(m, r * C + col);
                                cleared += c;
                                kept.push_back(cmv);
                            }
                        }
                    } else if (strat == 1) {
                        // Targeted small-digit-waster ruin!
                        Mask sim = root;
                        vector<bool> drop(L, false);
                        for (int i = 0; i < L; ++i) {
                            const auto& mv = cur_best.moves[i];
                            if (is_small_waster(sim, mv) && (rng() % 100) < 80) {
                                drop[i] = true;
                            } else if ((rng() % 100) < 12) {
                                drop[i] = true;
                            }
                            for (int r = mv.r1; r <= mv.r2; ++r)
                                for (int col = mv.c1; col <= mv.c2; ++col)
                                    clear_bit(sim, r * C + col);
                        }
                        for (int i = 0; i < L; ++i) {
                            if (drop[i]) continue;
                            const auto& mv = cur_best.moves[i];
                            int c = check_move_valid(m, mv);
                            if (c) {
                                Move cmv = canonicalize_move(m, mv);
                                for (int r = cmv.r1; r <= cmv.r2; ++r)
                                    for (int col = cmv.c1; col <= cmv.c2; ++col)
                                        clear_bit(m, r * C + col);
                                cleared += c;
                                kept.push_back(cmv);
                            }
                        }
                    } else if (strat == 2) {
                        // Spatial ruin around a leftover tile
                        vector<pair<int, int>> leftover;
                        for (int r = 0; r < R; ++r)
                            for (int c = 0; c < C; ++c)
                                if (get_bit(cur_best.final_mask, r * C + c))
                                    leftover.push_back({r, c});
                        if (leftover.empty()) break;
                        auto [lr, lc] = leftover[rng() % leftover.size()];
                        int rad_r = 2 + rng() % 3;
                        int rad_c = 3 + rng() % 5;
                        for (int i = 0; i < L; ++i) {
                            const auto& mv = cur_best.moves[i];
                            bool near = !(mv.r2 < lr - rad_r || mv.r1 > lr + rad_r || mv.c2 < lc - rad_c || mv.c1 > lc + rad_c);
                            if (near && (rng() % 100) < 75) continue;
                            int c = check_move_valid(m, mv);
                            if (c) {
                                Move cmv = canonicalize_move(m, mv);
                                for (int r = cmv.r1; r <= cmv.r2; ++r)
                                    for (int col = cmv.c1; col <= cmv.c2; ++col)
                                        clear_bit(m, r * C + col);
                                cleared += c;
                                kept.push_back(cmv);
                            }
                        }
                    } else {
                        // Random subset ruin
                        int drop_pct = 15 + (rng() % 30);
                        for (int i = 0; i < L; ++i) {
                            if ((int)(rng() % 100) < drop_pct) continue;
                            const auto& mv = cur_best.moves[i];
                            int c = check_move_valid(m, mv);
                            if (c) {
                                Move cmv = canonicalize_move(m, mv);
                                for (int r = cmv.r1; r <= cmv.r2; ++r)
                                    for (int col = cmv.c1; col <= cmv.c2; ++col)
                                        clear_bit(m, r * C + col);
                                cleared += c;
                                kept.push_back(cmv);
                            }
                        }
                    }

                    HeuristicParams hp = params[rng() % params.size()];
                    hp.noise = 6.0f + (float)(rng() % 24);
                    Solution suffix = depth_beam_search(m, total_alive, cleared, 900, hp,
                                                        rng(), theoretical_max, phase2_deadline, stop_flag);
                    if (suffix.cleared > cur_best.cleared) {
                        lock_guard<mutex> lk(mtx);
                        if (suffix.cleared > best.cleared) {
                            best.cleared = suffix.cleared;
                            best.final_mask = suffix.final_mask;
                            best.moves = std::move(kept);
                            best.moves.insert(best.moves.end(), suffix.moves.begin(), suffix.moves.end());
                            if (best.cleared >= theoretical_max) {
                                stop_flag.store(true, memory_order_relaxed);
                            }
                        }
                    }
                }
            });
        }
        for (auto& t : ths) t.join();
    }

    // Phase 3: Exact Endgame DFS polish (rewind 2..6 moves from tail)
    if (best.cleared < theoretical_max && best.moves.size() >= 3) {
        int max_undo = min(7, (int)best.moves.size());
        for (int undo = 2; undo <= max_undo; ++undo) {
            if (chrono::steady_clock::now() >= total_deadline) break;
            Mask m = root;
            int keep_k = (int)best.moves.size() - undo;
            int cleared = 0;
            for (int i = 0; i < keep_k; ++i) {
                const auto& mv = best.moves[i];
                cleared += check_move_valid(m, mv);
                for (int r = mv.r1; r <= mv.r2; ++r)
                    for (int c = mv.c1; c <= mv.c2; ++c)
                        clear_bit(m, r * C + c);
            }
            if (total_alive - cleared > 32) break;
            EndgameDFS dfs;
            dfs.best_cleared = best.cleared;
            dfs.best_mask = best.final_mask;
            dfs.node_limit = 35000;
            dfs.nodes = 0;
            dfs.target_cleared = theoretical_max;
            dfs.dfs(m, cleared);
            if (dfs.best_cleared > best.cleared) {
                best.cleared = dfs.best_cleared;
                best.final_mask = dfs.best_mask;
                best.moves.resize(keep_k);
                best.moves.insert(best.moves.end(), dfs.best_tail.begin(), dfs.best_tail.end());
            }
        }
    }

    // Final validation + canonicalization + JSON output
    auto t1 = chrono::steady_clock::now();
    double elapsed_ms = chrono::duration<double, milli>(t1 - t0).count();

    Mask sim = root;
    int verified_cleared = 0;
    cout << "{\n";
    cout << "  \"rows\": " << R << ",\n";
    cout << "  \"cols\": " << C << ",\n";
    cout << "  \"total\": " << total_alive << ",\n";
    cout << "  \"total_sum\": " << total_sum << ",\n";
    cout << "  \"theoretical_max\": " << theoretical_max << ",\n";
    cout << "  \"elapsed_ms\": " << (int)round(elapsed_ms) << ",\n";
    cout << "  \"moves\": [\n";

    bool first_mv = true;
    for (size_t i = 0; i < best.moves.size(); ++i) {
        Move mv = canonicalize_move(sim, best.moves[i]);
        int sum = 0;
        vector<tuple<int, int, int>> cells;
        for (int r = mv.r1; r <= mv.r2; ++r) {
            for (int c = mv.c1; c <= mv.c2; ++c) {
                if (get_bit(sim, r * C + c)) {
                    int v = init_grid[r][c];
                    sum += v;
                    cells.push_back({r, c, v});
                    clear_bit(sim, r * C + c);
                }
            }
        }
        if (sum != 10 || cells.size() < 2) {
            cerr << "INTERNAL ERROR: invalid move at step " << i << " sum=" << sum << "\n";
            return 2;
        }
        verified_cleared += (int)cells.size();
        if (!first_mv) cout << ",\n";
        first_mv = false;
        cout << "    {\"r1\": " << (int)mv.r1 << ", \"c1\": " << (int)mv.c1
             << ", \"r2\": " << (int)mv.r2 << ", \"c2\": " << (int)mv.c2
             << ", \"tiles\": " << cells.size() << ", \"cells\": [";
        for (size_t j = 0; j < cells.size(); ++j) {
            if (j) cout << ", ";
            auto [cr, cc, cv] = cells[j];
            cout << "[" << cr << ", " << cc << ", " << cv << "]";
        }
        cout << "]}";
    }
    cout << "\n  ],\n";
    cout << "  \"cleared\": " << verified_cleared << ",\n";
    cout << "  \"leftover\": [";
    bool first_lo = true;
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            if (get_bit(sim, r * C + c)) {
                if (!first_lo) cout << ", ";
                first_lo = false;
                cout << "[" << r << ", " << c << ", " << (int)init_grid[r][c] << "]";
            }
        }
    }
    cout << "]\n";
    cout << "}\n";
    return 0;
}
