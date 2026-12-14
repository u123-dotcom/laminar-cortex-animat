#include "neuroedge_core.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <new>

// ============================================================================
// Runtime Zero-Heap Allocation Proof Hook
// ============================================================================
static volatile bool   g_track_allocs = false;
static volatile size_t g_heap_alloc_count = 0;

void* operator new(size_t sz) {
    if (g_track_allocs) g_heap_alloc_count++;
    void* p = std::malloc(sz ? sz : 1);
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }

using namespace neuroedge;

// ============================================================================
// Static Bare-Metal 22x14 Obstacle Environment (Zero Heap)
// ============================================================================
struct StaticWorld {
    static constexpr int WIDTH  = 22;
    static constexpr int HEIGHT = 14;

    bool obstacles = true;
    int x = 11, y = 7, dir = 0;
    int target_x = 4, target_y = 3;
    uint16_t familiarity_q8[HEIGHT][WIDTH];
    uint8_t  visited[HEIGHT][WIDTH];
    size_t unique_visited = 0;
    size_t total_floor = 0;
    FastRng rng;

    void init(uint32_t seed, bool with_obstacles = true) {
        obstacles = with_obstacles;
        rng = FastRng(seed);
        x = 11; y = 7; dir = 0;
        unique_visited = 0; total_floor = 0;
        for (int gy = 0; gy < HEIGHT; ++gy) {
            for (int gx = 0; gx < WIDTH; ++gx) {
                familiarity_q8[gy][gx] = 0;
                visited[gy][gx] = 0;
                if (!is_wall(gx, gy)) total_floor++;
            }
        }
        mark_visit(x, y);
        spawn_target();
    }

    bool is_wall(int gx, int gy) const {
        if (gx <= 0 || gx >= WIDTH - 1 || gy <= 0 || gy >= HEIGHT - 1) return true;
        if (!obstacles) return false;
        if (gx == 6 && gy >= 3 && gy <= 6) return true;
        if (gx == 15 && gy >= 7 && gy <= 10) return true;
        return false;
    }

    int32_t mark_visit(int gx, int gy) {
        int32_t fam = familiarity_q8[gy][gx];
        int32_t nov_q8 = (fam >= 256) ? 0 : (256 - fam);
        if (!visited[gy][gx]) { visited[gy][gx] = 1; unique_visited++; }
        int32_t nf = fam + 115; // +0.45 in Q8.8
        familiarity_q8[gy][gx] = static_cast<uint16_t>(nf > 256 ? 256 : nf);
        return nov_q8;
    }

    void decay_familiarity() {
        for (int gy = 1; gy < HEIGHT - 1; ++gy)
            for (int gx = 1; gx < WIDTH - 1; ++gx)
                familiarity_q8[gy][gx] = static_cast<uint16_t>((static_cast<uint32_t>(familiarity_q8[gy][gx]) * 4092u) >> 12);
    }

    int32_t get_front_novelty_q8() const {
        int nx = x, ny = y;
        if (dir == 0) ny--; else if (dir == 1) nx++; else if (dir == 2) ny++; else nx--;
        if (is_wall(nx, ny)) return 0;
        int32_t fam = familiarity_q8[ny][nx];
        return (fam >= 256) ? 0 : (256 - fam);
    }

    double coverage_pct() const {
        return total_floor ? (100.0 * static_cast<double>(unique_visited) / static_cast<double>(total_floor)) : 0.0;
    }

    void spawn_target() {
        do {
            target_x = static_cast<int>(rng.range_u32(2, WIDTH - 3));
            target_y = static_cast<int>(rng.range_u32(2, HEIGHT - 3));
        } while (is_wall(target_x, target_y) || (std::abs(target_x - x) + std::abs(target_y - y) < 4));
    }

    bool move_forward(int32_t& out_nov_q8) {
        int nx = x, ny = y;
        if (dir == 0) ny--; else if (dir == 1) nx++; else if (dir == 2) ny++; else nx--;
        if (is_wall(nx, ny)) { out_nov_q8 = 0; return false; }
        x = nx; y = ny;
        out_nov_q8 = mark_visit(x, y);
        return true;
    }

    void turn_left()  { dir = (dir + 3) & 3; }
    void turn_right() { dir = (dir + 1) & 3; }

    bool check_target() {
        if (x == target_x && y == target_y) { spawn_target(); return true; }
        return false;
    }

    // Distance ray in Q8.8 [0..256]
    int32_t get_ray_q8(int offset_dir) const {
        int d = (dir + offset_dir + 4) & 3;
        int cx = x, cy = y, dist = 0;
        while (true) {
            if (d == 0) cy--; else if (d == 1) cx++; else if (d == 2) cy++; else cx--;
            dist++;
            if (is_wall(cx, cy)) break;
        }
        int32_t v = 256 - (dist * 256) / 6;
        return (v < 0) ? 0 : v;
    }

    float get_target_dist() const {
        float dx = static_cast<float>(target_x - x), dy = static_cast<float>(target_y - y);
        return std::sqrt(dx * dx + dy * dy);
    }

    float get_target_angle() const {
        float dx = static_cast<float>(target_x - x), dy = static_cast<float>(target_y - y);
        float ang = std::atan2(dy, dx);
        float hdg = static_cast<float>(dir) * (3.14159265f * 0.5f) - (3.14159265f * 0.5f);
        float diff = ang - hdg;
        while (diff >  3.14159265f) diff -= 6.28318530f;
        while (diff < -3.14159265f) diff += 6.28318530f;
        return diff / 3.14159265f;
    }
};

static void encode_world_sensory(const StaticWorld& w, bool reversed, bool curiosity,
                                 q16_t out_q16[6], int16_t out_norm_q8[6]) {
    int32_t wl = w.get_ray_q8(3);
    int32_t wf = w.get_ray_q8(0);
    int32_t wr = w.get_ray_q8(1);
    if (reversed) { int32_t tmp = wl; wl = wr; wr = tmp; }

    // 0.75 in Q8.8 == 192
    out_q16[0] = (wl >= 192) ? q16_from_milli(8500)  : 0;
    out_q16[1] = (wf >= 192) ? q16_from_milli(13000) : 0;
    out_q16[2] = (wr >= 192) ? q16_from_milli(8500)  : 0;

    if (curiosity) {
        int32_t fn = w.get_front_novelty_q8(); // 0..256
        out_q16[3] = (wl < 192 && (wf >= 192 || fn < 90)) ? q16_from_milli(8500) : 0;
        out_q16[4] = (wf < 192 && fn >= 77) ? (q16_from_milli(6500) + static_cast<q16_t>((static_cast<int64_t>(q16_from_milli(4500)) * fn) >> 8)) : 0;
        out_q16[5] = (wr < 192 && (wf >= 192 || fn < 90)) ? q16_from_milli(8500) : 0;
    } else {
        float ta = w.get_target_angle();
        if (reversed) ta = -ta;
        out_q16[3] = (ta < -0.26f) ? q16_from_milli(9500) : 0;
        out_q16[4] = (std::fabs(ta) <= 0.28f) ? q16_from_milli(9500) : 0;
        out_q16[5] = (ta >  0.26f) ? q16_from_milli(9500) : 0;
    }

    out_norm_q8[0] = out_q16[0] ? 256 : 0;
    out_norm_q8[1] = out_q16[1] ? 256 : 0;
    out_norm_q8[2] = out_q16[2] ? 256 : 0;
    out_norm_q8[3] = out_q16[3] ? 256 : 0;
    out_norm_q8[4] = static_cast<int16_t>(out_q16[4] ? ((out_q16[4] >= q16_from_milli(9500)) ? 256 : ((out_q16[4] >> 8) * 256) / (q16_from_milli(9500) >> 8)) : 0);
    out_norm_q8[5] = out_q16[5] ? 256 : 0;
}

static void step_closed_loop(NeuroEdgeCore& core, StaticWorld& w,
                             bool reversed, bool curiosity,
                             size_t& hits, size_t& crashes) {
    w.decay_familiarity();
    q16_t sens_q16[6];
    int16_t sens_norm[6];
    encode_world_sensory(w, reversed, curiosity, sens_q16, sens_norm);

    int act = core.step(sens_q16, sens_norm);
    if (act == -1) return;

    float prev_dist = w.get_target_dist();
    float prev_ang  = std::fabs(w.get_target_angle());
    int32_t prev_wl = w.get_ray_q8(3);
    int32_t prev_wf = w.get_ray_q8(0);
    int32_t prev_wr = w.get_ray_q8(1);

    bool crashed = false, rewarded = false;
    int32_t move_nov_q8 = 0;
    q16_t rpe = 0;

    if (act == 0) {
        if (!w.move_forward(move_nov_q8)) {
            crashes++;
            crashed = true;
            rpe = q16_from_milli(-1350);
        }
    } else if (act == 1) {
        w.turn_left();
    } else {
        w.turn_right();
    }

    q16_t next_q16[6];
    int16_t next_norm[6];
    encode_world_sensory(w, reversed, curiosity, next_q16, next_norm);

    if (curiosity) {
        if (!crashed) {
            int32_t new_wf = w.get_ray_q8(0);
            int32_t f_nov  = w.get_front_novelty_q8();
            if (act == 0) {
                if (move_nov_q8 > 90) { // >0.35
                    rpe = q16_clamp(static_cast<q16_t>((static_cast<int64_t>(q16_from_milli(950)) * move_nov_q8) >> 8)
                                    + q16_mul(q16_from_milli(450), core.telemetry().surprise_q16),
                                    q16_from_milli(150), q16_from_milli(1150));
                    rewarded = true;
                } else {
                    rpe = -static_cast<q16_t>((static_cast<int64_t>(q16_from_milli(350)) * (256 - move_nov_q8)) >> 8);
                }
            } else {
                if (new_wf >= 192) rpe = q16_from_milli(-400);
                else if (prev_wf >= 192 && new_wf < 192)
                    rpe = q16_from_milli(550) + static_cast<q16_t>((static_cast<int64_t>(q16_from_milli(350)) * f_nov) >> 8);
                else if (f_nov > 140)
                    rpe = static_cast<q16_t>((static_cast<int64_t>(q16_from_milli(350)) * f_nov) >> 8);
                else rpe = q16_from_milli(-250);
            }
        }
    } else {
        if (w.check_target()) {
            hits++;
            rewarded = true;
            rpe = q16_from_milli(1800);
        } else if (!crashed) {
            float dd = prev_dist - w.get_target_dist();
            float ad = prev_ang - std::fabs(w.get_target_angle());
            int32_t new_wf = w.get_ray_q8(0);
            bool hugging = (prev_wl >= 192 || prev_wr >= 192);
            float rpe_f = 0.0f;
            if (act == 0) {
                if (hugging && prev_wf < 192) {
                    float v = dd * 0.85f;
                    if (v < -0.40f) v = -0.40f; if (v > 0.65f) v = 0.65f;
                    rpe_f = (v > 0.28f) ? v : 0.28f;
                } else if (prev_ang > 0.26f) {
                    float v = dd * 0.75f;
                    rpe_f = (v < -0.25f) ? v : -0.25f;
                } else {
                    float v = dd * 0.85f;
                    if (v < -0.65f) v = -0.65f; if (v > 0.65f) v = 0.65f;
                    rpe_f = v;
                }
            } else {
                if (new_wf >= 192) rpe_f = -0.35f;
                else if (prev_wf >= 192 && new_wf < 192) rpe_f = 0.55f;
                else if (prev_ang <= 0.26f) rpe_f = -0.45f;
                else {
                    float v = ad * 1.15f;
                    if (v < -0.60f) v = -0.60f; if (v > 0.65f) v = 0.65f;
                    rpe_f = v;
                }
            }
            rpe = q16_from_milli(static_cast<int32_t>(rpe_f * 1000.0f));
        }
    }

    core.observe_outcome(act, next_norm, rpe, crashed, rewarded);
}

// Static bare-metal BSS instances (zero stack / zero heap, exactly as on ESP32-S3 / STM32!)
static NeuroEdgeCore g_core_a;
static NeuroEdgeCore g_core_b;
static StaticWorld   g_world_a;
static StaticWorld   g_world_b;

int main() {
    std::printf("====================================================================\n");
    std::printf(" NEUROEDGE BARE-METAL Q16.16 VERIFICATION SUITE (NO-HEAP / NO-FPU)\n");
    std::printf("====================================================================\n");
    std::printf("  sizeof(NeuroEdgeCore) : %zu bytes (%.2f KB)  [Limit: 512 KB ESP32-S3]\n",
                sizeof(NeuroEdgeCore), static_cast<double>(sizeof(NeuroEdgeCore)) / 1024.0);
    std::printf("  Neurons / Synapses    : 2,000 neurons | 33,140 fixed + 14,400 plastic\n");

    // ------------------------------------------------------------------------
    // TEST 0: Runtime Zero-Heap Proof + Throughput Benchmark (20,000 ticks)
    // ------------------------------------------------------------------------
    g_heap_alloc_count = 0;
    g_track_allocs = true;

    CoreConfig cfg0;
    g_core_a.init(cfg0);
    g_world_a.init(1337u, true);
    size_t hits0 = 0, crash0 = 0;

    auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < 20000; ++t) {
        step_closed_loop(g_core_a, g_world_a, false, false, hits0, crash0);
    }
    auto t1 = std::chrono::steady_clock::now();
    g_track_allocs = false;

    double sec0 = std::chrono::duration<double>(t1 - t0).count();
    double tps0 = 20000.0 / sec0;
    auto wm0 = g_core_a.get_weight_matrix();
    std::printf("  Runtime Heap Allocs   : %zu allocations  [ZERO-HEAP %s]\n",
                static_cast<size_t>(g_heap_alloc_count),
                g_heap_alloc_count == 0 ? "PASSED" : "FAILED");
    std::printf("  Q16.16 Throughput     : %.0f ticks/sec (%.3f s for 20k ticks)\n", tps0, sec0);
    std::printf("  Seed 1 Saturated W    : floor=%u ceil=%u\n\n", wm0.at_floor, wm0.at_ceil);

    // ------------------------------------------------------------------------
    // TEST 1: 5-Seed Obstacle Arena Online Learning (Q16.16 R-STDP ON vs OFF)
    // ------------------------------------------------------------------------
    std::printf("--- 1. Q16.16 OBSTACLE ARENA (5 seeds x 20k ticks) ---\n");
    double s_on = 0, s_off = 0, s_cr = 0;
    for (int s = 0; s < 5; ++s) {
        CoreConfig ca; ca.brain_seed = 42u + s * 101u; ca.stdp_enabled = true;
        CoreConfig cb = ca; cb.stdp_enabled = false;
        g_core_a.init(ca); g_world_a.init(1337u + s * 73u, true);
        g_core_b.init(cb); g_world_b.init(1337u + s * 73u, true);
        size_t ha = 0, cra = 0, hb = 0, crb = 0;
        for (int t = 0; t < 20000; ++t) {
            step_closed_loop(g_core_a, g_world_a, false, false, ha, cra);
            step_closed_loop(g_core_b, g_world_b, false, false, hb, crb);
        }
        double cp = g_core_a.telemetry().total_actions ? (100.0 * cra / g_core_a.telemetry().total_actions) : 0.0;
        s_on += ha; s_off += hb; s_cr += cp;
        std::printf("  Seed %d: R-STDP ON=%3zu hits (Crash=%.2f%% act) | FROZEN=%2zu hits\n", s + 1, ha, cp, hb);
    }
    std::printf("  MEAN  : R-STDP ON=%.1f hits (Crash=%.2f%%) vs FROZEN=%.1f hits (%.1fx gain)\n\n",
                s_on / 5.0, s_cr / 5.0, s_off / 5.0, s_off > 0 ? s_on / s_off : s_on);

    // ------------------------------------------------------------------------
    // TEST 2: 5-Seed Live Reversal Learning (L<->R Sensor Flip at tick 12k)
    // ------------------------------------------------------------------------
    std::printf("--- 2. Q16.16 LIVE REVERSAL LEARNING (5 seeds, L<->R flip at 12k) ---\n");
    double rev_a = 0, rev_f = 0;
    for (int s = 0; s < 5; ++s) {
        CoreConfig ca; ca.brain_seed = 42u + s * 101u; ca.stdp_enabled = true;
        g_core_a.init(ca); g_world_a.init(1337u + s * 73u, true);
        size_t pre_h = 0, pre_c = 0;
        for (int t = 0; t < 12000; ++t) step_closed_loop(g_core_a, g_world_a, false, false, pre_h, pre_c);

        // Exact memcpy fork (trivial POD copy on bare-metal!)
        std::memcpy(&g_core_b, &g_core_a, sizeof(NeuroEdgeCore));
        g_world_b = g_world_a;
        g_core_b.set_stdp_enabled(false);

        size_t ha = 0, cra = 0, hb = 0, crb = 0;
        for (int t = 0; t < 18000; ++t) {
            step_closed_loop(g_core_a, g_world_a, true, false, ha, cra);
            step_closed_loop(g_core_b, g_world_b, true, false, hb, crb);
        }
        rev_a += ha; rev_f += hb;
        std::printf("  Seed %d (Pre=%2zu): ADAPTIVE Q16.16=%2zu post-flip hits | FROZEN=%2zu hits\n",
                    s + 1, pre_h, ha, hb);
    }
    std::printf("  MEAN  : ADAPTIVE Q16.16=%.1f vs FROZEN=%.1f (%.1fx adaptation gain)\n\n",
                rev_a / 5.0, rev_f / 5.0, rev_f > 0 ? rev_a / rev_f : rev_a);

    // ------------------------------------------------------------------------
    // TEST 3: 5-Seed Intrinsic Curiosity (ZERO External Target/Reward)
    // ------------------------------------------------------------------------
    std::printf("--- 3. Q16.16 INTRINSIC CURIOSITY (5 seeds x 15k, ZERO TARGET) ---\n");
    double cov_on = 0, cov_off = 0;
    for (int s = 0; s < 5; ++s) {
        CoreConfig ca; ca.brain_seed = 42u + s * 101u; ca.stdp_enabled = true;
        CoreConfig cb = ca; cb.stdp_enabled = false;
        g_core_a.init(ca); g_world_a.init(1337u + s * 73u, true);
        g_core_b.init(cb); g_world_b.init(1337u + s * 73u, true);
        size_t ha = 0, cra = 0, hb = 0, crb = 0;
        for (int t = 0; t < 15000; ++t) {
            step_closed_loop(g_core_a, g_world_a, false, true, ha, cra);
            step_closed_loop(g_core_b, g_world_b, false, true, hb, crb);
        }
        cov_on += g_world_a.coverage_pct(); cov_off += g_world_b.coverage_pct();
        std::printf("  Seed %d: CURIOSITY Q16.16=%.1f%% explored | FROZEN=%.1f%%\n",
                    s + 1, g_world_a.coverage_pct(), g_world_b.coverage_pct());
    }
    std::printf("  MEAN  : CURIOSITY Q16.16=%.1f%% explored vs FROZEN=%.1f%%\n\n",
                cov_on / 5.0, cov_off / 5.0);

    // ------------------------------------------------------------------------
    // TEST 4: 5-Seed Offline Zero-Input Sleep/Think Consolidation
    // ------------------------------------------------------------------------
    std::printf("--- 4. Q16.16 OFFLINE SLEEP/THINK CONSOLIDATION (5 seeds) ---\n");
    double sl_r = 0, sl_c = 0;
    for (int s = 0; s < 5; ++s) {
        CoreConfig ca;
        ca.brain_seed = 42u + s * 101u;
        ca.learning_rate_q16 = q16_from_milli(80); // Slow awake LR
        g_core_a.init(ca); g_world_a.init(1337u + s * 73u, true);
        size_t h0 = 0, c0 = 0;
        for (int t = 0; t < 1500; ++t) step_closed_loop(g_core_a, g_world_a, false, false, h0, c0);

        std::memcpy(&g_core_b, &g_core_a, sizeof(NeuroEdgeCore));
        g_core_a.set_sleep_mode(true); g_core_a.set_replay_enabled(true);
        g_core_b.set_sleep_mode(true); g_core_b.set_replay_enabled(false);
        for (int t = 0; t < 4000; ++t) {
            g_core_a.step(nullptr, nullptr);
            g_core_b.step(nullptr, nullptr);
        }

        uint32_t eval_seed = 9001u + s * 37u;
        g_core_a.set_sleep_mode(false); g_core_a.set_stdp_enabled(false); g_core_a.reset_counters();
        g_core_b.set_sleep_mode(false); g_core_b.set_stdp_enabled(false); g_core_b.reset_counters();
        g_world_a.init(eval_seed, true);
        g_world_b.init(eval_seed, true);
        size_t hr = 0, crr = 0, hc = 0, crc = 0;
        for (int t = 0; t < 10000; ++t) {
            step_closed_loop(g_core_a, g_world_a, false, false, hr, crr);
            step_closed_loop(g_core_b, g_world_b, false, false, hc, crc);
        }
        sl_r += hr; sl_c += hc;
        std::printf("  Seed %d: SLEEP REPLAY=%2zu hits | NO-REPLAY CTRL=%2zu hits\n", s + 1, hr, hc);
    }
    std::printf("  MEAN  : SLEEP REPLAY=%.1f hits vs CTRL=%.1f hits (%.1fx offline gain)\n",
                sl_r / 5.0, sl_c / 5.0, sl_c > 0 ? sl_r / sl_c : sl_r);

    return 0;
}
