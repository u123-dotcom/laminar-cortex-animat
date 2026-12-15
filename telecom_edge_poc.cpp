#include "neuroedge_core.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <new>

// ============================================================================
// Runtime Zero-Heap Allocation Proof Hook
// ============================================================================
static volatile bool   g_track_allocs = false;
static volatile size_t g_heap_allocs  = 0;

void* operator new(size_t sz) {
    if (g_track_allocs) g_heap_allocs++;
    return std::malloc(sz ? sz : 1);
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }

using namespace neuroedge;

// ============================================================================
// Realistic 5G / Edge IoT Remote Base-Station Telemetry Simulator
// ============================================================================
// Radio Power Modes (driven directly by L5/6 motor pools 0, 1, 2):
//   0 = ECO_SLEEP (0.4 W)  — Micro-sleep / ultra-low-power carrier
//   1 = BALANCED  (1.8 W)  — Nominal adaptive modulation & coding
//   2 = TURBO     (4.5 W)  — Full MIMO + high-power anti-jamming boost
//
// Regime Shift (Concept Drift) at tick 12,000 (Backhaul cut — no cloud!):
//   - Carrier band interference & relay offloading shift abruptly so the
//     optimal radio-mode policy changes mid-deployment.
// ============================================================================
struct TelecomNodeEnv {
    static constexpr double POWER_W[3] = {0.4, 1.8, 4.5};

    FastRng rng;
    bool drift_active = false;

    // Physical node telemetry state
    int    regime_state = 0; // 0: Off-Peak/Low, 1: Nominal Band A, 2: Surge/Interference Band B
    int    regime_hold  = 0;
    double queue_load   = 0.15; // [0..1.5]
    double rf_noise     = 0.10; // [0..1.0]
    double temp_c       = 42.0; // Thermal state (Celsius)
    double battery_pct  = 95.0;

    // Aggregated telecom KPIs
    uint64_t decisions      = 0;
    uint64_t sla_ok_count   = 0;
    uint64_t packet_drops   = 0;
    uint64_t thermal_events = 0;
    uint64_t optimal_hits   = 0;
    double   total_watts_sum = 0.0;

    void init(uint32_t seed) {
        rng = FastRng(seed);
        drift_active = false;
        regime_state = 0;
        regime_hold = 0;
        queue_load = 0.15;
        rf_noise = 0.10;
        temp_c = 42.0;
        battery_pct = 95.0;
        reset_kpis();
        sample_traffic_window();
    }

    void reset_kpis() {
        decisions = 0;
        sla_ok_count = 0;
        packet_drops = 0;
        thermal_events = 0;
        optimal_hits = 0;
        total_watts_sum = 0.0;
    }

    void sample_traffic_window() {
        regime_state = static_cast<int>(rng.range_u32(0, 2));
        regime_hold  = static_cast<int>(rng.range_u32(4, 10));
        if (regime_state == 0) {
            rf_noise = 0.08;
        } else if (regime_state == 1) {
            rf_noise = drift_active ? 0.78 : 0.22; // Drift: Band A gets hit by co-channel jamming!
        } else {
            rf_noise = drift_active ? 0.18 : 0.82; // Drift: Band B offloaded to relay!
        }
    }

    // Physical ground-truth optimal mode for KPI audit ONLY (NEVER shown to the SNN!)
    int physical_optimal_mode() const {
        if (!drift_active) {
            // Phase 1 (Normal): Low -> ECO(0), Nominal -> BALANCED(1), Burst/Jam -> TURBO(2)
            if (queue_load > 0.72) return 2;
            return regime_state;
        } else {
            // Phase 2 (Post-Drift): Low -> ECO(0), Jammed Band A -> TURBO(2), Offloaded Band B -> BALANCED(1)
            if (queue_load > 0.72) return 2;
            if (regime_state == 0) return 0;
            return (regime_state == 1) ? 2 : 1;
        }
    }

    // Encode 6 raw hardware telemetry channels directly into Thalamus (250 neurons)
    void encode_telemetry(q16_t out_q16[6], int16_t out_norm_q8[6]) const {
        bool thermal_or_batt = (temp_c > 72.0 || battery_pct < 25.0);
        bool queue_high      = (queue_load > 0.65);
        bool rf_jam          = (rf_noise > 0.60);

        out_q16[0] = thermal_or_batt ? q16_from_milli(8500)  : 0;
        out_q16[1] = queue_high      ? q16_from_milli(12500) : 0;
        out_q16[2] = rf_jam          ? q16_from_milli(9000)  : 0;

        // Traffic profile channels (raw cell-site telemetry — meanings shift under concept drift!)
        out_q16[3] = (regime_state == 0) ? q16_from_milli(9500) : 0; // Off-Peak Low Load
        out_q16[4] = (regime_state == 1) ? q16_from_milli(9500) : 0; // Carrier Band A Load
        out_q16[5] = (regime_state == 2) ? q16_from_milli(9500) : 0; // Carrier Band B Load

        for (int k = 0; k < 6; ++k) out_norm_q8[k] = out_q16[k] ? 256 : 0;
    }

    // Execute chosen radio power mode and compute scalar physical SLA+Energy RPE
    // (purely from packet loss, queue health, power draw, and thermal limits)
    q16_t apply_radio_mode(int mode, bool& out_fault, bool& out_good) {
        decisions++;
        total_watts_sum += POWER_W[mode];
        out_fault = false;
        out_good  = false;

        int opt = physical_optimal_mode();
        if (mode == opt) optimal_hits++;

        // Effective incoming packet load & interference penalty under current RF regime
        double arrival = 0.0;
        if (regime_state == 0) {
            arrival = 0.20;
        } else if (regime_state == 1) {
            arrival = drift_active ? 0.92 : 0.50;
        } else {
            arrival = drift_active ? 0.48 : 0.95;
        }

        // Service capacity of each radio power mode
        static constexpr double CAPACITY[3] = {0.26, 0.60, 1.15};
        double prev_q = queue_load;
        queue_load = queue_load + arrival - CAPACITY[mode];
        if (queue_load < 0.0) queue_load = 0.0;

        // Thermal & battery dynamics
        if (mode == 2) temp_c += 1.6;
        else if (mode == 1) temp_c += (temp_c > 50.0) ? -0.4 : 0.2;
        else temp_c -= 1.2;
        if (temp_c < 34.0) temp_c = 34.0;
        if (temp_c > 90.0) temp_c = 90.0;

        // Evaluate physical SLA outcome & energy efficiency -> scalar dopamine RPE
        double rpe_f = 0.0;
        bool sla_drop = (queue_load > 0.78) || (arrival > CAPACITY[mode] + 0.15);
        bool over_power = (mode > opt); // Wasting Watts unnecessarily
        bool thermal_hit = (temp_c > 76.0 && mode == 2);

        if (sla_drop) {
            packet_drops++;
            out_fault = true;
            rpe_f = -1.15; // Severe SLA packet drop penalty
            if (queue_load > 1.2) queue_load = 1.2;
        } else {
            sla_ok_count++;
            if (thermal_hit) {
                thermal_events++;
                out_fault = true;
                rpe_f = -0.85;
            } else if (over_power) {
                // SLA met, but burned excess Watts (e.g. Turbo during Idle or Offloaded Band)
                double waste = (POWER_W[mode] - POWER_W[opt]) / 4.5;
                rpe_f = -0.55 - 0.55 * waste;
            } else {
                // Optimal energy-SLA sweet spot!
                out_good = true;
                double q_bonus = (prev_q > 0.5 && queue_load < prev_q) ? 0.35 : 0.0;
                rpe_f = 0.95 + q_bonus;
            }
        }

        // Advance traffic window periodically
        if (--regime_hold <= 0) {
            sample_traffic_window();
        }

        return q16_from_milli(static_cast<int32_t>(rpe_f * 1000.0));
    }

    double avg_watts() const { return decisions ? (total_watts_sum / static_cast<double>(decisions)) : 0.0; }
    double sla_pct()   const { return decisions ? (100.0 * static_cast<double>(sla_ok_count) / static_cast<double>(decisions)) : 0.0; }
    double opt_pct()   const { return decisions ? (100.0 * static_cast<double>(optimal_hits) / static_cast<double>(decisions)) : 0.0; }
    double energy_saved_vs_turbo_pct() const {
        return decisions ? (100.0 * (1.0 - avg_watts() / POWER_W[2])) : 0.0;
    }
};

static void step_telecom_snn(NeuroEdgeCore& core, TelecomNodeEnv& env) {
    q16_t sens_q16[6];
    int16_t sens_norm[6];
    env.encode_telemetry(sens_q16, sens_norm);

    int act = core.step(sens_q16, sens_norm);
    if (act == -1) return;

    bool fault = false, good = false;
    q16_t rpe = env.apply_radio_mode(act, fault, good);

    q16_t next_q16[6];
    int16_t next_norm[6];
    env.encode_telemetry(next_q16, next_norm);
    core.observe_outcome(act, next_norm, rpe, fault, good);
}

// Static bare-metal BSS instances (zero heap)
static NeuroEdgeCore  g_snn_adapt;
static NeuroEdgeCore  g_snn_frozen;
static TelecomNodeEnv g_env_adapt;
static TelecomNodeEnv g_env_frozen;

int main() {
    std::printf("===========================================================================\n");
    std::printf(" NEUROEDGE SEVIYE 4 — 5G/IoT TELECOM EDGE NODE ADAPTIVE RADIO & POWER PoC\n");
    std::printf("===========================================================================\n");
    std::printf("  Core Engine        : neuroedge_core.hpp (UNMODIFIED 2,000-neuron Q16.16)\n");
    std::printf("  Static Core SRAM   : %zu bytes (%.2f KB)  [Fits ESP32-S3 512 KB]\n",
                sizeof(NeuroEdgeCore), static_cast<double>(sizeof(NeuroEdgeCore)) / 1024.0);

    // Zero-heap & latency verification run
    g_heap_allocs = 0;
    g_track_allocs = true;
    CoreConfig c0;
    g_snn_adapt.init(c0);
    g_env_adapt.init(2026u);
    auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < 20000; ++t) step_telecom_snn(g_snn_adapt, g_env_adapt);
    auto t1 = std::chrono::steady_clock::now();
    g_track_allocs = false;

    double sec = std::chrono::duration<double>(t1 - t0).count();
    double tps = 20000.0 / sec;
    std::printf("  Runtime Heap Allocs: %zu  [ZERO-HEAP %s]\n",
                static_cast<size_t>(g_heap_allocs), g_heap_allocs == 0 ? "PASSED" : "FAILED");
    std::printf("  Telemetry Speed    : %.0f ticks/sec (%.1f us/tick)\n\n", tps, (sec * 1e6) / 20000.0);

    // -------------------------------------------------------------------------
    // 5-SEED TELECOM CONCEPT-DRIFT BENCHMARK:
    //   Phase 1 (12k ticks): Normal 5G daytime cell-site operation (learn from scratch)
    //   Tick 12,000        : BACKHAUL CUT + RF INTERFERENCE/BAND CONCEPT DRIFT!
    //   Phase 2 (18k ticks): Adaptive NeuroEdge Q16.16 vs Frozen Static TinyML
    //                        (measured over final 6k stabilized window)
    // -------------------------------------------------------------------------
    constexpr int SEEDS      = 5;
    constexpr int PRE_TICKS  = 12000;
    constexpr int POST_TICKS = 18000;
    constexpr int EVAL_START = 12000; // Measure final 6,000 ticks of Phase 2

    std::printf("--- 5-SEED 5G TELECOM BENCHMARK (Normal -> Backhaul Cut & RF Concept Drift) ---\n");
    double p1_sla = 0, p1_sav = 0, p1_opt = 0;
    double ad_sla = 0, ad_sav = 0, ad_opt = 0, ad_w = 0;
    double fr_sla = 0, fr_sav = 0, fr_opt = 0, fr_w = 0;

    for (int s = 0; s < SEEDS; ++s) {
        CoreConfig cfg;
        cfg.brain_seed = 100u + s * 97u;
        cfg.stdp_enabled = true;
        g_snn_adapt.init(cfg);
        g_env_adapt.init(5000u + s * 61u);

        // Phase 1: Learn normal daytime 5G profile from scratch
        for (int t = 0; t < PRE_TICKS; ++t) {
            if (t == PRE_TICKS - 4000) g_env_adapt.reset_kpis(); // Measure stabilized Phase 1
            step_telecom_snn(g_snn_adapt, g_env_adapt);
        }
        p1_sla += g_env_adapt.sla_pct();
        p1_sav += g_env_adapt.energy_saved_vs_turbo_pct();
        p1_opt += g_env_adapt.opt_pct();

        // Fork identical trained telecom brain at the exact instant of Backhaul Loss + RF Drift!
        std::memcpy(&g_snn_frozen, &g_snn_adapt, sizeof(NeuroEdgeCore));
        g_env_frozen = g_env_adapt;

        g_snn_adapt.set_stdp_enabled(true);
        g_snn_frozen.set_stdp_enabled(false); // Static TinyML / TFLite Micro (cannot adapt offline)

        g_env_adapt.drift_active  = true;
        g_env_frozen.drift_active = true;

        // Phase 2: Post-drift operation without cloud backhaul
        for (int t = 0; t < POST_TICKS; ++t) {
            if (t == EVAL_START) {
                g_env_adapt.reset_kpis();
                g_env_frozen.reset_kpis();
            }
            step_telecom_snn(g_snn_adapt, g_env_adapt);
            step_telecom_snn(g_snn_frozen, g_env_frozen);
        }

        ad_sla += g_env_adapt.sla_pct();  ad_sav += g_env_adapt.energy_saved_vs_turbo_pct();
        ad_opt += g_env_adapt.opt_pct();  ad_w   += g_env_adapt.avg_watts();
        fr_sla += g_env_frozen.sla_pct(); fr_sav += g_env_frozen.energy_saved_vs_turbo_pct();
        fr_opt += g_env_frozen.opt_pct(); fr_w   += g_env_frozen.avg_watts();

        std::printf("  Seed %d | POST-DRIFT -> ADAPTIVE Q16.16: SLA=%5.1f%% Power=%.2fW (Save %4.1f%%, Opt=%5.1f%%)"
                    "  |  FROZEN TinyML: SLA=%5.1f%% Power=%.2fW (Opt=%5.1f%%)\n",
                    s + 1,
                    g_env_adapt.sla_pct(),  g_env_adapt.avg_watts(),  g_env_adapt.energy_saved_vs_turbo_pct(), g_env_adapt.opt_pct(),
                    g_env_frozen.sla_pct(), g_env_frozen.avg_watts(), g_env_frozen.opt_pct());
    }

    std::printf("\n=== 5-SEED SUMMARY (5G Edge Node — Always-On Turbo Baseline = 4.50 W) ===\n");
    std::printf("  Phase 1 Stabilized (Normal)    : SLA = %5.1f%% | Energy Saved = %4.1f%% | Optimal Policy = %5.1f%%\n",
                p1_sla / SEEDS, p1_sav / SEEDS, p1_opt / SEEDS);
    std::printf("  Phase 2 ADAPTIVE NeuroEdge SNN : SLA = %5.1f%% | Avg = %.2fW (Saved %4.1f%%) | Optimal Policy = %5.1f%%\n",
                ad_sla / SEEDS, ad_w / SEEDS, ad_sav / SEEDS, ad_opt / SEEDS);
    std::printf("  Phase 2 FROZEN Static (TinyML) : SLA = %5.1f%% | Avg = %.2fW (Saved %4.1f%%) | Optimal Policy = %5.1f%%\n",
                fr_sla / SEEDS, fr_w / SEEDS, fr_sav / SEEDS, fr_opt / SEEDS);

    return 0;
}
