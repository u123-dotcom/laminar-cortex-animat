#pragma once

// ============================================================================
// NeuroEdge Core (NoroUc) — Bare-Metal, Zero-Heap, Zero-FPU Q16.16 SNN Engine
// ============================================================================
// - Exact 2,000-neuron laminar cortex (Thalamus 250, L4 350, L2/3 1000, L5/6 400)
// - 100% static memory (< 450 KB SRAM): ZERO malloc/new, ZERO std::vector
// - 100% integer / fixed-point arithmetic (Q16.16 membrane, Q7.8 / Q3.12 weights)
// - Compiles cleanly with -fno-exceptions -fno-rtti for ESP32-S3 / ARM Cortex-M
// - Includes: Weighted axonal delay rings, Dale's law E/I balance, causal
//   3-factor R-STDP, Predictive World Model (PE + NE meta-plasticity),
//   Intrinsic Curiosity, and Hippocampal SWR Offline Replay Consolidation.
// ============================================================================

#include <cstdint>
#include <cstddef>

namespace neuroedge {

// Fixed-point helpers (Q16.16: 1.0 == 65536)
using q16_t = int32_t;
static constexpr int   Q16_SHIFT = 16;
static constexpr q16_t Q16_ONE   = 1 << Q16_SHIFT;

static constexpr inline q16_t q16_from_milli(int32_t milli) {
    return static_cast<q16_t>((static_cast<int64_t>(milli) << Q16_SHIFT) / 1000);
}

static constexpr inline q16_t q16_mul(q16_t a, q16_t b) {
    return static_cast<q16_t>((static_cast<int64_t>(a) * static_cast<int64_t>(b)) >> Q16_SHIFT);
}

static constexpr inline q16_t q16_clamp(q16_t v, q16_t lo, q16_t hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static constexpr inline q16_t q16_abs(q16_t v) {
    return (v < 0) ? -v : v;
}

static constexpr inline int16_t i16_clamp(int32_t v, int32_t lo, int32_t hi) {
    return static_cast<int16_t>((v < lo) ? lo : ((v > hi) ? hi : v));
}

// Fast 32-bit Xorshift PRNG (zero stdlib state, deterministic across MCUs)
struct FastRng {
    uint32_t state;
    explicit FastRng(uint32_t seed = 42u) : state(seed ? seed : 0x9E3779B9u) {}

    inline uint32_t next_u32() {
        uint32_t x = state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        state = x;
        return x;
    }

    inline uint32_t range_u32(uint32_t lo, uint32_t hi_inclusive) {
        uint32_t span = hi_inclusive - lo + 1u;
        return lo + (next_u32() % span);
    }

    // Approximate Gaussian noise via Irwin-Hall (sum of 4 signed 8-bit uniforms)
    // Output std dev ≈ 0.85 in Q16.16 (~55,700), ZERO log/sqrt/float ops!
    inline q16_t noise_q16() {
        uint32_t r = next_u32();
        int32_t s = static_cast<int32_t>(r & 0xFFu)
                  + static_cast<int32_t>((r >> 8) & 0xFFu)
                  + static_cast<int32_t>((r >> 16) & 0xFFu)
                  + static_cast<int32_t>((r >> 24) & 0xFFu)
                  - 510;
        // std(s) ≈ sqrt(4 * 256^2 / 12) ≈ 147.8 -> scale by 377 => std ≈ 55,720 ≈ 0.85 * 65536
        return static_cast<q16_t>(s * 377);
    }
};

// 64-entry quarter-wave sine LUT -> full 256-step sine in Q16.16 (zero std::sin!)
inline q16_t sin_q16(uint8_t phase) {
    static constexpr int32_t QUARTER_SIN[65] = {
            0,  1608,  3216,  4821,  6424,  8022,  9616, 11204,
        12785, 14359, 15924, 17479, 19024, 20557, 22078, 23586,
        25080, 26558, 28020, 29466, 30893, 32303, 33692, 35062,
        36410, 37736, 39040, 40320, 41576, 42806, 44011, 45190,
        46341, 47464, 48559, 49624, 50660, 51665, 52639, 53581,
        54491, 55368, 56212, 57022, 57798, 58538, 59244, 59914,
        60547, 61145, 61705, 62228, 62714, 63162, 63572, 63944,
        64277, 64571, 64827, 65043, 65220, 65358, 65457, 65516,
        65536
    };
    uint8_t q = phase >> 6;
    uint8_t idx = phase & 63u;
    if (q == 0) return  QUARTER_SIN[idx];
    if (q == 1) return  QUARTER_SIN[64 - idx];
    if (q == 2) return -QUARTER_SIN[idx];
    return -QUARTER_SIN[64 - idx];
}

// Packed 4-byte fixed structural synapse: 12-bit target_id + 4-bit delay, Q7.8 signed weight
struct PackedFixedSynapse {
    uint16_t target_and_delay; // bits [0..11]: target_id (0..1999), bits [12..15]: delay (1..7)
    int16_t  weight_q8;        // Q7.8 signed weight (<< 8 converts to Q16.16 in 1 cycle)

    inline uint16_t target() const { return target_and_delay & 0x0FFFu; }
    inline uint8_t  delay()  const { return static_cast<uint8_t>(target_and_delay >> 12); }
};

// Packed 8-byte plastic R-STDP synapse
struct PackedPlasticSynapse {
    uint16_t pre_id;
    uint16_t post_id;
    int16_t  weight_q12; // Q3.12 unsigned weight (1.0 == 4096, << 4 converts to Q16.16)
    int16_t  trace_q10;  // Q5.10 signed eligibility trace (1.0 == 1024)
};

// Packed 4-byte axonal spike event
struct PackedSpikeEvent {
    uint16_t target_id;
    int16_t  current_q8; // Q7.8 signed current
};

// Compact 20-byte CA3/CA1 Hippocampal Episodic Memory Engram
struct CompactEpisode {
    uint8_t  sensory_q4[6]; // Sensory drive scaled in Q4.4 (0..15.94)
    uint8_t  motor_pool;    // 0:FWD, 1:LEFT, 2:RIGHT
    uint8_t  replay_count;
    int16_t  rpe_q10;       // Q5.10 signed dopamine RPE
    uint16_t salience_q10;  // |rpe_q10|
};

// 252-byte Local Cortical Predictive World Model (Q8.8 fixed-point, zero backprop)
struct FixedPredictiveModel {
    int16_t w_q8[3][6][7]; // [action][pred_ch][6 prev_ch + 1 bias]
    q16_t   pe_ema_q16;

    void reset() {
        for (int a = 0; a < 3; ++a)
            for (int o = 0; o < 6; ++o)
                for (int i = 0; i < 7; ++i)
                    w_q8[a][o][i] = (i == o) ? 128 : 0; // 0.5 in Q8.8
        pe_ema_q16 = Q16_ONE / 4; // 0.25
    }

    // s_prev_q8 & s_next_q8 are normalized sensory channels in [0..256] (Q8.8)
    // Returns Prediction Error (PE) in Q16.16 [0..Q16_ONE]
    q16_t update_and_error(int action, const int16_t s_prev_q8[6], const int16_t s_next_q8[6]) {
        int32_t abs_err_sum_q8 = 0;
        for (int o = 0; o < 6; ++o) {
            int32_t sum_q8 = w_q8[action][o][6]; // bias
            for (int i = 0; i < 6; ++i) {
                sum_q8 += (static_cast<int32_t>(w_q8[action][o][i]) * s_prev_q8[i]) >> 8;
            }
            int32_t pred_q8 = (sum_q8 < 0) ? 0 : ((sum_q8 > 256) ? 256 : sum_q8);
            int32_t err_q8  = static_cast<int32_t>(s_next_q8[o]) - pred_q8;
            abs_err_sum_q8 += (err_q8 < 0) ? -err_q8 : err_q8;

            // pred_lr ≈ 0.09 ≈ 23/256
            int32_t scaled_err_q8 = (err_q8 * 23) >> 8;
            for (int i = 0; i < 6; ++i) {
                int32_t dw = (scaled_err_q8 * s_prev_q8[i]) >> 8;
                w_q8[action][o][i] = i16_clamp(static_cast<int32_t>(w_q8[action][o][i]) + dw, -512, 512);
            }
            w_q8[action][o][6] = i16_clamp(static_cast<int32_t>(w_q8[action][o][6]) + scaled_err_q8, -384, 384);
        }
        q16_t pe_q16 = static_cast<q16_t>((abs_err_sum_q8 << 8) / 6);
        // pe_ema = pe_ema * 0.92 + pe * 0.08
        pe_ema_q16 = static_cast<q16_t>((static_cast<int64_t>(pe_ema_q16) * 235 + static_cast<int64_t>(pe_q16) * 21) >> 8);
        return pe_q16;
    }
};

struct CoreConfig {
    bool stdp_enabled       = true;
    bool sensory_enabled    = true;
    bool replay_enabled     = true;
    bool predictive_enabled = true;
    q16_t learning_rate_q16 = q16_from_milli(350); // 0.35
    uint32_t brain_seed     = 42u;
};

struct CoreTelemetry {
    uint64_t ticks         = 0;
    uint64_t swr_replays   = 0;
    uint32_t last_spikes   = 0;
    uint32_t total_actions = 0;
    q16_t    dopamine_q16  = q16_from_milli(500);
    q16_t    gaba_q16      = q16_from_milli(150);
    q16_t    surprise_q16  = 0;
    q16_t    ne_arousal_q16 = 0;
    uint16_t episode_count = 0;
};

struct WeightMatrixQ16 {
    q16_t col_to_motor[6][3];
    uint16_t at_floor;
    uint16_t at_ceil;
};

// ============================================================================
// NeuroEdgeCore: Complete 2,000-Neuron Bare-Metal SNN (~425 KB Static SRAM)
// ============================================================================
class NeuroEdgeCore {
public:
    static constexpr size_t NUM_NEURONS      = 2000;
    static constexpr size_t THAL_START       = 0;
    static constexpr size_t THAL_COUNT       = 250;
    static constexpr size_t L4_START         = 250;
    static constexpr size_t L4_E_COUNT       = 280;
    static constexpr size_t L4_I_START       = 530;
    static constexpr size_t L4_I_COUNT       = 70;
    static constexpr size_t L23_START        = 600;
    static constexpr size_t L23_E_COUNT      = 800;
    static constexpr size_t L23_I_START      = 1400;
    static constexpr size_t L23_I_COUNT      = 200;
    static constexpr size_t L56_START        = 1600;
    static constexpr size_t POOL_SIZE        = 100;
    static constexpr size_t L56_MOTOR_COUNT  = 300;
    static constexpr size_t L56_MOTOR_END    = 1900;
    static constexpr size_t L56_I_START      = 1900;
    static constexpr size_t L56_I_COUNT      = 100;

    static constexpr size_t FIXED_SYN_COUNT   = 33140;
    static constexpr size_t PLASTIC_PER_L23E  = 18;
    static constexpr size_t PLASTIC_SYN_COUNT = L23_E_COUNT * PLASTIC_PER_L23E; // 14,400
    static constexpr size_t RING_SIZE         = 8;    // Power of 2, supports delays 1..7
    static constexpr size_t RING_SLOT_CAP     = 3072; // 8 * 3072 * 4B = 96 KB
    static constexpr size_t MAX_ACTIVE_TRACES = 4096;
    static constexpr size_t MAX_EPISODES      = 128;

    // Q16.16 Biophysical Constants
    static constexpr q16_t V_REST_Q16         = -70 * Q16_ONE;
    static constexpr q16_t V_RESET_Q16        = -72 * Q16_ONE;
    static constexpr q16_t V_TH_BASE_Q16      = -60 * Q16_ONE;
    static constexpr q16_t V_MIN_Q16          = -90 * Q16_ONE;
    static constexpr q16_t V_TH_MAX_Q16       = -48 * Q16_ONE;
    static constexpr q16_t TH_ADAPT_INC_Q16   = q16_from_milli(1600);
    static constexpr q16_t BASELINE_DA_Q16    = q16_from_milli(500);
    static constexpr q16_t BASELINE_GABA_Q16  = q16_from_milli(150);

    // Q3.12 Weight bounds (1.0 == 4096)
    static constexpr int16_t W_MIN_Q12        = 205;   // 0.05
    static constexpr int16_t W_MAX_Q12        = 13107; // 3.20

private:
    // Neuron state (~26 KB)
    q16_t    v_mem[NUM_NEURONS];
    q16_t    v_th[NUM_NEURONS];
    uint8_t  refractory[NUM_NEURONS];
    uint16_t x_pre_q12[NUM_NEURONS];  // 1.0 == 4096
    uint16_t y_post_q12[NUM_NEURONS]; // 1.0 == 4096

    // Fixed structural synapses CSR (~140.6 KB)
    uint32_t           f_head[NUM_NEURONS + 1];
    PackedFixedSynapse f_syn[FIXED_SYN_COUNT];

    // Plastic R-STDP synapses (~154 KB; outgoing is implicit O(1): (i - L23_START) * 18)
    PackedPlasticSynapse p_syn[PLASTIC_SYN_COUNT];
    uint16_t             in_p_head[L56_MOTOR_COUNT + 1];
    uint16_t             in_p_idx[PLASTIC_SYN_COUNT];

    // Sparse active trace tracking (~9.8 KB)
    uint16_t active_traces[MAX_ACTIVE_TRACES];
    uint16_t active_trace_len;
    uint8_t  trace_bitset[(PLASTIC_SYN_COUNT + 7) / 8];

    // Weighted axonal delay rings (96 KB)
    PackedSpikeEvent ring_buf[RING_SIZE][RING_SLOT_CAP];
    uint16_t         ring_len[RING_SIZE];
    uint8_t          ring_idx;

    // Scratch spiker list (4 KB)
    uint16_t cur_spikers[NUM_NEURONS];

    // Hippocampal Episodic Memory (~2.5 KB)
    CompactEpisode hippocampus[MAX_EPISODES];
    uint16_t       hippo_count;
    uint16_t       hippo_write_idx;
    bool           sleep_mode;
    uint8_t        swr_phase_ticks;
    int16_t        swr_active_ep;

    // Predictive World Model (256 B)
    FixedPredictiveModel predictor;

    // Internal neuromodulation & oscillator state
    CoreConfig    cfg;
    CoreTelemetry telem;
    FastRng       rng;

    uint8_t  theta_phase;
    uint8_t  gamma_phase;
    uint8_t  action_cooldown;
    uint32_t ticks_since_reward;
    q16_t    motor_activity_q16[3];
    q16_t    motor_rate_ema_q16[3];
    q16_t    last_sensory_q16[6];
    int16_t  last_sensory_norm_q8[6];

    static inline bool is_inhibitory(size_t id) {
        return (id >= L4_I_START && id < L23_START) ||
               (id >= L23_I_START && id < L56_START) ||
               (id >= L56_I_START && id < NUM_NEURONS);
    }

    inline bool get_trace_flag(uint16_t idx) const {
        return (trace_bitset[idx >> 3] & static_cast<uint8_t>(1u << (idx & 7u))) != 0;
    }

    inline void set_trace_flag(uint16_t idx) {
        trace_bitset[idx >> 3] |= static_cast<uint8_t>(1u << (idx & 7u));
    }

    inline void clear_trace_flag(uint16_t idx) {
        trace_bitset[idx >> 3] &= static_cast<uint8_t>(~(1u << (idx & 7u)));
    }

    inline void mark_trace_active(uint16_t s_idx) {
        if (!get_trace_flag(s_idx) && active_trace_len < MAX_ACTIVE_TRACES) {
            set_trace_flag(s_idx);
            active_traces[active_trace_len++] = s_idx;
        }
    }

    inline void push_ring(uint8_t delay, uint16_t target_id, int16_t current_q8) {
        uint8_t slot = static_cast<uint8_t>((ring_idx + delay) & (RING_SIZE - 1u));
        uint16_t len = ring_len[slot];
        if (len < RING_SLOT_CAP) {
            ring_buf[slot][len] = {target_id, current_q8};
            ring_len[slot] = static_cast<uint16_t>(len + 1u);
        }
    }

    void inject_thalamic_q16(const q16_t ch[6]) {
        if (ch[0]) for (size_t i = 0;   i < 40;  ++i) v_mem[i] += ch[0];
        if (ch[1]) for (size_t i = 40;  i < 80;  ++i) v_mem[i] += ch[1];
        if (ch[2]) for (size_t i = 80;  i < 120; ++i) v_mem[i] += ch[2];
        if (ch[3]) for (size_t i = 120; i < 165; ++i) v_mem[i] += ch[3];
        if (ch[4]) for (size_t i = 165; i < 205; ++i) v_mem[i] += ch[4];
        if (ch[5]) for (size_t i = 205; i < 250; ++i) v_mem[i] += ch[5];
    }

    void encode_episode(const q16_t ch[6], uint8_t motor_pool, q16_t rpe_q16) {
        q16_t sal_q16 = q16_abs(rpe_q16);
        if (sal_q16 < q16_from_milli(220)) return;

        CompactEpisode ep{};
        for (int k = 0; k < 6; ++k) {
            int32_t q4 = ch[k] >> 12; // Q16.16 -> Q4.4
            ep.sensory_q4[k] = static_cast<uint8_t>((q4 < 0) ? 0 : ((q4 > 255) ? 255 : q4));
        }
        ep.motor_pool   = motor_pool;
        ep.replay_count = 0;
        ep.rpe_q10      = i16_clamp(rpe_q16 >> 6, -16384, 16384);
        ep.salience_q10 = static_cast<uint16_t>((ep.rpe_q10 < 0) ? -ep.rpe_q10 : ep.rpe_q10);

        if (hippo_count < MAX_EPISODES) {
            hippocampus[hippo_count++] = ep;
        } else {
            hippocampus[hippo_write_idx] = ep;
            hippo_write_idx = static_cast<uint16_t>((hippo_write_idx + 1u) % MAX_EPISODES);
        }
    }

    int16_t sample_salient_episode() {
        if (hippo_count == 0) return -1;
        uint32_t total_w = 0;
        for (uint16_t i = 0; i < hippo_count; ++i) {
            uint32_t denom = 12u + hippocampus[i].replay_count;
            total_w += (static_cast<uint32_t>(hippocampus[i].salience_q10) * 12u) / denom;
        }
        if (total_w == 0) return 0;
        uint32_t pick = rng.next_u32() % total_w;
        uint32_t acc = 0;
        for (uint16_t i = 0; i < hippo_count; ++i) {
            uint32_t denom = 12u + hippocampus[i].replay_count;
            acc += (static_cast<uint32_t>(hippocampus[i].salience_q10) * 12u) / denom;
            if (acc > pick) return static_cast<int16_t>(i);
        }
        return static_cast<int16_t>(hippo_count - 1u);
    }

    void apply_rstdp_to_pool(uint8_t target_pool, q16_t rpe_q16, q16_t lr_scale_q16) {
        if (!cfg.stdp_enabled || q16_abs(rpe_q16) <= q16_from_milli(10)) return;
        uint16_t win0 = static_cast<uint16_t>(L56_START + static_cast<size_t>(target_pool) * POOL_SIZE);
        uint16_t win1 = static_cast<uint16_t>(win0 + POOL_SIZE);

        // Locus Coeruleus surprise meta-plasticity in pure Q16.16
        q16_t ne_boost = cfg.predictive_enabled
            ? (Q16_ONE + q16_mul(q16_from_milli(2500), telem.ne_arousal_q16)) : Q16_ONE;
        q16_t ltd_boost = (rpe_q16 < 0 && cfg.predictive_enabled)
            ? (Q16_ONE + q16_mul(q16_from_milli(2000), telem.ne_arousal_q16)) : Q16_ONE;

        q16_t eff_lr = q16_mul(q16_mul(cfg.learning_rate_q16, lr_scale_q16), q16_mul(ne_boost, ltd_boost));
        q16_t lr_rpe = q16_mul(eff_lr, rpe_q16); // Q16.16

        for (uint16_t k = 0; k < active_trace_len; ++k) {
            uint16_t s_idx = active_traces[k];
            auto& ps = p_syn[s_idx];
            if (ps.post_id >= win0 && ps.post_id < win1) {
                // delta_q12 = (lr_rpe (Q16.16) * trace_q10 (Q5.10)) >> 14
                int64_t raw = static_cast<int64_t>(lr_rpe) * static_cast<int64_t>(ps.trace_q10);
                int32_t delta_q12 = static_cast<int32_t>(raw >> 14);
                int32_t w = ps.weight_q12;
                int32_t scaled_dw;
                if (delta_q12 > 0) {
                    scaled_dw = static_cast<int32_t>((static_cast<int64_t>(delta_q12) * (W_MAX_Q12 - w)) / W_MAX_Q12);
                } else {
                    scaled_dw = static_cast<int32_t>((static_cast<int64_t>(delta_q12) * (w - W_MIN_Q12)) / W_MAX_Q12);
                }
                ps.weight_q12 = i16_clamp(w + scaled_dw, W_MIN_Q12, W_MAX_Q12);
            }
            // trace *= 0.20 ≈ 51/256
            ps.trace_q10 = static_cast<int16_t>((static_cast<int32_t>(ps.trace_q10) * 51) >> 8);
        }
    }

    void build_connectome() {
        uint32_t f_pos = 0;
        const size_t thal_bounds[7] = {0, 40, 80, 120, 165, 205, 250};

        auto add_fixed = [&](uint16_t tgt, int16_t w_q8, uint8_t d) {
            f_syn[f_pos++] = {static_cast<uint16_t>((static_cast<uint16_t>(d) << 12) | tgt), w_q8};
        };

        // 1. Thalamus -> L4
        for (size_t g = 0; g < 6; ++g) {
            size_t t0 = THAL_START + thal_bounds[g];
            size_t t1 = THAL_START + thal_bounds[g + 1];
            uint32_t col0 = static_cast<uint32_t>(L4_START + (g * L4_E_COUNT) / 6);
            uint32_t col1 = static_cast<uint32_t>(L4_START + ((g + 1) * L4_E_COUNT) / 6 - 1);
            for (size_t i = t0; i < t1; ++i) {
                f_head[i] = f_pos;
                for (int c = 0; c < 10; ++c) add_fixed(static_cast<uint16_t>(rng.range_u32(col0, col1)), 717, 1); // 2.80
                for (int c = 0; c < 4;  ++c) add_fixed(static_cast<uint16_t>(rng.range_u32(L4_I_START, L23_START - 1)), 512, 1); // 2.00
            }
        }

        // 2. L4 E -> L2/3
        for (size_t g = 0; g < 6; ++g) {
            size_t l40 = L4_START + (g * L4_E_COUNT) / 6;
            size_t l41 = L4_START + ((g + 1) * L4_E_COUNT) / 6;
            uint32_t l20 = static_cast<uint32_t>(L23_START + (g * L23_E_COUNT) / 6);
            uint32_t l21 = static_cast<uint32_t>(L23_START + ((g + 1) * L23_E_COUNT) / 6 - 1);
            for (size_t i = l40; i < l41; ++i) {
                f_head[i] = f_pos;
                for (int c = 0; c < 14; ++c) add_fixed(static_cast<uint16_t>(rng.range_u32(l20, l21)), 666, 1); // 2.60
                for (int c = 0; c < 4;  ++c) add_fixed(static_cast<uint16_t>(rng.range_u32(L23_I_START, L56_START - 1)), 461, 1); // 1.80
            }
        }

        // L4 I -> L4 E
        for (size_t i = L4_I_START; i < L23_START; ++i) {
            f_head[i] = f_pos;
            for (int c = 0; c < 20; ++c) add_fixed(static_cast<uint16_t>(rng.range_u32(L4_START, L4_I_START - 1)), -512, 1); // -2.00
        }

        // 3. L2/3 E columnar recurrence + L2/3 I
        for (size_t g = 0; g < 6; ++g) {
            size_t l20 = L23_START + (g * L23_E_COUNT) / 6;
            size_t l21 = L23_START + ((g + 1) * L23_E_COUNT) / 6;
            for (size_t i = l20; i < l21; ++i) {
                f_head[i] = f_pos;
                for (int c = 0; c < 6; ++c) {
                    int16_t w = static_cast<int16_t>(rng.range_u32(64, 141)); // 0.25..0.55
                    uint8_t d = static_cast<uint8_t>(rng.range_u32(1, 3));
                    add_fixed(static_cast<uint16_t>(rng.range_u32(static_cast<uint32_t>(l20), static_cast<uint32_t>(l21 - 1))), w, d);
                }
                for (int c = 0; c < 2; ++c) {
                    uint8_t d = static_cast<uint8_t>(rng.range_u32(1, 3));
                    add_fixed(static_cast<uint16_t>(rng.range_u32(L23_START, L23_I_START - 1)), 77, d); // 0.30
                }
                for (int c = 0; c < 6; ++c) {
                    add_fixed(static_cast<uint16_t>(rng.range_u32(L23_I_START, L56_START - 1)), 410, 1); // 1.60
                }
            }
        }
        for (size_t i = L23_I_START; i < L56_START; ++i) {
            f_head[i] = f_pos;
            for (int c = 0; c < 30; ++c) add_fixed(static_cast<uint16_t>(rng.range_u32(L23_START, L23_I_START - 1)), -614, 1); // -2.40
            for (int c = 0; c < 6;  ++c) add_fixed(static_cast<uint16_t>(rng.range_u32(L23_I_START, L56_START - 1)), -307, 1); // -1.20
        }

        // 4. L5/6 cross-pool WTA lateral inhibition
        const size_t i_bounds[4] = {0, 33, 66, 100};
        for (size_t m = 0; m < 3; ++m) {
            size_t p0 = L56_START + m * POOL_SIZE;
            uint32_t i0 = static_cast<uint32_t>(L56_I_START + i_bounds[m]);
            uint32_t i1 = static_cast<uint32_t>(L56_I_START + i_bounds[m + 1] - 1);
            for (size_t i = p0; i < p0 + POOL_SIZE; ++i) {
                f_head[i] = f_pos;
                for (int c = 0; c < 4; ++c) add_fixed(static_cast<uint16_t>(rng.range_u32(i0, i1)), 717, 1); // 2.80
            }
        }
        for (size_t m = 0; m < 3; ++m) {
            size_t i0 = L56_I_START + i_bounds[m];
            size_t i1 = L56_I_START + i_bounds[m + 1];
            for (size_t i = i0; i < i1; ++i) {
                f_head[i] = f_pos;
                for (size_t rival = 0; rival < 3; ++rival) {
                    if (rival == m) continue;
                    uint32_t r0 = static_cast<uint32_t>(L56_START + rival * POOL_SIZE);
                    for (int c = 0; c < 18; ++c) {
                        add_fixed(static_cast<uint16_t>(rng.range_u32(r0, r0 + POOL_SIZE - 1)), -819, 1); // -3.20
                    }
                }
            }
        }
        f_head[NUM_NEURONS] = f_pos;

        // 5. Plastic R-STDP synapses: L2/3 E (800) -> 3 L5/6 motor pools (6/pool = 14,400)
        // Build incoming CSR in two zero-heap counting passes!
        uint16_t in_counts[L56_MOTOR_COUNT];
        for (size_t j = 0; j < L56_MOTOR_COUNT; ++j) in_counts[j] = 0;

        size_t p_pos = 0;
        for (size_t i = L23_START; i < L23_I_START; ++i) {
            for (size_t m = 0; m < 3; ++m) {
                uint32_t p0 = static_cast<uint32_t>(L56_START + m * POOL_SIZE);
                for (int c = 0; c < 6; ++c) {
                    uint16_t tgt = static_cast<uint16_t>(rng.range_u32(p0, p0 + POOL_SIZE - 1));
                    int16_t w_init = static_cast<int16_t>(rng.range_u32(2867, 4096)); // 0.70..1.00 in Q3.12
                    p_syn[p_pos++] = {static_cast<uint16_t>(i), tgt, w_init, 0};
                    in_counts[tgt - L56_START]++;
                }
            }
        }

        uint16_t acc = 0;
        for (size_t j = 0; j < L56_MOTOR_COUNT; ++j) {
            in_p_head[j] = acc;
            acc = static_cast<uint16_t>(acc + in_counts[j]);
            in_counts[j] = in_p_head[j]; // reuse as write cursor
        }
        in_p_head[L56_MOTOR_COUNT] = acc;

        for (uint16_t s = 0; s < PLASTIC_SYN_COUNT; ++s) {
            size_t local_post = p_syn[s].post_id - L56_START;
            in_p_idx[in_counts[local_post]++] = s;
        }
    }

public:
    void init(CoreConfig config = {}) {
        cfg = config;
        rng = FastRng(config.brain_seed);
        telem = CoreTelemetry{};
        predictor.reset();

        for (size_t i = 0; i < NUM_NEURONS; ++i) {
            v_mem[i] = -72 * Q16_ONE + static_cast<q16_t>(rng.range_u32(0, 9u * Q16_ONE));
            v_th[i]  = V_TH_BASE_Q16;
            refractory[i] = 0;
            x_pre_q12[i]  = 0;
            y_post_q12[i] = 0;
        }
        for (size_t s = 0; s < RING_SIZE; ++s) ring_len[s] = 0;
        ring_idx = 0;

        active_trace_len = 0;
        for (size_t b = 0; b < sizeof(trace_bitset); ++b) trace_bitset[b] = 0;

        hippo_count = 0;
        hippo_write_idx = 0;
        sleep_mode = false;
        swr_phase_ticks = 0;
        swr_active_ep = -1;

        theta_phase = 0;
        gamma_phase = 0;
        action_cooldown = 0;
        ticks_since_reward = 0;
        for (int m = 0; m < 3; ++m) {
            motor_activity_q16[m] = 0;
            motor_rate_ema_q16[m] = Q16_ONE / 3;
        }
        for (int k = 0; k < 6; ++k) {
            last_sensory_q16[k] = 0;
            last_sensory_norm_q8[k] = 0;
        }

        build_connectome();
    }

    void set_stdp_enabled(bool e)   { cfg.stdp_enabled = e; }
    void set_replay_enabled(bool e) { cfg.replay_enabled = e; }
    void set_sleep_mode(bool s) {
        sleep_mode = s;
        swr_phase_ticks = 0;
        swr_active_ep = -1;
        motor_activity_q16[0] = motor_activity_q16[1] = motor_activity_q16[2] = 0;
    }
    void reset_counters() {
        telem.ticks = 0;
        telem.total_actions = 0;
        telem.dopamine_q16 = BASELINE_DA_Q16;
        telem.gaba_q16 = BASELINE_GABA_Q16;
        ticks_since_reward = 0;
        motor_activity_q16[0] = motor_activity_q16[1] = motor_activity_q16[2] = 0;
    }

    const CoreTelemetry& telemetry() const { return telem; }
    q16_t pe_ema_q16() const { return predictor.pe_ema_q16; }

    // Advance SNN by 1 tick.
    // Returns chosen motor action: -1 (none/wait), 0 (FORWARD), 1 (TURN_LEFT), 2 (TURN_RIGHT)
    int step(const q16_t sensory_q16[6], const int16_t sensory_norm_q8[6]) {
        telem.ticks++;
        ticks_since_reward++;
        if (action_cooldown > 0) action_cooldown--;

        // 1. Decay STDP spike traces (0.82 ≈ 210/256)
        for (size_t i = 0; i < NUM_NEURONS; ++i) {
            x_pre_q12[i]  = static_cast<uint16_t>((static_cast<uint32_t>(x_pre_q12[i])  * 210u) >> 8);
            y_post_q12[i] = static_cast<uint16_t>((static_cast<uint32_t>(y_post_q12[i]) * 210u) >> 8);
        }

        // 2. Endogenous theta/gamma oscillation (pure integer LUT, zero std::sin)
        theta_phase = static_cast<uint8_t>(theta_phase + 3u);
        gamma_phase = static_cast<uint8_t>(gamma_phase + 14u);
        q16_t rhythm_q16 = q16_mul(q16_from_milli(550), sin_q16(theta_phase))
                         + q16_mul(q16_from_milli(300), sin_q16(gamma_phase));

        // 3. Sensory Drive (Awake) OR Offline Hippocampal SWR Reactivation (Sleep/Think)
        if (!sleep_mode && cfg.sensory_enabled && sensory_q16 != nullptr) {
            for (int k = 0; k < 6; ++k) {
                last_sensory_q16[k] = sensory_q16[k];
                last_sensory_norm_q8[k] = sensory_norm_q8[k];
            }
            inject_thalamic_q16(last_sensory_q16);
        } else if (sleep_mode && cfg.replay_enabled && hippo_count > 0) {
            if (swr_phase_ticks == 0 && (telem.ticks % 10u == 0u)) {
                swr_active_ep = sample_salient_episode();
                if (swr_active_ep >= 0) {
                    swr_phase_ticks = 6;
                    if (hippocampus[swr_active_ep].replay_count < 255) hippocampus[swr_active_ep].replay_count++;
                    telem.swr_replays++;
                }
            }
            if (swr_phase_ticks > 0 && swr_active_ep >= 0) {
                const auto& ep = hippocampus[swr_active_ep];
                if (swr_phase_ticks >= 4) {
                    q16_t re_ch[6];
                    for (int k = 0; k < 6; ++k) re_ch[k] = static_cast<q16_t>(ep.sensory_q4[k]) << 12;
                    inject_thalamic_q16(re_ch);
                }
                if (swr_phase_ticks == 2) {
                    size_t p0 = L56_START + static_cast<size_t>(ep.motor_pool) * POOL_SIZE;
                    constexpr q16_t CUE = q16_from_milli(5500);
                    for (size_t i = p0; i < p0 + POOL_SIZE; ++i) v_mem[i] += CUE;
                }
            }
        }

        // 4. Deliver weighted axonal spikes on current delay slot
        uint16_t r_len = ring_len[ring_idx];
        const auto* slot_ptr = ring_buf[ring_idx];
        for (uint16_t k = 0; k < r_len; ++k) {
            v_mem[slot_ptr[k].target_id] += static_cast<q16_t>(slot_ptr[k].current_q8) << 8;
        }
        ring_len[ring_idx] = 0;

        // 5. LIF integration & event-driven spike generation (100% integer)
        uint16_t n_spk = 0;
        uint16_t motor_spikes[3] = {0, 0, 0};

        q16_t ne_explore = cfg.predictive_enabled
            ? (Q16_ONE + q16_mul(q16_from_milli(1800), telem.ne_arousal_q16)) : Q16_ONE;
        q16_t exp_gain = (!sleep_mode && ticks_since_reward > 50u && ne_explore < 2 * Q16_ONE)
            ? (2 * Q16_ONE) : ne_explore;
        q16_t gaba_term = telem.gaba_q16 << 1; // gaba * 2.0

        constexpr q16_t L23_TONIC = q16_from_milli(780);
        constexpr q16_t L56_TONIC = q16_from_milli(650);
        constexpr q16_t RATE_LO   = q16_from_milli(260);
        constexpr q16_t RATE_HI   = q16_from_milli(350);

        for (size_t i = 0; i < NUM_NEURONS; ++i) {
            if (refractory[i] > 0) { refractory[i]--; continue; }

            q16_t n_noise = rng.noise_q16();
            q16_t tonic = 0;
            if (i >= L23_START && i < L23_I_START) {
                tonic = L23_TONIC;
            } else if (i >= L56_START && i < L56_MOTOR_END) {
                size_t m = (i - L56_START) / POOL_SIZE;
                q16_t under = 0;
                q16_t fatigue = 0;
                if (!sleep_mode) {
                    if (motor_rate_ema_q16[m] < RATE_LO) {
                        under = q16_mul(RATE_LO - motor_rate_ema_q16[m], q16_from_milli(3500));
                    }
                    if ((ticks_since_reward > 65u || telem.ne_arousal_q16 > q16_from_milli(350)) &&
                        motor_rate_ema_q16[m] > RATE_HI) {
                        fatigue = -q16_mul(motor_rate_ema_q16[m] - RATE_HI, q16_from_milli(3200));
                    }
                }
                tonic = L56_TONIC + under + fatigue;
                if (exp_gain != Q16_ONE) n_noise = q16_mul(n_noise, exp_gain);
            }

            // Leak: TAU_LEAK = 0.84 ≈ 215/256
            q16_t vm = V_REST_Q16 + static_cast<q16_t>((static_cast<int64_t>(v_mem[i] - V_REST_Q16) * 215) >> 8)
                     + n_noise + tonic + rhythm_q16 - gaba_term;
            if (vm < V_MIN_Q16) vm = V_MIN_Q16;

            if (vm >= v_th[i]) {
                cur_spikers[n_spk++] = static_cast<uint16_t>(i);
                v_mem[i] = V_RESET_Q16;
                refractory[i] = is_inhibitory(i) ? 2u : 3u;
                q16_t new_th = v_th[i] + TH_ADAPT_INC_Q16;
                v_th[i] = (new_th > V_TH_MAX_Q16) ? V_TH_MAX_Q16 : new_th;

                if (i >= L56_START && i < L56_MOTOR_END) {
                    motor_spikes[(i - L56_START) / POOL_SIZE]++;
                }

                // Propagate weighted fixed spikes
                for (uint32_t k = f_head[i], end = f_head[i + 1]; k < end; ++k) {
                    push_ring(f_syn[k].delay(), f_syn[k].target(), f_syn[k].weight_q8);
                }
                // Propagate weighted plastic spikes (O(1) implicit slice for L2/3 E)
                if (i >= L23_START && i < L23_I_START) {
                    size_t p_base = (i - L23_START) * PLASTIC_PER_L23E;
                    for (size_t c = 0; c < PLASTIC_PER_L23E; ++c) {
                        const auto& ps = p_syn[p_base + c];
                        push_ring(1u, ps.post_id, static_cast<int16_t>(ps.weight_q12 >> 4));
                    }
                }
            } else {
                v_mem[i] = vm;
                // TH_ADAPT_DECAY = 0.95 ≈ 243/256
                v_th[i] = V_TH_BASE_Q16 + static_cast<q16_t>((static_cast<int64_t>(v_th[i] - V_TH_BASE_Q16) * 243) >> 8);
            }
        }

        telem.last_spikes = n_spk;

        // 6. Causal Pair-Based STDP Eligibility Traces (pure integer)
        for (uint16_t j = 0; j < n_spk; ++j) {
            uint16_t id = cur_spikers[j];
            uint32_t xp_new = static_cast<uint32_t>(x_pre_q12[id]) + 4096u;
            uint32_t yp_new = static_cast<uint32_t>(y_post_q12[id]) + 4096u;
            x_pre_q12[id]  = static_cast<uint16_t>(xp_new > 65535u ? 65535u : xp_new);
            y_post_q12[id] = static_cast<uint16_t>(yp_new > 65535u ? 65535u : yp_new);

            if (cfg.stdp_enabled) {
                if (id >= L23_START && id < L23_I_START) {
                    uint16_t p_base = static_cast<uint16_t>((id - L23_START) * PLASTIC_PER_L23E);
                    for (uint16_t c = 0; c < PLASTIC_PER_L23E; ++c) {
                        uint16_t s_idx = static_cast<uint16_t>(p_base + c);
                        uint16_t yp = y_post_q12[p_syn[s_idx].post_id];
                        if (yp > 205u) {
                            // -0.08 * y_post: (yp * 20) >> 10 converts Q12 -> Q10 * 0.08
                            int32_t dt = static_cast<int32_t>((static_cast<uint32_t>(yp) * 20u) >> 10);
                            p_syn[s_idx].trace_q10 = i16_clamp(static_cast<int32_t>(p_syn[s_idx].trace_q10) - dt, -30000, 30000);
                            mark_trace_active(s_idx);
                        }
                    }
                } else if (id >= L56_START && id < L56_MOTOR_END) {
                    size_t local_post = id - L56_START;
                    for (uint16_t k = in_p_head[local_post], end = in_p_head[local_post + 1]; k < end; ++k) {
                        uint16_t s_idx = in_p_idx[k];
                        uint16_t xp = x_pre_q12[p_syn[s_idx].pre_id];
                        if (xp > 205u) {
                            // +0.40 * x_pre: (xp * 102) >> 10 converts Q12 -> Q10 * 0.40
                            int32_t dt = static_cast<int32_t>((static_cast<uint32_t>(xp) * 102u) >> 10);
                            p_syn[s_idx].trace_q10 = i16_clamp(static_cast<int32_t>(p_syn[s_idx].trace_q10) + dt, -30000, 30000);
                            mark_trace_active(s_idx);
                        }
                    }
                }
            }
        }

        int winner_action = -1;

        // 7A. Offline SWR Consolidation Commit
        if (sleep_mode) {
            if (swr_phase_ticks > 0 && swr_active_ep >= 0) {
                swr_phase_ticks--;
                if (swr_phase_ticks == 0) {
                    const auto& ep = hippocampus[swr_active_ep];
                    q16_t rpe_q16 = static_cast<q16_t>(ep.rpe_q10) << 6;
                    telem.dopamine_q16 = q16_clamp(BASELINE_DA_Q16 + q16_mul(rpe_q16, q16_from_milli(750)),
                                                   q16_from_milli(50), q16_from_milli(2100));
                    apply_rstdp_to_pool(ep.motor_pool, rpe_q16, q16_from_milli(1350));
                    swr_active_ep = -1;
                    for (size_t i = L56_START; i < L56_MOTOR_END; ++i) {
                        v_mem[i] = -74 * Q16_ONE;
                        refractory[i] = 2u;
                    }
                }
            }
        } else {
            // 7B. Pure Cortical Motor Decoding (WTA over L5/6 motor pools)
            for (int m = 0; m < 3; ++m) {
                motor_activity_q16[m] = static_cast<q16_t>((static_cast<int64_t>(motor_activity_q16[m]) * 154) >> 8)
                                      + (static_cast<q16_t>(motor_spikes[m]) << Q16_SHIFT);
            }
            if (cfg.sensory_enabled && action_cooldown == 0) {
                q16_t best_val = q16_from_milli(4500);
                for (int m = 0; m < 3; ++m) {
                    if (motor_activity_q16[m] > best_val) {
                        best_val = motor_activity_q16[m];
                        winner_action = m;
                    }
                }
            }
            if (winner_action != -1) {
                telem.total_actions++;
                action_cooldown = 4;
                for (int m = 0; m < 3; ++m) {
                    motor_rate_ema_q16[m] = static_cast<q16_t>((static_cast<int64_t>(motor_rate_ema_q16[m]) * 246) >> 8)
                                          + ((m == winner_action) ? q16_from_milli(40) : 0);
                    motor_activity_q16[m] = 0;
                }
            }
        }

        // 8. Sparse trace decay (0.86 ≈ 220/256)
        if (cfg.stdp_enabled && active_trace_len > 0) {
            uint16_t wp = 0;
            for (uint16_t k = 0; k < active_trace_len; ++k) {
                uint16_t s_idx = active_traces[k];
                int16_t tr = static_cast<int16_t>((static_cast<int32_t>(p_syn[s_idx].trace_q10) * 220) >> 8);
                if (tr > 2 || tr < -2) {
                    p_syn[s_idx].trace_q10 = tr;
                    active_traces[wp++] = s_idx;
                } else {
                    p_syn[s_idx].trace_q10 = 0;
                    clear_trace_flag(s_idx);
                }
            }
            active_trace_len = wp;
        }

        // 9. Advance delay ring & relax neuromodulators
        ring_idx = static_cast<uint8_t>((ring_idx + 1u) & (RING_SIZE - 1u));
        telem.dopamine_q16 = BASELINE_DA_Q16 + static_cast<q16_t>((static_cast<int64_t>(telem.dopamine_q16 - BASELINE_DA_Q16) * 218) >> 8);
        telem.gaba_q16     = BASELINE_GABA_Q16 + static_cast<q16_t>((static_cast<int64_t>(telem.gaba_q16 - BASELINE_GABA_Q16) * 241) >> 8);
        telem.ne_arousal_q16 = static_cast<q16_t>((static_cast<int64_t>(telem.ne_arousal_q16) * 254) >> 8);
        telem.episode_count = hippo_count;

        return winner_action;
    }

    // Deliver closed-loop environment feedback right after executing winner_action
    q16_t observe_outcome(int action, const int16_t next_sensory_norm_q8[6], q16_t rpe_q16, bool crashed, bool rewarded) {
        if (crashed) {
            telem.gaba_q16 = q16_clamp(telem.gaba_q16 + q16_from_milli(300), 0, q16_from_milli(600));
        }
        if (rewarded) {
            ticks_since_reward = 0;
        }

        // Predictive world model update -> Surprise (PE) & NE arousal
        q16_t pe_q16 = predictor.update_and_error(action, last_sensory_norm_q8, next_sensory_norm_q8);
        telem.surprise_q16 = pe_q16;
        q16_t exc = pe_q16 - q16_from_milli(140);
        if (exc < 0) exc = 0;
        telem.ne_arousal_q16 = q16_clamp(
            static_cast<q16_t>((static_cast<int64_t>(telem.ne_arousal_q16) * 225) >> 8)
            + q16_mul(exc, q16_from_milli(1450)),
            0, Q16_ONE
        );

        telem.dopamine_q16 = q16_clamp(BASELINE_DA_Q16 + rpe_q16, q16_from_milli(20), q16_from_milli(2300));
        encode_episode(last_sensory_q16, static_cast<uint8_t>(action), rpe_q16);
        apply_rstdp_to_pool(static_cast<uint8_t>(action), rpe_q16, Q16_ONE);

        // Post-movement motor pool refractory reset
        for (size_t i = L56_START; i < L56_MOTOR_END; ++i) {
            v_mem[i] = -74 * Q16_ONE;
            refractory[i] = 3u;
        }
        return pe_q16;
    }

    WeightMatrixQ16 get_weight_matrix() const {
        WeightMatrixQ16 wm{};
        int64_t sums[6][3] = {};
        uint32_t cnts[6][3] = {};
        wm.at_floor = 0;
        wm.at_ceil  = 0;

        for (size_t s = 0; s < PLASTIC_SYN_COUNT; ++s) {
            int16_t w = p_syn[s].weight_q12;
            if (w <= W_MIN_Q12 + 80) wm.at_floor++;
            if (w >= W_MAX_Q12 - 80) wm.at_ceil++;
            size_t col = ((p_syn[s].pre_id - L23_START) * 6u) / L23_E_COUNT;
            if (col > 5) col = 5;
            size_t m = (p_syn[s].post_id - L56_START) / POOL_SIZE;
            if (m < 3) {
                sums[col][m] += static_cast<int64_t>(w) << 4; // Q16.16
                cnts[col][m]++;
            }
        }
        for (size_t c = 0; c < 6; ++c)
            for (size_t m = 0; m < 3; ++m)
                wm.col_to_motor[c][m] = cnts[c][m] ? static_cast<q16_t>(sums[c][m] / cnts[c][m]) : 0;
        return wm;
    }
};

} // namespace neuroedge
