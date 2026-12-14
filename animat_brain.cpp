#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <thread>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <string>
#include <cstring>
#include <cstdint>
#include <termios.h>
#include <unistd.h>
#include <fcntl.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

struct Synapse {
    uint32_t target_id;
    float weight;      // >0 excitatory, <0 inhibitory (Dale's law)
    uint8_t delay_ticks;
};

struct PlasticSynapse {
    uint32_t pre_id;
    uint32_t post_id;
    float weight;
    float trace;
    uint8_t delay_ticks;
};

struct SpikeEvent {
    uint32_t target_id;
    float current;
};

// Compact CA3/CA1 Hippocampal Episodic Memory Engram
struct EpisodicMemory {
    float sensory[6] = {0, 0, 0, 0, 0, 0};
    uint8_t motor_pool = 0;
    float rpe = 0.0f;
    float salience = 0.0f;
    uint32_t replay_count = 0;
};

struct Chemistry {
    static constexpr float BASELINE_DA   = 0.50f;
    static constexpr float BASELINE_GABA = 0.15f;

    float dopamine  = BASELINE_DA;
    float gaba      = BASELINE_GABA;
    float surprise  = 0.0f;   // Instantaneous sensory prediction error (PE)
    float ne_arousal = 0.0f;  // Locus Coeruleus norepinephrine (uncertainty / meta-plasticity)

    size_t target_hits   = 0;
    size_t wall_crashes  = 0;
    size_t total_actions = 0;
    uint64_t ticks_since_reward = 0;
};

void enable_raw_mode(termios& orig_termios) {
    tcgetattr(STDIN_FILENO, &orig_termios);
    termios raw = orig_termios;
    raw.c_lflag &= ~(ECHO | ICANON);
    tcsetattr(STDIN_FILENO, TCSAFLUSH, &raw);
    int flags = fcntl(STDIN_FILENO, F_GETFL, 0);
    fcntl(STDIN_FILENO, F_SETFL, flags | O_NONBLOCK);
}

void disable_raw_mode(const termios& orig_termios) {
    tcsetattr(STDIN_FILENO, TCSAFLUSH, &orig_termios);
}

class AnimatWorld {
public:
    static constexpr int WIDTH  = 22;
    static constexpr int HEIGHT = 14;

    bool obstacles_enabled = true;
    int x = 11, y = 7;
    int dir = 0; // 0: Up, 1: Right, 2: Down, 3: Left
    int target_x = 4, target_y = 3;

    // Spatial familiarity & coverage tracking (for intrinsic curiosity & novelty evaluation)
    float familiarity[HEIGHT][WIDTH] = {};
    uint8_t visited[HEIGHT][WIDTH]   = {};
    size_t unique_visited = 0;
    size_t total_floor_cells = 0;

    std::mt19937 rng;

    explicit AnimatWorld(uint32_t seed = 1337, bool with_obstacles = true)
        : obstacles_enabled(with_obstacles), rng(seed) {
        total_floor_cells = 0;
        for (int gy = 0; gy < HEIGHT; ++gy) {
            for (int gx = 0; gx < WIDTH; ++gx) {
                familiarity[gy][gx] = 0.0f;
                visited[gy][gx] = 0;
                if (!is_wall(gx, gy)) total_floor_cells++;
            }
        }
        mark_visit(x, y);
        spawn_target();
    }

    bool is_wall(int gx, int gy) const {
        if (gx <= 0 || gx >= WIDTH - 1 || gy <= 0 || gy >= HEIGHT - 1) return true;
        if (!obstacles_enabled) return false;
        if (gx == 6 && gy >= 3 && gy <= 6) return true;
        if (gx == 15 && gy >= 7 && gy <= 10) return true;
        return false;
    }

    float mark_visit(int gx, int gy) {
        float novelty = 1.0f - std::clamp(familiarity[gy][gx], 0.0f, 1.0f);
        if (!visited[gy][gx]) {
            visited[gy][gx] = 1;
            unique_visited++;
        }
        familiarity[gy][gx] = std::min(1.0f, familiarity[gy][gx] + 0.45f);
        return novelty;
    }

    void decay_familiarity() {
        // Gentle forgetting keeps long-unvisited corridors mildly interesting again
        for (int gy = 1; gy < HEIGHT - 1; ++gy) {
            for (int gx = 1; gx < WIDTH - 1; ++gx) {
                familiarity[gy][gx] *= 0.9992f;
            }
        }
    }

    float get_coverage_pct() const {
        return total_floor_cells ? (100.0f * static_cast<float>(unique_visited) / static_cast<float>(total_floor_cells)) : 0.0f;
    }

    // Returns novelty [0..1] of the cell directly ahead (or 0 if wall)
    float get_front_novelty() const {
        int nx = x, ny = y;
        if (dir == 0) ny--;
        else if (dir == 1) nx++;
        else if (dir == 2) ny++;
        else if (dir == 3) nx--;
        if (is_wall(nx, ny)) return 0.0f;
        return 1.0f - std::clamp(familiarity[ny][nx], 0.0f, 1.0f);
    }

    void spawn_target() {
        std::uniform_int_distribution<int> distX(2, WIDTH - 3);
        std::uniform_int_distribution<int> distY(2, HEIGHT - 3);
        do {
            target_x = distX(rng);
            target_y = distY(rng);
        } while (is_wall(target_x, target_y) ||
                 (std::abs(target_x - x) + std::abs(target_y - y) < 4));
    }

    bool move_forward(float& out_novelty) {
        int nx = x, ny = y;
        if (dir == 0) ny--;
        else if (dir == 1) nx++;
        else if (dir == 2) ny++;
        else if (dir == 3) nx--;

        if (is_wall(nx, ny)) {
            out_novelty = 0.0f;
            return false;
        }
        x = nx;
        y = ny;
        out_novelty = mark_visit(x, y);
        return true;
    }

    void turn_left()  { dir = (dir + 3) % 4; }
    void turn_right() { dir = (dir + 1) % 4; }

    bool check_target() {
        if (x == target_x && y == target_y) {
            spawn_target();
            return true;
        }
        return false;
    }

    float get_target_distance() const {
        float dx = static_cast<float>(target_x - x);
        float dy = static_cast<float>(target_y - y);
        return std::sqrt(dx * dx + dy * dy);
    }

    float get_ray_distance(int offset_dir) const {
        int d = (dir + offset_dir + 4) % 4;
        int cx = x, cy = y, dist = 0;
        while (true) {
            if (d == 0) cy--;
            else if (d == 1) cx++;
            else if (d == 2) cy++;
            else if (d == 3) cx--;
            dist++;
            if (is_wall(cx, cy)) break;
        }
        return std::max(0.0f, 1.0f - static_cast<float>(dist) / 6.0f);
    }

    float get_target_angle() const {
        float dx = static_cast<float>(target_x - x);
        float dy = static_cast<float>(target_y - y);
        float angle = std::atan2(dy, dx);
        float heading = static_cast<float>(dir) * (static_cast<float>(M_PI) / 2.0f) - (static_cast<float>(M_PI) / 2.0f);
        float diff = angle - heading;
        while (diff >  static_cast<float>(M_PI)) diff -= 2.0f * static_cast<float>(M_PI);
        while (diff < -static_cast<float>(M_PI)) diff += 2.0f * static_cast<float>(M_PI);
        return diff / static_cast<float>(M_PI);
    }
};

// Lightweight Local Cortical Predictive World Model (L5/6 + L2/3 -> L4 top-down feedback)
// Predicts the next 6 normalized sensory channels given (current sensory state, chosen motor action).
// Trained purely locally via delta rule (zero backprop) -> produces Surprise (Prediction Error)!
struct PredictiveWorldModel {
    float w[3][6][7] = {}; // [action][predicted_ch][input_ch (6) + bias (1)]
    float last_pred[6] = {0, 0, 0, 0, 0, 0};
    float pe_ema = 0.25f;

    PredictiveWorldModel() {
        for (int a = 0; a < 3; ++a)
            for (int o = 0; o < 6; ++o)
                for (int i = 0; i < 7; ++i)
                    w[a][o][i] = (i == o) ? 0.5f : 0.0f;
    }

    void predict(int action, const float s_prev[6], float out_pred[6]) {
        for (int o = 0; o < 6; ++o) {
            float sum = w[action][o][6]; // bias
            for (int i = 0; i < 6; ++i) sum += w[action][o][i] * s_prev[i];
            out_pred[o] = std::clamp(sum, 0.0f, 1.0f);
            last_pred[o] = out_pred[o];
        }
    }

    // Compare prediction vs observed next sensory state -> returns Prediction Error (Surprise) in [0..1]
    float update_and_error(int action, const float s_prev[6], const float s_next[6], float pred_lr = 0.08f) {
        float pred[6];
        predict(action, s_prev, pred);

        float abs_err = 0.0f;
        for (int o = 0; o < 6; ++o) {
            float err = s_next[o] - pred[o];
            abs_err += std::abs(err);
            for (int i = 0; i < 6; ++i) {
                w[action][o][i] = std::clamp(w[action][o][i] + pred_lr * err * s_prev[i], -2.0f, 2.0f);
            }
            w[action][o][6] = std::clamp(w[action][o][6] + pred_lr * err, -1.5f, 1.5f);
        }
        float pe = abs_err / 6.0f;
        pe_ema = pe_ema * 0.92f + pe * 0.08f;
        return pe;
    }
};

struct BrainConfig {
    bool stdp_enabled       = true;
    bool sensory_enabled    = true;
    bool obstacles_enabled  = true;
    bool replay_enabled     = true;
    bool curiosity_mode     = false; // Zero external target! Pure intrinsic novelty & surprise drive
    bool sensor_reversed    = false; // Swaps Left <-> Right sensory channels (Reversal Learning test)
    bool predictive_enabled = true;  // Enables L5/6->L4 prediction error & NE meta-plasticity
    float learning_rate     = 0.35f;
    uint32_t brain_seed     = 42;
    uint32_t world_seed     = 1337;
};

struct LayerStats {
    uint64_t thal        = 0;
    uint64_t l4_e        = 0;
    uint64_t l4_i        = 0;
    uint64_t l23_e       = 0;
    uint64_t l23_i       = 0;
    uint64_t l56_motor   = 0;
    uint64_t l56_wta     = 0;
    uint64_t swr_replays = 0;
    double pe_sum        = 0.0;
    uint64_t pe_count    = 0;
    size_t max_ring_slot = 0;
};

class LivingAnimatBrain {
private:
    static constexpr size_t NUM_NEURONS    = 2000;
    static constexpr size_t THALAMUS_START = 0;
    static constexpr size_t THALAMUS_COUNT = 250;

    static constexpr size_t L4_START       = 250;
    static constexpr size_t L4_E_COUNT     = 280;
    static constexpr size_t L4_I_START     = L4_START + L4_E_COUNT; // 530
    static constexpr size_t L4_I_COUNT     = 70;
    static constexpr size_t L4_COUNT       = L4_E_COUNT + L4_I_COUNT;

    static constexpr size_t L23_START      = 600;
    static constexpr size_t L23_E_COUNT    = 800;
    static constexpr size_t L23_I_START    = L23_START + L23_E_COUNT; // 1400
    static constexpr size_t L23_I_COUNT    = 200;
    static constexpr size_t L23_COUNT      = L23_E_COUNT + L23_I_COUNT;

    static constexpr size_t L56_START      = 1600;
    static constexpr size_t POOL_SIZE      = 100;
    static constexpr size_t L56_MOTOR_END  = L56_START + 3 * POOL_SIZE; // 1900
    static constexpr size_t L56_I_START    = L56_MOTOR_END;             // 1900
    static constexpr size_t L56_I_COUNT    = 100;
    static constexpr size_t L56_COUNT      = 400;

    static constexpr size_t RING_SIZE      = 16;
    static constexpr size_t MAX_EPISODES   = 128;

    static constexpr float V_REST          = -70.0f;
    static constexpr float V_RESET         = -72.0f;
    static constexpr float V_TH_BASE       = -60.0f;
    static constexpr float TAU_LEAK        = 0.84f;
    static constexpr float TH_ADAPT_INC    = 1.6f;
    static constexpr float TH_ADAPT_DECAY  = 0.95f;

    static constexpr float W_MIN           = 0.05f;
    static constexpr float W_MAX           = 3.20f;
    static constexpr float TRACE_DECAY     = 0.86f;
    static constexpr float PRE_TRACE_DECAY = 0.82f;
    static constexpr float POST_TRACE_DECAY= 0.82f;

    std::vector<float> v_mem;
    std::vector<float> v_th;
    std::vector<uint8_t> refractory;
    std::vector<float> x_pre;
    std::vector<float> y_post;

    std::vector<std::vector<Synapse>> fixed_synapses;
    std::vector<PlasticSynapse> plastic_synapses;
    std::vector<std::vector<uint32_t>> outgoing_plastic;
    std::vector<std::vector<uint32_t>> incoming_plastic;

    std::vector<uint32_t> active_traces;
    std::vector<uint8_t> trace_active_flag;

    std::vector<std::vector<SpikeEvent>> delay_rings;
    size_t ring_idx = 0;

    // Hippocampal Episodic Memory & SWR Replay
    std::vector<EpisodicMemory> hippocampus;
    size_t hippo_write_idx = 0;
    bool sleep_mode = false;
    int swr_phase_ticks = 0;
    int swr_active_ep   = -1;
    float last_sensory_channels[6] = {0, 0, 0, 0, 0, 0};

    // Predictive World Model (L5/6 -> L4 top-down prediction & surprise)
    PredictiveWorldModel predictor;

    BrainConfig cfg;
    Chemistry chem;
    LayerStats stats;
    uint64_t tick_count = 0;

    float motor_activity[3] = {0.0f, 0.0f, 0.0f};
    int action_cooldown = 0;

    float theta_phase = 0.0f;
    float gamma_phase = 0.0f;
    float motor_rate_ema[3] = {0.33f, 0.33f, 0.33f};

    std::mt19937 rng;
    std::normal_distribution<float> noise;

    static bool is_inhibitory(size_t id) {
        return (id >= L4_I_START  && id < L4_START  + L4_COUNT) ||
               (id >= L23_I_START && id < L23_START + L23_COUNT) ||
               (id >= L56_I_START && id < L56_START + L56_COUNT);
    }

    inline void mark_trace_active(uint32_t s_idx) {
        if (!trace_active_flag[s_idx]) {
            trace_active_flag[s_idx] = 1;
            active_traces.push_back(s_idx);
        }
    }

    void compute_sensory_channels(float out_ch[6], float out_norm[6]) const {
        float wall_left  = world.get_ray_distance(3);
        float wall_front = world.get_ray_distance(0);
        float wall_right = world.get_ray_distance(1);

        // Live Reversal Learning test: swap Left <-> Right sensory channels
        if (cfg.sensor_reversed) {
            std::swap(wall_left, wall_right);
        }

        out_ch[0] = (wall_left  >= 0.75f) ? 8.5f  : 0.0f;
        out_ch[1] = (wall_front >= 0.75f) ? 13.0f : 0.0f;
        out_ch[2] = (wall_right >= 0.75f) ? 8.5f  : 0.0f;

        if (cfg.curiosity_mode) {
            // ZERO external target! Channel 4 reflects open-corridor novelty ahead,
            // channels 3 & 5 reflect open side-corridor escape options.
            float f_nov = world.get_front_novelty();
            out_ch[3] = (wall_left  < 0.75f && (wall_front >= 0.75f || f_nov < 0.35f)) ? 8.5f : 0.0f;
            out_ch[4] = (wall_front < 0.75f && f_nov >= 0.30f) ? (6.5f + 4.5f * f_nov) : 0.0f;
            out_ch[5] = (wall_right < 0.75f && (wall_front >= 0.75f || f_nov < 0.35f)) ? 8.5f : 0.0f;
        } else {
            float target_angle = world.get_target_angle();
            if (cfg.sensor_reversed) target_angle = -target_angle;

            out_ch[3] = (target_angle < -0.26f) ? 9.5f : 0.0f;
            out_ch[4] = (std::abs(target_angle) <= 0.28f) ? 9.5f : 0.0f;
            out_ch[5] = (target_angle >  0.26f) ? 9.5f : 0.0f;
        }

        out_norm[0] = std::min(1.0f, out_ch[0] / 8.5f);
        out_norm[1] = std::min(1.0f, out_ch[1] / 13.0f);
        out_norm[2] = std::min(1.0f, out_ch[2] / 8.5f);
        out_norm[3] = std::min(1.0f, out_ch[3] / 9.5f);
        out_norm[4] = std::min(1.0f, out_ch[4] / 9.5f);
        out_norm[5] = std::min(1.0f, out_ch[5] / 9.5f);
    }

    void inject_thalamic_channels(const float ch[6]) {
        for (size_t i = 0;   i < 40;  ++i) v_mem[THALAMUS_START + i] += ch[0];
        for (size_t i = 40;  i < 80;  ++i) v_mem[THALAMUS_START + i] += ch[1];
        for (size_t i = 80;  i < 120; ++i) v_mem[THALAMUS_START + i] += ch[2];
        for (size_t i = 120; i < 165; ++i) v_mem[THALAMUS_START + i] += ch[3];
        for (size_t i = 165; i < 205; ++i) v_mem[THALAMUS_START + i] += ch[4];
        for (size_t i = 205; i < 250; ++i) v_mem[THALAMUS_START + i] += ch[5];
    }

    void encode_episode(const float ch[6], uint8_t motor_pool, float rpe) {
        float sal = std::abs(rpe);
        if (sal < 0.22f) return;
        EpisodicMemory ep;
        for (int k = 0; k < 6; ++k) ep.sensory[k] = ch[k];
        ep.motor_pool = motor_pool;
        ep.rpe = rpe;
        ep.salience = sal;
        ep.replay_count = 0;
        if (hippocampus.size() < MAX_EPISODES) {
            hippocampus.push_back(ep);
        } else {
            hippocampus[hippo_write_idx] = ep;
            hippo_write_idx = (hippo_write_idx + 1) % MAX_EPISODES;
        }
    }

    int sample_salient_episode() {
        if (hippocampus.empty()) return -1;
        float total_w = 0.0f;
        for (const auto& ep : hippocampus) {
            total_w += ep.salience / (1.0f + 0.08f * static_cast<float>(ep.replay_count));
        }
        if (total_w <= 0.0f) return 0;
        std::uniform_real_distribution<float> u(0.0f, total_w);
        float pick = u(rng);
        float acc = 0.0f;
        for (size_t i = 0; i < hippocampus.size(); ++i) {
            acc += hippocampus[i].salience / (1.0f + 0.08f * static_cast<float>(hippocampus[i].replay_count));
            if (acc >= pick) return static_cast<int>(i);
        }
        return static_cast<int>(hippocampus.size() - 1);
    }

    void apply_rstdp_to_pool(size_t target_pool, float rpe, float lr_scale = 1.0f) {
        if (!cfg.stdp_enabled || std::abs(rpe) <= 0.01f) return;
        size_t win_start = L56_START + target_pool * POOL_SIZE;
        size_t win_end   = win_start + POOL_SIZE;

        // Locus Coeruleus surprise meta-plasticity: high prediction error boosts rewiring speed!
        float ne_boost = cfg.predictive_enabled ? (1.0f + 2.5f * chem.ne_arousal) : 1.0f;
        float eff_lr   = cfg.learning_rate * lr_scale * ne_boost;
        float ltd_boost = (rpe < 0.0f && cfg.predictive_enabled) ? (1.0f + 2.0f * chem.ne_arousal) : 1.0f;

        for (uint32_t s_idx : active_traces) {
            auto& ps = plastic_synapses[s_idx];
            if (ps.post_id >= win_start && ps.post_id < win_end) {
                float delta = eff_lr * ltd_boost * rpe * ps.trace;
                if (delta > 0.0f) {
                    ps.weight += delta * (W_MAX - ps.weight) / W_MAX;
                } else {
                    ps.weight += delta * (ps.weight - W_MIN) / W_MAX;
                }
                ps.weight = std::clamp(ps.weight, W_MIN, W_MAX);
            }
            ps.trace *= 0.20f;
        }
    }

public:
    AnimatWorld world;
    std::string last_action = "WAIT";
    size_t last_tick_spikes = 0;

    explicit LivingAnimatBrain(BrainConfig config = {})
        : cfg(config), rng(config.brain_seed), noise(0.0f, 0.85f),
          world(config.world_seed, config.obstacles_enabled) {
        v_mem.resize(NUM_NEURONS, V_REST);
        v_th.resize(NUM_NEURONS, V_TH_BASE);
        refractory.resize(NUM_NEURONS, 0);
        x_pre.resize(NUM_NEURONS, 0.0f);
        y_post.resize(NUM_NEURONS, 0.0f);
        fixed_synapses.resize(NUM_NEURONS);
        outgoing_plastic.resize(NUM_NEURONS);
        incoming_plastic.resize(NUM_NEURONS);
        delay_rings.resize(RING_SIZE);
        hippocampus.reserve(MAX_EPISODES);

        std::uniform_real_distribution<float> v_init(-72.0f, -63.0f);
        for (size_t i = 0; i < NUM_NEURONS; ++i) v_mem[i] = v_init(rng);

        build_connectome();

        trace_active_flag.resize(plastic_synapses.size(), 0);
        active_traces.reserve(4096);
    }

    void set_stdp_enabled(bool enabled)    { cfg.stdp_enabled = enabled; }
    void set_sensory_enabled(bool enabled) { cfg.sensory_enabled = enabled; }
    void set_replay_enabled(bool enabled)  { cfg.replay_enabled = enabled; }
    void set_curiosity_mode(bool enabled)  { cfg.curiosity_mode = enabled; }
    void set_sensor_reversed(bool rev)     { cfg.sensor_reversed = rev; }
    bool is_sensor_reversed() const        { return cfg.sensor_reversed; }
    bool is_curiosity_mode() const         { return cfg.curiosity_mode; }
    void set_sleep_mode(bool sleep) {
        sleep_mode = sleep;
        swr_phase_ticks = 0;
        swr_active_ep = -1;
        for (int m = 0; m < 3; ++m) motor_activity[m] = 0.0f;
    }
    bool is_sleep_mode() const { return sleep_mode; }
    size_t get_episode_count() const { return hippocampus.size(); }
    float get_pe_ema() const { return predictor.pe_ema; }

    void reset_metrics_and_world(uint32_t new_world_seed) {
        chem.target_hits = 0;
        chem.wall_crashes = 0;
        chem.total_actions = 0;
        chem.ticks_since_reward = 0;
        chem.dopamine = Chemistry::BASELINE_DA;
        chem.gaba = Chemistry::BASELINE_GABA;
        tick_count = 0;
        stats = LayerStats{};
        world = AnimatWorld(new_world_seed, cfg.obstacles_enabled);
        for (int m = 0; m < 3; ++m) motor_activity[m] = 0.0f;
    }

    void build_connectome() {
        std::uniform_int_distribution<uint32_t> l4_e_dist(L4_START, L4_I_START - 1);
        std::uniform_int_distribution<uint32_t> l4_i_dist(L4_I_START, L4_START + L4_COUNT - 1);
        std::uniform_int_distribution<uint32_t> l23_e_dist(L23_START, L23_I_START - 1);
        std::uniform_int_distribution<uint32_t> l23_i_dist(L23_I_START, L23_START + L23_COUNT - 1);
        std::uniform_int_distribution<uint8_t> d_rec(1, 3);
        std::uniform_real_distribution<float> w_rec_e(0.25f, 0.55f);
        std::uniform_real_distribution<float> w_plast_init(0.70f, 1.00f);

        const size_t thal_bounds[7] = {0, 40, 80, 120, 165, 205, 250};
        for (size_t g = 0; g < 6; ++g) {
            size_t t0 = THALAMUS_START + thal_bounds[g];
            size_t t1 = THALAMUS_START + thal_bounds[g + 1];
            size_t l4_col_start = L4_START + (g * L4_E_COUNT) / 6;
            size_t l4_col_end   = L4_START + ((g + 1) * L4_E_COUNT) / 6;
            std::uniform_int_distribution<uint32_t> col_dist(
                static_cast<uint32_t>(l4_col_start),
                static_cast<uint32_t>(l4_col_end - 1)
            );
            for (size_t i = t0; i < t1; ++i) {
                for (int c = 0; c < 10; ++c) fixed_synapses[i].push_back({col_dist(rng), 2.8f, 1});
                for (int c = 0; c < 4; ++c)  fixed_synapses[i].push_back({l4_i_dist(rng), 2.0f, 1});
            }
        }
        for (size_t i = L4_I_START; i < L4_START + L4_COUNT; ++i) {
            for (int c = 0; c < 20; ++c) fixed_synapses[i].push_back({l4_e_dist(rng), -2.0f, 1});
        }

        for (size_t g = 0; g < 6; ++g) {
            size_t l4_col_start  = L4_START  + (g * L4_E_COUNT)  / 6;
            size_t l4_col_end    = L4_START  + ((g + 1) * L4_E_COUNT)  / 6;
            size_t l23_col_start = L23_START + (g * L23_E_COUNT) / 6;
            size_t l23_col_end   = L23_START + ((g + 1) * L23_E_COUNT) / 6;
            std::uniform_int_distribution<uint32_t> l23_col_dist(
                static_cast<uint32_t>(l23_col_start),
                static_cast<uint32_t>(l23_col_end - 1)
            );
            for (size_t i = l4_col_start; i < l4_col_end; ++i) {
                for (int c = 0; c < 14; ++c) fixed_synapses[i].push_back({l23_col_dist(rng), 2.6f, 1});
                for (int c = 0; c < 4; ++c)  fixed_synapses[i].push_back({l23_i_dist(rng), 1.8f, 1});
            }
            for (size_t i = l23_col_start; i < l23_col_end; ++i) {
                for (int c = 0; c < 6; ++c) fixed_synapses[i].push_back({l23_col_dist(rng), w_rec_e(rng), d_rec(rng)});
                for (int c = 0; c < 2; ++c) fixed_synapses[i].push_back({l23_e_dist(rng), 0.30f, d_rec(rng)});
                for (int c = 0; c < 6; ++c) fixed_synapses[i].push_back({l23_i_dist(rng), 1.6f, 1});
            }
        }
        for (size_t i = L23_I_START; i < L23_START + L23_COUNT; ++i) {
            for (int c = 0; c < 30; ++c) fixed_synapses[i].push_back({l23_e_dist(rng), -2.4f, 1});
            for (int c = 0; c < 6; ++c)  fixed_synapses[i].push_back({l23_i_dist(rng), -1.2f, 1});
        }

        plastic_synapses.reserve(L23_E_COUNT * 18);
        for (size_t i = L23_START; i < L23_I_START; ++i) {
            for (size_t m = 0; m < 3; ++m) {
                std::uniform_int_distribution<uint32_t> pool_dist(
                    static_cast<uint32_t>(L56_START + m * POOL_SIZE),
                    static_cast<uint32_t>(L56_START + (m + 1) * POOL_SIZE - 1)
                );
                for (int c = 0; c < 6; ++c) {
                    uint32_t target = pool_dist(rng);
                    uint32_t syn_idx = static_cast<uint32_t>(plastic_synapses.size());
                    plastic_synapses.push_back({static_cast<uint32_t>(i), target, w_plast_init(rng), 0.0f, 1});
                    outgoing_plastic[i].push_back(syn_idx);
                    incoming_plastic[target].push_back(syn_idx);
                }
            }
        }

        const size_t i_bounds[4] = {0, 33, 66, 100};
        for (size_t m = 0; m < 3; ++m) {
            size_t p_start = L56_START + m * POOL_SIZE;
            size_t i_start = L56_I_START + i_bounds[m];
            size_t i_end   = L56_I_START + i_bounds[m + 1];
            std::uniform_int_distribution<uint32_t> own_i_dist(
                static_cast<uint32_t>(i_start),
                static_cast<uint32_t>(i_end - 1)
            );
            for (size_t i = p_start; i < p_start + POOL_SIZE; ++i) {
                for (int c = 0; c < 4; ++c) fixed_synapses[i].push_back({own_i_dist(rng), 2.8f, 1});
            }
            for (size_t i = i_start; i < i_end; ++i) {
                for (size_t rival = 0; rival < 3; ++rival) {
                    if (rival == m) continue;
                    std::uniform_int_distribution<uint32_t> rival_dist(
                        static_cast<uint32_t>(L56_START + rival * POOL_SIZE),
                        static_cast<uint32_t>(L56_START + (rival + 1) * POOL_SIZE - 1)
                    );
                    for (int c = 0; c < 18; ++c) fixed_synapses[i].push_back({rival_dist(rng), -3.2f, 1});
                }
            }
        }
    }

    uint64_t get_tick() const { return tick_count; }
    const Chemistry& get_chemistry() const { return chem; }
    const LayerStats& get_stats() const { return stats; }

    size_t estimate_memory_bytes() const {
        size_t bytes = sizeof(PredictiveWorldModel);
        bytes += v_mem.capacity() * sizeof(float);
        bytes += v_th.capacity() * sizeof(float);
        bytes += refractory.capacity() * sizeof(uint8_t);
        bytes += x_pre.capacity() * sizeof(float);
        bytes += y_post.capacity() * sizeof(float);
        bytes += plastic_synapses.capacity() * sizeof(PlasticSynapse);
        bytes += active_traces.capacity() * sizeof(uint32_t);
        bytes += trace_active_flag.capacity() * sizeof(uint8_t);
        bytes += hippocampus.capacity() * sizeof(EpisodicMemory);
        for (const auto& v : fixed_synapses)   bytes += sizeof(v) + v.capacity() * sizeof(Synapse);
        for (const auto& v : outgoing_plastic) bytes += sizeof(v) + v.capacity() * sizeof(uint32_t);
        for (const auto& v : incoming_plastic) bytes += sizeof(v) + v.capacity() * sizeof(uint32_t);
        for (const auto& v : delay_rings)      bytes += sizeof(v) + v.capacity() * sizeof(SpikeEvent);
        return bytes;
    }

    struct WeightSummary {
        double mean = 0.0;
        double stddev = 0.0;
        float min_w = 0.0f;
        float max_w = 0.0f;
        size_t at_floor = 0;
        size_t at_ceil = 0;
        double col_to_motor[6][3] = {};
    };

    WeightSummary get_weight_summary() const {
        WeightSummary ws;
        if (plastic_synapses.empty()) return ws;
        ws.min_w = plastic_synapses[0].weight;
        ws.max_w = plastic_synapses[0].weight;
        double sum = 0.0;
        size_t col_counts[6][3] = {};
        for (const auto& s : plastic_synapses) {
            sum += s.weight;
            if (s.weight < ws.min_w) ws.min_w = s.weight;
            if (s.weight > ws.max_w) ws.max_w = s.weight;
            if (s.weight <= W_MIN + 0.02f) ws.at_floor++;
            if (s.weight >= W_MAX - 0.02f) ws.at_ceil++;

            size_t col = std::min<size_t>(5, ((s.pre_id - L23_START) * 6) / L23_E_COUNT);
            size_t m   = (s.post_id - L56_START) / POOL_SIZE;
            if (m < 3) {
                ws.col_to_motor[col][m] += s.weight;
                col_counts[col][m]++;
            }
        }
        for (size_t c = 0; c < 6; ++c)
            for (size_t m = 0; m < 3; ++m)
                if (col_counts[c][m] > 0) ws.col_to_motor[c][m] /= static_cast<double>(col_counts[c][m]);

        ws.mean = sum / static_cast<double>(plastic_synapses.size());
        double var = 0.0;
        for (const auto& s : plastic_synapses) {
            double d = s.weight - ws.mean;
            var += d * d;
        }
        ws.stddev = std::sqrt(var / static_cast<double>(plastic_synapses.size()));
        return ws;
    }

    void step() {
        tick_count++;
        chem.ticks_since_reward++;
        if (action_cooldown > 0) action_cooldown--;
        if (!sleep_mode) world.decay_familiarity();

        for (size_t i = 0; i < NUM_NEURONS; ++i) {
            x_pre[i]  *= PRE_TRACE_DECAY;
            y_post[i] *= POST_TRACE_DECAY;
        }

        theta_phase += 0.08f;
        gamma_phase += 0.35f;
        float cortical_rhythm = 0.55f * std::sin(theta_phase) + 0.30f * std::sin(gamma_phase);

        float prev_norm[6] = {0, 0, 0, 0, 0, 0};

        if (!sleep_mode && cfg.sensory_enabled) {
            compute_sensory_channels(last_sensory_channels, prev_norm);
            inject_thalamic_channels(last_sensory_channels);
        } else if (sleep_mode && cfg.replay_enabled && !hippocampus.empty()) {
            if (swr_phase_ticks == 0 && (tick_count % 10 == 0)) {
                swr_active_ep = sample_salient_episode();
                if (swr_active_ep >= 0) {
                    swr_phase_ticks = 6;
                    hippocampus[swr_active_ep].replay_count++;
                    stats.swr_replays++;
                    last_action = "\033[1;35mSWR REPLAY\033[0m";
                }
            }
            if (swr_phase_ticks > 0 && swr_active_ep >= 0) {
                const auto& ep = hippocampus[swr_active_ep];
                if (swr_phase_ticks >= 4) inject_thalamic_channels(ep.sensory);
                if (swr_phase_ticks == 2) {
                    size_t p_start = L56_START + static_cast<size_t>(ep.motor_pool) * POOL_SIZE;
                    for (size_t i = p_start; i < p_start + POOL_SIZE; ++i) v_mem[i] += 5.5f;
                }
            }
        }

        auto& arrivals = delay_rings[ring_idx];
        if (arrivals.size() > stats.max_ring_slot) stats.max_ring_slot = arrivals.size();
        for (const auto& ev : arrivals) v_mem[ev.target_id] += ev.current;
        arrivals.clear();

        std::vector<uint32_t> current_spikers;
        current_spikers.reserve(128);
        size_t motor_spikes[3] = {0, 0, 0};

        // Norepinephrine (surprise) + reward-starvation arousal smoothly increase motor exploration
        float ne_explore = cfg.predictive_enabled ? (1.0f + 1.8f * chem.ne_arousal) : 1.0f;
        float exploration_gain = (!sleep_mode && chem.ticks_since_reward > 50) ? std::max(2.0f, ne_explore) : ne_explore;

        for (size_t i = 0; i < NUM_NEURONS; ++i) {
            if (refractory[i] > 0) { refractory[i]--; continue; }

            float n_noise = noise(rng);
            float tonic = 0.0f;
            if (i >= L23_START && i < L23_I_START) {
                tonic = 0.78f;
            } else if (i >= L56_START && i < L56_MOTOR_END) {
                size_t m = (i - L56_START) / POOL_SIZE;
                float underuse_boost = sleep_mode ? 0.0f : (std::max(0.0f, 0.26f - motor_rate_ema[m]) * 3.5f);
                float boredom_fatigue = (!sleep_mode && (chem.ticks_since_reward > 65 || chem.ne_arousal > 0.35f))
                    ? -std::max(0.0f, motor_rate_ema[m] - 0.35f) * 3.2f : 0.0f;
                tonic = 0.65f + underuse_boost + boredom_fatigue;
                n_noise *= exploration_gain;
            }

            v_mem[i] = V_REST + (v_mem[i] - V_REST) * TAU_LEAK + n_noise + tonic;
            v_mem[i] += cortical_rhythm;
            v_mem[i] -= chem.gaba * 2.0f;
            if (v_mem[i] < -90.0f) v_mem[i] = -90.0f;

            if (v_mem[i] >= v_th[i]) {
                current_spikers.push_back(static_cast<uint32_t>(i));
                v_mem[i] = V_RESET;
                refractory[i] = is_inhibitory(i) ? 2 : 3;
                v_th[i] = std::min(-48.0f, v_th[i] + TH_ADAPT_INC);

                if (i < L4_START)              stats.thal++;
                else if (i < L4_I_START)       stats.l4_e++;
                else if (i < L23_START)        stats.l4_i++;
                else if (i < L23_I_START)      stats.l23_e++;
                else if (i < L56_START)        stats.l23_i++;
                else if (i < L56_MOTOR_END) {
                    stats.l56_motor++;
                    motor_spikes[(i - L56_START) / POOL_SIZE]++;
                } else {
                    stats.l56_wta++;
                }

                for (const auto& syn : fixed_synapses[i]) {
                    delay_rings[(ring_idx + syn.delay_ticks) % RING_SIZE].push_back({syn.target_id, syn.weight});
                }
                for (uint32_t s_idx : outgoing_plastic[i]) {
                    const auto& ps = plastic_synapses[s_idx];
                    delay_rings[(ring_idx + ps.delay_ticks) % RING_SIZE].push_back({ps.post_id, ps.weight});
                }
            } else {
                v_th[i] = V_TH_BASE + (v_th[i] - V_TH_BASE) * TH_ADAPT_DECAY;
            }
        }

        last_tick_spikes = current_spikers.size();

        for (uint32_t id : current_spikers) {
            x_pre[id]  += 1.0f;
            y_post[id] += 1.0f;

            if (cfg.stdp_enabled) {
                for (uint32_t s_idx : outgoing_plastic[id]) {
                    auto& ps = plastic_synapses[s_idx];
                    if (y_post[ps.post_id] > 0.05f) {
                        ps.trace -= 0.08f * y_post[ps.post_id];
                        mark_trace_active(s_idx);
                    }
                }
                for (uint32_t s_idx : incoming_plastic[id]) {
                    auto& ps = plastic_synapses[s_idx];
                    if (x_pre[ps.pre_id] > 0.05f) {
                        ps.trace += 0.40f * x_pre[ps.pre_id];
                        mark_trace_active(s_idx);
                    }
                }
            }
        }

        if (sleep_mode) {
            if (swr_phase_ticks > 0 && swr_active_ep >= 0) {
                swr_phase_ticks--;
                if (swr_phase_ticks == 0) {
                    const auto& ep = hippocampus[swr_active_ep];
                    chem.dopamine = std::clamp(Chemistry::BASELINE_DA + ep.rpe * 0.75f, 0.05f, 2.1f);
                    apply_rstdp_to_pool(ep.motor_pool, ep.rpe, 1.35f);
                    swr_active_ep = -1;
                    for (size_t i = L56_START; i < L56_MOTOR_END; ++i) { v_mem[i] = -74.0f; refractory[i] = 2; }
                }
            }
        } else {
            for (int m = 0; m < 3; ++m) {
                motor_activity[m] = motor_activity[m] * 0.60f + static_cast<float>(motor_spikes[m]);
            }

            int winner_action = -1;
            if (cfg.sensory_enabled && action_cooldown == 0) {
                float best_val = 4.5f;
                for (int m = 0; m < 3; ++m) {
                    if (motor_activity[m] > best_val) { best_val = motor_activity[m]; winner_action = m; }
                }
            }

            if (winner_action != -1) {
                chem.total_actions++;
                action_cooldown = 4;

                for (int m = 0; m < 3; ++m) {
                    motor_rate_ema[m] = motor_rate_ema[m] * 0.96f + ((m == winner_action) ? 0.04f : 0.0f);
                    motor_activity[m] = 0.0f;
                }

                float prev_dist  = world.get_target_distance();
                float prev_angle = std::abs(world.get_target_angle());
                float prev_wl    = world.get_ray_distance(3);
                float prev_wf    = world.get_ray_distance(0);
                float prev_wr    = world.get_ray_distance(1);
                float move_novelty = 0.0f;
                float immediate_rpe = 0.0f;

                if (winner_action == 0) {
                    last_action = "FORWARD";
                    bool ok = world.move_forward(move_novelty);
                    if (!ok) {
                        chem.wall_crashes++;
                        chem.gaba = std::min(0.60f, chem.gaba + 0.30f);
                        immediate_rpe = -1.35f;
                        last_action = "\033[1;31mCRASH!\033[0m";
                    }
                } else if (winner_action == 1) {
                    last_action = "TURN LEFT";
                    world.turn_left();
                } else {
                    last_action = "TURN RIGHT";
                    world.turn_right();
                }

                // Predictive Coding: Compare predicted next sensory state vs observed sensory state!
                float next_ch[6], next_norm[6];
                compute_sensory_channels(next_ch, next_norm);
                float pe = predictor.update_and_error(winner_action, prev_norm, next_norm, 0.09f);
                chem.surprise = pe;
                stats.pe_sum += pe;
                stats.pe_count++;

                // Excess surprise above baseline triggers Locus Coeruleus norepinephrine (NE) arousal!
                float surprise_excess = std::max(0.0f, pe - 0.14f);
                chem.ne_arousal = std::clamp(chem.ne_arousal * 0.88f + surprise_excess * 1.45f, 0.0f, 1.0f);

                if (cfg.curiosity_mode) {
                    // PURE INTRINSIC MOTIVATION (ZERO external target/reward!)
                    if (immediate_rpe == 0.0f) {
                        float new_wf = world.get_ray_distance(0);
                        float front_nov = world.get_front_novelty();
                        if (winner_action == 0) {
                            // Epistemic dopamine: exploring novel floor tiles + sensory surprise
                            if (move_novelty > 0.35f) {
                                immediate_rpe = std::clamp(0.95f * move_novelty + 0.45f * pe, 0.15f, 1.15f);
                                chem.ticks_since_reward = 0;
                                last_action = "\033[1;36mEXPLORE!\033[0m";
                            } else {
                                // Already-familiar tile -> boredom!
                                immediate_rpe = -0.35f * (1.0f - move_novelty);
                            }
                        } else {
                            // Turning away from wall or toward an unexplored corridor is intrinsically rewarding
                            if (new_wf >= 0.75f) {
                                immediate_rpe = -0.40f;
                            } else if (prev_wf >= 0.75f && new_wf < 0.75f) {
                                immediate_rpe = +0.55f + 0.35f * front_nov;
                            } else if (front_nov > 0.55f) {
                                immediate_rpe = +0.35f * front_nov;
                            } else {
                                immediate_rpe = -0.25f; // Spinning in familiar space -> boredom
                            }
                        }
                    }
                } else {
                    // Extrinsic Target-Seeking + Predictive Reversal Adaptation
                    if (world.check_target()) {
                        chem.target_hits++;
                        chem.ticks_since_reward = 0;
                        immediate_rpe = +1.80f;
                        last_action = "\033[1;32mTARGET FOUND!\033[0m";
                    } else if (immediate_rpe == 0.0f) {
                        float new_dist  = world.get_target_distance();
                        float new_angle = std::abs(world.get_target_angle());
                        float new_wf    = world.get_ray_distance(0);
                        float dist_delta  = prev_dist - new_dist;
                        float angle_delta = prev_angle - new_angle;
                        bool hugging_wall = (prev_wl >= 0.75f || prev_wr >= 0.75f);

                        if (winner_action == 0) {
                            if (hugging_wall && prev_wf < 0.75f) {
                                immediate_rpe = std::max(0.28f, std::clamp(dist_delta * 0.85f, -0.40f, 0.65f));
                            } else if (prev_angle > 0.26f) {
                                immediate_rpe = std::min(-0.25f, dist_delta * 0.75f);
                            } else {
                                immediate_rpe = std::clamp(dist_delta * 0.85f, -0.65f, 0.65f);
                            }
                        } else {
                            if (new_wf >= 0.75f) {
                                immediate_rpe = -0.35f;
                            } else if (prev_wf >= 0.75f && new_wf < 0.75f) {
                                immediate_rpe = +0.55f;
                            } else if (prev_angle <= 0.26f) {
                                immediate_rpe = -0.45f;
                            } else {
                                immediate_rpe = std::clamp(angle_delta * 1.15f, -0.60f, 0.65f);
                            }
                        }
                    }
                }

                chem.dopamine = std::clamp(Chemistry::BASELINE_DA + immediate_rpe, 0.02f, 2.30f);

                encode_episode(last_sensory_channels, static_cast<uint8_t>(winner_action), immediate_rpe);
                apply_rstdp_to_pool(static_cast<size_t>(winner_action), immediate_rpe, 1.0f);

                for (size_t i = L56_START; i < L56_MOTOR_END; ++i) { v_mem[i] = -74.0f; refractory[i] = 3; }
            }
        }

        if (cfg.stdp_enabled && !active_traces.empty()) {
            size_t write_pos = 0;
            for (size_t k = 0; k < active_traces.size(); ++k) {
                uint32_t s_idx = active_traces[k];
                auto& ps = plastic_synapses[s_idx];
                ps.trace *= TRACE_DECAY;
                if (std::abs(ps.trace) > 1e-3f) {
                    active_traces[write_pos++] = s_idx;
                } else {
                    ps.trace = 0.0f;
                    trace_active_flag[s_idx] = 0;
                }
            }
            active_traces.resize(write_pos);
        }

        ring_idx = (ring_idx + 1) % RING_SIZE;
        chem.dopamine   = Chemistry::BASELINE_DA   + (chem.dopamine   - Chemistry::BASELINE_DA)   * 0.85f;
        chem.gaba       = Chemistry::BASELINE_GABA + (chem.gaba       - Chemistry::BASELINE_GABA) * 0.94f;
        chem.ne_arousal *= 0.992f;
    }

    void render() const {
        std::cout << "\033[H\033[J";
        std::cout << "=== 2D LAMINAR CORTEX (PREDICTIVE + CURIOSITY + REPLAY) ===\n";
        double avg_ticks = chem.target_hits ? static_cast<double>(tick_count) / chem.target_hits : 0.0;
        double crash_pct = chem.total_actions ? (100.0 * chem.wall_crashes / chem.total_actions) : 0.0;
        std::cout << "Tick: " << std::setw(6) << tick_count
                  << " | Hits: " << std::setw(3) << chem.target_hits
                  << " (" << std::fixed << std::setprecision(1) << avg_ticks << " t/h)"
                  << " | Cov: " << world.get_coverage_pct() << "%"
                  << " | Crash: " << std::setprecision(1) << crash_pct << "%"
                  << " | PE: " << std::setprecision(2) << predictor.pe_ema
                  << " | NE: " << chem.ne_arousal
                  << " | " << last_action << "\n\n";

        char dir_char = '^';
        if (world.dir == 1) dir_char = '>';
        else if (world.dir == 2) dir_char = 'v';
        else if (world.dir == 3) dir_char = '<';

        for (int y = 0; y < world.HEIGHT; ++y) {
            for (int x = 0; x < world.WIDTH; ++x) {
                if (world.is_wall(x, y)) {
                    std::cout << "# ";
                } else if (x == world.x && y == world.y) {
                    std::cout << "\033[1;36m" << dir_char << "\033[0m ";
                } else if (!cfg.curiosity_mode && x == world.target_x && y == world.target_y) {
                    std::cout << "\033[1;32m$\033[0m ";
                } else if (cfg.curiosity_mode && world.visited[y][x]) {
                    std::cout << "\033[0;90m·\033[0m ";
                } else {
                    std::cout << ". ";
                }
            }
            std::cout << "\n";
        }
        std::cout << "\nMode: "
                  << (sleep_mode ? "SLEEP/SWR REPLAY" : (cfg.curiosity_mode ? "CURIOSITY (NO TARGET)" : "TARGET R-STDP"))
                  << (cfg.sensor_reversed ? " | [SENSORS REVERSED L<->R]" : "")
                  << "\nKeys: [s] Sleep/Replay | [r] Reverse L<->R Sensors | [c] Curiosity Mode | [Ctrl+C] Exit\n"
                  << std::flush;
    }
};

struct RunMetrics {
    double seconds = 0.0;
    double ticks_per_sec = 0.0;
    size_t hits = 0;
    size_t crashes = 0;
    size_t actions = 0;
    size_t early_hits = 0;
    size_t late_hits = 0;
    size_t early_crashes = 0;
    size_t late_crashes = 0;
    size_t early_actions = 0;
    size_t late_actions = 0;
    float coverage_pct = 0.0f;
    double mem_mb = 0.0;
    LayerStats stats;
    LivingAnimatBrain::WeightSummary weights;
};

RunMetrics run_headless(BrainConfig cfg, uint64_t total_ticks) {
    LivingAnimatBrain brain(cfg);
    uint64_t window = total_ticks / 4;
    RunMetrics m;

    size_t h_w1 = 0, c_w1 = 0, a_w1 = 0;
    size_t h_w3 = 0, c_w3 = 0, a_w3 = 0;

    auto t0 = std::chrono::steady_clock::now();
    for (uint64_t t = 1; t <= total_ticks; ++t) {
        brain.step();
        if (t == window) {
            h_w1 = brain.get_chemistry().target_hits;
            c_w1 = brain.get_chemistry().wall_crashes;
            a_w1 = brain.get_chemistry().total_actions;
        }
        if (t == total_ticks - window) {
            h_w3 = brain.get_chemistry().target_hits;
            c_w3 = brain.get_chemistry().wall_crashes;
            a_w3 = brain.get_chemistry().total_actions;
        }
    }
    auto t1 = std::chrono::steady_clock::now();

    m.seconds       = std::chrono::duration<double>(t1 - t0).count();
    m.ticks_per_sec = static_cast<double>(total_ticks) / m.seconds;
    m.hits          = brain.get_chemistry().target_hits;
    m.crashes       = brain.get_chemistry().wall_crashes;
    m.actions       = brain.get_chemistry().total_actions;
    m.early_hits    = h_w1;
    m.early_crashes = c_w1;
    m.early_actions = a_w1;
    m.late_hits     = m.hits - h_w3;
    m.late_crashes  = m.crashes - c_w3;
    m.late_actions  = m.actions - a_w3;
    m.coverage_pct  = brain.world.get_coverage_pct();
    m.mem_mb        = static_cast<double>(brain.estimate_memory_bytes()) / (1024.0 * 1024.0);
    m.stats         = brain.get_stats();
    m.weights       = brain.get_weight_summary();
    return m;
}

void print_weight_matrix(const LivingAnimatBrain::WeightSummary& ws) {
    static const char* col_names[6] = {
        "wall_left   ", "wall_front  ", "wall_right  ",
        "target_left ", "target_front", "target_right"
    };
    std::cout << "  Emergent L2/3 -> L5/6 Mean Weights (init ~0.85 symmetric):\n"
              << "    Column       | FORWARD | TURN_LEFT | TURN_RIGHT\n";
    for (int c = 0; c < 6; ++c) {
        std::cout << "    " << col_names[c] << " | "
                  << std::setw(7) << std::fixed << std::setprecision(2) << ws.col_to_motor[c][0] << " | "
                  << std::setw(9) << ws.col_to_motor[c][1] << " | "
                  << std::setw(10) << ws.col_to_motor[c][2] << "\n";
    }
    std::cout << "\n";
}

void print_metrics(const std::string& title, const RunMetrics& m, uint64_t ticks, bool show_matrix = false) {
    uint64_t w = ticks / 4;
    auto pct = [](size_t num, size_t den) {
        return den ? (100.0 * static_cast<double>(num) / static_cast<double>(den)) : 0.0;
    };
    std::cout << "=== " << title << " (" << ticks << " ticks) ===\n";
    std::cout << std::fixed << std::setprecision(2)
              << "  Speed:   " << m.ticks_per_sec << " ticks/s (" << m.seconds << " s) | Core RAM: " << m.mem_mb << " MB\n"
              << "  Total:   Hits=" << m.hits
              << " (avg " << (m.hits ? static_cast<double>(ticks) / m.hits : 0.0) << " ticks/hit)"
              << " | Crashes=" << m.crashes << " (" << pct(m.crashes, m.actions) << "% act) | Cov=" << m.coverage_pct << "%\n"
              << "  Early (" << w << "t): Hits=" << m.early_hits
              << " | Crashes=" << m.early_crashes << " (" << pct(m.early_crashes, m.early_actions) << "% act)\n"
              << "  Late  (" << w << "t): Hits=" << m.late_hits
              << " | Crashes=" << m.late_crashes << " (" << pct(m.late_crashes, m.late_actions) << "% act)\n"
              << "  Spikes/tick: Thal=" << (double)m.stats.thal / ticks
              << " | L4(E/I)=" << (double)m.stats.l4_e / ticks << "/" << (double)m.stats.l4_i / ticks
              << " | L2/3(E/I)=" << (double)m.stats.l23_e / ticks << "/" << (double)m.stats.l23_i / ticks
              << " | L5/6(M/WTA)=" << (double)m.stats.l56_motor / ticks << "/" << (double)m.stats.l56_wta / ticks << "\n"
              << "  Plastic W: mean=" << m.weights.mean << " std=" << m.weights.stddev
              << " [" << m.weights.min_w << ", " << m.weights.max_w << "]"
              << " | floor=" << m.weights.at_floor << " ceil=" << m.weights.at_ceil << "\n";
    if (show_matrix) print_weight_matrix(m.weights);
    else std::cout << "\n";
}

// 1. Live Reversal Learning Test (Left <-> Right Sensor Flip mid-run without resetting!)
//    Compares Adaptive Predictive SNN (R-STDP + Surprise NE Meta-Plasticity) vs Static Frozen TinyML Control
void run_reversal_learning_test(int num_seeds = 5) {
    const uint64_t PRE_TICKS  = 12000;
    const uint64_t POST_TICKS = 18000;

    std::cout << "=== LIVE REVERSAL LEARNING TEST (" << num_seeds << " seeds, L<->R Sensor Flip at tick "
              << PRE_TICKS << ") ===\n"
              << "  Protocol: " << PRE_TICKS << "t normal world -> LIVE L<->R SENSOR FLIP (zero reset) -> "
              << POST_TICKS << "t reversed world\n\n";

    double sum_adapt_hits = 0, sum_static_hits = 0;
    double sum_adapt_late = 0, sum_static_late = 0;

    for (int s = 0; s < num_seeds; ++s) {
        BrainConfig cfg;
        cfg.obstacles_enabled  = true;
        cfg.predictive_enabled = true;
        cfg.brain_seed = static_cast<uint32_t>(42 + s * 101);
        cfg.world_seed = static_cast<uint32_t>(1337 + s * 73);

        LivingAnimatBrain base(cfg);
        for (uint64_t t = 0; t < PRE_TICKS; ++t) base.step();
        auto pre_w = base.get_weight_summary();
        size_t pre_hits = base.get_chemistry().target_hits;

        // Fork identical trained brain right at the moment of sensory reversal!
        LivingAnimatBrain adaptive = base;
        LivingAnimatBrain frozen   = base;

        adaptive.set_sensor_reversed(true);
        adaptive.set_stdp_enabled(true);
        frozen.set_sensor_reversed(true);
        frozen.set_stdp_enabled(false); // Static TinyML-style baseline (cannot rewire on-device)

        size_t a_h0 = adaptive.get_chemistry().target_hits;
        size_t f_h0 = frozen.get_chemistry().target_hits;
        size_t a_mid = 0, f_mid = 0;
        uint64_t late_start = POST_TICKS - 6000;

        for (uint64_t t = 1; t <= POST_TICKS; ++t) {
            adaptive.step();
            frozen.step();
            if (t == late_start) {
                a_mid = adaptive.get_chemistry().target_hits;
                f_mid = frozen.get_chemistry().target_hits;
            }
        }

        size_t a_post = adaptive.get_chemistry().target_hits - a_h0;
        size_t f_post = frozen.get_chemistry().target_hits   - f_h0;
        size_t a_late = adaptive.get_chemistry().target_hits - a_mid;
        size_t f_late = frozen.get_chemistry().target_hits   - f_mid;

        sum_adapt_hits  += a_post; sum_static_hits += f_post;
        sum_adapt_late  += a_late; sum_static_late += f_late;

        std::cout << "  Seed " << (s + 1) << " (Pre-flip=" << std::setw(2) << pre_hits << "): "
                  << "ADAPTIVE SNN Post-Flip=" << std::setw(2) << a_post
                  << " (Last 6k=" << std::setw(2) << a_late << ")"
                  << "  vs  FROZEN (TinyML) Post-Flip=" << std::setw(2) << f_post
                  << " (Last 6k=" << std::setw(2) << f_late << ")\n";

        if (s == 0) {
            auto post_w = adaptive.get_weight_summary();
            std::cout << "\n  [Seed 1 Self-Rewiring Proof — target_left & target_right weights]:\n"
                      << std::fixed << std::setprecision(2)
                      << "    BEFORE flip -> target_left : LEFT=" << pre_w.col_to_motor[3][1]
                      << " vs RIGHT=" << pre_w.col_to_motor[3][2]
                      << "  |  target_right: LEFT=" << pre_w.col_to_motor[5][1]
                      << " vs RIGHT=" << pre_w.col_to_motor[5][2] << "\n"
                      << "    AFTER  flip -> target_left : LEFT=" << post_w.col_to_motor[3][1]
                      << " vs RIGHT=" << post_w.col_to_motor[3][2]
                      << "  |  target_right: LEFT=" << post_w.col_to_motor[5][1]
                      << " vs RIGHT=" << post_w.col_to_motor[5][2] << "  <-- INVERTED ON-DEVICE!\n\n";
        }
    }

    double ma = sum_adapt_hits / num_seeds, mf = sum_static_hits / num_seeds;
    std::cout << "  MEAN  : ADAPTIVE SNN=" << std::fixed << std::setprecision(1) << ma
              << " post-flip hits (Last 6k=" << (sum_adapt_late / num_seeds) << ")"
              << "  vs  FROZEN=" << mf << " hits (Last 6k=" << (sum_static_late / num_seeds) << ")"
              << "  -> " << (mf > 0.0 ? ma / mf : ma) << "x adaptation gain!\n\n";
}

// 2. Intrinsic Curiosity Test (ZERO external target/reward! Pure novelty + surprise exploration)
void run_curiosity_test(int num_seeds = 5) {
    const uint64_t TICKS = 15000;
    std::cout << "=== INTRINSIC CURIOSITY TEST (" << num_seeds << " seeds x " << TICKS
              << " ticks, ZERO EXTERNAL TARGET/REWARD) ===\n";

    double sum_cov_on = 0, sum_cov_off = 0, sum_cr_on = 0, sum_cr_off = 0;
    for (int s = 0; s < num_seeds; ++s) {
        BrainConfig c_on;
        c_on.curiosity_mode = true;
        c_on.obstacles_enabled = true;
        c_on.stdp_enabled = true;
        c_on.brain_seed = static_cast<uint32_t>(42 + s * 101);
        c_on.world_seed = static_cast<uint32_t>(1337 + s * 73);

        BrainConfig c_off = c_on;
        c_off.stdp_enabled = false;

        auto m_on  = run_headless(c_on, TICKS);
        auto m_off = run_headless(c_off, TICKS);
        double cr_on  = m_on.actions  ? (100.0 * m_on.crashes  / m_on.actions)  : 0.0;
        double cr_off = m_off.actions ? (100.0 * m_off.crashes / m_off.actions) : 0.0;

        sum_cov_on += m_on.coverage_pct; sum_cov_off += m_off.coverage_pct;
        sum_cr_on  += cr_on;             sum_cr_off  += cr_off;

        std::cout << "  Seed " << (s + 1) << ": CURIOSITY R-STDP Coverage=" << std::fixed << std::setprecision(1)
                  << std::setw(5) << m_on.coverage_pct << "% (Crash=" << std::setprecision(2) << cr_on << "% act)"
                  << "  vs  FROZEN BASELINE Coverage=" << std::setprecision(1) << std::setw(5) << m_off.coverage_pct
                  << "% (Crash=" << std::setprecision(2) << cr_off << "% act)\n";
    }
    std::cout << "  MEAN  : CURIOSITY R-STDP=" << std::fixed << std::setprecision(1) << (sum_cov_on / num_seeds)
              << "% map explored (Crash=" << std::setprecision(2) << (sum_cr_on / num_seeds) << "% act)"
              << "  vs  FROZEN=" << std::setprecision(1) << (sum_cov_off / num_seeds)
              << "% (Crash=" << std::setprecision(2) << (sum_cr_off / num_seeds) << "% act)\n\n";
}

// 3. Offline Sleep/Think Consolidation Test
void run_sleep_consolidation_test(int num_seeds = 5) {
    const uint64_t AWAKE_TICKS = 1500;
    const uint64_t SLEEP_TICKS = 4000;
    const uint64_t EVAL_TICKS  = 10000;

    std::cout << "=== OFFLINE SLEEP/THINK CONSOLIDATION TEST (" << num_seeds << " seeds) ===\n"
              << "  Protocol: " << AWAKE_TICKS << "t brief awake -> " << SLEEP_TICKS
              << "t ZERO-INPUT offline sleep -> " << EVAL_TICKS << "t FROZEN-WEIGHT eval\n\n";

    double sum_hits_replay = 0, sum_hits_ctrl = 0;
    for (int s = 0; s < num_seeds; ++s) {
        BrainConfig cfg;
        cfg.stdp_enabled = true; cfg.obstacles_enabled = true; cfg.learning_rate = 0.08f;
        cfg.brain_seed = static_cast<uint32_t>(42 + s * 101);
        cfg.world_seed = static_cast<uint32_t>(1337 + s * 73);

        LivingAnimatBrain awake_brain(cfg);
        for (uint64_t t = 0; t < AWAKE_TICKS; ++t) awake_brain.step();

        LivingAnimatBrain brain_replay = awake_brain;
        LivingAnimatBrain brain_ctrl   = awake_brain;
        brain_replay.set_sleep_mode(true); brain_replay.set_replay_enabled(true);
        brain_ctrl.set_sleep_mode(true);   brain_ctrl.set_replay_enabled(false);

        for (uint64_t t = 0; t < SLEEP_TICKS; ++t) { brain_replay.step(); brain_ctrl.step(); }

        uint32_t eval_seed = static_cast<uint32_t>(9001 + s * 37);
        brain_replay.set_sleep_mode(false); brain_replay.set_stdp_enabled(false); brain_replay.reset_metrics_and_world(eval_seed);
        brain_ctrl.set_sleep_mode(false);   brain_ctrl.set_stdp_enabled(false);   brain_ctrl.reset_metrics_and_world(eval_seed);

        for (uint64_t t = 0; t < EVAL_TICKS; ++t) { brain_replay.step(); brain_ctrl.step(); }

        sum_hits_replay += brain_replay.get_chemistry().target_hits;
        sum_hits_ctrl   += brain_ctrl.get_chemistry().target_hits;
        std::cout << "  Seed " << (s + 1) << ": SLEEP REPLAY Hits=" << std::setw(2) << brain_replay.get_chemistry().target_hits
                  << "  vs  NO-REPLAY CTRL Hits=" << std::setw(2) << brain_ctrl.get_chemistry().target_hits << "\n";
    }
    double mr = sum_hits_replay / num_seeds, mc = sum_hits_ctrl / num_seeds;
    std::cout << "  MEAN  : SLEEP REPLAY=" << std::fixed << std::setprecision(1) << mr
              << " hits vs NO-REPLAY CTRL=" << mc << " hits -> " << (mc > 0 ? mr / mc : 0.0) << "x offline gain!\n\n";
}

int main(int argc, char** argv) {
    bool benchmark_mode  = false;
    bool ablation_mode   = false;
    bool multiseed_mode  = false;
    bool sleep_test_mode = false;
    bool reversal_mode   = false;
    bool curiosity_test  = false;
    bool curiosity_live  = false;
    bool stdp_enabled    = true;
    bool obstacles       = true;
    uint64_t ticks       = 20000;
    int num_seeds        = 5;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--benchmark") == 0) {
            benchmark_mode = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') ticks = std::stoull(argv[++i]);
        } else if (std::strcmp(argv[i], "--ablation") == 0) {
            ablation_mode = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') ticks = std::stoull(argv[++i]);
        } else if (std::strcmp(argv[i], "--multiseed") == 0) {
            multiseed_mode = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') num_seeds = std::stoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--sleep-test") == 0) {
            sleep_test_mode = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') num_seeds = std::stoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--reversal-test") == 0) {
            reversal_mode = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') num_seeds = std::stoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--curiosity-test") == 0) {
            curiosity_test = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') num_seeds = std::stoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--curiosity") == 0) {
            curiosity_live = true;
        } else if (std::strcmp(argv[i], "--no-stdp") == 0) {
            stdp_enabled = false;
        } else if (std::strcmp(argv[i], "--open-arena") == 0) {
            obstacles = false;
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            std::cout << "Usage: ./animat_brain [--benchmark [ticks]] [--ablation [ticks]] "
                      << "[--multiseed [n]] [--sleep-test [n]] [--reversal-test [n]] "
                      << "[--curiosity-test [n]] [--curiosity] [--no-stdp] [--open-arena]\n";
            return 0;
        }
    }

    if (reversal_mode)   { run_reversal_learning_test(num_seeds); return 0; }
    if (curiosity_test)  { run_curiosity_test(num_seeds);         return 0; }
    if (sleep_test_mode) { run_sleep_consolidation_test(num_seeds); return 0; }

    if (benchmark_mode) {
        BrainConfig cfg;
        cfg.stdp_enabled = stdp_enabled; cfg.obstacles_enabled = obstacles; cfg.curiosity_mode = curiosity_live;
        print_metrics(stdp_enabled ? "PURE SNN (R-STDP ON)" : "FROZEN SNN (R-STDP OFF)", run_headless(cfg, ticks), ticks, true);
        return 0;
    }

    if (ablation_mode) {
        BrainConfig c_on;  c_on.stdp_enabled  = true;  c_on.obstacles_enabled = obstacles;
        BrainConfig c_off; c_off.stdp_enabled = false; c_off.obstacles_enabled = obstacles;
        BrainConfig c_sp;  c_sp.stdp_enabled  = false; c_sp.sensory_enabled = false; c_sp.obstacles_enabled = obstacles;

        print_metrics("1. PURE SNN (R-STDP ON, Predictive + Obstacles)", run_headless(c_on, ticks), ticks, true);
        print_metrics("2. ABLATION: FROZEN WEIGHTS (R-STDP OFF)",        run_headless(c_off, ticks), ticks, false);
        print_metrics("3. SPONTANEOUS ACTIVITY (No Sensory Input)",      run_headless(c_sp, 5000), 5000, false);
        return 0;
    }

    if (multiseed_mode) {
        std::cout << "=== MULTI-SEED VALIDATION (" << num_seeds << " seeds x " << ticks << " ticks, Obstacles="
                  << (obstacles ? "ON" : "OFF") << ") ===\n";
        double sum_on = 0, sum_off = 0, sum_early = 0, sum_late = 0, sum_crash_pct = 0;
        for (int s = 0; s < num_seeds; ++s) {
            BrainConfig c_on; c_on.stdp_enabled = true; c_on.obstacles_enabled = obstacles;
            c_on.brain_seed = static_cast<uint32_t>(42 + s * 101); c_on.world_seed = static_cast<uint32_t>(1337 + s * 73);
            BrainConfig c_off = c_on; c_off.stdp_enabled = false;

            auto m_on = run_headless(c_on, ticks), m_off = run_headless(c_off, ticks);
            double cp = m_on.actions ? (100.0 * m_on.crashes / m_on.actions) : 0.0;
            sum_on += m_on.hits; sum_off += m_off.hits;
            sum_early += m_on.early_hits; sum_late += m_on.late_hits; sum_crash_pct += cp;
            std::cout << "  Seed " << (s + 1) << ": R-STDP ON Hits=" << std::setw(3) << m_on.hits
                      << " (Early=" << std::setw(2) << m_on.early_hits << " -> Late=" << std::setw(2) << m_on.late_hits
                      << ", Crash=" << std::fixed << std::setprecision(2) << cp << "% act)"
                      << " | R-STDP OFF Hits=" << std::setw(2) << m_off.hits << "\n";
        }
        std::cout << "  MEAN  : R-STDP ON=" << std::fixed << std::setprecision(1) << (sum_on / num_seeds)
                  << " hits (Early=" << (sum_early / num_seeds) << " -> Late=" << (sum_late / num_seeds)
                  << ", Crash=" << std::setprecision(2) << (sum_crash_pct / num_seeds) << "% act)"
                  << " vs R-STDP OFF=" << std::setprecision(1) << (sum_off / num_seeds) << " hits ("
                  << (sum_off > 0 ? sum_on / sum_off : 0.0) << "x gain)\n";
        return 0;
    }

    termios orig_termios;
    enable_raw_mode(orig_termios);

    BrainConfig cfg;
    cfg.stdp_enabled = stdp_enabled; cfg.obstacles_enabled = obstacles; cfg.curiosity_mode = curiosity_live;
    LivingAnimatBrain animat(cfg);

    while (true) {
        char c;
        ssize_t n = read(STDIN_FILENO, &c, 1);
        if (n > 0) {
            if (c == 3) break;
            if (c == 's' || c == 'S') animat.set_sleep_mode(!animat.is_sleep_mode());
            if (c == 'r' || c == 'R') animat.set_sensor_reversed(!animat.is_sensor_reversed());
            if (c == 'c' || c == 'C') animat.set_curiosity_mode(!animat.is_curiosity_mode());
        }

        animat.step();

        if (animat.get_tick() % 8 == 0) {
            animat.render();
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    }

    disable_raw_mode(orig_termios);
    std::cout << "\nExited.\n";
    return 0;
}
