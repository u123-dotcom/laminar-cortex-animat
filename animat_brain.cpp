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

struct Chemistry {
    static constexpr float BASELINE_DA   = 0.50f;
    static constexpr float BASELINE_GABA = 0.15f;

    float dopamine = BASELINE_DA;
    float gaba     = BASELINE_GABA;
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

    int x = 11, y = 7;
    int dir = 0; // 0: Up, 1: Right, 2: Down, 3: Left
    int target_x = 4, target_y = 3;

    std::mt19937 rng;

    explicit AnimatWorld(uint32_t seed = 1337) : rng(seed) { spawn_target(); }

    void spawn_target() {
        std::uniform_int_distribution<int> distX(2, WIDTH - 3);
        std::uniform_int_distribution<int> distY(2, HEIGHT - 3);
        do {
            target_x = distX(rng);
            target_y = distY(rng);
        } while (std::abs(target_x - x) + std::abs(target_y - y) < 4);
    }

    bool move_forward() {
        int nx = x, ny = y;
        if (dir == 0) ny--;
        else if (dir == 1) nx++;
        else if (dir == 2) ny++;
        else if (dir == 3) nx--;

        if (nx <= 0 || nx >= WIDTH - 1 || ny <= 0 || ny >= HEIGHT - 1) {
            return false;
        }
        x = nx;
        y = ny;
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
            if (cx <= 0 || cx >= WIDTH - 1 || cy <= 0 || cy >= HEIGHT - 1) break;
        }
        return std::max(0.0f, 1.0f - static_cast<float>(dist) / 6.0f);
    }

    // Returns normalized bearing in [-1, +1]: negative = target left, 0 = ahead, positive = right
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

struct BrainConfig {
    bool stdp_enabled    = true;
    bool sensory_enabled = true;
    uint32_t brain_seed  = 42;
    uint32_t world_seed  = 1337;
};

struct LayerStats {
    uint64_t thal      = 0;
    uint64_t l4_e      = 0;
    uint64_t l4_i      = 0;
    uint64_t l23_e     = 0;
    uint64_t l23_i     = 0;
    uint64_t l56_motor = 0;
    uint64_t l56_wta   = 0;
    size_t max_ring_slot = 0;
};

class LivingAnimatBrain {
private:
    // Exact 2,000-neuron laminar cortical microcircuit (100% active & connected)
    static constexpr size_t NUM_NEURONS    = 2000;

    // Thalamus (250): 6 sensory channels covering walls & target bearing
    static constexpr size_t THALAMUS_START = 0;
    static constexpr size_t THALAMUS_COUNT = 250;
    //   [0..39]    wall_left    (40)
    //   [40..79]   wall_front   (40)
    //   [80..119]  wall_right   (40)
    //   [120..164] target_left  (45)
    //   [165..204] target_front (40)
    //   [205..249] target_right (45)

    // L4 (350): 280 Excitatory + 70 Inhibitory (Dale's law)
    static constexpr size_t L4_START       = 250;
    static constexpr size_t L4_E_COUNT     = 280;
    static constexpr size_t L4_I_START     = L4_START + L4_E_COUNT; // 530
    static constexpr size_t L4_I_COUNT     = 70;
    static constexpr size_t L4_COUNT       = L4_E_COUNT + L4_I_COUNT;

    // L2/3 (1000): 800 Excitatory + 200 Inhibitory (Dale's law)
    static constexpr size_t L23_START      = 600;
    static constexpr size_t L23_E_COUNT    = 800;
    static constexpr size_t L23_I_START    = L23_START + L23_E_COUNT; // 1400
    static constexpr size_t L23_I_COUNT    = 200;
    static constexpr size_t L23_COUNT      = L23_E_COUNT + L23_I_COUNT;

    // L5/6 (400): 3 competitive motor pools (100 each) + 100 cross-pool WTA inhibitory neurons
    static constexpr size_t L56_START      = 1600;
    static constexpr size_t POOL_SIZE      = 100;
    static constexpr size_t L56_MOTOR_END  = L56_START + 3 * POOL_SIZE; // 1900
    static constexpr size_t L56_I_START    = L56_MOTOR_END;             // 1900
    static constexpr size_t L56_I_COUNT    = 100;
    static constexpr size_t L56_COUNT      = 400;

    static constexpr size_t RING_SIZE      = 16;

    // Biophysical LIF constants
    static constexpr float V_REST          = -70.0f;
    static constexpr float V_RESET         = -72.0f;
    static constexpr float V_TH_BASE       = -60.0f;
    static constexpr float TAU_LEAK        = 0.84f;
    static constexpr float TH_ADAPT_INC    = 1.6f;
    static constexpr float TH_ADAPT_DECAY  = 0.95f;

    // Three-Factor R-STDP constants
    static constexpr float W_MIN           = 0.05f;
    static constexpr float W_MAX           = 3.20f;
    static constexpr float TRACE_DECAY     = 0.86f;
    static constexpr float PRE_TRACE_DECAY = 0.82f;
    static constexpr float POST_TRACE_DECAY= 0.82f;
    static constexpr float LEARNING_RATE   = 0.35f;

    std::vector<float> v_mem;
    std::vector<float> v_th;
    std::vector<uint8_t> refractory;
    std::vector<float> x_pre;
    std::vector<float> y_post;

    // Fixed structural synapses (Thal->L4, L4->L2/3, columnar L2/3 E/I, L5/6 lateral WTA)
    std::vector<std::vector<Synapse>> fixed_synapses;

    // Plastic R-STDP synapses (L2/3 E -> L5/6 motor pools)
    std::vector<PlasticSynapse> plastic_synapses;
    std::vector<std::vector<uint32_t>> outgoing_plastic;
    std::vector<std::vector<uint32_t>> incoming_plastic;

    // Sparse active-trace list so R-STDP stays strictly event-driven & O(active)
    std::vector<uint32_t> active_traces;
    std::vector<uint8_t> trace_active_flag;

    // Axonal delay rings storing weighted SpikeEvents
    std::vector<std::vector<SpikeEvent>> delay_rings;
    size_t ring_idx = 0;

    BrainConfig cfg;
    Chemistry chem;
    LayerStats stats;
    uint64_t tick_count = 0;

    // Motor population accumulator
    float motor_activity[3] = {0.0f, 0.0f, 0.0f};
    int action_cooldown = 0;

    // Endogenous cortical rhythms (theta + gamma)
    float theta_phase = 0.0f;
    float gamma_phase = 0.0f;

    // Homeostatic action-rate tracker (prevents motor pool collapse)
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

public:
    AnimatWorld world;
    std::string last_action = "WAIT";
    size_t last_tick_spikes = 0;

    explicit LivingAnimatBrain(BrainConfig config = {})
        : cfg(config), rng(config.brain_seed), noise(0.0f, 0.85f), world(config.world_seed) {
        v_mem.resize(NUM_NEURONS, V_REST);
        v_th.resize(NUM_NEURONS, V_TH_BASE);
        refractory.resize(NUM_NEURONS, 0);
        x_pre.resize(NUM_NEURONS, 0.0f);
        y_post.resize(NUM_NEURONS, 0.0f);
        fixed_synapses.resize(NUM_NEURONS);
        outgoing_plastic.resize(NUM_NEURONS);
        incoming_plastic.resize(NUM_NEURONS);
        delay_rings.resize(RING_SIZE);

        // Desynchronize initial membrane potentials to avoid artificial tick-1 burst avalanches
        std::uniform_real_distribution<float> v_init(-72.0f, -63.0f);
        for (size_t i = 0; i < NUM_NEURONS; ++i) {
            v_mem[i] = v_init(rng);
        }

        build_connectome();

        trace_active_flag.resize(plastic_synapses.size(), 0);
        active_traces.reserve(4096);
    }

    void build_connectome() {
        std::uniform_int_distribution<uint32_t> l4_e_dist(L4_START, L4_I_START - 1);
        std::uniform_int_distribution<uint32_t> l4_i_dist(L4_I_START, L4_START + L4_COUNT - 1);
        std::uniform_int_distribution<uint32_t> l23_e_dist(L23_START, L23_I_START - 1);
        std::uniform_int_distribution<uint32_t> l23_i_dist(L23_I_START, L23_START + L23_COUNT - 1);
        std::uniform_int_distribution<uint8_t> d_short(1, 2);
        std::uniform_int_distribution<uint8_t> d_rec(1, 3);
        std::uniform_real_distribution<float> w_rec_e(0.25f, 0.55f);
        std::uniform_real_distribution<float> w_plast_init(0.70f, 1.00f);

        // 1. Thalamus -> L4 (6 cortical sensory columns + global L4 E/I normalization)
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
                for (int c = 0; c < 10; ++c) {
                    fixed_synapses[i].push_back({col_dist(rng), 2.8f, 1});
                }
                for (int c = 0; c < 4; ++c) {
                    fixed_synapses[i].push_back({l4_i_dist(rng), 2.0f, 1});
                }
            }
        }
        // L4 GABAergic inhibition suppresses background noise and sharpens active sensory columns
        for (size_t i = L4_I_START; i < L4_START + L4_COUNT; ++i) {
            for (int c = 0; c < 20; ++c) {
                fixed_synapses[i].push_back({l4_e_dist(rng), -2.0f, 1});
            }
        }

        // 2. L4 E -> L2/3 (columnar feedforward + local recurrence + broad lateral GABA inhibition)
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
                for (int c = 0; c < 14; ++c) {
                    fixed_synapses[i].push_back({l23_col_dist(rng), 2.6f, 1});
                }
                for (int c = 0; c < 4; ++c) {
                    fixed_synapses[i].push_back({l23_i_dist(rng), 1.8f, 1});
                }
            }

            // Local intra-column recurrence keeps sensory representations sharp (avoids global smearing)
            for (size_t i = l23_col_start; i < l23_col_end; ++i) {
                for (int c = 0; c < 6; ++c) {
                    fixed_synapses[i].push_back({l23_col_dist(rng), w_rec_e(rng), d_rec(rng)});
                }
                for (int c = 0; c < 2; ++c) {
                    fixed_synapses[i].push_back({l23_e_dist(rng), 0.30f, d_rec(rng)});
                }
                for (int c = 0; c < 6; ++c) {
                    fixed_synapses[i].push_back({l23_i_dist(rng), 1.6f, 1});
                }
            }
        }

        // L2/3 GABAergic interneurons enforce sparse asynchronous irregular (AI) balance
        for (size_t i = L23_I_START; i < L23_START + L23_COUNT; ++i) {
            for (int c = 0; c < 30; ++c) {
                fixed_synapses[i].push_back({l23_e_dist(rng), -2.4f, 1});
            }
            for (int c = 0; c < 6; ++c) {
                fixed_synapses[i].push_back({l23_i_dist(rng), -1.2f, 1});
            }
        }

        // 3. Plastic R-STDP pathway: L2/3 E (800) -> L5/6 3 motor pools (3 x 100)
        // Completely symmetric random initialization across all 3 pools (ZERO initial action bias).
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
                    plastic_synapses.push_back({
                        static_cast<uint32_t>(i),
                        target,
                        w_plast_init(rng),
                        0.0f,
                        1
                    });
                    outgoing_plastic[i].push_back(syn_idx);
                    incoming_plastic[target].push_back(syn_idx);
                }
            }
        }

        // 4. L5/6 cross-pool Winner-Take-All (WTA) lateral inhibition (all 400 L5/6 neurons active)
        // Each motor pool m excites inhibitory sub-pool m, which suppresses the two rival pools.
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
                for (int c = 0; c < 4; ++c) {
                    fixed_synapses[i].push_back({own_i_dist(rng), 2.8f, 1});
                }
            }
            for (size_t i = i_start; i < i_end; ++i) {
                for (size_t rival = 0; rival < 3; ++rival) {
                    if (rival == m) continue;
                    std::uniform_int_distribution<uint32_t> rival_dist(
                        static_cast<uint32_t>(L56_START + rival * POOL_SIZE),
                        static_cast<uint32_t>(L56_START + (rival + 1) * POOL_SIZE - 1)
                    );
                    for (int c = 0; c < 18; ++c) {
                        fixed_synapses[i].push_back({rival_dist(rng), -3.2f, 1});
                    }
                }
            }
        }
    }

    uint64_t get_tick() const { return tick_count; }
    const Chemistry& get_chemistry() const { return chem; }
    const LayerStats& get_stats() const { return stats; }
    size_t get_plastic_synapse_count() const { return plastic_synapses.size(); }

    size_t estimate_memory_bytes() const {
        size_t bytes = 0;
        bytes += v_mem.capacity() * sizeof(float);
        bytes += v_th.capacity() * sizeof(float);
        bytes += refractory.capacity() * sizeof(uint8_t);
        bytes += x_pre.capacity() * sizeof(float);
        bytes += y_post.capacity() * sizeof(float);
        bytes += plastic_synapses.capacity() * sizeof(PlasticSynapse);
        bytes += active_traces.capacity() * sizeof(uint32_t);
        bytes += trace_active_flag.capacity() * sizeof(uint8_t);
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
        for (size_t c = 0; c < 6; ++c) {
            for (size_t m = 0; m < 3; ++m) {
                if (col_counts[c][m] > 0) {
                    ws.col_to_motor[c][m] /= static_cast<double>(col_counts[c][m]);
                }
            }
        }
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

        // 1. Decay pre/post STDP spike traces
        for (size_t i = 0; i < NUM_NEURONS; ++i) {
            x_pre[i]  *= PRE_TRACE_DECAY;
            y_post[i] *= POST_TRACE_DECAY;
        }

        // 2. Endogenous theta (0.08 rad/tick) + gamma (0.35 rad/tick) cortical rhythm
        theta_phase += 0.08f;
        gamma_phase += 0.35f;
        float cortical_rhythm = 0.55f * std::sin(theta_phase) + 0.30f * std::sin(gamma_phase);

        // 3. Sensory encoding into ALL 250 Thalamus neurons (ZERO direct injection into L5/6!)
        if (cfg.sensory_enabled) {
            float wall_left    = world.get_ray_distance(3);
            float wall_front   = world.get_ray_distance(0);
            float wall_right   = world.get_ray_distance(1);
            float target_angle = world.get_target_angle();

            // Imminent wall proximity channels (dist == 1 -> ray = 0.833)
            float wl_in = (wall_left  >= 0.75f) ? 8.5f : 0.0f;
            float wf_in = (wall_front >= 0.75f) ? 11.5f : 0.0f;
            float wr_in = (wall_right >= 0.75f) ? 8.5f : 0.0f;

            // Target bearing population channels (crisp angular receptive fields)
            float t_left  = (target_angle < -0.26f) ? 9.5f : 0.0f;
            float t_front = (std::abs(target_angle) <= 0.28f) ? 9.5f : 0.0f;
            float t_right = (target_angle >  0.26f) ? 9.5f : 0.0f;

            for (size_t i = 0;   i < 40;  ++i) v_mem[THALAMUS_START + i] += wl_in;
            for (size_t i = 40;  i < 80;  ++i) v_mem[THALAMUS_START + i] += wf_in;
            for (size_t i = 80;  i < 120; ++i) v_mem[THALAMUS_START + i] += wr_in;
            for (size_t i = 120; i < 165; ++i) v_mem[THALAMUS_START + i] += t_left;
            for (size_t i = 165; i < 205; ++i) v_mem[THALAMUS_START + i] += t_front;
            for (size_t i = 205; i < 250; ++i) v_mem[THALAMUS_START + i] += t_right;
        }

        // 4. Deliver weighted axonal spike events for the current delay slot
        auto& arrivals = delay_rings[ring_idx];
        if (arrivals.size() > stats.max_ring_slot) stats.max_ring_slot = arrivals.size();
        for (const auto& ev : arrivals) {
            v_mem[ev.target_id] += ev.current;
        }
        arrivals.clear();

        // 5. LIF integration & event-driven spike generation
        std::vector<uint32_t> current_spikers;
        current_spikers.reserve(128);
        size_t motor_spikes[3] = {0, 0, 0};

        // Homeostatic exploration noise increases gently if no reward arrived recently
        float exploration_gain = (chem.ticks_since_reward > 50) ? 1.6f : 1.0f;

        for (size_t i = 0; i < NUM_NEURONS; ++i) {
            if (refractory[i] > 0) {
                refractory[i]--;
                continue;
            }

            float n_noise = noise(rng);
            float tonic = 0.0f;
            if (i >= L23_START && i < L23_I_START) {
                // Sub-threshold tonic drive places L2/3 at edge of threshold for sparse spontaneous AI activity
                tonic = 0.78f;
            } else if (i >= L56_START && i < L56_MOTOR_END) {
                size_t m = (i - L56_START) / POOL_SIZE;
                float underuse_boost = std::max(0.0f, 0.22f - motor_rate_ema[m]) * 2.8f;
                tonic = 0.65f + underuse_boost;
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

                // Propagate weighted fixed spikes
                for (const auto& syn : fixed_synapses[i]) {
                    size_t slot = (ring_idx + syn.delay_ticks) % RING_SIZE;
                    delay_rings[slot].push_back({syn.target_id, syn.weight});
                }
                // Propagate weighted plastic spikes
                for (uint32_t s_idx : outgoing_plastic[i]) {
                    const auto& ps = plastic_synapses[s_idx];
                    size_t slot = (ring_idx + ps.delay_ticks) % RING_SIZE;
                    delay_rings[slot].push_back({ps.post_id, ps.weight});
                }
            } else {
                v_th[i] = V_TH_BASE + (v_th[i] - V_TH_BASE) * TH_ADAPT_DECAY;
            }
        }

        last_tick_spikes = current_spikers.size();

        // 6. Causal Pair-Based STDP Eligibility Trace Update (sparse, event-driven)
        for (uint32_t id : current_spikers) {
            x_pre[id]  += 1.0f;
            y_post[id] += 1.0f;

            if (cfg.stdp_enabled) {
                // Pre-spike after post-spike -> mild anti-causal LTD trace
                for (uint32_t s_idx : outgoing_plastic[id]) {
                    auto& ps = plastic_synapses[s_idx];
                    if (y_post[ps.post_id] > 0.05f) {
                        ps.trace -= 0.08f * y_post[ps.post_id];
                        mark_trace_active(s_idx);
                    }
                }
                // Post-spike after pre-spike -> strong CAUSAL LTP eligibility trace
                for (uint32_t s_idx : incoming_plastic[id]) {
                    auto& ps = plastic_synapses[s_idx];
                    if (x_pre[ps.pre_id] > 0.05f) {
                        ps.trace += 0.40f * x_pre[ps.pre_id];
                        mark_trace_active(s_idx);
                    }
                }
            }
        }

        // 7. Pure Cortical Motor Decoding (Winner-Take-All over L5/6 motor pools)
        for (int m = 0; m < 3; ++m) {
            motor_activity[m] = motor_activity[m] * 0.60f + static_cast<float>(motor_spikes[m]);
        }

        int winner_action = -1;
        if (cfg.sensory_enabled && action_cooldown == 0) {
            float best_val = 4.5f;
            for (int m = 0; m < 3; ++m) {
                if (motor_activity[m] > best_val) {
                    best_val = motor_activity[m];
                    winner_action = m;
                }
            }
        }

        float immediate_rpe = 0.0f;

        if (winner_action != -1) {
            chem.total_actions++;
            action_cooldown = 4;

            for (int m = 0; m < 3; ++m) {
                motor_rate_ema[m] = motor_rate_ema[m] * 0.96f + ((m == winner_action) ? 0.04f : 0.0f);
                motor_activity[m] = 0.0f;
            }

            float prev_dist  = world.get_target_distance();
            float prev_angle = std::abs(world.get_target_angle());

            if (winner_action == 0) {
                last_action = "FORWARD";
                bool ok = world.move_forward();
                if (!ok) {
                    chem.wall_crashes++;
                    chem.gaba = std::min(0.60f, chem.gaba + 0.30f);
                    immediate_rpe = -1.10f;
                    last_action = "\033[1;31mCRASH!\033[0m";
                }
            } else if (winner_action == 1) {
                last_action = "TURN LEFT";
                world.turn_left();
            } else {
                last_action = "TURN RIGHT";
                world.turn_right();
            }

            if (world.check_target()) {
                chem.target_hits++;
                chem.ticks_since_reward = 0;
                immediate_rpe = +1.80f;
                last_action = "\033[1;32mTARGET FOUND!\033[0m";
            } else if (immediate_rpe == 0.0f) {
                float new_dist  = world.get_target_distance();
                float new_angle = std::abs(world.get_target_angle());
                float dist_delta  = prev_dist - new_dist;
                float angle_delta = prev_angle - new_angle;

                if (winner_action == 0) {
                    // Reward moving closer when facing target; penalize moving forward when off-axis
                    if (prev_angle > 0.26f) {
                        immediate_rpe = std::min(-0.25f, dist_delta * 0.75f);
                    } else {
                        immediate_rpe = std::clamp(dist_delta * 0.85f, -0.65f, 0.65f);
                    }
                } else {
                    if (prev_angle <= 0.26f) {
                        immediate_rpe = -0.45f; // Already aligned with target
                    } else {
                        immediate_rpe = std::clamp(angle_delta * 1.15f, -0.60f, 0.65f);
                    }
                }
            }

            chem.dopamine = std::clamp(Chemistry::BASELINE_DA + immediate_rpe, 0.02f, 2.30f);

            // Apply crisp three-factor R-STDP immediately to the traces that caused this action!
            // Restrict credit specifically to the winning motor pool (temporal credit assignment).
            if (cfg.stdp_enabled && std::abs(immediate_rpe) > 0.01f) {
                size_t win_start = L56_START + static_cast<size_t>(winner_action) * POOL_SIZE;
                size_t win_end   = win_start + POOL_SIZE;
                for (uint32_t s_idx : active_traces) {
                    auto& ps = plastic_synapses[s_idx];
                    if (ps.post_id >= win_start && ps.post_id < win_end) {
                        float delta = LEARNING_RATE * immediate_rpe * ps.trace;
                        if (delta > 0.0f) {
                            ps.weight += delta * (W_MAX - ps.weight) / W_MAX;
                        } else {
                            ps.weight += delta * (ps.weight - W_MIN) / W_MAX;
                        }
                        ps.weight = std::clamp(ps.weight, W_MIN, W_MAX);
                    }
                    // Attenuate traces after credit assignment so the next sensory state starts clean
                    ps.trace *= 0.20f;
                }
            }

            // Post-movement motor pool refractory reset
            for (size_t i = L56_START; i < L56_MOTOR_END; ++i) {
                v_mem[i] = -74.0f;
                refractory[i] = 3;
            }
        }

        // 8. Sparse trace decay (O(active_traces), never scans idle synapses)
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

        // 9. Advance ring buffer & relax neuromodulators strictly toward neutral baselines
        ring_idx = (ring_idx + 1) % RING_SIZE;
        chem.dopamine = Chemistry::BASELINE_DA   + (chem.dopamine - Chemistry::BASELINE_DA)   * 0.85f;
        chem.gaba     = Chemistry::BASELINE_GABA + (chem.gaba     - Chemistry::BASELINE_GABA) * 0.94f;
    }

    void render() const {
        std::cout << "\033[H\033[J";
        std::cout << "=== 2D LAMINAR CORTEX ANIMAT (PURE R-STDP SNN) ===\n";
        double avg_ticks = chem.target_hits ? static_cast<double>(tick_count) / chem.target_hits : 0.0;
        double crash_pct = chem.total_actions ? (100.0 * chem.wall_crashes / chem.total_actions) : 0.0;
        std::cout << "Tick: " << std::setw(6) << tick_count
                  << " | Hits: " << std::setw(3) << chem.target_hits
                  << " (" << std::fixed << std::setprecision(1) << avg_ticks << " t/hit)"
                  << " | Crash: " << chem.wall_crashes << " (" << std::setprecision(1) << crash_pct << "% act)"
                  << " | Dopa: " << std::setprecision(2) << chem.dopamine
                  << " | Spikes: " << std::setw(3) << last_tick_spikes
                  << " | " << last_action << "\n\n";

        char dir_char = '^';
        if (world.dir == 1) dir_char = '>';
        else if (world.dir == 2) dir_char = 'v';
        else if (world.dir == 3) dir_char = '<';

        for (int y = 0; y < world.HEIGHT; ++y) {
            for (int x = 0; x < world.WIDTH; ++x) {
                if (x == 0 || x == world.WIDTH - 1 || y == 0 || y == world.HEIGHT - 1) {
                    std::cout << "# ";
                } else if (x == world.x && y == world.y) {
                    std::cout << "\033[1;36m" << dir_char << "\033[0m ";
                } else if (x == world.target_x && y == world.target_y) {
                    std::cout << "\033[1;32m$\033[0m ";
                } else {
                    std::cout << ". ";
                }
            }
            std::cout << "\n";
        }
        std::cout << "\nMode: " << (cfg.stdp_enabled ? "R-STDP ON (Pure SNN, Zero Hardcoded Guidance)" : "R-STDP OFF (Frozen Random Weights)")
                  << "\nAnimat: '^, >, v, <' | Target: '$' | Wall: '#' | Exit: Ctrl+C\n" << std::flush;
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
              << " | Crashes=" << m.crashes << " (" << pct(m.crashes, m.actions) << "% of actions, "
              << pct(m.crashes, ticks) << "% of ticks) | Actions=" << m.actions << "\n"
              << "  Early (" << w << "t): Hits=" << m.early_hits
              << " | Crashes=" << m.early_crashes << " (" << pct(m.early_crashes, m.early_actions) << "% act)\n"
              << "  Late  (" << w << "t): Hits=" << m.late_hits
              << " | Crashes=" << m.late_crashes << " (" << pct(m.late_crashes, m.late_actions) << "% act)\n"
              << "  Spikes/tick: Thal=" << (double)m.stats.thal / ticks
              << " | L4(E/I)=" << (double)m.stats.l4_e / ticks << "/" << (double)m.stats.l4_i / ticks
              << " | L2/3(E/I)=" << (double)m.stats.l23_e / ticks << "/" << (double)m.stats.l23_i / ticks
              << " | L5/6(M/WTA)=" << (double)m.stats.l56_motor / ticks << "/" << (double)m.stats.l56_wta / ticks
              << " | MaxRing=" << m.stats.max_ring_slot << "\n"
              << "  Plastic W: mean=" << m.weights.mean << " std=" << m.weights.stddev
              << " [" << m.weights.min_w << ", " << m.weights.max_w << "]"
              << " | floor=" << m.weights.at_floor << " ceil=" << m.weights.at_ceil << "\n";
    if (show_matrix) {
        print_weight_matrix(m.weights);
    } else {
        std::cout << "\n";
    }
}

int main(int argc, char** argv) {
    bool benchmark_mode = false;
    bool ablation_mode  = false;
    bool multiseed_mode = false;
    bool stdp_enabled   = true;
    uint64_t ticks      = 20000;
    int num_seeds       = 5;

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
        } else if (std::strcmp(argv[i], "--no-stdp") == 0) {
            stdp_enabled = false;
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            std::cout << "Usage: ./animat_brain [--benchmark [ticks]] [--ablation [ticks]] [--multiseed [n]] [--no-stdp]\n";
            return 0;
        }
    }

    if (benchmark_mode) {
        BrainConfig cfg;
        cfg.stdp_enabled = stdp_enabled;
        auto m = run_headless(cfg, ticks);
        print_metrics(stdp_enabled ? "PURE SNN (R-STDP ON)" : "FROZEN SNN (R-STDP OFF)", m, ticks, true);
        return 0;
    }

    if (ablation_mode) {
        BrainConfig c_on;  c_on.stdp_enabled  = true;  c_on.sensory_enabled  = true;
        BrainConfig c_off; c_off.stdp_enabled = false; c_off.sensory_enabled = true;
        BrainConfig c_sp;  c_sp.stdp_enabled  = false; c_sp.sensory_enabled  = false;

        print_metrics("1. PURE SNN (R-STDP ON, Zero Hardcoded Rules)", run_headless(c_on, ticks), ticks, true);
        print_metrics("2. ABLATION: FROZEN WEIGHTS (R-STDP OFF)",       run_headless(c_off, ticks), ticks, false);
        print_metrics("3. SPONTANEOUS ACTIVITY (No Sensory Input)",     run_headless(c_sp, 5000), 5000, false);
        return 0;
    }

    if (multiseed_mode) {
        std::cout << "=== MULTI-SEED VALIDATION (" << num_seeds << " seeds x " << ticks << " ticks) ===\n";
        double sum_on = 0, sum_off = 0, sum_early = 0, sum_late = 0, sum_crash_pct = 0;
        for (int s = 0; s < num_seeds; ++s) {
            BrainConfig c_on{true,  true, static_cast<uint32_t>(42 + s * 101), static_cast<uint32_t>(1337 + s * 73)};
            BrainConfig c_off{false, true, static_cast<uint32_t>(42 + s * 101), static_cast<uint32_t>(1337 + s * 73)};
            auto m_on  = run_headless(c_on, ticks);
            auto m_off = run_headless(c_off, ticks);
            double cp = m_on.actions ? (100.0 * m_on.crashes / m_on.actions) : 0.0;
            sum_on += m_on.hits; sum_off += m_off.hits;
            sum_early += m_on.early_hits; sum_late += m_on.late_hits;
            sum_crash_pct += cp;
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
    cfg.stdp_enabled = stdp_enabled;
    LivingAnimatBrain animat(cfg);

    while (true) {
        char c;
        ssize_t n = read(STDIN_FILENO, &c, 1);
        if (n > 0 && c == 3) break;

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
