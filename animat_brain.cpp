#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <thread>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <termios.h>
#include <unistd.h>
#include <fcntl.h>

struct Synapse {
    uint32_t target_id;
    float weight;
    float trace;
    uint8_t delay_ticks;
};

struct Chemistry {
    float dopamine = 0.5f;
    float gaba = 0.15f;
    size_t target_hits = 0;
    size_t wall_crashes = 0;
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
    const int WIDTH = 22;
    const int HEIGHT = 14;

    int x = 11, y = 7;
    int dir = 0; // 0: Up, 1: Right, 2: Down, 3: Left
    int target_x = 4, target_y = 3;

    std::mt19937 rng;

    AnimatWorld() : rng(1337) { spawn_target(); }

    void spawn_target() {
        std::uniform_int_distribution<int> distX(2, WIDTH - 3);
        std::uniform_int_distribution<int> distY(2, HEIGHT - 3);
        do {
            target_x = distX(rng);
            target_y = distY(rng);
        } while (target_x == x && target_y == y);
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

    void turn_left() { dir = (dir + 3) % 4; }
    void turn_right() { dir = (dir + 1) % 4; }

    bool check_target() {
        if (x == target_x && y == target_y) {
            spawn_target();
            return true;
        }
        return false;
    }

    float get_ray_distance(int offset_dir) {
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
        return std::max(0.0f, 1.0f - (float)dist / 8.0f);
    }

    float get_target_angle() {
        float dx = target_x - x;
        float dy = target_y - y;
        float angle = std::atan2(dy, dx);
        float heading = dir * (M_PI / 2.0f) - (M_PI / 2.0f);
        float diff = angle - heading;
        while (diff > M_PI) diff -= 2 * M_PI;
        while (diff < -M_PI) diff += 2 * M_PI;
        return diff / M_PI;
    }
};

class LivingAnimatBrain {
private:
    const size_t NUM_NEURONS    = 2000;
    const size_t THALAMUS_START = 0;
    const size_t THALAMUS_COUNT = 250;
    const size_t L4_START       = 250;
    const size_t L4_COUNT       = 350;
    const size_t L23_START      = 600;
    const size_t L23_COUNT      = 1000;
    const size_t L56_START      = 1600;
    const size_t L56_COUNT      = 400;
    const size_t POOL_SIZE      = 24;

    const float V_REST   = -70.0f;
    const float V_RESET  = -72.0f;
    const float TAU_LEAK = 0.88f;

    std::vector<float> v_mem;
    std::vector<float> v_th;
    std::vector<uint8_t> refractory;
    std::vector<std::vector<Synapse>> connections;
    std::vector<int64_t> last_spike_time;

    std::vector<std::vector<uint32_t>> delay_rings;
    size_t ring_idx = 0;

    Chemistry chem;
    uint64_t tick_count = 0;
    int escape_ticks = 0;
    size_t escape_pool = 0;

    float theta_phase = 0.0f;
    float gamma_phase = 0.0f;

    std::mt19937 rng;
    std::normal_distribution<float> noise;

public:
    AnimatWorld world;
    std::string last_action = "WAIT";

    LivingAnimatBrain() : rng(42), noise(0.0f, 0.70f) {
        v_mem.resize(NUM_NEURONS, V_REST);
        v_th.resize(NUM_NEURONS, -61.0f);
        refractory.resize(NUM_NEURONS, 0);
        last_spike_time.resize(NUM_NEURONS, -200);
        connections.resize(NUM_NEURONS);
        delay_rings.resize(16);

        std::uniform_int_distribution<uint32_t> l4_dist(L4_START, L4_START + L4_COUNT - 1);
        std::uniform_int_distribution<uint32_t> l23_dist(L23_START, L23_START + L23_COUNT - 1);
        std::uniform_int_distribution<uint32_t> l56_dist(L56_START, L56_START + 3 * POOL_SIZE - 1);
        std::uniform_real_distribution<float> w_init(0.40f, 0.70f);
        std::uniform_int_distribution<uint8_t> d_dist(1, 3);

        for (size_t i = THALAMUS_START; i < THALAMUS_START + THALAMUS_COUNT; ++i) {
            for (int c = 0; c < 12; ++c) {
                connections[i].push_back({l4_dist(rng), 1.8f, 0.0f, 1});
            }
        }

        for (size_t i = L4_START; i < L4_START + L4_COUNT; ++i) {
            for (int c = 0; c < 14; ++c) {
                connections[i].push_back({l23_dist(rng), 1.6f, 0.0f, 2});
            }
        }

        for (size_t i = L23_START; i < L23_START + L23_COUNT; ++i) {
            for (int c = 0; c < 16; ++c) {
                connections[i].push_back({l23_dist(rng), w_init(rng), 0.0f, d_dist(rng)});
            }
            for (int c = 0; c < 10; ++c) {
                connections[i].push_back({l56_dist(rng), 0.65f, 0.0f, 2});
            }
        }
    }

    uint64_t get_tick() const { return tick_count; }

    void step() {
        tick_count++;
        chem.ticks_since_reward++;
        std::vector<uint32_t> current_spikers;

        theta_phase += 0.08f;
        gamma_phase += 0.35f;
        float cortical_rhythm = 0.5f * std::sin(theta_phase) + 0.25f * std::sin(gamma_phase);

        float wall_left = world.get_ray_distance(3);
        float wall_front = world.get_ray_distance(0);
        float wall_right = world.get_ray_distance(1);
        float target_angle = world.get_target_angle();

        for (size_t i = 0; i < 50; ++i) v_mem[THALAMUS_START + i] += wall_left * 15.0f;
        for (size_t i = 50; i < 100; ++i) v_mem[THALAMUS_START + i] += wall_front * 18.0f;
        for (size_t i = 100; i < 150; ++i) v_mem[THALAMUS_START + i] += wall_right * 15.0f;

        size_t fwd_p  = L56_START;
        size_t left_p = L56_START + POOL_SIZE;
        size_t rgt_p  = L56_START + 2 * POOL_SIZE;

        if (chem.ticks_since_reward > 0 && chem.ticks_since_reward % 140 == 0) {
            escape_ticks = 16;
            std::uniform_int_distribution<int> choice(0, 2);
            int c = choice(rng);
            escape_pool = (c == 0) ? fwd_p : ((c == 1) ? left_p : rgt_p);
        }

        if (escape_ticks > 0) {
            escape_ticks--;
            size_t drive_p = (wall_front > 0.6f) ? ((wall_left < wall_right) ? left_p : rgt_p) : escape_pool;
            for (size_t k = 0; k < POOL_SIZE; ++k) v_mem[drive_p + k] += 5.0f;
        } else if (wall_front > 0.6f && std::abs(target_angle) > 0.25f) {
            size_t turn_p = (wall_left < wall_right) ? left_p : rgt_p;
            for (size_t k = 0; k < POOL_SIZE; ++k) v_mem[turn_p + k] += 4.2f;
        } else {
            if (target_angle < -0.26f) {
                for (size_t k = 0; k < POOL_SIZE; ++k) v_mem[left_p + k] += std::max(3.6f, std::abs(target_angle) * 4.2f);
            } else if (target_angle > 0.26f) {
                for (size_t k = 0; k < POOL_SIZE; ++k) v_mem[rgt_p + k] += std::max(3.6f, target_angle * 4.2f);
            } else {
                for (size_t k = 0; k < POOL_SIZE; ++k) v_mem[fwd_p + k] += 4.4f;
            }
        }

        float hunger_dopamine_target = (chem.ticks_since_reward > 80) ? 0.30f : 0.50f;

        auto& arrivals = delay_rings[ring_idx];
        for (uint32_t target : arrivals) {
            v_mem[target] += 2.2f;
        }
        arrivals.clear();

        std::vector<size_t> motor_spikes(3, 0);

        for (size_t i = 0; i < NUM_NEURONS; ++i) {
            if (refractory[i] > 0) {
                refractory[i]--;
                continue;
            }

            v_mem[i] = V_REST + (v_mem[i] - V_REST) * TAU_LEAK + noise(rng);
            v_mem[i] += cortical_rhythm;
            v_mem[i] -= chem.gaba * 2.0f;

            if (v_mem[i] >= v_th[i]) {
                current_spikers.push_back(i);
                v_mem[i] = V_RESET;
                refractory[i] = 3;
                v_th[i] += 1.8f;

                if (i >= L56_START && i < L56_START + 3 * POOL_SIZE) {
                    size_t m_idx = (i - L56_START) / POOL_SIZE;
                    motor_spikes[m_idx]++;
                }

                for (auto& syn : connections[i]) {
                    if (syn.weight > 0.30f) {
                        size_t slot = (ring_idx + syn.delay_ticks) % 16;
                        delay_rings[slot].push_back(syn.target_id);
                    }
                }
            } else {
                v_th[i] = -61.0f + (v_th[i] - (-61.0f)) * 0.98f;
            }
        }

        int winner_action = -1;
        size_t max_m = 2;
        for (int m = 0; m < 3; ++m) {
            if (motor_spikes[m] > max_m) {
                max_m = motor_spikes[m];
                winner_action = m;
            }
        }

        if (winner_action != -1) {
            if (winner_action == 0) {
                last_action = "FORWARD";
                bool ok = world.move_forward();
                if (!ok) {
                    chem.dopamine = 0.1f;
                    chem.gaba = 0.4f;
                    chem.wall_crashes++;
                    last_action = "\033[1;31mCRASH!\033[0m";
                    for (size_t k = 0; k < POOL_SIZE; ++k) {
                        v_mem[fwd_p + k] = -82.0f;
                        refractory[fwd_p + k] = 10;
                    }
                }
            } else if (winner_action == 1) {
                last_action = "TURN LEFT";
                world.turn_left();
            } else if (winner_action == 2) {
                last_action = "TURN RIGHT";
                world.turn_right();
            }

            if (world.check_target()) {
                chem.dopamine = 2.2f;
                chem.target_hits++;
                chem.ticks_since_reward = 0;
                escape_ticks = 0;
                last_action = "\033[1;32mTARGET FOUND!\033[0m";
            }

            for (size_t m = 0; m < 3; ++m) {
                size_t p = L56_START + m * POOL_SIZE;
                for (size_t k = 0; k < POOL_SIZE; ++k) {
                    v_mem[p + k] = -75.0f;
                    refractory[p + k] = 4;
                }
            }
        }

        for (uint32_t pre : current_spikers) {
            last_spike_time[pre] = tick_count;

            for (auto& syn : connections[pre]) {
                uint32_t post = syn.target_id;
                int64_t post_last = last_spike_time[post];

                if (post_last > 0) {
                    int64_t dt = (int64_t)tick_count - post_last;
                    if (dt > 0 && dt <= 70) {
                        syn.trace += 0.15f * std::exp(-((float)dt / 25.0f));
                    }
                }

                if (syn.trace > 0.001f) {
                    float reward_signal = chem.dopamine - 0.45f;
                    if (reward_signal > 0.0f) {
                        syn.weight = std::min(3.5f, syn.weight + syn.trace * reward_signal * 0.18f);
                    } else if (reward_signal < 0.0f) {
                        syn.weight = std::max(0.15f, syn.weight + syn.trace * reward_signal * 0.12f);
                    }
                    syn.trace *= 0.95f;
                }
            }
        }

        ring_idx = (ring_idx + 1) % 16;
        chem.dopamine = hunger_dopamine_target + (chem.dopamine - hunger_dopamine_target) * 0.98f;
        chem.gaba = 0.15f + (chem.gaba - 0.15f) * 0.96f;
    }

    void render() {
        std::cout << "\033[H\033[J";
        std::cout << "=== 2D LAMINAR CORTEX ANIMAT SIMULATION ===\n";
        std::cout << "Tick: " << std::setw(6) << tick_count 
                  << " | Hits: " << chem.target_hits 
                  << " | Crashes: " << chem.wall_crashes 
                  << " | Dopa: " << std::fixed << std::setprecision(2) << chem.dopamine 
                  << " | Action: " << last_action << "\n\n";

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
        std::cout << "\nAnimat: '^, >, v, <' | Target: '$' | Wall: '#'\n";
        std::cout << "Exit: Ctrl+C\n" << std::flush;
    }
};

int main() {
    termios orig_termios;
    enable_raw_mode(orig_termios);

    LivingAnimatBrain animat;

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
