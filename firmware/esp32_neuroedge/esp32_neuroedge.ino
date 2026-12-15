// ============================================================================
// NeuroEdge (NoroUc) — ESP32-S3 / Arduino Bare-Metal SNN Firmware Sketch
// ============================================================================
// Target: ESP32-S3 (512 KB internal SRAM, optional PSRAM), STM32H7, Teensy 4.x
// Memory: 415.45 KB static SRAM (ZERO heap allocations, ZERO FPU in core)
//
// How to flash in Arduino IDE / PlatformIO:
//   1. Copy neuroedge_core.hpp alongside this .ino file (or keep repo layout).
//   2. Board: "ESP32S3 Dev Module" (240 MHz), Serial Monitor: 115200 baud.
//   3. Interactive UART commands:
//        'd' -> Toggle live RF Concept Drift (watch on-device self-rewiring!)
//        's' -> Toggle Offline Sleep / Hippocampal SWR Replay mode
//        'm' -> Print emergent L2/3 -> L5/6 synaptic weight matrix
//        'r' -> Reset cortical weights & telemetry
// ============================================================================

#include <Arduino.h>
#include "../../neuroedge_core.hpp"

using namespace neuroedge;

// Statically allocated in .bss (ZERO malloc/new; safe from stack overflow)
static NeuroEdgeCore g_brain;
static FastRng       g_env_rng(2026u);

// Optional hardware GPIO outputs for the 3 L5/6 radio power states
static constexpr int PIN_LED_ECO      = 4;
static constexpr int PIN_LED_BALANCED = 5;
static constexpr int PIN_LED_TURBO    = 6;

// Embedded 5G edge telemetry state (can be replaced directly with analogRead() / SPI / I2C sensors)
static bool     g_drift       = false;
static bool     g_sleep       = false;
static int      g_regime      = 0;
static int      g_regime_hold = 6;
static int32_t  g_queue_q8    = 38;   // Q8.8 [0..384]
static uint32_t g_decisions   = 0;
static uint32_t g_sla_ok      = 0;
static uint32_t g_watts_mw    = 0;    // Cumulative milliwatts across decisions

static void sample_regime() {
    g_regime      = static_cast<int>(g_env_rng.range_u32(0, 2));
    g_regime_hold = static_cast<int>(g_env_rng.range_u32(4, 10));
}

static void encode_sensors(q16_t ch_q16[6], int16_t norm_q8[6]) {
    bool queue_high = (g_queue_q8 > 166); // >0.65
    bool rf_jam     = (g_regime == (g_drift ? 1 : 2));

    ch_q16[0] = 0;
    ch_q16[1] = queue_high ? q16_from_milli(12500) : 0;
    ch_q16[2] = rf_jam     ? q16_from_milli(9000)  : 0;
    ch_q16[3] = (g_regime == 0) ? q16_from_milli(9500) : 0;
    ch_q16[4] = (g_regime == 1) ? q16_from_milli(9500) : 0;
    ch_q16[5] = (g_regime == 2) ? q16_from_milli(9500) : 0;

    for (int k = 0; k < 6; ++k) norm_q8[k] = ch_q16[k] ? 256 : 0;
}

static void print_weights() {
    auto wm = g_brain.get_weight_matrix();
    Serial.println("\n--- Emergent L2/3 -> L5/6 Weights (Q16.16) ---");
    static const char* names[3] = {"LowLoad ", "Band_A  ", "Band_B  "};
    for (int r = 0; r < 3; ++r) {
        int col = r + 3;
        Serial.printf("  %s | ECO=%.2f  BAL=%.2f  TURBO=%.2f\n",
                      names[r],
                      wm.col_to_motor[col][0] / 65536.0f,
                      wm.col_to_motor[col][1] / 65536.0f,
                      wm.col_to_motor[col][2] / 65536.0f);
    }
    Serial.println("----------------------------------------------\n");
}

void setup() {
    Serial.begin(115200);
    delay(400);

    pinMode(PIN_LED_ECO, OUTPUT);
    pinMode(PIN_LED_BALANCED, OUTPUT);
    pinMode(PIN_LED_TURBO, OUTPUT);

    CoreConfig cfg;
    cfg.brain_seed = 42u;
    g_brain.init(cfg);
    sample_regime();

    Serial.println("\n====================================================");
    Serial.println(" NeuroEdge Bare-Metal Q16.16 SNN — ESP32-S3 Firmware");
    Serial.println("====================================================");
    Serial.printf(" Static Core SRAM : %u bytes (%.2f KB)\n",
                  static_cast<unsigned>(sizeof(NeuroEdgeCore)),
                  sizeof(NeuroEdgeCore) / 1024.0f);
#ifdef ESP32
    Serial.printf(" Free Heap Ready  : %u bytes (Core uses 0 heap)\n", ESP.getFreeHeap());
#endif
    Serial.println(" Commands: [d] Drift | [s] Sleep/SWR | [m] Weights | [r] Reset\n");
}

void loop() {
    // Handle live interactive serial commands
    while (Serial.available() > 0) {
        char cmd = static_cast<char>(Serial.read());
        if (cmd == 'd' || cmd == 'D') {
            g_drift = !g_drift;
            g_decisions = g_sla_ok = g_watts_mw = 0;
            Serial.printf("\n[EVENT] RF Concept Drift: %s\n", g_drift ? "ACTIVE (Band A jammed, Band B offloaded)" : "NORMAL");
        } else if (cmd == 's' || cmd == 'S') {
            g_sleep = !g_sleep;
            g_brain.set_sleep_mode(g_sleep);
            Serial.printf("\n[MODE] %s\n", g_sleep ? "OFFLINE SLEEP / SWR REPLAY" : "AWAKE REAL-TIME CONTROL");
        } else if (cmd == 'm' || cmd == 'M') {
            print_weights();
        } else if (cmd == 'r' || cmd == 'R') {
            CoreConfig cfg;
            g_brain.init(cfg);
            g_decisions = g_sla_ok = g_watts_mw = 0;
            g_drift = g_sleep = false;
            Serial.println("\n[RESET] Brain weights re-initialized symmetrically.\n");
        }
    }

    uint32_t t0 = micros();
    q16_t sens_q16[6];
    int16_t sens_norm[6];

    if (g_sleep) {
        g_brain.step(nullptr, nullptr);
    } else {
        encode_sensors(sens_q16, sens_norm);
        int act = g_brain.step(sens_q16, sens_norm);

        if (act != -1) {
            static constexpr uint16_t POWER_MW[3] = {400, 1800, 4500};
            static constexpr int32_t  CAP_Q8[3]   = {67, 154, 294}; // 0.26, 0.60, 1.15

            // Drive physical GPIO status LEDs / radio power pins
            digitalWrite(PIN_LED_ECO,      act == 0 ? HIGH : LOW);
            digitalWrite(PIN_LED_BALANCED, act == 1 ? HIGH : LOW);
            digitalWrite(PIN_LED_TURBO,    act == 2 ? HIGH : LOW);

            int32_t arr_q8 = (g_regime == 0) ? 51 : (g_regime == 1 ? (g_drift ? 236 : 128) : (g_drift ? 123 : 243));
            int opt = (g_queue_q8 > 184) ? 2 : (g_regime == 0 ? 0 : (g_drift ? (g_regime == 1 ? 2 : 1) : g_regime));

            g_queue_q8 = g_queue_q8 + arr_q8 - CAP_Q8[act];
            if (g_queue_q8 < 0) g_queue_q8 = 0;

            g_decisions++;
            g_watts_mw += POWER_MW[act];

            bool fault = false, good = false;
            q16_t rpe = 0;
            if (g_queue_q8 > 200 || arr_q8 > CAP_Q8[act] + 38) {
                fault = true;
                rpe = q16_from_milli(-1150);
                if (g_queue_q8 > 307) g_queue_q8 = 307;
            } else {
                g_sla_ok++;
                if (act > opt) {
                    rpe = q16_from_milli(-750);
                } else {
                    good = true;
                    rpe = q16_from_milli(950);
                }
            }

            if (--g_regime_hold <= 0) sample_regime();

            q16_t next_q16[6];
            int16_t next_norm[6];
            encode_sensors(next_q16, next_norm);
            g_brain.observe_outcome(act, next_norm, rpe, fault, good);
        }
    }
    uint32_t dt_us = micros() - t0;

    // Periodic UART telemetry (every 500 ticks)
    const auto& tm = g_brain.telemetry();
    if (tm.ticks % 500u == 0u) {
        float sla = g_decisions ? (100.0f * g_sla_ok / g_decisions) : 100.0f;
        float avg_w = g_decisions ? (g_watts_mw / (1000.0f * g_decisions)) : 0.0f;
        Serial.printf("tick=%lu | mode=%s | SLA=%.1f%% | P=%.2fW | PE=%.2f | NE=%.2f | SWR=%lu | dt=%luus\n",
                      static_cast<unsigned long>(tm.ticks),
                      g_sleep ? "SLEEP" : (g_drift ? "DRIFT" : "NORM "),
                      sla, avg_w,
                      g_brain.pe_ema_q16() / 65536.0f,
                      tm.ne_arousal_q16 / 65536.0f,
                      static_cast<unsigned long>(tm.swr_replays),
                      static_cast<unsigned long>(dt_us));
    }
}
