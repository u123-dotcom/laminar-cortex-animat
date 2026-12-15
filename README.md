# Laminar Cortex & NeuroEdge Bare-Metal SNN Core

A zero-dependency C++17 spiking neural network (SNN) cognitive core modeling a 2,000-neuron laminar cortex (`Thalamus → L4 → L2/3 → L5/6`) with **zero hardcoded control rules**, **three-factor R-STDP**, **predictive world modeling (`L5/6 → L4` surprise & NE meta-plasticity)**, **intrinsic zero-reward curiosity**, **live on-device reversal learning**, and **hippocampal Sharp-Wave Ripple (SWR) offline replay consolidation**.

The exact same unmodified bare-metal integer core (`neuroedge_core.hpp`, **415.45 KB static SRAM**, **0 heap**, **0 FPU**) powers **both** closed-loop robotics navigation and real-time **5G/IoT Telecom Edge Base-Station adaptive radio & power control**.

## Project Components

| File | Role | Specs |
| :--- | :--- | :--- |
| **`neuroedge_core.hpp`** | Header-only bare-metal `Q16.16` SNN core | `415.45 KB` static SRAM, **0 heap**, **0 FPU**, `-fno-exceptions -fno-rtti` |
| **`telecom_edge_poc.cpp`** | 5G/IoT Edge Base-Station Radio/Power PoC | Uses **unmodified** `neuroedge_core.hpp` under backhaul loss & RF concept drift |
| **`firmware/esp32_neuroedge/`** | Ready-to-flash ESP32-S3 / Arduino firmware | Static `.bss` allocation, GPIO radio-mode outputs, live UART `[d]/[s]/[m]/[r]` CLI |
| **`neuroedge_bench.cpp`** | Bare-metal zero-heap & 5-seed test suite | Runtime `operator new` hook (`0` allocs) + 4 cognitive benchmarks (`95.9k ticks/s`) |
| **`animat_brain.cpp`** | Interactive 2D terminal prototype (`float`) | Live `[s]` Sleep/SWR, `[r]` Reverse `L↔R` Sensors, `[c]` Curiosity toggles |

## Build & Run (Linux / macOS)

### 1. 5G Telecom Edge Node PoC (Backhaul Cut & RF Concept Drift)
```bash
g++ -O3 -std=c++17 -fno-exceptions -fno-rtti -Wall -Wextra telecom_edge_poc.cpp -o telecom_edge_poc
./telecom_edge_poc
```

### 2. Bare-Metal `Q16.16` Zero-Heap Verification Suite
```bash
g++ -O3 -std=c++17 -fno-exceptions -fno-rtti -Wall -Wextra neuroedge_bench.cpp -o neuroedge_bench
./neuroedge_bench
```

### 3. Interactive 2D Terminal Simulation (`float` reference)
```bash
g++ -O3 -std=c++17 -Wall -Wextra animat_brain.cpp -o animat_brain
./animat_brain
```

## Verified Benchmarks (Apple Silicon, `-O3 -std=c++17`)

### 1. 5G/IoT Telecom Edge Node PoC (`./telecom_edge_poc`, 5 seeds, unmodified `neuroedge_core.hpp`)
Controls 3 hardware radio power modes (`ECO 0.4W`, `BALANCED 1.8W`, `TURBO 4.5W`) from raw telemetry. At tick `12,000`, backhaul disconnects and RF co-channel interference / carrier offloading shifts abruptly (**Concept Drift**):

| Condition (5-seed mean, vs 4.50 W Always-On Turbo) | SLA Delivery | Avg Power (Energy Saved) | Optimal Policy |
| :--- | :---: | :---: | :---: |
| **Phase 1 Stabilized (Normal 5G Cell Site)** | **93.2%** | `2.13 W` (**52.7% saved**) | **92.9%** |
| **Phase 2 Post-Drift — Adaptive NeuroEdge Q16.16** | **91.4%** | **`2.17 W` (51.8% saved)** | **90.2%** |
| **Phase 2 Post-Drift — Frozen Static (TinyML)** | 64.2% | `2.31 W` (48.7% saved) | 42.3% |

- **Zero-Heap & Latency:** `415.45 KB` static SRAM · `0` heap allocations · `89,800 ticks/sec` (`11.1 µs/tick`).

### 2. Bare-Metal `Q16.16` vs Float Reference — 2D Closed-Loop Suite (`./neuroedge_bench`)

| Metric / 5-Seed Cognitive Proof | Float Reference (`animat_brain.cpp`) | **Bare-Metal `Q16.16` (`neuroedge_core.hpp`)** |
| :--- | :---: | :---: |
| **Memory Footprint** | ~2,270 KB (`2.22 MB`, heap vectors) | **`415.45 KB`** (`425,416 B`, `<512 KB` ESP32-S3) |
| **Runtime Heap Allocations** | Dynamic (`std::vector`) | **`0` allocations** (verified via `operator new` hook) |
| **Throughput (20k closed-loop)** | ~37,000 ticks/sec | **`95,890 ticks/sec`** (**2.6× faster**, `10.4 µs/tick`) |
| **Obstacle Arena Online Learning (5 seeds)** | 61.2 vs 1.6 frozen (**38.2×**) | **73.8 vs 1.4 frozen (`52.7×` gain)** |
| **Live Reversal Learning `L↔R` (5 seeds)** | 63.4 vs 6.0 frozen (**10.6×**) | **60.2 vs 5.0 frozen (`12.0×` gain)** |
| **Zero-Reward Intrinsic Curiosity (5 seeds)** | **95.4%** vs 42.4% frozen | **95.6%** vs 45.8% frozen |
| **Zero-Input Offline Sleep Replay (5 seeds)** | 19.4 vs 6.8 ctrl (**2.9×**) | **14.6 vs 3.4 ctrl (`4.3×` offline gain)** |
| **Synaptic Saturation (floor / ceil)** | `0 / 0` | **`0 / 0`** |

## License

MIT
