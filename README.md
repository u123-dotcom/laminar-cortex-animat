# Laminar Cortex 2D Animat & NeuroEdge Bare-Metal SNN Core

A zero-dependency C++17 spiking neural network (SNN) engine modeling a 2,000-neuron laminar cortical microcircuit (`Thalamus → L4 → L2/3 → L5/6`) with **zero hardcoded navigation rules**, **three-factor R-STDP**, **predictive world modeling (`L5/6 → L4` surprise & NE meta-plasticity)**, **intrinsic zero-reward curiosity**, **live on-device reversal learning**, and **hippocampal Sharp-Wave Ripple (SWR) offline replay consolidation**.

Includes **two complete implementations**:
1. **`neuroedge_core.hpp`** — Production-ready, header-only **bare-metal `Q16.16` fixed-point** engine (`415.45 KB` static SRAM, **0 heap allocations**, **0 FPU ops**, compiles with `-fno-exceptions -fno-rtti` for ESP32-S3 / ARM Cortex-M, **~95,900 ticks/sec**).
2. **`animat_brain.cpp`** — Interactive single-file terminal simulation & floating-point reference (`~2.2 MB` RAM, live `[s]` Sleep/Replay, `[r]` Reverse `L↔R` Sensors, `[c]` Curiosity toggles).

## Architecture (2,000 Neurons — 100% Active & Connected)

| Layer / Module | Size | Composition | Role |
| :--- | :---: | :--- | :--- |
| **Thalamus** | 250 | 6 sensory channels | Population encoding of `wall_left/front/right` (120) and `target` / `novelty` channels (130) |
| **L4** | 350 | 280 E / 70 I | Columnar sensory integration with local GABAergic contrast normalization |
| **L2/3** | 1,000 | 800 E / 200 I | Recurrent cortical microcircuit with Dale's law E/I balance & theta/gamma rhythms |
| **L5/6** | 400 | 3×100 Motor / 100 I | Competitive motor pools (`FORWARD`, `TURN_LEFT`, `TURN_RIGHT`) + cross-pool WTA inhibition |
| **Predictive World Model** | 126 w | Local `L5/6 → L4` delta rule | Predicts next sensory state; Prediction Error (PE) drives Locus Coeruleus NE meta-plasticity |
| **Hippocampus (CA3/CA1)** | 128 engrams | Salience-prioritized ring | Stores surprising episodes and drives offline SWR replay when sensory input is cut |

## Build & Run (Linux / macOS)

### 1. Bare-Metal `Q16.16` Zero-Heap Verification Suite (`neuroedge_core.hpp`)
```bash
g++ -O3 -std=c++17 -fno-exceptions -fno-rtti -Wall -Wextra neuroedge_bench.cpp -o neuroedge_bench
./neuroedge_bench
```

### 2. Interactive Terminal Simulation & Float Reference (`animat_brain.cpp`)
```bash
g++ -O3 -std=c++17 -Wall -Wextra animat_brain.cpp -o animat_brain

# Interactive 2D terminal simulation
# Keys: [s] Sleep/Replay | [r] Reverse L<->R Sensors | [c] Curiosity Mode | [Ctrl+C] Exit
./animat_brain

# Individual 5-seed scientific benchmarks
./animat_brain --reversal-test 5
./animat_brain --curiosity-test 5
./animat_brain --sleep-test 5
./animat_brain --multiseed 5
```

## Verified Benchmarks: Bare-Metal `Q16.16` vs Float Reference (Apple Silicon, `-O3`)

| Metric / 5-Seed Cognitive Proof | Float Reference (`animat_brain.cpp`) | **Bare-Metal `Q16.16` (`neuroedge_core.hpp`)** |
| :--- | :---: | :---: |
| **Static Memory Footprint** | ~2,270 KB (`2.22 MB`, heap vectors) | **`415.45 KB`** (`425,416 B` — fits ESP32-S3 512 KB SRAM) |
| **Runtime Heap Allocations** | Dynamic (`std::vector`) | **`0` allocations** (verified via global `operator new` hook) |
| **Arithmetic / MCU Flags** | IEEE-754 `float`, `std::sin/exp` | **100% Integer `Q16.16` + Sine LUT** (`-fno-exceptions -fno-rtti`) |
| **Throughput (20k closed-loop)** | ~37,000 ticks/sec | **`95,890 ticks/sec`** (**2.6× faster**, `10.4 µs/tick`) |
| **Obstacle Arena Online Learning (5 seeds)** | 61.2 vs 1.6 frozen (**38.2×**) | **73.8 vs 1.4 frozen (`52.7×` gain)** |
| **Live Reversal Learning `L↔R` (5 seeds)** | 63.4 vs 6.0 frozen (**10.6×**) | **60.2 vs 5.0 frozen (`12.0×` gain)** |
| **Zero-Reward Intrinsic Curiosity (5 seeds)** | **95.4%** vs 42.4% frozen | **95.6%** vs 45.8% frozen |
| **Zero-Input Offline Sleep Replay (5 seeds)** | 19.4 vs 6.8 ctrl (**2.9×**) | **14.6 vs 3.4 ctrl (`4.3×` offline gain)** |
| **Synaptic Saturation (floor / ceil)** | `0 / 0` | **`0 / 0`** |

## License

MIT
