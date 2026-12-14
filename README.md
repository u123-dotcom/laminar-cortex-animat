# Laminar Cortex 2D Animat

A single-file, zero-dependency C++17 spiking neural network (SNN) core driving an autonomous 2D animat in an obstacle-filled closed-loop environment—with **zero hardcoded navigation rules**, **pure on-device three-factor R-STDP**, and **hippocampal Sharp-Wave Ripple (SWR) offline replay consolidation** (learning while "thinking/sleeping" with zero external sensory input).

## Architecture (2,000 Neurons — 100% Active & Connected)

| Layer / Module | Neurons | Composition | Role |
| :--- | :---: | :--- | :--- |
| **Thalamus** | 250 | 6 sensory channels | Population encoding of `wall_left/front/right` (120) and `target_left/front/right` (130) |
| **L4** | 350 | 280 E / 70 I | Columnar sensory integration with local GABAergic contrast normalization |
| **L2/3** | 1,000 | 800 E / 200 I | Recurrent cortical microcircuit with Dale's law E/I balance & theta/gamma rhythms |
| **L5/6** | 400 | 3×100 Motor / 100 I | Competitive motor pools (`FORWARD`, `TURN_LEFT`, `TURN_RIGHT`) + cross-pool WTA inhibition |
| **Hippocampus (CA3/CA1)** | 128 engrams | Salience-prioritized ring | Encodes high-surprise experiences and drives offline SWR reactivation through the cortex |

### Key Biophysical Mechanisms
- **Weighted Axonal Delay Rings:** 16-slot circular spike queues propagate signed synaptic currents (`+w` excitatory, `-w` inhibitory) strictly on spike events.
- **Causal Three-Factor R-STDP (`L2/3 E → L5/6`):** Pair-based pre/post spike traces build causal eligibility traces modulated by phasic dopamine RPE relative to a neutral homeostatic baseline (`da_error = 0` at rest) with multiplicative soft bounds (`0` saturated synapses).
- **Offline Sleep / Thinking Consolidation (`--sleep-test`):** When external sensory input is cut (`sleep_mode`), endogenous theta/gamma oscillations trigger hippocampal Sharp-Wave Ripple (SWR) reactivations through `Thalamus → L4 → L2/3 → L5/6`, consolidating synaptic weights **with zero new external data**.
- **Homeostatic Arousal & Motor Fatigue:** Extended reward absence gently increases exploratory variance and applies spike-frequency fatigue to overused motor pools, breaking obstacle limit-cycles without hardcoded escape rules.

## Build & Run (Linux / macOS)

```bash
g++ -O3 -std=c++17 animat_brain.cpp -o animat_brain

# Interactive 2D terminal simulation (press 's' to toggle Offline Sleep/Replay live!)
./animat_brain

# Offline zero-input Sleep/Think Consolidation proof (5 seeds, frozen-weight wakeup eval)
./animat_brain --sleep-test 5

# Side-by-side ablation (R-STDP ON vs Frozen OFF vs Zero-Sensory Spontaneous)
./animat_brain --ablation 20000

# 5-seed reproducibility validation (with interior obstacles, or add --open-arena)
./animat_brain --multiseed 5

# Headless single-run benchmark (--no-stdp freezes weights)
./animat_brain --benchmark 20000
```

Press `s` in interactive mode to toggle **Offline Sleep / SWR Replay**, and `Ctrl+C` to exit cleanly.

## Verified Benchmarks (Apple Silicon, `-O3 -std=c++17`)

### 1. Offline Zero-Input Sleep/Think Consolidation (`./animat_brain --sleep-test 5`)
Protocol: `1,500t` brief awake exposure → `4,000t` **ZERO external input** offline period → `10,000t` **FROZEN-WEIGHT** (`R-STDP OFF`) evaluation on unseen targets:

| Condition (5-seed mean) | Post-Wakeup Hits (Frozen Weights) | Offline Gain |
| :--- | :---: | :---: |
| **Offline Hippocampal SWR Replay (ON)** | **18.0** (400 SWR ripples, 0 external inputs) | **6.00×** |
| **Idle Control (Replay OFF)** | 3.0 | 1.00× |

All 6 sensory-to-motor columns self-organized purely during zero-input offline replay (`wall_front → FWD` suppressed to `0.72` while `TURN_LEFT/RIGHT` rose to `0.95/0.91`; `target_left → LEFT = 1.04`; `target_front → FWD = 1.00`; `target_right → RIGHT = 1.09`).

### 2. Obstacle Arena Online Learning (`./animat_brain --multiseed 5`, 20,000 ticks/seed)

| Condition | Mean Hits | Early (5k) → Late (5k) | Crash Drop (Seed 1: Early → Late) | Gain vs Frozen |
| :--- | :---: | :---: | :---: | :---: |
| **Pure SNN (R-STDP ON, Obstacles)** | **61.2** | **9.2 → 17.6** | **7.71% → 0.83%** (9.3× drop) | **38.2×** |
| **Ablation (R-STDP OFF / Frozen)** | 1.6 | — | 8.52% → 8.35% | 1.0× |

- **Throughput:** ~37,000 ticks/s (online R-STDP), ~45,800 ticks/s (spontaneous no-input mode)
- **Core Memory Footprint:** ~2.2 MB (zero external libraries, `0` saturated synapses)

## License

MIT
