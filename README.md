# Laminar Cortex 2D Animat

A single-file, zero-dependency C++17 spiking neural network (SNN) core driving an autonomous 2D animat in an obstacle-filled closed-loop environment—with **zero hardcoded navigation rules**, **three-factor R-STDP**, **predictive world modeling (`L5/6 → L4` surprise & NE meta-plasticity)**, **intrinsic zero-reward curiosity**, **live on-device reversal learning**, and **hippocampal Sharp-Wave Ripple (SWR) offline replay consolidation**.

## Architecture (2,000 Neurons — 100% Active & Connected)

| Layer / Module | Size | Composition | Role |
| :--- | :---: | :--- | :--- |
| **Thalamus** | 250 | 6 sensory channels | Population encoding of `wall_left/front/right` (120) and `target` / `novelty` channels (130) |
| **L4** | 350 | 280 E / 70 I | Columnar sensory integration with local GABAergic contrast normalization |
| **L2/3** | 1,000 | 800 E / 200 I | Recurrent cortical microcircuit with Dale's law E/I balance & theta/gamma rhythms |
| **L5/6** | 400 | 3×100 Motor / 100 I | Competitive motor pools (`FORWARD`, `TURN_LEFT`, `TURN_RIGHT`) + cross-pool WTA inhibition |
| **Predictive World Model** | 126 w | Local `L5/6 → L4` delta rule | Predicts next sensory state; Prediction Error (PE) drives Locus Coeruleus NE meta-plasticity |
| **Hippocampus (CA3/CA1)** | 128 engrams | Salience-prioritized ring | Stores surprising episodes and drives offline SWR replay when sensory input is cut |

### Key Biophysical Mechanisms
- **Weighted Axonal Delay Rings:** 16-slot circular spike queues propagate signed synaptic currents (`+w` excitatory, `-w` inhibitory) strictly on spike events.
- **Causal Three-Factor R-STDP (`L2/3 E → L5/6`):** Pair-based pre/post traces modulated by phasic dopamine RPE relative to a neutral homeostatic baseline (`da_error = 0` at rest) with multiplicative soft bounds (`0` saturated synapses).
- **Predictive Coding & Live Reversal Learning (`--reversal-test`):** When the environment breaks learned physics (e.g., Left ↔ Right sensors flipped mid-run), sensory Prediction Error spikes Locus Coeruleus norepinephrine (`ne_arousal`), dynamically boosting cortical plasticity so the SNN rewires itself on-device with zero reset.
- **Intrinsic Zero-Reward Curiosity (`--curiosity-test`):** With external targets removed completely, spatial novelty + sensory surprise generate epistemic dopamine, driving autonomous exploration of ~95% of the obstacle map.
- **Offline Sleep / Thinking Consolidation (`--sleep-test`):** With external sensory input cut (`sleep_mode`), endogenous theta/gamma oscillations trigger hippocampal SWR reactivations through the laminar cortex, consolidating weights with zero external data.

## Build & Run (Linux / macOS)

```bash
g++ -O3 -std=c++17 animat_brain.cpp -o animat_brain

# Interactive 2D terminal simulation
# Keys: [s] Sleep/Replay | [r] Reverse L<->R Sensors | [c] Curiosity Mode | [Ctrl+C] Exit
./animat_brain

# Live Reversal Learning proof (5 seeds: L<->R sensor flip at tick 12k, zero reset)
./animat_brain --reversal-test 5

# Intrinsic Curiosity proof (5 seeds: ZERO external target/reward, map coverage)
./animat_brain --curiosity-test 5

# Offline Zero-Input Sleep/Think Consolidation proof (5 seeds, frozen-weight wakeup eval)
./animat_brain --sleep-test 5

# Side-by-side ablation & 5-seed obstacle validation
./animat_brain --ablation 20000
./animat_brain --multiseed 5
```

## Verified Benchmarks (Apple Silicon, `-O3 -std=c++17`)

### 1. Live Reversal Learning (`./animat_brain --reversal-test 5`)
Trained `12,000t` in normal world → **instant `L ↔ R` sensor flip (zero reset)** → `18,000t` reversed world:

| Condition (5-seed mean) | Post-Flip Hits (18k) | Final 6k Window Hits | Adaptation Gain |
| :--- | :---: | :---: | :---: |
| **Adaptive Predictive SNN (R-STDP + Surprise NE)** | **63.4** | **24.2** | **10.6×** (11.0× late) |
| **Frozen Baseline (TinyML-style static weights)** | 6.0 | 2.2 | 1.0× |

Seed 1 on-device synaptic self-rewiring (`L2/3 → L5/6` mean weights):
- **Before flip:** `target_left → LEFT=1.34` (vs `RIGHT=0.93`) · `target_right → RIGHT=1.35` (vs `LEFT=0.85`)
- **After flip (zero reset):** `target_left → RIGHT=1.54` (vs `LEFT=1.09`) · `target_right → LEFT=1.50` (vs `RIGHT=1.28`)

### 2. Intrinsic Curiosity — Zero External Reward (`./animat_brain --curiosity-test 5`, 15,000 ticks)

| Condition (5-seed mean) | Unique Obstacle Map Explored | Crash Rate (% actions) |
| :--- | :---: | :---: |
| **Curiosity R-STDP (Novelty + Surprise)** | **95.4%** (`93.5%–97.0%`) | **1.41%** |
| **Frozen Baseline (R-STDP OFF)** | 42.4% | 4.39% |

### 3. Offline Zero-Input Sleep/Think Consolidation (`./animat_brain --sleep-test 5`)
`1,500t` brief awake → `4,000t` **zero external input** sleep → `10,000t` **frozen-weight** eval on unseen targets:
- **Hippocampal SWR Replay ON:** **19.4 hits** vs **No-Replay Control:** **6.8 hits** (**2.9× offline gain** with zero new data).

- **Core Footprint & Speed:** ~2.2 MB RAM, ~37,000 ticks/sec headless, zero external libraries, zero saturated synapses.

## License

MIT
