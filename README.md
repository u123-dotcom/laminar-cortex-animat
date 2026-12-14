# Laminar Cortex 2D Animat

A single-file, zero-dependency C++17 spiking neural network (SNN) core driving an autonomous 2D animat in a closed-loop environment—with **zero hardcoded navigation rules** and **pure on-device three-factor R-STDP learning**.

## Architecture (2,000 Neurons — 100% Active & Connected)

| Layer | Neurons | Composition | Role |
| :--- | :---: | :--- | :--- |
| **Thalamus** | 250 | 6 sensory channels | Population encoding of `wall_left/front/right` (120) and `target_left/front/right` (130) |
| **L4** | 350 | 280 E / 70 I | Columnar sensory integration with local GABAergic contrast normalization |
| **L2/3** | 1,000 | 800 E / 200 I | Recurrent cortical microcircuit with Dale's law E/I balance & theta/gamma rhythms |
| **L5/6** | 400 | 3×100 Motor / 100 I | Competitive motor pools (`FORWARD`, `TURN_LEFT`, `TURN_RIGHT`) + cross-pool WTA inhibition |

### Key Biophysical Mechanisms
- **Weighted Axonal Delay Rings:** 16-slot circular spike queues propagate actual signed synaptic currents (`+w` excitatory, `-w` inhibitory) strictly on spike events.
- **Causal Three-Factor R-STDP (`L2/3 E → L5/6`):** Pair-based pre/post spike traces build causal eligibility traces modulated by phasic dopamine RPE relative to a neutral homeostatic baseline (`da_error = 0` at rest) with multiplicative soft bounds to prevent synaptic saturation.
- **Sparse Event-Driven Plasticity:** Active eligibility traces are tracked in a compact index list (`O(active)`), keeping headless simulation above **37,000+ ticks/sec** within **~2 MB RAM**.
- **Spontaneous Cortical Activity:** Sub-threshold tonic drive and endogenous theta (`0.08 rad/tick`) / gamma (`0.35 rad/tick`) oscillations sustain sparse internal spiking even with zero sensory input.

## Build & Run (Linux / macOS)

```bash
g++ -O3 -std=c++17 animat_brain.cpp -o animat_brain

# Interactive 2D terminal simulation (pure R-STDP)
./animat_brain

# Interactive mode with frozen random weights (observe difference live)
./animat_brain --no-stdp

# Headless performance & emergent weight matrix benchmark
./animat_brain --benchmark 20000

# Side-by-side ablation (R-STDP ON vs Frozen OFF vs Zero-Sensory Spontaneous)
./animat_brain --ablation 20000

# 5-seed reproducibility validation
./animat_brain --multiseed 5
```

Press `Ctrl+C` to exit interactive mode cleanly.

## Verified Benchmarks (Apple Silicon, `-O3 -std=c++17`)

### 5-Seed Reproducibility (`./animat_brain --multiseed 5`, 20,000 ticks/seed)

| Condition | Mean Hits | Early (5k) → Late (5k) | Crash Rate (% actions) | Gain vs Frozen |
| :--- | :---: | :---: | :---: | :---: |
| **Pure SNN (R-STDP ON)** | **133.2** | **24.8 → 34.0** | **0.16%** | **95.1×** |
| **Ablation (R-STDP OFF / Frozen)** | 1.4 | — | 6.06% (Seed 1) | 1.0× |

### Single-Run Telemetry (`./animat_brain --ablation 20000`)
- **Throughput:** ~37,600 ticks/s (R-STDP ON), ~46,300 ticks/s (spontaneous no-input mode)
- **Core Memory Footprint:** ~2.0 MB (zero external libraries)
- **Synaptic Homeostasis:** `0` weights saturated at floor/ceiling (`mean = 1.08`, `std = 0.50`, range `[0.65, 3.04]`)
- **Emergent Self-Organized `L2/3 → L5/6` Mean Weights** (initialized symmetrically at `~0.85`):

| Sensory Column | `FORWARD` | `TURN_LEFT` | `TURN_RIGHT` |
| :--- | :---: | :---: | :---: |
| `target_left` | 1.32 | **1.43** | 0.95 |
| `target_front` | **2.08** | 1.05 | 1.05 |
| `target_right` | 1.33 | 0.92 | **1.46** |

## License

MIT
