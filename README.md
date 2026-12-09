# Laminar Cortex 2D Animat

A single-file, zero-dependency C++17 spiking neural network (SNN) simulation driving an autonomous 2D animat in a terminal environment. Models a 2,000-neuron laminar cortical microcircuit (Thalamus, L4, L2/3, L5/6) coupled with subcortical reflex pathways, limit-cycle escape bursts, and dopamine-modulated eligibility traces (R-STDP).

## Build & Run (Linux / macOS)

```bash
g++ -O3 -std=c++17 animat_brain.cpp -o animat_brain
./animat_brain
```

Press `Ctrl+C` to exit cleanly.

## License

MIT
