# evo-lab

Pure JAX GPU open-ended artificial life emergence laboratory with a local browser scientific microscope.

## Architecture

1. **Headless JAX Kernel (`evo_lab/sim/`)**:
   - Continuous 2D toroidal Lagrangian agents (`max_agents = 1024` default for Colab T4) + `64×64` Eulerian resource (`R`) and unlabeled chemical (`C1`, `C2`) fields.
   - Strict thermodynamic energy accounting (`|residual|` bounded near float32 precision).
   - 4D physiological genome (`size`, `trophic_alpha`, `repro_share`, `body_hue`) with convex trophic trade-off (`(1 - alpha)^gamma` vs `alpha^gamma`, `gamma = 1.8`) and slowly drifting seasonal oasis carrying capacity.
   - Fixed-topology 16-neuron CTRNN (`757` params/agent), non-episodic asexual reproduction with Gaussian mutation and collision-free rank pairing.
2. **Analysis & Causal Falsification (`evo_lab/analysis/`)**:
   - `metrics.py`: Ashman's D bimodality, ecological fluxes, discrete mutual information `I(C; R)` / `I(C; Pred)`, and MODES-inspired phylogeny statistics (`active_clades`, `clade_shannon_entropy`, `mean_age`, `mean_trait_shift`).
   - `cic.py`: Paired synthetic chemical plume intervention test (**Causal Influence of Communication**, Lowe et al., 2019).
3. **Local Browser Microscope (`viewer/`)**:
   - Vite + TypeScript + Canvas2D zero-backend playback of `frames.bin`, macro telemetry strips, live `size × trophic_alpha` phase-space scatter, and single-agent CTRNN hidden-state dissector.

## Quickstart (Local)

```bash
# Run unit & physics conservation tests
pytest -v

# Run local smoke simulation
python -m evo_lab.run \
  --experiment smoke --ticks 600 --max-agents 256 --chunk-size 50 \
  --metric-interval 50 --frame-interval 10 --seed 42 --run-cic --run-arena --out runs/smoke_local

# Launch browser microscope
cd viewer
npm run dev
```

## Phase 1 Experiments (Colab T4)

Upload `notebooks/colab_t4_runner.ipynb` to Google Colab (T4 GPU) to run 50k–100k tick multi-seed experiments:

- **`exp1a` vs `exp1a_linear`**: Zero-carnivore-seed speciation into grazers vs predators (`gamma=1.8` convex trade-off vs `gamma=1.0` linear ablation).
- **`exp1b_treat` vs `exp1b_null`**: Unlabeled chemical communication under metabolic emission cost vs sensory-ablated null control, verified with synthetic plume CIC testing.
