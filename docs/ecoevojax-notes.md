# EcoEvoJax Reference Notes & Architectural Divergence

Inspected `flowersteam/EcoEvoJax` (`source/gridworld.py`, `source/agent.py`, `source/natural_env.py`).

## Concrete Patterns We Borrow
1. **Static-Shape Agent Pool + `alive` Mask**: Fixed `[MAX_AGENTS, ...]` buffers (`posx`, `energy`, `params`, RNN hidden state) avoid XLA recompilation under dynamic birth/death.
2. **Non-Episodic Local-Energy Reproduction**: No global generation resets or external fitness functions; organisms live, metabolize, reproduce when internal energy clears a threshold, and die when energy hits zero.
3. **Heterogeneous Habitat Carrying Capacity**: Spatial resource gradients create distinct ecological niches rather than uniform lawns.
4. **Vectorized Policy Forward (`vmap`)**: Batched per-agent recurrent forward passes executed cleanly inside `jax.jit`.

## Pitfalls in EcoEvoJax We Deliberately Fix / Diverge From
1. **Reproduction Slot Assignment**:
   - *EcoEvoJax*: Reserves slots `0:5` as dummy dump slots and uses `jax.random.choice(..., shape=(5,))`, capping births at 5/tick and risking alive-slot collision if `< 5` dead slots remain.
   - *evo-lab*: Deterministic rank-pairing via `jnp.argsort(~repro_mask)` and `jnp.argsort(~dead_mask)` capped by `n_actual = min(n_births, n_dead)`. Zero dump slots, zero collision, supports arbitrary simultaneous births.
2. **Host-Device Sync Overhead**:
   - *EcoEvoJax*: Steps via a Python `for timestep in range(...)` loop in `natural_env.py`, triggering per-step Python dispatch and host syncs.
   - *evo-lab*: Wraps `step_world` inside `jax.lax.scan` (`run_chunk`) so 50–100 ticks execute purely on GPU per host read.
3. **Dependencies & PyTrees**:
   - *EcoEvoJax*: Couples `flax.linen` + `flax.struct` + bundled `evojax`.
   - *evo-lab*: Zero-dependency `typing.NamedTuple` PyTrees + pure `jax.numpy` matrices (`float32` for Colab T4 compatibility).
4. **Physics & Emergence Substrate**:
   - *EcoEvoJax*: Discrete grid movement, no mass/energy conservation, no predation/trophic trade-off, no chemical signaling.
   - *evo-lab*: Continuous 2D toroidal Lagrangian agents + 64×64 Eulerian fields (`R, C1, C2`), exact energy closure (`|residual| < 1e-4` closed-box), convex trophic trade-off (`gamma = 1.8`), and causal chemical signaling (CIC).
