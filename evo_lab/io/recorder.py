"""Compact binary trajectory recorder and manifest/lineage writer."""

import json
import struct
from pathlib import Path
from typing import Any
import jax
import jax.numpy as jnp
import numpy as np

from evo_lab.sim.config import SimParams, WorldShape
from evo_lab.sim.state import WorldState

FRAME_HEADER_FMT = "<IIfff"
FRAME_HEADER_SIZE = struct.calcsize(FRAME_HEADER_FMT)  # 20 bytes
AGENT_FLOATS_FMT_V1 = "<13f"
AGENT_FLOATS_FMT_V2 = "<14f"
AGENT_FLOATS_FMT = "<15f"
AGENT_FLOATS_SIZE = struct.calcsize(AGENT_FLOATS_FMT)  # 60 bytes
AGENT_HIDDEN_LEN = 16
AGENT_RECORD_SIZE = AGENT_FLOATS_SIZE + AGENT_HIDDEN_LEN  # 76 bytes


class RunRecorder:
    """Streams simulation frames, metrics, lineage, and checkpoints to disk."""

    def __init__(
        self,
        out_dir: str | Path,
        experiment: str,
        seed: int,
        shape: WorldShape,
        params: SimParams,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.experiment = experiment
        self.seed = seed
        self.shape = shape
        self.params = params

        self._frames_fp = (self.out_dir / "frames.bin").open("wb")
        self._metrics_fp = (self.out_dir / "metrics.jsonl").open("w", encoding="utf-8")
        self._frame_index: list[dict[str, int]] = []
        self._lineage: dict[int, dict[str, Any]] = {}
        self._last_alive_ids: set[int] = set()
        self._last_metrics: dict[str, Any] = {}
        self._arena_summary: dict[str, Any] | None = None

    def record_metrics(self, metrics: dict[str, Any]) -> None:
        """Append one JSONL telemetry record."""
        self._last_metrics = metrics
        self._metrics_fp.write(json.dumps(metrics) + "\n")
        self._metrics_fp.flush()

    def record_frame(self, state: WorldState) -> None:
        """Encode and append one binary snapshot + update lineage table."""
        tick = int(state.tick)
        alive = np.asarray(state.alive, dtype=bool)
        alive_idx = np.flatnonzero(alive)
        n_alive = int(alive_idx.size)

        grid = np.asarray(state.grid, dtype=np.float32)
        r_max = max(float(np.max(grid[0])), 1e-6)
        c1_max = max(float(np.max(grid[1])), 1e-6)
        c2_max = max(float(np.max(grid[2])), 1e-6)

        q_r = np.clip(np.round(grid[0] / r_max * 255.0), 0, 255).astype(np.uint8)
        q_c1 = np.clip(np.round(grid[1] / c1_max * 255.0), 0, 255).astype(np.uint8)
        q_c2 = np.clip(np.round(grid[2] / c2_max * 255.0), 0, 255).astype(np.uint8)
        grid_bytes = np.stack([q_r, q_c1, q_c2], axis=0).tobytes(order="C")

        agent_chunks = bytearray()
        current_ids: set[int] = set()
        if n_alive > 0:
            aid = np.asarray(state.agent_id, dtype=np.int32)[alive_idx]
            pid = np.asarray(state.parent_id, dtype=np.int32)[alive_idx]
            cid = np.asarray(state.clade_id, dtype=np.int32)[alive_idx]
            btick = np.asarray(state.birth_tick, dtype=np.int32)[alive_idx]
            pos = np.asarray(state.pos, dtype=np.float32)[alive_idx]
            heading = np.asarray(state.heading, dtype=np.float32)[alive_idx]
            body = np.asarray(state.body_genes, dtype=np.float32)[alive_idx]
            energy = np.asarray(state.energy, dtype=np.float32)[alive_idx]
            actions = np.asarray(state.last_actions, dtype=np.float32)[alive_idx]
            bite_target = np.asarray(state.last_bite_target_id, dtype=np.int32)[alive_idx]
            hidden = np.asarray(state.hidden, dtype=np.float32)[alive_idx]

            q_hidden = np.clip(np.round(hidden * 127.0), -127, 127).astype(np.int8)

            for i in range(n_alive):
                agent_id_val = int(aid[i])
                current_ids.add(agent_id_val)
                if agent_id_val not in self._lineage:
                    self._lineage[agent_id_val] = {
                        "id": agent_id_val,
                        "parent_id": int(pid[i]),
                        "clade_id": int(cid[i]),
                        "birth_tick": int(btick[i]),
                        "death_tick": None,
                        "size": round(float(body[i, 0]), 4),
                        "alpha": round(float(body[i, 1]), 4),
                        "hue": round(float(body[i, 3]), 4),
                    }

                agent_chunks.extend(
                    struct.pack(
                        AGENT_FLOATS_FMT,
                        float(agent_id_val),
                        float(pid[i]),
                        float(cid[i]),
                        float(pos[i, 0]),
                        float(pos[i, 1]),
                        float(heading[i]),
                        float(body[i, 0]),
                        float(body[i, 1]),
                        float(body[i, 2]),
                        float(energy[i]),
                        float(actions[i, 2]),
                        float(actions[i, 3]),
                        float(actions[i, 4]),
                        float(bite_target[i]),
                        float(body[i, 3]),
                    )
                )
                hidden_bytes = q_hidden[i, :AGENT_HIDDEN_LEN].tobytes()
                if len(hidden_bytes) < AGENT_HIDDEN_LEN:
                    hidden_bytes = hidden_bytes + b"\x00" * (AGENT_HIDDEN_LEN - len(hidden_bytes))
                agent_chunks.extend(hidden_bytes)

        # Mark newly disappeared agents with approximate death_tick
        for vanished_id in self._last_alive_ids - current_ids:
            if vanished_id in self._lineage and self._lineage[vanished_id]["death_tick"] is None:
                self._lineage[vanished_id]["death_tick"] = tick
        self._last_alive_ids = current_ids

        offset = self._frames_fp.tell()
        header = struct.pack(FRAME_HEADER_FMT, tick, n_alive, r_max, c1_max, c2_max)
        self._frames_fp.write(header)
        self._frames_fp.write(grid_bytes)
        self._frames_fp.write(agent_chunks)
        byte_len = FRAME_HEADER_SIZE + len(grid_bytes) + len(agent_chunks)

        self._frame_index.append(
            {
                "tick": tick,
                "offset": offset,
                "byte_length": byte_len,
                "n_alive": n_alive,
            }
        )

    def save_checkpoint(self, state: WorldState, filename: str = "checkpoint_final.npz") -> None:
        """Persist complete WorldState arrays as compressed numpy archive."""
        payload = {
            "alive": np.asarray(state.alive),
            "agent_id": np.asarray(state.agent_id),
            "parent_id": np.asarray(state.parent_id),
            "birth_tick": np.asarray(state.birth_tick),
            "clade_id": np.asarray(state.clade_id),
            "pos": np.asarray(state.pos),
            "vel": np.asarray(state.vel),
            "heading": np.asarray(state.heading),
            "energy": np.asarray(state.energy),
            "body_genes": np.asarray(state.body_genes),
            "neutral_tag": np.asarray(state.neutral_tag),
            "sensor_gates": np.asarray(state.sensor_gates),
            "toxin_gene": np.asarray(state.toxin_gene),
            "brain_weights": np.asarray(state.brain_weights),
            "hidden": np.asarray(state.hidden),
            "last_actions": np.asarray(state.last_actions),
            "last_bite_target_id": np.asarray(state.last_bite_target_id),
            "grid": np.asarray(state.grid),
            "carrying_cap": np.asarray(state.carrying_cap),
            "tick": np.asarray(state.tick),
            "next_agent_id": np.asarray(state.next_agent_id),
            "cum_solar_in": np.asarray(state.cum_solar_in),
            "cum_solar_comp": np.asarray(state.cum_solar_comp),
            "cum_heat_out": np.asarray(state.cum_heat_out),
            "cum_heat_comp": np.asarray(state.cum_heat_comp),
            "initial_total_energy": np.asarray(state.initial_total_energy),
            "rng_key": np.asarray(
                jax.random.key_data(state.rng_key)
                if hasattr(jax.random, "key_data") and not jnp.issubdtype(state.rng_key.dtype, jnp.integer)
                else state.rng_key
            ),
        }
        np.savez_compressed(self.out_dir / filename, **payload)

    def save_arena_compare(self, arena_data: dict[str, Any]) -> None:
        """Persist standardized Gen-0 vs Evolved arena comparison bundle."""
        with (self.out_dir / "arena_compare.json").open("w", encoding="utf-8") as f:
            json.dump(arena_data, f)
        self._arena_summary = {
            "forage": {
                "gen0": arena_data["scenarios"]["forage"]["gen0"]["summary"],
                "evolved": arena_data["scenarios"]["forage"]["evolved"]["summary"],
            },
            "plume": {
                "gen0": arena_data["scenarios"]["plume"]["gen0"]["summary"],
                "evolved": arena_data["scenarios"]["plume"]["evolved"]["summary"],
            },
        }

    def finalize(self, cic_result: dict[str, Any] | None = None) -> None:
        """Flush streams and write frame_index.json, lineage.json, and manifest.json."""
        self._frames_fp.close()
        self._metrics_fp.close()

        with (self.out_dir / "frame_index.json").open("w", encoding="utf-8") as f:
            json.dump(self._frame_index, f)

        lineage_list = sorted(self._lineage.values(), key=lambda item: item["id"])
        with (self.out_dir / "lineage.json").open("w", encoding="utf-8") as f:
            json.dump(lineage_list, f)

        manifest = {
            "schema_version": 3,
            "experiment": self.experiment,
            "seed": self.seed,
            "shape": self.shape._asdict(),
            "params": self.params._asdict(),
            "frame_count": len(self._frame_index),
            "frame_ticks": [entry["tick"] for entry in self._frame_index],
            "summary": self._last_metrics,
            "cic_result": cic_result,
            "arena_summary": self._arena_summary,
        }
        with (self.out_dir / "manifest.json").open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)


def decode_frames_bin(run_dir: str | Path) -> list[dict[str, Any]]:
    """Decode frames.bin using manifest.json for roundtrip verification."""
    run_path = Path(run_dir)
    manifest = json.loads((run_path / "manifest.json").read_text(encoding="utf-8"))
    schema_ver = int(manifest.get("schema_version", 1))
    if schema_ver >= 3:
        floats_fmt = AGENT_FLOATS_FMT
    elif schema_ver == 2:
        floats_fmt = AGENT_FLOATS_FMT_V2
    else:
        floats_fmt = AGENT_FLOATS_FMT_V1
    floats_size = struct.calcsize(floats_fmt)
    g = int(manifest["shape"]["grid_size"])
    grid_bytes_len = 3 * g * g
    raw = (run_path / "frames.bin").read_bytes()

    frames: list[dict[str, Any]] = []
    pos = 0
    while pos < len(raw):
        tick, n_alive, r_max, c1_max, c2_max = struct.unpack_from(FRAME_HEADER_FMT, raw, pos)
        pos += FRAME_HEADER_SIZE

        q_grid = np.frombuffer(raw, dtype=np.uint8, count=grid_bytes_len, offset=pos).reshape((3, g, g))
        pos += grid_bytes_len
        grid = np.stack(
            [
                q_grid[0].astype(np.float32) * (r_max / 255.0),
                q_grid[1].astype(np.float32) * (c1_max / 255.0),
                q_grid[2].astype(np.float32) * (c2_max / 255.0),
            ],
            axis=0,
        )

        agents: list[dict[str, Any]] = []
        for _ in range(n_alive):
            vals = struct.unpack_from(floats_fmt, raw, pos)
            pos += floats_size
            h_q = np.frombuffer(raw, dtype=np.int8, count=AGENT_HIDDEN_LEN, offset=pos)
            pos += AGENT_HIDDEN_LEN
            agents.append(
                {
                    "agent_id": int(round(vals[0])),
                    "parent_id": int(round(vals[1])),
                    "clade_id": int(round(vals[2])),
                    "x": vals[3],
                    "y": vals[4],
                    "heading": vals[5],
                    "size": vals[6],
                    "alpha": vals[7],
                    "repro_share": vals[8],
                    "energy": vals[9],
                    "bite": vals[10],
                    "emit1": vals[11],
                    "emit2": vals[12],
                    "bite_target_id": int(round(vals[13])) if schema_ver >= 2 else 0,
                    "hue": vals[14] if schema_ver >= 3 else 0.35,
                    "hidden": (h_q.astype(np.float32) / 127.0),
                }
            )

        frames.append({"tick": tick, "n_alive": n_alive, "grid": grid, "agents": agents})
    return frames
