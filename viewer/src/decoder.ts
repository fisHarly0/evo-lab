export interface AgentSnapshot {
  agentId: number;
  parentId: number;
  cladeId: number;
  x: number;
  y: number;
  heading: number;
  size: number;
  alpha: number;
  reproShare: number;
  energy: number;
  bite: number;
  emit1: number;
  emit2: number;
  biteTargetId: number;
  hue: number;
  hidden: Float32Array;
}

export interface FrameData {
  tick: number;
  nAlive: number;
  rMax: number;
  c1Max: number;
  c2Max: number;
  gridR: Uint8Array;
  gridC1: Uint8Array;
  gridC2: Uint8Array;
  agents: AgentSnapshot[];
}

export interface MetricPoint {
  tick: number;
  pop: number;
  total_energy: number;
  grid_energy: number;
  agent_energy: number;
  energy_residual: number;
  rel_energy_residual: number;
  alpha_mean: number;
  alpha_std: number;
  alpha_hist: number[];
  ashmans_d: number;
  frac_grazer: number;
  frac_predator: number;
  size_mean: number;
  size_std: number;
  graze_flow: number;
  predation_flow: number;
  predation_ratio: number;
  births: number;
  deaths: number;
  mean_emit_c1: number;
  mean_emit_c2: number;
  mi_c1_resource: number;
  mi_c2_resource: number;
  mi_c1_predator: number;
  mi_c2_predator: number;
  active_clades: number;
  clade_shannon_entropy: number;
  mean_age: number;
  mean_trait_shift: number;
  hue_diversity?: number;
  hue_alpha_corr?: number;
  oasis_phase?: number;
}

export interface LineageEntry {
  id: number;
  parent_id: number;
  clade_id: number;
  birth_tick: number;
  death_tick: number | null;
  size: number;
  alpha: number;
}

export interface CicResult {
  valid: boolean;
  n_sampled: number;
  cic_l2_c1: number;
  cic_l2_c2: number;
  chemotaxis_bias_c1: number;
  chemotaxis_bias_c2: number;
  p_bias_c1: number;
  p_bias_c2: number;
}

export interface RunManifest {
  schema_version: number;
  experiment: string;
  seed: number;
  shape: {
    max_agents: number;
    grid_size: number;
    world_size: number;
    obs_dim: number;
    hidden_dim: number;
    act_dim: number;
  };
  params: Record<string, number>;
  frame_count: number;
  frame_ticks: number[];
  summary: MetricPoint;
  cic_result: CicResult | null;
}

export interface ArenaGroupData {
  summary: Record<string, number>;
  frames: number[][][];
}

export interface ArenaScenarioData {
  center: [number, number];
  radius: number;
  sigma: number;
  gen0: ArenaGroupData;
  evolved: ArenaGroupData;
}

export interface ArenaCompareData {
  world_size: number;
  steps: number;
  frame_step: number;
  n_agents: number;
  scenarios: {
    forage: ArenaScenarioData;
    plume: ArenaScenarioData;
  };
}

export interface RunBundle {
  manifest: RunManifest;
  metrics: MetricPoint[];
  frames: FrameData[];
  lineageMap: Map<number, LineageEntry>;
  arenaCompare: ArenaCompareData | null;
}

const FRAME_HEADER_BYTES = 20;
const AGENT_HIDDEN_LEN = 16;

export function decodeFramesBinary(
  buffer: ArrayBuffer,
  gridSize: number,
  schemaVersion = 3,
): FrameData[] {
  const view = new DataView(buffer);
  const bytes = new Uint8Array(buffer);
  const gridChannelBytes = gridSize * gridSize;
  const totalGridBytes = 3 * gridChannelBytes;
  const agentFloats = schemaVersion >= 3 ? 15 : schemaVersion == 2 ? 14 : 13;
  const agentFloatBytes = agentFloats * 4;
  const agentRecordBytes = agentFloatBytes + AGENT_HIDDEN_LEN;

  const frames: FrameData[] = [];
  let offset = 0;

  while (offset + FRAME_HEADER_BYTES <= buffer.byteLength) {
    const tick = view.getUint32(offset, true);
    const nAlive = view.getUint32(offset + 4, true);
    const rMax = view.getFloat32(offset + 8, true);
    const c1Max = view.getFloat32(offset + 12, true);
    const c2Max = view.getFloat32(offset + 16, true);
    offset += FRAME_HEADER_BYTES;

    const gridR = bytes.subarray(offset, offset + gridChannelBytes);
    const gridC1 = bytes.subarray(offset + gridChannelBytes, offset + 2 * gridChannelBytes);
    const gridC2 = bytes.subarray(offset + 2 * gridChannelBytes, offset + totalGridBytes);
    offset += totalGridBytes;

    const agents: AgentSnapshot[] = new Array(nAlive);
    for (let i = 0; i < nAlive; i++) {
      const fOff = offset;
      const agentId = Math.round(view.getFloat32(fOff + 0, true));
      const parentId = Math.round(view.getFloat32(fOff + 4, true));
      const cladeId = Math.round(view.getFloat32(fOff + 8, true));
      const x = view.getFloat32(fOff + 12, true);
      const y = view.getFloat32(fOff + 16, true);
      const heading = view.getFloat32(fOff + 20, true);
      const size = view.getFloat32(fOff + 24, true);
      const alpha = view.getFloat32(fOff + 28, true);
      const reproShare = view.getFloat32(fOff + 32, true);
      const energy = view.getFloat32(fOff + 36, true);
      const bite = view.getFloat32(fOff + 40, true);
      const emit1 = view.getFloat32(fOff + 44, true);
      const emit2 = view.getFloat32(fOff + 48, true);
      const biteTargetId = schemaVersion >= 2 ? Math.round(view.getFloat32(fOff + 52, true)) : 0;
      const hue = schemaVersion >= 3 ? view.getFloat32(fOff + 56, true) : 0.35;

      const hidden = new Float32Array(AGENT_HIDDEN_LEN);
      const hOff = fOff + agentFloatBytes;
      for (let h = 0; h < AGENT_HIDDEN_LEN; h++) {
        hidden[h] = view.getInt8(hOff + h) / 127.0;
      }

      agents[i] = {
        agentId,
        parentId,
        cladeId,
        x,
        y,
        heading,
        size,
        alpha,
        reproShare,
        energy,
        bite,
        emit1,
        emit2,
        biteTargetId,
        hue,
        hidden,
      };
      offset += agentRecordBytes;
    }

    frames.push({
      tick,
      nAlive,
      rMax,
      c1Max,
      c2Max,
      gridR,
      gridC1,
      gridC2,
      agents,
    });
  }

  return frames;
}

function parseMetricsJsonl(text: string): MetricPoint[] {
  return text
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0)
    .map((line) => JSON.parse(line) as MetricPoint);
}

function buildLineageMap(entries: LineageEntry[]): Map<number, LineageEntry> {
  const map = new Map<number, LineageEntry>();
  for (const e of entries) {
    map.set(e.id, e);
  }
  return map;
}

export async function loadRunFromUrl(baseUrl: string): Promise<RunBundle> {
  const cleanBase = baseUrl.replace(/\/+$/, "");
  const [manifestRes, metricsRes, framesRes, lineageRes, arenaRes] = await Promise.all([
    fetch(`${cleanBase}/manifest.json`),
    fetch(`${cleanBase}/metrics.jsonl`),
    fetch(`${cleanBase}/frames.bin`),
    fetch(`${cleanBase}/lineage.json`),
    fetch(`${cleanBase}/arena_compare.json`).catch(() => null),
  ]);

  if (!manifestRes.ok || !metricsRes.ok || !framesRes.ok || !lineageRes.ok) {
    throw new Error(`Failed to fetch run bundle from ${cleanBase}`);
  }

  const manifest = (await manifestRes.json()) as RunManifest;
  const metricsText = await metricsRes.text();
  const framesBuf = await framesRes.arrayBuffer();
  const lineageEntries = (await lineageRes.json()) as LineageEntry[];
  let arenaCompare: ArenaCompareData | null = null;
  if (arenaRes && arenaRes.ok) {
    const ctype = arenaRes.headers.get("content-type") ?? "";
    if (ctype.includes("json")) {
      try {
        arenaCompare = (await arenaRes.json()) as ArenaCompareData;
      } catch {
        arenaCompare = null;
      }
    }
  }

  return {
    manifest,
    metrics: parseMetricsJsonl(metricsText),
    frames: decodeFramesBinary(framesBuf, manifest.shape.grid_size, manifest.schema_version ?? 1),
    lineageMap: buildLineageMap(lineageEntries),
    arenaCompare,
  };
}

export async function loadRunFromFiles(files: FileList): Promise<RunBundle> {
  const byName = new Map<string, File>();
  for (const file of Array.from(files)) {
    byName.set(file.name, file);
  }
  const manifestFile = byName.get("manifest.json");
  const metricsFile = byName.get("metrics.jsonl");
  const framesFile = byName.get("frames.bin");
  const lineageFile = byName.get("lineage.json");
  const arenaFile = byName.get("arena_compare.json");

  if (!manifestFile || !metricsFile || !framesFile || !lineageFile) {
    throw new Error("Folder must contain manifest.json, metrics.jsonl, frames.bin, and lineage.json.");
  }

  const manifest = JSON.parse(await manifestFile.text()) as RunManifest;
  const metrics = parseMetricsJsonl(await metricsFile.text());
  const frames = decodeFramesBinary(
    await framesFile.arrayBuffer(),
    manifest.shape.grid_size,
    manifest.schema_version ?? 1,
  );
  const lineageEntries = JSON.parse(await lineageFile.text()) as LineageEntry[];
  const arenaCompare = arenaFile
    ? (JSON.parse(await arenaFile.text()) as ArenaCompareData)
    : null;

  return {
    manifest,
    metrics,
    frames,
    lineageMap: buildLineageMap(lineageEntries),
    arenaCompare,
  };
}
