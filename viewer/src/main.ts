import "./styles.css";
import {
  loadRunFromFiles,
  loadRunFromUrl,
  type AgentSnapshot,
  type LineageEntry,
  type RunBundle,
} from "./decoder.ts";
import {
  hitTestAgent,
  hueToColor,
  renderArenaCanvas,
  renderPhaseSpace,
  renderTelemetryCharts,
  renderWorldCanvas,
  type WorldViewOptions,
} from "./renderers.ts";

let bundle: RunBundle | null = null;
let frameIdx = 0;
let playing = false;
let speed = 1;
let lastAnimTime = 0;
let accumMs = 0;

let activeTab: "world" | "arena" = "world";
let arenaScenario: "forage" | "plume" = "forage";
let arenaFrameIdx = 0;
let arenaPlaying = false;
let arenaAccumMs = 0;

const viewOpts: WorldViewOptions = {
  showR: true,
  showC1: true,
  showC2: true,
  showTrails: true,
  showRadar: true,
  colorMode: "alpha",
  zoom: 1,
  panX: 0,
  panY: 0,
  selectedAgentId: null,
};

const runBadge = document.getElementById("run-badge") as HTMLSpanElement;
const folderInput = document.getElementById("folder-input") as HTMLInputElement;
const btnPlay = document.getElementById("btn-play") as HTMLButtonElement;
const speedSelect = document.getElementById("speed-select") as HTMLSelectElement;
const scrubber = document.getElementById("scrubber") as HTMLInputElement;
const tickReadout = document.getElementById("tick-readout") as HTMLSpanElement;

const tabWorldBtn = document.getElementById("tab-world") as HTMLButtonElement;
const tabArenaBtn = document.getElementById("tab-arena") as HTMLButtonElement;
const worldLayout = document.querySelector(".grid-layout") as HTMLElement;
const arenaView = document.getElementById("arena-view") as HTMLElement;

const chkR = document.getElementById("chk-r") as HTMLInputElement;
const chkC1 = document.getElementById("chk-c1") as HTMLInputElement;
const chkC2 = document.getElementById("chk-c2") as HTMLInputElement;
const chkTrails = document.getElementById("chk-trails") as HTMLInputElement;
const chkRadar = document.getElementById("chk-radar") as HTMLInputElement;
const colorModeSelect = document.getElementById("color-mode") as HTMLSelectElement;
const btnResetView = document.getElementById("btn-reset-view") as HTMLButtonElement;
const btnPickAlive = document.getElementById("btn-pick-alive") as HTMLButtonElement;

const worldCanvas = document.getElementById("world-canvas") as HTMLCanvasElement;
const phaseCanvas = document.getElementById("phase-canvas") as HTMLCanvasElement;
const phaseStats = document.getElementById("phase-stats") as HTMLSpanElement;
const agentIdBadge = document.getElementById("agent-id-badge") as HTMLSpanElement;
const dissectorBody = document.getElementById("dissector-body") as HTMLDivElement;

const energyBadge = document.getElementById("energy-badge") as HTMLSpanElement;
const cicBadge = document.getElementById("cic-badge") as HTMLSpanElement;
const chartPop = document.getElementById("chart-pop") as HTMLCanvasElement;
const chartAlpha = document.getElementById("chart-alpha") as HTMLCanvasElement;
const chartChem = document.getElementById("chart-chem") as HTMLCanvasElement;

const arenaScenarioSelect = document.getElementById("arena-scenario") as HTMLSelectElement;
const arenaPlayBtn = document.getElementById("arena-play") as HTMLButtonElement;
const arenaScrubber = document.getElementById("arena-scrubber") as HTMLInputElement;
const arenaTickReadout = document.getElementById("arena-tick") as HTMLSpanElement;
const arenaDeltaBadge = document.getElementById("arena-delta-badge") as HTMLSpanElement;
const arenaStatGen0 = document.getElementById("arena-stat-gen0") as HTMLSpanElement;
const arenaStatEvo = document.getElementById("arena-stat-evo") as HTMLSpanElement;
const arenaCanvasGen0 = document.getElementById("arena-canvas-gen0") as HTMLCanvasElement;
const arenaCanvasEvo = document.getElementById("arena-canvas-evo") as HTMLCanvasElement;

function buildAncestryChain(agentId: number, lineageMap: Map<number, LineageEntry>): string {
  const chain: string[] = [];
  let currId: number | undefined = agentId;
  let hops = 0;
  while (currId !== undefined && currId > 0 && hops < 12) {
    const entry = lineageMap.get(currId);
    if (!entry) {
      chain.push(`#${currId}`);
      break;
    }
    chain.push(`#${entry.id} (α=${entry.alpha.toFixed(2)}, t=${entry.birth_tick})`);
    currId = entry.parent_id;
    hops++;
  }
  return chain.length > 0 ? chain.join(" ← ") : "no lineage record";
}

function renderDissector(agent: AgentSnapshot | null): void {
  if (!agent || !bundle) {
    agentIdBadge.textContent = "none selected";
    dissectorBody.innerHTML =
      '<p class="muted">Click any agent in the World Viewport or click "Pick Alive" to inspect its genome, CTRNN hidden state, and ancestry.</p>';
    return;
  }

  agentIdBadge.textContent = `agent #${agent.agentId} (clade ${agent.cladeId})`;
  const maxE = bundle.manifest.params.max_internal_energy_per_mass * agent.size * agent.size;
  const ePct = Math.max(0, Math.min(100, (agent.energy / Math.max(1e-4, maxE)) * 100));

  const hiddenCells = Array.from(agent.hidden)
    .map((val) => {
      const clamp = Math.max(-1, Math.min(1, val));
      const bg =
        clamp >= 0
          ? `rgba(56, 189, 248, ${(0.12 + 0.78 * clamp).toFixed(2)})`
          : `rgba(244, 63, 94, ${(0.12 + 0.78 * -clamp).toFixed(2)})`;
      return `<div class="hidden-cell" style="background:${bg}">${val.toFixed(2)}</div>`;
    })
    .join("");

  const ancestry = buildAncestryChain(agent.agentId, bundle.lineageMap);

  dissectorBody.innerHTML = `
    <div class="kv-grid">
      <div class="kv-card"><div class="kv-label">Parent ID</div><div class="kv-val">#${agent.parentId}</div></div>
      <div class="kv-card"><div class="kv-label">Size</div><div class="kv-val">${agent.size.toFixed(3)}</div></div>
      <div class="kv-card"><div class="kv-label">Trophic α</div><div class="kv-val">${agent.alpha.toFixed(3)}</div></div>
      <div class="kv-card"><div class="kv-label">Repro Share</div><div class="kv-val">${agent.reproShare.toFixed(3)}</div></div>
      <div class="kv-card"><div class="kv-label">Position</div><div class="kv-val">(${agent.x.toFixed(1)}, ${agent.y.toFixed(1)})</div></div>
      <div class="kv-card"><div class="kv-label">Body Hue</div><div class="kv-val"><span style="display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:middle;background:${hueToColor(agent.hue)}"></span>${agent.hue.toFixed(3)}</div></div>
    </div>
    <div class="bar-row"><span>Energy</span><div class="bar-track"><div class="bar-fill" style="width:${ePct.toFixed(1)}%"></div></div><span>${agent.energy.toFixed(1)}/${maxE.toFixed(1)}</span></div>
    <div class="bar-row"><span>Bite</span><div class="bar-track"><div class="bar-fill" style="width:${(agent.bite * 100).toFixed(0)}%;background:#f87171"></div></div><span>${agent.bite.toFixed(2)}</span></div>
    <div class="bar-row"><span>Emit C1</span><div class="bar-track"><div class="bar-fill" style="width:${(agent.emit1 * 100).toFixed(0)}%;background:#22d3ee"></div></div><span>${agent.emit1.toFixed(2)}</span></div>
    <div class="bar-row"><span>Emit C2</span><div class="bar-track"><div class="bar-fill" style="width:${(agent.emit2 * 100).toFixed(0)}%;background:#e879f9"></div></div><span>${agent.emit2.toFixed(2)}</span></div>
    <div>
      <div class="kv-label" style="margin-bottom:4px">CTRNN Hidden State (16 neurons)</div>
      <div class="hidden-grid">${hiddenCells}</div>
    </div>
    <div>
      <div class="kv-label" style="margin-bottom:4px">Phylogenetic Ancestry</div>
      <div class="lineage-chain">${ancestry}</div>
    </div>
  `;
}

function updateTelemetryBadges(): void {
  if (!bundle) return;
  const s = bundle.manifest.summary;
  const rel = s?.rel_energy_residual ?? 0;
  energyBadge.textContent = `ΔE/E₀: ${rel.toExponential(2)}`;
  energyBadge.className = `badge mono ${Math.abs(rel) < 1e-4 ? "ok" : "warn"}`;

  const cic = bundle.manifest.cic_result;
  if (cic && cic.valid) {
    cicBadge.textContent = `CIC L2(C1)=${cic.cic_l2_c1.toFixed(3)} bias=${cic.chemotaxis_bias_c1.toFixed(3)} (p=${cic.p_bias_c1.toExponential(1)})`;
  } else {
    cicBadge.textContent = "CIC: not run";
  }
}

function renderCurrentFrame(): void {
  if (!bundle || bundle.frames.length === 0) return;
  frameIdx = Math.max(0, Math.min(bundle.frames.length - 1, frameIdx));
  const frame = bundle.frames[frameIdx];
  const { grid_size, world_size } = bundle.manifest.shape;

  scrubber.value = String(frameIdx);
  const maxTick = bundle.frames[bundle.frames.length - 1].tick;
  tickReadout.textContent = `tick ${frame.tick} / ${maxTick} (pop ${frame.nAlive})`;

  renderWorldCanvas(worldCanvas, bundle.frames, frameIdx, grid_size, world_size, viewOpts);
  renderPhaseSpace(phaseCanvas, frame, viewOpts.selectedAgentId);
  renderTelemetryCharts(chartPop, chartAlpha, chartChem, bundle.metrics, frame.tick);

  let nearestM = bundle.metrics[0];
  for (const m of bundle.metrics) {
    if (m.tick <= frame.tick) nearestM = m;
  }
  if (nearestM) {
    const hDiv = nearestM.hue_diversity ?? 0;
    phaseStats.textContent = `D=${nearestM.ashmans_d.toFixed(2)} | clades=${nearestM.active_clades} | hueDiv=${hDiv.toFixed(2)}`;
  }

  if (viewOpts.selectedAgentId !== null) {
    const found = frame.agents.find((a) => a.agentId === viewOpts.selectedAgentId) ?? null;
    renderDissector(found);
  } else {
    renderDissector(null);
  }
}

function renderArenaView(): void {
  if (!bundle || !bundle.arenaCompare) {
    arenaDeltaBadge.textContent = "No arena_compare.json in this run";
    arenaStatGen0.textContent = "--";
    arenaStatEvo.textContent = "--";
    return;
  }
  const arena = bundle.arenaCompare;
  const sc = arena.scenarios[arenaScenario];
  const nFrames = sc.gen0.frames.length;
  arenaFrameIdx = Math.max(0, Math.min(nFrames - 1, arenaFrameIdx));
  arenaScrubber.max = String(Math.max(0, nFrames - 1));
  arenaScrubber.value = String(arenaFrameIdx);
  arenaTickReadout.textContent = `step ${arenaFrameIdx * arena.frame_step} / ${arena.steps}`;

  if (arenaScenario === "forage") {
    const g0 = sc.gen0.summary.mean_food_eaten ?? 0;
    const g1 = sc.evolved.summary.mean_food_eaten ?? 0;
    const t0 = ((sc.gen0.summary.mean_time_in_island ?? 0) * 100).toFixed(1);
    const t1 = ((sc.evolved.summary.mean_time_in_island ?? 0) * 100).toFixed(1);
    arenaStatGen0.textContent = `eaten=${g0.toFixed(2)} | in_island=${t0}%`;
    arenaStatEvo.textContent = `eaten=${g1.toFixed(2)} | in_island=${t1}%`;
    const ratio = g0 > 1e-4 ? g1 / g0 : 1.0;
    arenaDeltaBadge.textContent = `Evolved / Gen0 = ${ratio.toFixed(2)}x`;
    arenaDeltaBadge.className = `badge mono ${g1 > g0 ? "ok" : ""}`;
  } else {
    const d0 = sc.gen0.summary.delta_dist ?? 0;
    const d1 = sc.evolved.summary.delta_dist ?? 0;
    arenaStatGen0.textContent = `end_dist=${(sc.gen0.summary.mean_end_dist ?? 0).toFixed(1)} (Δ=${d0.toFixed(1)})`;
    arenaStatEvo.textContent = `end_dist=${(sc.evolved.summary.mean_end_dist ?? 0).toFixed(1)} (Δ=${d1.toFixed(1)})`;
    arenaDeltaBadge.textContent = `Δdist Evo - Gen0 = ${(d1 - d0).toFixed(2)}`;
    arenaDeltaBadge.className = `badge mono ${Math.abs(d1 - d0) > 2.0 ? "ok" : ""}`;
  }

  renderArenaCanvas(
    arenaCanvasGen0,
    sc.gen0,
    arenaFrameIdx,
    arena.world_size,
    arenaScenario,
    sc.center,
    sc.radius,
    sc.sigma,
  );
  renderArenaCanvas(
    arenaCanvasEvo,
    sc.evolved,
    arenaFrameIdx,
    arena.world_size,
    arenaScenario,
    sc.center,
    sc.radius,
    sc.sigma,
  );
}

function setTab(nextTab: "world" | "arena"): void {
  activeTab = nextTab;
  tabWorldBtn.classList.toggle("active", nextTab === "world");
  tabArenaBtn.classList.toggle("active", nextTab === "arena");
  worldLayout.classList.toggle("hidden", nextTab !== "world");
  arenaView.classList.toggle("hidden", nextTab !== "arena");
  if (nextTab === "arena") {
    renderArenaView();
  } else {
    renderCurrentFrame();
  }
}

function setBundle(nextBundle: RunBundle, sourceLabel: string): void {
  bundle = nextBundle;
  frameIdx = 0;
  playing = false;
  btnPlay.textContent = "Play";
  scrubber.max = String(Math.max(0, bundle.frames.length - 1));
  runBadge.textContent = `${bundle.manifest.experiment} (seed=${bundle.manifest.seed}) • ${sourceLabel}`;
  const firstAlive = bundle.frames[0]?.agents[0] ?? null;
  viewOpts.selectedAgentId = firstAlive ? firstAlive.agentId : null;

  arenaFrameIdx = 0;
  arenaPlaying = false;
  arenaPlayBtn.textContent = "Play Arena";
  tabArenaBtn.disabled = !bundle.arenaCompare;

  updateTelemetryBadges();
  renderCurrentFrame();
  if (activeTab === "arena") {
    renderArenaView();
  }
}

function animLoop(now: number): void {
  const dt = lastAnimTime > 0 ? now - lastAnimTime : 0;
  if (activeTab === "world" && playing && bundle && bundle.frames.length > 1) {
    accumMs += dt * speed;
    const stepMs = 120;
    if (accumMs >= stepMs) {
      const adv = Math.floor(accumMs / stepMs);
      accumMs -= adv * stepMs;
      frameIdx = (frameIdx + adv) % bundle.frames.length;
      renderCurrentFrame();
    }
  } else if (activeTab === "arena" && arenaPlaying && bundle?.arenaCompare) {
    arenaAccumMs += dt * speed;
    const stepMs = 80;
    const nFrames = bundle.arenaCompare.scenarios[arenaScenario].gen0.frames.length;
    if (nFrames > 1 && arenaAccumMs >= stepMs) {
      const adv = Math.floor(arenaAccumMs / stepMs);
      arenaAccumMs -= adv * stepMs;
      arenaFrameIdx = (arenaFrameIdx + adv) % nFrames;
      renderArenaView();
    }
  }
  lastAnimTime = now;
  requestAnimationFrame(animLoop);
}

tabWorldBtn.addEventListener("click", () => setTab("world"));
tabArenaBtn.addEventListener("click", () => setTab("arena"));

btnPlay.addEventListener("click", () => {
  playing = !playing;
  btnPlay.textContent = playing ? "Pause" : "Play";
});

speedSelect.addEventListener("change", () => {
  speed = parseFloat(speedSelect.value) || 1;
});

scrubber.addEventListener("input", () => {
  frameIdx = parseInt(scrubber.value, 10) || 0;
  renderCurrentFrame();
});

chkR.addEventListener("change", () => {
  viewOpts.showR = chkR.checked;
  renderCurrentFrame();
});
chkC1.addEventListener("change", () => {
  viewOpts.showC1 = chkC1.checked;
  renderCurrentFrame();
});
chkC2.addEventListener("change", () => {
  viewOpts.showC2 = chkC2.checked;
  renderCurrentFrame();
});
chkTrails.addEventListener("change", () => {
  viewOpts.showTrails = chkTrails.checked;
  renderCurrentFrame();
});
chkRadar.addEventListener("change", () => {
  viewOpts.showRadar = chkRadar.checked;
  renderCurrentFrame();
});
colorModeSelect.addEventListener("change", () => {
  const v = colorModeSelect.value;
  viewOpts.colorMode = v === "clade" ? "clade" : v === "hue" ? "hue" : "alpha";
  renderCurrentFrame();
});

btnResetView.addEventListener("click", () => {
  viewOpts.zoom = 1;
  viewOpts.panX = 0;
  viewOpts.panY = 0;
  renderCurrentFrame();
});

btnPickAlive.addEventListener("click", () => {
  if (!bundle) return;
  const frame = bundle.frames[frameIdx];
  if (!frame || frame.agents.length === 0) return;
  const chosen = frame.agents[Math.floor(Math.random() * frame.agents.length)];
  viewOpts.selectedAgentId = chosen.agentId;
  renderCurrentFrame();
});

arenaScenarioSelect.addEventListener("change", () => {
  arenaScenario = arenaScenarioSelect.value === "plume" ? "plume" : "forage";
  arenaFrameIdx = 0;
  renderArenaView();
});

arenaPlayBtn.addEventListener("click", () => {
  arenaPlaying = !arenaPlaying;
  arenaPlayBtn.textContent = arenaPlaying ? "Pause Arena" : "Play Arena";
});

arenaScrubber.addEventListener("input", () => {
  arenaFrameIdx = parseInt(arenaScrubber.value, 10) || 0;
  renderArenaView();
});

let dragging = false;
let dragMoved = false;
let dragStartX = 0;
let dragStartY = 0;

worldCanvas.addEventListener("mousedown", (e) => {
  dragging = true;
  dragMoved = false;
  dragStartX = e.clientX;
  dragStartY = e.clientY;
});

window.addEventListener("mousemove", (e) => {
  if (!dragging) return;
  const dx = e.clientX - dragStartX;
  const dy = e.clientY - dragStartY;
  if (Math.hypot(dx, dy) > 4) {
    dragMoved = true;
    viewOpts.panX += dx;
    viewOpts.panY += dy;
    dragStartX = e.clientX;
    dragStartY = e.clientY;
    renderCurrentFrame();
  }
});

window.addEventListener("mouseup", (e) => {
  if (!dragging) return;
  dragging = false;
  if (!dragMoved && bundle && e.target === worldCanvas) {
    const frame = bundle.frames[frameIdx];
    const hit = hitTestAgent(
      worldCanvas,
      e.clientX,
      e.clientY,
      frame,
      bundle.manifest.shape.world_size,
      viewOpts,
    );
    viewOpts.selectedAgentId = hit ? hit.agentId : null;
    renderCurrentFrame();
  }
});

worldCanvas.addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.12 : 0.89;
    viewOpts.zoom = Math.max(0.5, Math.min(8.0, viewOpts.zoom * factor));
    renderCurrentFrame();
  },
  { passive: false },
);

folderInput.addEventListener("change", async () => {
  if (!folderInput.files || folderInput.files.length === 0) return;
  try {
    const loaded = await loadRunFromFiles(folderInput.files);
    setBundle(loaded, "local folder");
  } catch (err) {
    runBadge.textContent = `Load error: ${(err as Error).message}`;
  }
});

async function bootstrap(): Promise<void> {
  try {
    const loaded = await loadRunFromUrl("/sample_run");
    setBundle(loaded, "sample_run");
  } catch (err) {
    runBadge.textContent = "Ready (load a run folder)";
    console.warn("No default sample_run available:", err);
  }
  requestAnimationFrame(animLoop);
}

void bootstrap();
