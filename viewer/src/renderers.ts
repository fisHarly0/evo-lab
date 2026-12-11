import type { AgentSnapshot, ArenaGroupData, FrameData, MetricPoint } from "./decoder.ts";

export interface WorldViewOptions {
  showR: boolean;
  showC1: boolean;
  showC2: boolean;
  showTrails: boolean;
  showRadar: boolean;
  colorMode: "alpha" | "hue" | "clade";
  zoom: number;
  panX: number;
  panY: number;
  selectedAgentId: number | null;
}

export function alphaToColor(alpha: number): string {
  // 0.0 (grazer: emerald/cyan) -> 0.5 (amber) -> 1.0 (predator: crimson)
  const a = Math.max(0, Math.min(1, alpha));
  if (a < 0.5) {
    const t = a * 2;
    const r = Math.round(34 + (245 - 34) * t);
    const g = Math.round(211 + (158 - 211) * t);
    const b = Math.round(153 + (11 - 153) * t);
    return `rgb(${r},${g},${b})`;
  }
  const t = (a - 0.5) * 2;
  const r = Math.round(245 + (239 - 245) * t);
  const g = Math.round(158 + (68 - 158) * t);
  const b = Math.round(11 + (68 - 11) * t);
  return `rgb(${r},${g},${b})`;
}

export function cladeToColor(cladeId: number): string {
  const hue = (cladeId * 137.508) % 360;
  return `hsl(${hue.toFixed(1)}, 78%, 58%)`;
}

export function hueToColor(hue: number): string {
  const deg = (((hue % 1) + 1) % 1) * 360;
  return `hsl(${deg.toFixed(1)}, 82%, 56%)`;
}

function agentColor(ag: AgentSnapshot, mode: "alpha" | "hue" | "clade"): string {
  if (mode === "hue") return hueToColor(ag.hue);
  if (mode === "clade") return cladeToColor(ag.cladeId);
  return alphaToColor(ag.alpha);
}

let offscreenGrid: HTMLCanvasElement | null = null;
let offscreenImg: ImageData | null = null;

export function renderWorldCanvas(
  canvas: HTMLCanvasElement,
  frames: FrameData[],
  frameIdx: number,
  gridSize: number,
  worldSize: number,
  opts: WorldViewOptions,
): void {
  const frame = frames[frameIdx];
  if (!frame) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const w = canvas.width;
  const h = canvas.height;
  ctx.fillStyle = "#06080c";
  ctx.fillRect(0, 0, w, h);

  if (!offscreenGrid || offscreenGrid.width !== gridSize) {
    offscreenGrid = document.createElement("canvas");
    offscreenGrid.width = gridSize;
    offscreenGrid.height = gridSize;
    const octx = offscreenGrid.getContext("2d");
    offscreenImg = octx ? octx.createImageData(gridSize, gridSize) : null;
  }

  ctx.save();
  ctx.translate(w * 0.5 + opts.panX, h * 0.5 + opts.panY);
  ctx.scale(opts.zoom, opts.zoom);
  ctx.translate(-w * 0.5, -h * 0.5);

  // Draw Eulerian fields via upscaled offscreen ImageData
  if (offscreenGrid && offscreenImg) {
    const data = offscreenImg.data;
    const nCells = gridSize * gridSize;
    for (let i = 0; i < nCells; i++) {
      const rVal = opts.showR ? frame.gridR[i] : 0;
      const c1Val = opts.showC1 ? frame.gridC1[i] : 0;
      const c2Val = opts.showC2 ? frame.gridC2[i] : 0;

      const rr = Math.min(255, Math.round(c2Val * 0.85 + rVal * 0.08));
      const gg = Math.min(255, Math.round(rVal * 0.58 + c1Val * 0.65));
      const bb = Math.min(255, Math.round(c1Val * 0.95 + c2Val * 0.85 + rVal * 0.16));

      const p = i * 4;
      data[p] = rr;
      data[p + 1] = gg;
      data[p + 2] = bb;
      data[p + 3] = 255;
    }
    const octx = offscreenGrid.getContext("2d");
    if (octx) {
      octx.putImageData(offscreenImg, 0, 0);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(offscreenGrid, 0, 0, w, h);
    }
  }

  // Draw world border
  ctx.strokeStyle = "#263248";
  ctx.lineWidth = 1.5 / opts.zoom;
  ctx.strokeRect(0, 0, w, h);

  const scale = w / worldSize;
  const agentMap = new Map<number, AgentSnapshot>();
  for (const ag of frame.agents) {
    agentMap.set(ag.agentId, ag);
  }

  // Motion trails (last 15 frames per currently alive agent)
  if (opts.showTrails && frameIdx > 0) {
    const startIdx = Math.max(0, frameIdx - 14);
    const trailPts = new Map<number, Array<{ x: number; y: number }>>();
    for (const ag of frame.agents) {
      trailPts.set(ag.agentId, []);
    }
    for (let f = startIdx; f <= frameIdx; f++) {
      for (const ag of frames[f].agents) {
        const list = trailPts.get(ag.agentId);
        if (list) list.push({ x: ag.x, y: ag.y });
      }
    }
    ctx.lineWidth = 1.15 / opts.zoom;
    for (const ag of frame.agents) {
      const pts = trailPts.get(ag.agentId);
      if (!pts || pts.length < 2) continue;
      const baseColor = agentColor(ag, opts.colorMode);
      ctx.strokeStyle = baseColor;
      ctx.globalAlpha = opts.selectedAgentId === ag.agentId ? 0.85 : 0.32;
      ctx.beginPath();
      ctx.moveTo(pts[0].x * scale, pts[0].y * scale);
      for (let k = 1; k < pts.length; k++) {
        const dx = Math.abs(pts[k].x - pts[k - 1].x);
        const dy = Math.abs(pts[k].y - pts[k - 1].y);
        if (dx > worldSize * 0.45 || dy > worldSize * 0.45) {
          ctx.moveTo(pts[k].x * scale, pts[k].y * scale);
        } else {
          ctx.lineTo(pts[k].x * scale, pts[k].y * scale);
        }
      }
      ctx.stroke();
    }
    ctx.globalAlpha = 1.0;
  }

  // Predation siphon lines (biteTargetId > 0)
  for (const ag of frame.agents) {
    if (ag.biteTargetId > 0) {
      const victim = agentMap.get(ag.biteTargetId);
      if (victim) {
        const dx = Math.abs(victim.x - ag.x);
        const dy = Math.abs(victim.y - ag.y);
        if (dx < worldSize * 0.45 && dy < worldSize * 0.45) {
          ctx.beginPath();
          ctx.moveTo(victim.x * scale, victim.y * scale);
          ctx.lineTo(ag.x * scale, ag.y * scale);
          ctx.strokeStyle = "#fb7185";
          ctx.lineWidth = 2.0 / opts.zoom;
          ctx.stroke();

          ctx.beginPath();
          ctx.arc(victim.x * scale, victim.y * scale, Math.max(4, victim.size * scale), 0, Math.PI * 2);
          ctx.strokeStyle = "rgba(251, 113, 133, 0.85)";
          ctx.lineWidth = 1.5 / opts.zoom;
          ctx.stroke();
        }
      }
    }
  }

  // Selected agent sensory radar (3 vision sectors + 3 chemical/resource antennae)
  if (opts.showRadar && opts.selectedAgentId !== null) {
    const sel = agentMap.get(opts.selectedAgentId);
    if (sel) {
      const sx = sel.x * scale;
      const sy = sel.y * scale;
      const visionRadPx = 36.0 * scale;

      // Detect occupied vision sectors
      let hasCenter = false;
      let hasLeft = false;
      let hasRight = false;
      const fx = Math.cos(sel.heading);
      const fy = Math.sin(sel.heading);
      for (const other of frame.agents) {
        if (other.agentId === sel.agentId) continue;
        let dx = other.x - sel.x;
        let dy = other.y - sel.y;
        dx -= worldSize * Math.round(dx / worldSize);
        dy -= worldSize * Math.round(dy / worldSize);
        const d = Math.hypot(dx, dy);
        if (d > 36.0 || d < 1e-4) continue;
        const cosRel = (dx * fx + dy * fy) / d;
        const sinRel = (-dx * fy + dy * fx) / d;
        const relAngle = Math.atan2(sinRel, cosRel);
        if (Math.abs(relAngle) <= Math.PI / 6) hasCenter = true;
        else if (relAngle > Math.PI / 6 && relAngle <= (2 * Math.PI) / 3) hasLeft = true;
        else if (relAngle < -Math.PI / 6 && relAngle >= (-2 * Math.PI) / 3) hasRight = true;
      }

      const sectors: Array<[number, number, boolean]> = [
        [sel.heading - Math.PI / 6, sel.heading + Math.PI / 6, hasCenter],
        [sel.heading + Math.PI / 6, sel.heading + (2 * Math.PI) / 3, hasLeft],
        [sel.heading - (2 * Math.PI) / 3, sel.heading - Math.PI / 6, hasRight],
      ];
      for (const [a0, a1, active] of sectors) {
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.arc(sx, sy, visionRadPx, a0, a1);
        ctx.closePath();
        ctx.fillStyle = active ? "rgba(56, 189, 248, 0.22)" : "rgba(148, 163, 184, 0.08)";
        ctx.fill();
        ctx.strokeStyle = active ? "rgba(56, 189, 248, 0.72)" : "rgba(148, 163, 184, 0.28)";
        ctx.lineWidth = 1.0 / opts.zoom;
        ctx.stroke();
      }

      // 3 chemical/resource sensor points (center, +0.5 rad, -0.5 rad at size + 3.0)
      const sDist = (sel.size + 3.0) * scale;
      for (const ang of [sel.heading, sel.heading + 0.5, sel.heading - 0.5]) {
        const ax = sx + Math.cos(ang) * sDist;
        const ay = sy + Math.sin(ang) * sDist;
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(ax, ay);
        ctx.strokeStyle = "rgba(250, 204, 21, 0.65)";
        ctx.lineWidth = 1.0 / opts.zoom;
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(ax, ay, 2.2 / opts.zoom, 0, Math.PI * 2);
        ctx.fillStyle = "#facc15";
        ctx.fill();
      }
    }
  }

  // Draw agents
  for (const ag of frame.agents) {
    const cx = ag.x * scale;
    const cy = ag.y * scale;
    const rad = Math.max(2.2, ag.size * scale * 0.72);

    // Bite flash ring
    if (ag.bite > 0.15) {
      ctx.beginPath();
      ctx.arc(cx, cy, rad + 3.5 / opts.zoom, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(248, 113, 113, ${Math.min(0.9, ag.bite)})`;
      ctx.lineWidth = 1.6 / opts.zoom;
      ctx.stroke();
    }

    // Body circle
    ctx.beginPath();
    ctx.arc(cx, cy, rad, 0, Math.PI * 2);
    ctx.fillStyle = agentColor(ag, opts.colorMode);
    ctx.fill();

    // Selection highlight
    if (opts.selectedAgentId === ag.agentId) {
      ctx.beginPath();
      ctx.arc(cx, cy, rad + 5.5 / opts.zoom, 0, Math.PI * 2);
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2.2 / opts.zoom;
      ctx.stroke();
    }

    // Heading tick
    const hx = cx + Math.cos(ag.heading) * (rad + 2.5 / opts.zoom);
    const hy = cy + Math.sin(ag.heading) * (rad + 2.5 / opts.zoom);
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(hx, hy);
    ctx.strokeStyle = "#f8fafc";
    ctx.lineWidth = 1.2 / opts.zoom;
    ctx.stroke();
  }

  ctx.restore();
}

export function hitTestAgent(
  canvas: HTMLCanvasElement,
  clientX: number,
  clientY: number,
  frame: FrameData,
  worldSize: number,
  opts: WorldViewOptions,
): AgentSnapshot | null {
  const rect = canvas.getBoundingClientRect();
  const px = ((clientX - rect.left) / rect.width) * canvas.width;
  const py = ((clientY - rect.top) / rect.height) * canvas.height;

  const w = canvas.width;
  const h = canvas.height;
  // Invert transform: worldCanvasPt = (p - w/2 - pan) / zoom + w/2
  const wxCanvas = (px - w * 0.5 - opts.panX) / opts.zoom + w * 0.5;
  const wyCanvas = (py - h * 0.5 - opts.panY) / opts.zoom + h * 0.5;

  const scale = w / worldSize;
  let best: AgentSnapshot | null = null;
  let bestDist = 18 / opts.zoom;

  for (const ag of frame.agents) {
    const dx = ag.x * scale - wxCanvas;
    const dy = ag.y * scale - wyCanvas;
    const d = Math.hypot(dx, dy);
    const hitR = Math.max(8 / opts.zoom, ag.size * scale);
    if (d <= hitR && d < bestDist) {
      bestDist = d;
      best = ag;
    }
  }
  return best;
}

export function renderPhaseSpace(
  canvas: HTMLCanvasElement,
  frame: FrameData,
  selectedAgentId: number | null,
): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const w = canvas.width;
  const h = canvas.height;
  const pad = { l: 38, r: 12, t: 12, b: 26 };

  ctx.fillStyle = "#0a0e16";
  ctx.fillRect(0, 0, w, h);

  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  // Grid lines
  ctx.strokeStyle = "#1c2433";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = pad.t + (ph * i) / 4;
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(w - pad.r, y);
    ctx.stroke();
  }

  // Axes labels
  ctx.fillStyle = "#8b98b0";
  ctx.font = "10px monospace";
  ctx.fillText("1.0", 8, pad.t + 8);
  ctx.fillText("0.5", 8, pad.t + ph * 0.5 + 3);
  ctx.fillText("0.0", 8, pad.t + ph);
  ctx.fillText("size 1.2", pad.l, h - 7);
  ctx.fillText("4.0", w - 28, h - 7);
  ctx.fillText("α", 14, pad.t + ph * 0.5 - 12);

  // Scatter points
  for (const ag of frame.agents) {
    const nx = Math.max(0, Math.min(1, (ag.size - 1.2) / 2.8));
    const ny = Math.max(0, Math.min(1, ag.alpha));
    const x = pad.l + nx * pw;
    const y = pad.t + (1 - ny) * ph;
    ctx.fillStyle = alphaToColor(ag.alpha);
    ctx.globalAlpha = selectedAgentId === ag.agentId ? 1.0 : 0.78;
    ctx.beginPath();
    ctx.arc(x, y, selectedAgentId === ag.agentId ? 5 : 2.8, 0, Math.PI * 2);
    ctx.fill();
    if (selectedAgentId === ag.agentId) {
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }
  }
  ctx.globalAlpha = 1.0;
}

function drawLineSeries(
  ctx: CanvasRenderingContext2D,
  pts: number[],
  maxVal: number,
  color: string,
  padL: number,
  padT: number,
  pw: number,
  ph: number,
): void {
  if (pts.length === 0) return;
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  for (let i = 0; i < pts.length; i++) {
    const x = padL + (pts.length === 1 ? 0 : (i / (pts.length - 1)) * pw);
    const y = padT + (1 - Math.min(1, Math.max(0, pts[i] / maxVal))) * ph;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
}

export function renderTelemetryCharts(
  popCanvas: HTMLCanvasElement,
  alphaCanvas: HTMLCanvasElement,
  chemCanvas: HTMLCanvasElement,
  metrics: MetricPoint[],
  currentTick: number,
): void {
  const drawCursor = (ctx: CanvasRenderingContext2D, w: number, h: number, padL: number, padR: number) => {
    if (metrics.length < 2) return;
    const t0 = metrics[0].tick;
    const t1 = metrics[metrics.length - 1].tick;
    const frac = Math.max(0, Math.min(1, (currentTick - t0) / Math.max(1, t1 - t0)));
    const x = padL + frac * (w - padL - padR);
    ctx.strokeStyle = "rgba(56, 189, 248, 0.75)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, 6);
    ctx.lineTo(x, h - 14);
    ctx.stroke();
  };

  // Chart 1: Population & Graze/Predation Ratio
  const c1 = popCanvas.getContext("2d");
  if (c1) {
    const w = popCanvas.width;
    const h = popCanvas.height;
    c1.fillStyle = "#0a0e16";
    c1.fillRect(0, 0, w, h);
    if (metrics.length > 0) {
      const maxPop = Math.max(10, ...metrics.map((m) => m.pop));
      const padL = 34;
      const padR = 8;
      const padT = 10;
      const pw = w - padL - padR;
      const ph = h - 26;
      drawLineSeries(c1, metrics.map((m) => m.pop), maxPop, "#38bdf8", padL, padT, pw, ph);
      drawLineSeries(c1, metrics.map((m) => m.predation_ratio * maxPop), maxPop, "#f87171", padL, padT, pw, ph);
      drawCursor(c1, w, h, padL, padR);
      c1.fillStyle = "#8b98b0";
      c1.font = "10px monospace";
      c1.fillText(`pop≤${maxPop}`, 4, 14);
      c1.fillStyle = "#38bdf8";
      c1.fillText("pop", padL, h - 3);
      c1.fillStyle = "#f87171";
      c1.fillText("pred_ratio", padL + 34, h - 3);
    }
  }

  // Chart 2: Trophic alpha temporal heatmap (20 bins x time)
  const c2 = alphaCanvas.getContext("2d");
  if (c2) {
    const w = alphaCanvas.width;
    const h = alphaCanvas.height;
    c2.fillStyle = "#0a0e16";
    c2.fillRect(0, 0, w, h);
    if (metrics.length > 0) {
      const padL = 26;
      const padR = 8;
      const padT = 8;
      const pw = w - padL - padR;
      const ph = h - 22;
      const cols = metrics.length;
      const colW = Math.max(1, pw / cols);
      const binH = ph / 20;
      for (let i = 0; i < cols; i++) {
        const hist = metrics[i].alpha_hist;
        const x = padL + i * colW;
        for (let b = 0; b < 20; b++) {
          const val = Math.min(1, (hist[b] ?? 0) * 4.5);
          if (val > 0.01) {
            const r = Math.round(20 + 235 * val);
            const g = Math.round(40 + 180 * val * (1 - val * 0.4));
            const bl = Math.round(90 + 120 * (1 - val));
            c2.fillStyle = `rgb(${r},${g},${bl})`;
            const y = padT + (19 - b) * binH;
            c2.fillRect(x, y, Math.ceil(colW), Math.ceil(binH));
          }
        }
      }
      drawCursor(c2, w, h, padL, padR);
      c2.fillStyle = "#8b98b0";
      c2.font = "10px monospace";
      c2.fillText("1", 6, 14);
      c2.fillText("0", 6, h - 16);
    }
  }

  // Chart 3: Chemical Emission & Mutual Info
  const c3 = chemCanvas.getContext("2d");
  if (c3) {
    const w = chemCanvas.width;
    const h = chemCanvas.height;
    c3.fillStyle = "#0a0e16";
    c3.fillRect(0, 0, w, h);
    if (metrics.length > 0) {
      const padL = 32;
      const padR = 8;
      const padT = 10;
      const pw = w - padL - padR;
      const ph = h - 26;
      const maxY = Math.max(
        0.1,
        ...metrics.map((m) => Math.max(m.mean_emit_c1, m.mean_emit_c2, m.mi_c1_resource, m.mi_c2_resource)),
      );
      drawLineSeries(c3, metrics.map((m) => m.mean_emit_c1), maxY, "#22d3ee", padL, padT, pw, ph);
      drawLineSeries(c3, metrics.map((m) => m.mean_emit_c2), maxY, "#e879f9", padL, padT, pw, ph);
      drawLineSeries(c3, metrics.map((m) => m.mi_c1_resource), maxY, "#facc15", padL, padT, pw, ph);
      drawCursor(c3, w, h, padL, padR);
      c3.fillStyle = "#22d3ee";
      c3.font = "10px monospace";
      c3.fillText("emitC1", padL, h - 3);
      c3.fillStyle = "#e879f9";
      c3.fillText("emitC2", padL + 48, h - 3);
      c3.fillStyle = "#facc15";
      c3.fillText("I(C1;R)", padL + 96, h - 3);
    }
  }
}

export function renderArenaCanvas(
  canvas: HTMLCanvasElement,
  group: ArenaGroupData,
  frameIdx: number,
  worldSize: number,
  scenario: "forage" | "plume",
  center: [number, number],
  targetRadius: number,
  sigma: number,
): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const w = canvas.width;
  const h = canvas.height;
  const scale = w / worldSize;

  ctx.fillStyle = "#06090e";
  ctx.fillRect(0, 0, w, h);

  // Radial food island or C1 plume glow
  const cx = center[0] * scale;
  const cy = center[1] * scale;
  const gradR = sigma * 2.5 * scale;
  const grad = ctx.createRadialGradient(cx, cy, 0, cx, cy, gradR);
  if (scenario === "forage") {
    grad.addColorStop(0, "rgba(34, 197, 94, 0.55)");
    grad.addColorStop(0.55, "rgba(16, 185, 129, 0.22)");
    grad.addColorStop(1, "rgba(6, 9, 14, 0)");
  } else {
    grad.addColorStop(0, "rgba(34, 211, 238, 0.65)");
    grad.addColorStop(0.55, "rgba(56, 189, 248, 0.24)");
    grad.addColorStop(1, "rgba(6, 9, 14, 0)");
  }
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  // Target zone ring
  ctx.beginPath();
  ctx.arc(cx, cy, targetRadius * scale, 0, Math.PI * 2);
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = scenario === "forage" ? "rgba(74, 222, 128, 0.5)" : "rgba(34, 211, 238, 0.6)";
  ctx.lineWidth = 1.2;
  ctx.stroke();
  ctx.setLineDash([]);

  const frames = group.frames;
  if (frames.length === 0) return;
  const clampedIdx = Math.max(0, Math.min(frames.length - 1, frameIdx));
  const current = frames[clampedIdx];

  // 15-frame trails
  const startF = Math.max(0, clampedIdx - 14);
  for (let i = 0; i < current.length; i++) {
    const alpha = current[i][4];
    ctx.strokeStyle = alphaToColor(alpha);
    ctx.globalAlpha = 0.45;
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    let started = false;
    let prevX = 0;
    let prevY = 0;
    for (let f = startF; f <= clampedIdx; f++) {
      const pt = frames[f][i];
      if (!pt) continue;
      if (!started) {
        ctx.moveTo(pt[0] * scale, pt[1] * scale);
        started = true;
      } else if (Math.abs(pt[0] - prevX) > worldSize * 0.45 || Math.abs(pt[1] - prevY) > worldSize * 0.45) {
        ctx.moveTo(pt[0] * scale, pt[1] * scale);
      } else {
        ctx.lineTo(pt[0] * scale, pt[1] * scale);
      }
      prevX = pt[0];
      prevY = pt[1];
    }
    ctx.stroke();
  }
  ctx.globalAlpha = 1.0;

  // Agents
  for (const ag of current) {
    const [ax, ay, heading, size, alpha] = ag;
    const px = ax * scale;
    const py = ay * scale;
    const rad = Math.max(2.6, size * scale * 0.78);

    ctx.beginPath();
    ctx.arc(px, py, rad, 0, Math.PI * 2);
    ctx.fillStyle = alphaToColor(alpha);
    ctx.fill();

    ctx.beginPath();
    ctx.moveTo(px, py);
    ctx.lineTo(px + Math.cos(heading) * (rad + 3.5), py + Math.sin(heading) * (rad + 3.5));
    ctx.strokeStyle = "#f8fafc";
    ctx.lineWidth = 1.3;
    ctx.stroke();
  }
}
