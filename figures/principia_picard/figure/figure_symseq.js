// Principia-M (SymSeq) Architecture — Editorial Monochrome Schematic (Pure White Ground)
// Faithful to models/principia.py (CONFIGS['m'], loop_mode='symseq', use_pc=True)
// Same controlled template as Picard; highlights Predictive-Coding Error Gate + Symmetric Sequential (A→B / B→A) Fusion
// Hero: none, neural architecture schematic (P1/P30 flat diagrammatic register)

export const figure = {
  width: 183,
  height: 118,
  name: 'principia_symseq_arch',
  format: 'journal',
};

export default function draw(F, L) {
  const root = F.root;
  const W = L.mm(figure.width);
  const H = L.mm(figure.height);

  const M = {
    canvas: '#ffffff',
    ink: '#171a1f',
    muted: '#5c6470',
    subtle: '#8b94a0',
    border: '#252a31',
    boxBorder: '#b6bfc9',
    layerBg: '#f2f4f7',
    attnFill: '#e3e8f0',
    mlpFill: '#f0efe9',
    normFill: '#ffffff',
    softFill: '#dae1ec',
    seqFill: '#e8ecf3',    // quiet slate tint for symmetric sequential paths A→B / B→A
    homeoFill: '#f7f8fa',
    cardBack1: '#f5f6f8',
    cardBack2: '#eaecef',
    white: '#ffffff',
  };

  L.rect(root, 0, 0, W, H, { fill: M.canvas, stroke: 'none' });

  function card(parent, x, y, w, h, opts = {}) {
    const {
      fill = M.white,
      stroke = M.border,
      width = 0.85,
      r = 5.5,
      dash,
      lines = [],
      lineGap = 2.2,
    } = opts;
    const g = L.group(parent, {});
    L.rect(g, x, y, w, h, { fill, stroke, width, r, dash });
    const cx = x + w / 2;
    const cy = y + h / 2;
    if (lines.length === 1) {
      const ln = lines[0];
      L.text(g, cx, cy + 0.35, ln.text, {
        size: ln.size ?? 6.8,
        weight: ln.weight ?? 500,
        anchor: 'middle',
        valign: 'middle',
        color: ln.color ?? M.ink,
      });
    } else if (lines.length > 1) {
      const totalH =
        lines.reduce((s, ln) => s + (ln.size ?? 6.5), 0) + lineGap * (lines.length - 1);
      let curY = cy - totalH / 2;
      for (const ln of lines) {
        const sz = ln.size ?? 6.5;
        L.text(g, cx, curY + sz / 2 + 0.25, ln.text, {
          size: sz,
          weight: ln.weight ?? 500,
          anchor: 'middle',
          valign: 'middle',
          color: ln.color ?? M.ink,
        });
        curY += sz + lineGap;
      }
    }
    return { x, y, w, h, cx, cy, x1: x + w, y1: y + h };
  }

  function arr(parent, pts, opts = {}) {
    const base = {
      stroke: M.ink,
      width: 0.9,
      head: 3.3,
      headWidth: 2.3,
      radius: 6.0,
      ...opts,
    };
    if (pts.length === 2) return L.arrow(parent, pts[0], pts[1], base);
    return L.arrow(parent, pts[0], pts[pts.length - 1], {
      ...base,
      via: pts.slice(1, -1),
    });
  }

  function wire(parent, pts, opts = {}) {
    return L.arrow(parent, pts[0], pts[pts.length - 1], {
      stroke: M.ink,
      width: 0.9,
      radius: 6.0,
      noHead: true,
      via: pts.length > 2 ? pts.slice(1, -1) : undefined,
      ...opts,
    });
  }

  function pillar(parent, x, y, w, h, label, sub) {
    const g = L.group(parent, {});
    L.rect(g, x + 5, y - 5, w, h, { fill: M.cardBack2, stroke: '#9aa3af', width: 0.65, r: 6.5 });
    L.rect(g, x + 2.5, y - 2.5, w, h, { fill: M.cardBack1, stroke: '#6c7581', width: 0.72, r: 6.5 });
    L.rect(g, x, y, w, h, { fill: M.layerBg, stroke: M.border, width: 0.88, r: 6.5 });
    L.text(g, x + w / 2, y + h / 2 - 4.5, label, {
      size: 7.2, weight: 700, anchor: 'middle', valign: 'middle', color: M.ink,
    });
    L.text(g, x + w / 2, y + h / 2 + 5.5, sub, {
      size: 5.5, weight: 400, anchor: 'middle', valign: 'middle', color: M.muted,
    });
    return { x, y, w, h, cx: x + w / 2, cy: y + h / 2, x1: x + w, y1: y + h };
  }

  // ---- 0. Editorial Title ----
  L.text(root, 18, 17, 'Principia-M', {
    size: 13.0, weight: 700, color: M.ink, valign: 'middle',
  });
  L.text(root, 96, 17.5, 'SymSeq Cell-State World Model', {
    size: 7.4, weight: 400, color: M.muted, valign: 'middle',
  });

  // ---- 1. Left Inputs ----
  L.text(root, 62, 162, 'Perturbation', {
    size: 6.7, weight: 500, anchor: 'middle', valign: 'middle', color: M.ink,
  });
  const pertEnc = card(root, 22, 180, 80, 30, {
    fill: M.normFill,
    lines: [
      { text: 'Perturbation', size: 6.7, weight: 500 },
      { text: 'Encoder', size: 6.7, weight: 500 },
    ],
  });
  arr(root, [[62, 168], [62, pertEnc.y]], { gap1: 0.6 });

  const cellEnc = card(root, 22, 249, 80, 30, {
    fill: M.normFill,
    lines: [
      { text: 'Cell State', size: 6.7, weight: 500 },
      { text: 'Encoder', size: 6.7, weight: 500 },
    ],
  });
  L.text(root, 62, 298, 'Cell State', {
    size: 6.7, weight: 500, anchor: 'middle', valign: 'middle', color: M.ink,
  });
  arr(root, [[62, 291], [62, cellEnc.y1]], { gap1: 0.6 });

  // ---- 2. Open Hero Layer: Step K_1 (SymSeq: Predictive-Coding Gate + Fixed Damped Mix) ----
  const lX = 126;
  const lW = 148;
  const lY = 66;
  const lH = 216;
  const bx = 194;

  L.rect(root, lX, lY, lW, lH, {
    fill: M.layerBg, stroke: M.boxBorder, width: 0.85, r: 10,
  });
  L.text(root, bx + 2, lY + lH + 13, 'Step K_{1}  (3 × PC-CellStateBlock)', {
    size: 6.6, weight: 600, anchor: 'middle', valign: 'middle', color: M.ink,
  });

  const attn = card(root, bx - 46, 214, 92, 30, {
    fill: M.attnFill,
    lines: [
      { text: 'Entropy-Gated', size: 6.5, weight: 500 },
      { text: 'Slot Attention', size: 6.5, weight: 500 },
    ],
  });

  // Signature SymSeq Block Mechanism: Predictive-Coding + Entropy Error Gate (use_pc = True)!
  const gateY = 198;
  L.circle(root, bx, gateY, 5.2, { fill: M.white, stroke: M.ink, width: 0.85 });
  L.text(root, bx, gateY + 0.35, '×', {
    size: 8.0, weight: 600, anchor: 'middle', valign: 'middle', color: M.ink,
  });
  const pcPill = card(root, bx + 16, gateY - 10, 52, 20, {
    fill: M.white, stroke: M.ink, width: 0.78, r: 4.5,
    lines: [
      { text: 'Entropy &', size: 5.4, weight: 500, color: M.ink },
      { text: 'PC Error Gate', size: 5.4, weight: 600, color: M.ink },
    ],
    lineGap: 1.4,
  });
  arr(root, [[pcPill.x, gateY], [bx + 5.2, gateY]], { width: 0.78, head: 2.5, headWidth: 1.7 });

  const an1 = card(root, bx - 44, 170, 88, 16, {
    fill: M.normFill, r: 5, lines: [{ text: 'Add & Norm', size: 6.5, weight: 500 }],
  });
  const mlp = card(root, bx - 44, 142, 88, 19, {
    fill: M.mlpFill, r: 5.5, lines: [{ text: 'SwiGLU MLP', size: 6.6, weight: 500 }],
  });
  const an2 = card(root, bx - 44, 117, 88, 16, {
    fill: M.normFill, r: 5, lines: [{ text: 'Add & Norm', size: 6.5, weight: 500 }],
  });
  const homeo = card(root, bx - 44, 96.5, 88, 14, {
    fill: M.homeoFill, stroke: '#6c7581', width: 0.72, r: 4.5,
    lines: [{ text: 'Homeostatic Pull', size: 6.0, weight: 500, color: M.muted }],
  });
  // Fixed 0.55 Z + 0.45 Z_cand damped mix (SymSeq uses fixed damping instead of Picard α)
  const damp = card(root, bx - 46, 73, 92, 17, {
    fill: M.softFill, r: 5.5, lines: [{ text: 'Damped Mix  (0.55)', size: 6.5, weight: 600 }],
  });

  // Wiring inside Step K1
  const entryY = cellEnc.cy;
  arr(
    root,
    [[pertEnc.x1, pertEnc.cy], [113, pertEnc.cy], [113, 254], [bx - 26, 254], [bx - 26, attn.y1]],
    { gap1: 0.5, head: 2.9, headWidth: 2.0 }
  );
  L.text(root, 112, 188.5, 'Clamp', {
    size: 5.5, weight: 400, anchor: 'middle', valign: 'middle', color: M.muted,
  });

  wire(root, [[cellEnc.x1, entryY], [bx, entryY]]);
  L.text(root, 112, entryY + 6.8, 'Basal', {
    size: 5.5, weight: 400, anchor: 'middle', valign: 'middle', color: M.muted,
  });

  arr(root, [[bx, entryY], [bx, attn.y1]], { gap1: 0.5, head: 2.9, headWidth: 2.0 });
  arr(root, [[bx - 12, entryY], [bx + 26, entryY], [bx + 26, attn.y1]], {
    gap1: 0.5, head: 2.9, headWidth: 2.0,
  });

  const resL = 136;
  arr(root, [[bx, entryY], [resL, entryY], [resL, an1.cy], [an1.x, an1.cy]], {
    width: 0.82, head: 2.7, headWidth: 1.9, gap1: 0.5,
  });
  arr(root, [[bx, 165], [resL, 165], [resL, an2.cy], [an2.x, an2.cy]], {
    width: 0.82, head: 2.7, headWidth: 1.9, gap1: 0.5,
  });
  const resR = 264;
  arr(root, [[bx + 12, entryY], [resR, entryY], [resR, damp.cy], [damp.x1, damp.cy]], {
    stroke: M.muted, width: 0.78, dash: '2.6 1.8', head: 2.7, headWidth: 1.9, gap1: 0.5,
  });

  arr(root, [[bx, attn.y], [bx, gateY + 5.2]], { width: 0.85, head: 2.7, headWidth: 1.9 });
  arr(root, [[bx, gateY - 5.2], [bx, an1.y1]], { width: 0.85, head: 2.7, headWidth: 1.9 });
  arr(root, [[bx, an1.y], [bx, mlp.y1]], { width: 0.85, head: 2.8, headWidth: 1.9 });
  arr(root, [[bx, mlp.y], [bx, an2.y1]], { width: 0.85, head: 2.8, headWidth: 1.9 });
  arr(root, [[bx, an2.y], [bx, homeo.y1]], { width: 0.8, head: 2.6, headWidth: 1.8 });
  arr(root, [[bx, homeo.y], [bx, damp.y1]], { width: 0.85, head: 2.8, headWidth: 1.9 });

  // ---- 3. Column 3 — Simultaneous Unrolled Steps (top) + Symmetric Sequential Paths A→B / B→A (bottom) ----
  const pY = 122;
  const pH = 62;
  const pW = 34;
  const k2 = pillar(root, 288, pY, pW, pH, 'K_{2}', 'simul.');
  const kn = pillar(root, 342, pY, pW, pH, 'K_{n}', 'n = 4→8');

  // Graceful S-curve from Step K1 → Simultaneous K2
  arr(root, [[bx, damp.y], [bx, 56], [280, 56], [280, k2.cy], [k2.x, k2.cy]], {
    width: 0.92, radius: 7.0, gap1: 0.6,
  });
  L.text(root, 332, k2.cy - 0.5, '···', {
    size: 8.8, weight: 700, anchor: 'middle', valign: 'middle', color: M.ink,
  });
  arr(root, [[337.5, k2.cy], [kn.x, kn.cy]], { width: 0.88, head: 2.7, headWidth: 1.9, gap1: 0.5 });

  // Signature SymSeq Sequential Pair Paths (A→B and B→A) cleanly stacked below K2 ... Kn!
  const seqBox = card(root, 288, 200, 88, 44, {
    fill: M.seqFill, stroke: M.border, width: 0.82, r: 6.5,
    lines: [
      { text: 'Sequential Paths', size: 6.2, weight: 600, color: M.ink },
      { text: 'Z_{A→B}  &  Z_{B→A}', size: 5.9, weight: 500, color: M.ink },
      { text: '½(Z_{A→B} + Z_{B→A})', size: 5.4, weight: 400, color: M.muted },
    ],
    lineGap: 2.0,
  });
  // Clean branch from the S-curve vertical drop (x = 280) down into Sequential Paths!
  arr(root, [[280, k2.cy], [280, seqBox.cy], [seqBox.x, seqBox.cy]], {
    stroke: M.ink, width: 0.82, radius: 6.0, head: 2.7, headWidth: 1.9, gap1: 0.6,
  });

  // Symmetric Fusion circle/node merging Simultaneous (kn) + Sequential (seqBox) before Consensus!
  const fuseX = 394;
  const fuseY = 194;
  L.circle(root, fuseX, fuseY, 7.0, { fill: M.softFill, stroke: M.ink, width: 0.88 });
  L.text(root, fuseX, fuseY + 0.35, '⊕', {
    size: 9.2, weight: 500, anchor: 'middle', valign: 'middle', color: M.ink,
  });
  L.text(root, fuseX + 2, 233, 'Sym. Fusion', {
    size: 5.5, weight: 500, anchor: 'middle', valign: 'middle', color: M.muted,
  });

  arr(root, [[kn.x1 + 5, kn.cy], [fuseX, kn.cy], [fuseX, fuseY - 7.0]], {
    width: 0.85, radius: 5.5, head: 2.7, headWidth: 1.9, gap1: 0.5,
  });
  arr(root, [[seqBox.x1, seqBox.cy], [fuseX, seqBox.cy], [fuseX, fuseY + 7.0]], {
    width: 0.85, radius: 5.5, head: 2.7, headWidth: 1.9, gap1: 0.5,
  });

  L.text(root, 332, 260, 'Simultaneous + Commutative Pair Rollout', {
    size: 5.8, weight: 400, anchor: 'middle', valign: 'middle', color: M.muted,
  });

  // ---- 4. Pretraining JEPA EMA Target Arc ----
  const jepaTopY = 39;
  const jepaDropX = 394;
  const jepaPill = card(root, 206, jepaTopY - 8.5, 146, 17, {
    fill: M.white, stroke: M.subtle, width: 0.72, r: 8.5, dash: '2.6 2.0',
    lines: [{ text: 'JEPA · EMA Target  (pretraining)', size: 5.7, weight: 500, color: M.muted }],
  });
  wire(root, [[cellEnc.x, cellEnc.cy], [10, cellEnc.cy], [10, jepaTopY], [jepaPill.x, jepaTopY]], {
    stroke: M.subtle, width: 0.72, dash: '2.6 2.0', radius: 7.0,
  });
  arr(root, [[jepaPill.x1, jepaTopY], [jepaDropX, jepaTopY], [jepaDropX, kn.cy - 2.8]], {
    stroke: M.subtle, width: 0.72, dash: '2.6 2.0', radius: 7.0, head: 2.6, headWidth: 1.8,
  });
  L.circle(root, jepaDropX, kn.cy, 2.3, { fill: M.white, stroke: M.ink, width: 0.85 });

  // ---- 5. Consensus & Readouts ----
  const rx = 461;
  const energy = card(root, rx - 41, 180, 82, 28, {
    fill: M.attnFill,
    lines: [
      { text: 'Hopfield', size: 6.6, weight: 500 },
      { text: 'Free Energy', size: 6.6, weight: 500 },
    ],
  });
  arr(root, [[fuseX + 7.0, fuseY], [energy.x, fuseY]], { gap1: 0.6 });

  const soft = card(root, rx - 41, 134, 82, 27, {
    fill: M.softFill,
    lines: [
      { text: 'Boltzmann', size: 6.6, weight: 600 },
      { text: 'Softmax', size: 6.6, weight: 600 },
    ],
  });
  arr(root, [[rx, energy.y], [rx, soft.y1]], { gap1: 0.6 });
  L.text(root, rx, 221, 'Consensus', {
    size: 6.4, weight: 600, anchor: 'middle', valign: 'middle', color: M.muted,
  });

  const outL = card(root, 409, 72, 49, 34, {
    fill: M.white, r: 5.5,
    lines: [
      { text: 'Gene &', size: 6.2, weight: 500 },
      { text: 'Trait', size: 6.2, weight: 500 },
      { text: 'Readout', size: 6.2, weight: 500 },
    ],
    lineGap: 1.6,
  });
  const outR = card(root, 464, 72, 49, 34, {
    fill: M.white, r: 5.5,
    lines: [
      { text: 'Survival &', size: 6.2, weight: 500 },
      { text: 'Epistasis', size: 6.2, weight: 500 },
    ],
    lineGap: 2.0,
  });

  const outForkY = 120;
  arr(root, [[rx, soft.y], [rx, outForkY], [outL.cx, outForkY], [outL.cx, outL.y1]], {
    radius: 5.5, gap1: 0.6, head: 2.9, headWidth: 2.0,
  });
  arr(root, [[rx, soft.y], [rx, outForkY], [outR.cx, outForkY], [outR.cx, outR.y1]], {
    radius: 5.5, gap1: 0.6, head: 2.9, headWidth: 2.0,
  });

  L.text(root, rx, 57, 'Equilibrated Readouts', {
    size: 6.8, weight: 600, anchor: 'middle', valign: 'middle', color: M.ink,
  });
}
