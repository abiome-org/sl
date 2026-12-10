// Principia-M (Langevin) Architecture — Editorial Monochrome Schematic (Pure White Ground)
// Faithful to models/principia.py (CONFIGS['m'], loop_mode='langevin')
// Same controlled template as Picard; highlights in-loop Hopfield Force (−∇E) + Annealed Langevin Noise
// Hero: none, neural architecture schematic (P1/P30 flat diagrammatic register)

export const figure = {
  width: 183,
  height: 118,
  name: 'principia_langevin_arch',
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
    forceFill: '#d2dae6',  // slightly richer slate tint for Langevin's signature Hopfield Force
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
    L.rect(g, x + 6, y - 6, w, h, { fill: M.cardBack2, stroke: '#9aa3af', width: 0.65, r: 7 });
    L.rect(g, x + 3, y - 3, w, h, { fill: M.cardBack1, stroke: '#6c7581', width: 0.72, r: 7 });
    L.rect(g, x, y, w, h, { fill: M.layerBg, stroke: M.border, width: 0.88, r: 7 });
    L.text(g, x + w / 2, y + h / 2 - 5, label, {
      size: 7.4, weight: 700, anchor: 'middle', valign: 'middle', color: M.ink,
    });
    L.text(g, x + w / 2, y + h / 2 + 6, sub, {
      size: 5.7, weight: 400, anchor: 'middle', valign: 'middle', color: M.muted,
    });
    return { x, y, w, h, cx: x + w / 2, cy: y + h / 2, x1: x + w, y1: y + h };
  }

  // ---- 0. Editorial Title ----
  L.text(root, 18, 17, 'Principia-M', {
    size: 13.0, weight: 700, color: M.ink, valign: 'middle',
  });
  L.text(root, 96, 17.5, 'Langevin Cell-State World Model', {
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

  // ---- 2. Open Hero Layer: Step K_1 (Langevin: 3 x Block + Hopfield Force + Damped Noise) ----
  const lX = 128;
  const lW = 152; // x = 128..280 (tiny bit wider for clean annealed noise glyph on top right!)
  const lY = 62;
  const lH = 222; // y = 62..284
  const bx = 197;

  L.rect(root, lX, lY, lW, lH, {
    fill: M.layerBg, stroke: M.boxBorder, width: 0.85, r: 10,
  });
  L.text(root, bx + 2, lY + lH + 13, 'Step K_{1}  (3 × CellStateBlock + Langevin)', {
    size: 6.6, weight: 600, anchor: 'middle', valign: 'middle', color: M.ink,
  });

  // 1) Entropy-Gated Slot Attention
  const attn = card(root, bx - 46, 217, 92, 30, {
    fill: M.attnFill,
    lines: [
      { text: 'Entropy-Gated', size: 6.5, weight: 500 },
      { text: 'Slot Attention', size: 6.5, weight: 500 },
    ],
  });

  // Circular × + Entropy Gate bell glyph
  const gateY = 202.5;
  L.circle(root, bx, gateY, 5.0, { fill: M.white, stroke: M.ink, width: 0.85 });
  L.text(root, bx, gateY + 0.35, '×', {
    size: 7.8, weight: 600, anchor: 'middle', valign: 'middle', color: M.ink,
  });
  const entX = bx + 34;
  L.circle(root, entX, gateY, 6.8, { fill: M.white, stroke: M.ink, width: 0.78 });
  L.path(
    root,
    `M ${entX - 4.5} ${gateY + 2.2} C ${entX - 2.2} ${gateY + 2.2}, ${entX - 1.6} ${gateY - 3.0}, ${entX} ${gateY - 3.0} C ${entX + 1.6} ${gateY - 3.0}, ${entX + 2.2} ${gateY + 2.2}, ${entX + 4.5} ${gateY + 2.2}`,
    { fill: 'none', stroke: M.ink, width: 0.72 }
  );
  L.text(root, entX + 10, gateY - 3.0, 'Entropy', {
    size: 5.3, weight: 400, anchor: 'start', valign: 'middle', color: M.muted,
  });
  L.text(root, entX + 10, gateY + 3.0, 'Gate', {
    size: 5.3, weight: 400, anchor: 'start', valign: 'middle', color: M.muted,
  });
  arr(root, [[entX - 6.8, gateY], [bx + 5.0, gateY]], { width: 0.78, head: 2.5, headWidth: 1.7 });

  // 2) Add & Norm
  const an1 = card(root, bx - 44, 175.5, 88, 15.5, {
    fill: M.normFill, r: 5, lines: [{ text: 'Add & Norm', size: 6.4, weight: 500 }],
  });

  // 3) SwiGLU MLP
  const mlp = card(root, bx - 44, 149.5, 88, 18, {
    fill: M.mlpFill, r: 5.5, lines: [{ text: 'SwiGLU MLP', size: 6.5, weight: 500 }],
  });

  // 4) Add & Norm
  const an2 = card(root, bx - 44, 126, 88, 15.5, {
    fill: M.normFill, r: 5, lines: [{ text: 'Add & Norm', size: 6.4, weight: 500 }],
  });

  // 5) Homeostatic Pull
  const homeo = card(root, bx - 44, 108, 88, 13, {
    fill: M.homeoFill, stroke: '#6c7581', width: 0.72, r: 4.5,
    lines: [{ text: 'Homeostatic Pull', size: 5.8, weight: 500, color: M.muted }],
  });

  // 6) Signature Langevin mechanism: Analytical Hopfield Force (−∇E) step!
  const force = card(root, bx - 46, 86.5, 92, 16, {
    fill: M.forceFill, stroke: M.ink, width: 0.88, r: 5,
    lines: [{ text: 'Hopfield Force  (−η∇E)', size: 6.3, weight: 600 }],
  });

  // 7) Damped Mix & Annealed Langevin Noise (+ τ_k ε)
  const damp = card(root, bx - 44, 67, 88, 14.5, {
    fill: M.softFill, r: 5,
    lines: [{ text: 'Damped Mix & Noise', size: 6.1, weight: 600 }],
  });

  // Tiny crisp annealed noise circle + wave glyph feeding Damped Mix from right (echoing Transformer glyph!)
  const nX = bx + 57;
  const nY = damp.cy;
  L.circle(root, nX, nY, 6.2, { fill: M.white, stroke: M.ink, width: 0.75 });
  // Small decaying wiggle inside circle (annealed Langevin noise τ_k ε)
  L.path(
    root,
    `M ${nX - 4.2} ${nY} L ${nX - 2.6} ${nY - 2.8} L ${nX - 1.0} ${nY + 2.4} L ${nX + 0.6} ${nY - 1.8} L ${nX + 2.2} ${nY + 1.2} L ${nX + 3.8} ${nY - 0.5}`,
    { fill: 'none', stroke: M.ink, width: 0.7, cap: 'round', join: 'round' }
  );
  arr(root, [[nX - 6.2, nY], [damp.x1, nY]], { width: 0.75, head: 2.4, headWidth: 1.7 });
  L.text(root, nX, nY + 10.5, 'τ_{k}ε', {
    size: 5.2, weight: 500, anchor: 'middle', valign: 'middle', color: M.muted,
  });

  // Wiring inside Step K1
  const entryY = cellEnc.cy;
  arr(
    root,
    [[pertEnc.x1, pertEnc.cy], [114, pertEnc.cy], [114, 255], [bx - 26, 255], [bx - 26, attn.y1]],
    { gap1: 0.5, head: 2.9, headWidth: 2.0 }
  );
  L.text(root, 113, 188.5, 'Clamp', {
    size: 5.5, weight: 400, anchor: 'middle', valign: 'middle', color: M.muted,
  });

  wire(root, [[cellEnc.x1, entryY], [bx, entryY]]);
  L.text(root, 113, entryY + 6.8, 'Basal', {
    size: 5.5, weight: 400, anchor: 'middle', valign: 'middle', color: M.muted,
  });

  arr(root, [[bx, entryY], [bx, attn.y1]], { gap1: 0.5, head: 2.9, headWidth: 2.0 });
  arr(root, [[bx - 12, entryY], [bx + 26, entryY], [bx + 26, attn.y1]], {
    gap1: 0.5, head: 2.9, headWidth: 2.0,
  });

  const resL = 138;
  arr(root, [[bx, entryY], [resL, entryY], [resL, an1.cy], [an1.x, an1.cy]], {
    width: 0.82, head: 2.7, headWidth: 1.9, gap1: 0.5,
  });
  arr(root, [[bx, 170.5], [resL, 170.5], [resL, an2.cy], [an2.x, an2.cy]], {
    width: 0.82, head: 2.7, headWidth: 1.9, gap1: 0.5,
  });
  // Left outer damped bypass (0.55 Z + 0.45 Z_cand) cleanly up left margin (x = 133) into Damped Mix!
  // Wait: route it on the right at x = 270 up into right of Force/Damp? Notice nX = 254!
  // Even cleaner: place the Damped Mix bypass on the LEFT at x = 133 (cleanly outside resL = 138, or from resL = 138 at y = 126 up to damp.x)!
  arr(root, [[bx, entryY], [133, entryY], [133, damp.cy], [damp.x, damp.cy]], {
    stroke: M.muted, width: 0.76, dash: '2.6 1.8', head: 2.6, headWidth: 1.8, gap1: 0.5,
  });

  // Vertical spine inside Step K1
  arr(root, [[bx, attn.y], [bx, gateY + 5.0]], { width: 0.82, head: 2.5, headWidth: 1.8 });
  arr(root, [[bx, gateY - 5.0], [bx, an1.y1]], { width: 0.82, head: 2.5, headWidth: 1.8 });
  arr(root, [[bx, an1.y], [bx, mlp.y1]], { width: 0.82, head: 2.6, headWidth: 1.8 });
  arr(root, [[bx, mlp.y], [bx, an2.y1]], { width: 0.82, head: 2.6, headWidth: 1.8 });
  arr(root, [[bx, an2.y], [bx, homeo.y1]], { width: 0.78, head: 2.4, headWidth: 1.7 });
  arr(root, [[bx, homeo.y], [bx, force.y1]], { width: 0.82, head: 2.5, headWidth: 1.7 });
  arr(root, [[bx, force.y], [bx, damp.y1]], { width: 0.82, head: 2.5, headWidth: 1.7 });

  // ---- 3. Unrolled Shared Steps: K_2 ... K_n (Annealed Exploration → Noiseless Relaxation) ----
  const pY = 148;
  const pH = 92;
  const pW = 36;
  const k2 = pillar(root, 294, pY, pW, pH, 'K_{2}', 'noisy');
  const kn = pillar(root, 351, pY, pW, pH, 'K_{n}', 'calm');

  arr(root, [[bx, damp.y], [bx, 54], [285, 54], [285, k2.cy], [k2.x, k2.cy]], {
    width: 0.92, radius: 7.0, gap1: 0.6,
  });
  L.text(root, 340.5, k2.cy - 0.5, '···', {
    size: 9.0, weight: 700, anchor: 'middle', valign: 'middle', color: M.ink,
  });
  arr(root, [[346, k2.cy], [kn.x, kn.cy]], { width: 0.88, head: 2.7, headWidth: 1.9, gap1: 0.5 });
  L.text(root, 343, pY + pH + 16, 'Annealed Langevin · Parallel Particles', {
    size: 6.0, weight: 400, anchor: 'middle', valign: 'middle', color: M.muted,
  });

  // ---- 4. Pretraining JEPA EMA Target Arc ----
  const jepaTopY = 38;
  const jepaDropX = 401;
  const jepaPill = card(root, 210, jepaTopY - 8.5, 146, 17, {
    fill: M.white, stroke: M.subtle, width: 0.72, r: 8.5, dash: '2.6 2.0',
    lines: [{ text: 'JEPA · EMA Target  (pretraining)', size: 5.7, weight: 500, color: M.muted }],
  });
  wire(root, [[cellEnc.x, cellEnc.cy], [10, cellEnc.cy], [10, jepaTopY], [jepaPill.x, jepaTopY]], {
    stroke: M.subtle, width: 0.72, dash: '2.6 2.0', radius: 7.0,
  });
  arr(root, [[jepaPill.x1, jepaTopY], [jepaDropX, jepaTopY], [jepaDropX, kn.cy - 3.0]], {
    stroke: M.subtle, width: 0.72, dash: '2.6 2.0', radius: 7.0, head: 2.6, headWidth: 1.8,
  });
  L.circle(root, jepaDropX, kn.cy, 2.5, { fill: M.white, stroke: M.ink, width: 0.85 });

  // ---- 5. Consensus & Readouts ----
  const rx = 461;
  const energy = card(root, rx - 41, 180, 82, 28, {
    fill: M.attnFill,
    lines: [
      { text: 'Hopfield', size: 6.6, weight: 500 },
      { text: 'Free Energy', size: 6.6, weight: 500 },
    ],
  });
  arr(root, [[kn.x1 + 6, kn.cy], [energy.x, energy.cy]], { gap1: 0.6 });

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
