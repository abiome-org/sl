// Principia-M (Picard) Architecture — Editorial Monochrome Schematic (Pure White Ground)
// Faithful to models/principia.py (CONFIGS['m'], loop_mode='picard')
// Hero: none, neural architecture schematic (P1/P30 flat diagrammatic register)

export const figure = {
  width: 183,
  height: 118,
  name: 'principia_picard_arch',
  format: 'journal',
};

export default function draw(F, L) {
  const root = F.root;
  const W = L.mm(figure.width);
  const H = L.mm(figure.height);

  // ---- Pure white ground + serene monochrome paper tints -----------------------------------------
  const M = {
    canvas: '#ffffff',
    ink: '#171a1f',
    muted: '#5c6470',
    subtle: '#8b94a0',
    border: '#252a31',
    boxBorder: '#b6bfc9',
    layerBg: '#f2f4f7',
    attnFill: '#e3e8f0',   // cool slate mist (Attention / Free Energy)
    mlpFill: '#f0efe9',    // warm stone mist (SwiGLU MLP)
    normFill: '#ffffff',   // crisp white (Add & Norm / Encoders)
    softFill: '#dae1ec',   // deeper slate mist (Picard Blend / Boltzmann Softmax)
    homeoFill: '#f7f8fa',  // whisper grey (Homeostatic Pull)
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
  L.text(root, 96, 17.5, 'Picard Cell-State World Model', {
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

  // ---- 2. Open Hero Layer: Step K_1 ----
  const lX = 128;
  const lW = 148;
  const lY = 66;
  const lH = 216;
  const bx = 197;

  L.rect(root, lX, lY, lW, lH, {
    fill: M.layerBg, stroke: M.boxBorder, width: 0.85, r: 10,
  });
  L.text(root, bx, lY + lH + 13, 'Step K_{1}  (3 × CellStateBlock)', {
    size: 6.7, weight: 600, anchor: 'middle', valign: 'middle', color: M.ink,
  });

  const attn = card(root, bx - 46, 212, 92, 32, {
    fill: M.attnFill,
    lines: [
      { text: 'Entropy-Gated', size: 6.6, weight: 500 },
      { text: 'Slot Attention', size: 6.6, weight: 500 },
    ],
  });

  const gateY = 197;
  L.circle(root, bx, gateY, 5.2, { fill: M.white, stroke: M.ink, width: 0.85 });
  L.text(root, bx, gateY + 0.35, '×', {
    size: 8.0, weight: 600, anchor: 'middle', valign: 'middle', color: M.ink,
  });
  const entX = bx + 34;
  L.circle(root, entX, gateY, 7.2, { fill: M.white, stroke: M.ink, width: 0.78 });
  L.path(
    root,
    `M ${entX - 4.8} ${gateY + 2.4} C ${entX - 2.4} ${gateY + 2.4}, ${entX - 1.8} ${gateY - 3.2}, ${entX} ${gateY - 3.2} C ${entX + 1.8} ${gateY - 3.2}, ${entX + 2.4} ${gateY + 2.4}, ${entX + 4.8} ${gateY + 2.4}`,
    { fill: 'none', stroke: M.ink, width: 0.75 }
  );
  L.text(root, entX + 10.5, gateY - 3.1, 'Entropy', {
    size: 5.4, weight: 400, anchor: 'start', valign: 'middle', color: M.muted,
  });
  L.text(root, entX + 10.5, gateY + 3.1, 'Gate', {
    size: 5.4, weight: 400, anchor: 'start', valign: 'middle', color: M.muted,
  });
  arr(root, [[entX - 7.2, gateY], [bx + 5.2, gateY]], { width: 0.78, head: 2.6, headWidth: 1.8 });

  const an1 = card(root, bx - 44, 169, 88, 16, {
    fill: M.normFill, r: 5, lines: [{ text: 'Add & Norm', size: 6.5, weight: 500 }],
  });
  const mlp = card(root, bx - 44, 141, 88, 19, {
    fill: M.mlpFill, r: 5.5, lines: [{ text: 'SwiGLU MLP', size: 6.6, weight: 500 }],
  });
  const an2 = card(root, bx - 44, 116, 88, 16, {
    fill: M.normFill, r: 5, lines: [{ text: 'Add & Norm', size: 6.5, weight: 500 }],
  });
  const homeo = card(root, bx - 44, 96, 88, 14, {
    fill: M.homeoFill, stroke: '#6c7581', width: 0.72, r: 4.5,
    lines: [{ text: 'Homeostatic Pull', size: 6.0, weight: 500, color: M.muted }],
  });
  const picard = card(root, bx - 46, 73, 92, 17, {
    fill: M.softFill, r: 5.5, lines: [{ text: 'Picard Blend  (α)', size: 6.6, weight: 600 }],
  });

  const entryY = cellEnc.cy;
  arr(
    root,
    [[pertEnc.x1, pertEnc.cy], [114, pertEnc.cy], [114, 253], [bx - 26, 253], [bx - 26, attn.y1]],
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
  arr(root, [[bx, 164], [resL, 164], [resL, an2.cy], [an2.x, an2.cy]], {
    width: 0.82, head: 2.7, headWidth: 1.9, gap1: 0.5,
  });
  const resR = 266;
  arr(root, [[bx + 12, entryY], [resR, entryY], [resR, picard.cy], [picard.x1, picard.cy]], {
    stroke: M.muted, width: 0.78, dash: '2.6 1.8', head: 2.7, headWidth: 1.9, gap1: 0.5,
  });

  arr(root, [[bx, attn.y], [bx, gateY + 5.2]], { width: 0.85, head: 2.7, headWidth: 1.9 });
  arr(root, [[bx, gateY - 5.2], [bx, an1.y1]], { width: 0.85, head: 2.7, headWidth: 1.9 });
  arr(root, [[bx, an1.y], [bx, mlp.y1]], { width: 0.85, head: 2.8, headWidth: 1.9 });
  arr(root, [[bx, mlp.y], [bx, an2.y1]], { width: 0.85, head: 2.8, headWidth: 1.9 });
  arr(root, [[bx, an2.y], [bx, homeo.y1]], { width: 0.8, head: 2.6, headWidth: 1.8 });
  arr(root, [[bx, homeo.y], [bx, picard.y1]], { width: 0.85, head: 2.8, headWidth: 1.9 });

  // ---- 3. Unrolled Shared Steps: K_2 ... K_n ----
  const pY = 148;
  const pH = 92;
  const pW = 36;
  const k2 = pillar(root, 290, pY, pW, pH, 'K_{2}', 'shared');
  const kn = pillar(root, 348, pY, pW, pH, 'K_{n}', 'n = 4→8');

  arr(root, [[bx, picard.y], [bx, 56], [281, 56], [281, k2.cy], [k2.x, k2.cy]], {
    width: 0.92, radius: 7.0, gap1: 0.6,
  });
  L.text(root, 337, k2.cy - 0.5, '···', {
    size: 9.0, weight: 700, anchor: 'middle', valign: 'middle', color: M.ink,
  });
  arr(root, [[343, k2.cy], [kn.x, kn.cy]], { width: 0.88, head: 2.7, headWidth: 1.9, gap1: 0.5 });
  L.text(root, 340, pY + pH + 16, 'Shared Weights · Parallel Particles', {
    size: 6.1, weight: 400, anchor: 'middle', valign: 'middle', color: M.muted,
  });

  // ---- 4. Pretraining JEPA EMA Target Arc ----
  const jepaTopY = 39;
  const jepaDropX = 399;
  const jepaPill = card(root, 208, jepaTopY - 8.5, 146, 17, {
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
  const rx = 460;
  const energy = card(root, rx - 42, 180, 84, 28, {
    fill: M.attnFill,
    lines: [
      { text: 'Hopfield', size: 6.6, weight: 500 },
      { text: 'Free Energy', size: 6.6, weight: 500 },
    ],
  });
  arr(root, [[kn.x1 + 6, kn.cy], [energy.x, energy.cy]], { gap1: 0.6 });

  const soft = card(root, rx - 42, 134, 84, 27, {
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

  const outL = card(root, 408, 72, 49, 34, {
    fill: M.white, r: 5.5,
    lines: [
      { text: 'Gene &', size: 6.2, weight: 500 },
      { text: 'Trait', size: 6.2, weight: 500 },
      { text: 'Readout', size: 6.2, weight: 500 },
    ],
    lineGap: 1.6,
  });
  const outR = card(root, 463, 72, 49, 34, {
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
