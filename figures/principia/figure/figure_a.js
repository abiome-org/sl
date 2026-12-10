// Principia Architecture Schematic — Draft A (Unrolled K-Loop Pipeline + Aligned Cooling Trace + DiT Block Zoom)
// Hero: none, neural world-model architecture and block diagram whose routing is inherently 2D flat (P25, P30).
import * as D from '../engine/cs.js';

export const figure = { width: 183, height: 96, name: 'principia_a', format: 'journal' };

export default function draw(F, L) {
  // Semantic palette (Wong-inspired, colour-blind safe, carried identically across Panels a & b)
  const PAL = {
    ink: '#1F2328',
    mid: '#57606A',
    muted: '#8C959F',
    border: '#C8D1DA',
    panelBg: '#FAFBFD',
    cardBg: '#F4F6F9',
    white: '#FFFFFF',
    // Role 1: Perturbation / Clamp (Blue)
    blue: '#166699',
    blueDark: '#104A70',
    blueFill: '#E6F2FA',
    blueMid: '#CBE3F4',
    // Role 2: Basal Cell State / Homeostasis (Green)
    green: '#187B5E',
    greenDark: '#115944',
    greenFill: '#E6F5EF',
    // Role 3: Annealing / Cooling / Entropy Gate / Boltzmann (Warm Amber-Vermillion)
    amber: '#C45514',
    amberDark: '#8F3A0B',
    amberFill: '#FDF0E4',
    amberHot: '#FEF4EA',
    amberWarm: '#FCF8EE',
    coolLock: '#EBF3FA',
    coolStroke: '#3876A8',
    // Role 4: Survival Potential & Epistasis Polarity (Plum / Crimson / Green)
    plum: '#7A4692',
    plumFill: '#F4ECF8',
    slRed: '#C0392B',
    nullGrey: '#6B7280',
  };

  // ============================================================================================
  // PANEL A — Principia World Model (Unrolled K-Loop Pipeline + Aligned Cooling/Drift Strip)
  // ============================================================================================
  const a = F.panel('a', { x: 1, y: 1, w: 123, h: 94 });
  const aW = a.w, aH = a.h; // ~348.7 x 266.5 pt
  L.text(a, 13, 6.2, 'Principia world model', { size: 7.5, weight: 'bold', color: PAL.ink, role: 'title' });
  L.text(a, aW - 3, 6.2, 'Annealed energy-relaxation dynamics', { size: 6, anchor: 'end', color: PAL.mid });

  // Outer panel card
  L.rect(a, 1.5, 12.5, aW - 3, aH - 14.5, { r: 5, fill: PAL.white, stroke: PAL.border, width: 0.65 });

  // Stage grouping frames (drawn before connectors so wires sit cleanly on top)
  // 1. Prelude frame
  L.rect(a, 6, 37, 74, 159, { r: 4, fill: PAL.cardBg, stroke: '#D0D7DE', width: 0.55 });
  L.text(a, 43, 203.5, 'Prelude', { size: 6.5, weight: 'bold', anchor: 'middle', color: PAL.ink });
  L.text(a, 43, 211.5, 'S = 1–8 particles', { size: 5.5, anchor: 'middle', color: PAL.mid });

  // 2. Three cooling loop frames (thermal progression: warm amber -> pale amber -> cool blue lock)
  const loopSpecs = [
    { id: 'loop1', x: 89, title: 'Loop 1', sub: 'high τ_{1}', fill: PAL.amberHot, stroke: '#D9864B', badgeFill: PAL.amberFill, badgeCol: PAL.amberDark },
    { id: 'loop2', x: 149, title: 'Loop 2', sub: 'τ_{2} < τ_{1}', fill: PAL.amberWarm, stroke: '#C8A055', badgeFill: '#FBF1DB', badgeCol: '#8A6318' },
    { id: 'loopK', x: 211, title: 'Loop K', sub: 'τ_{K} = 0', fill: PAL.coolLock, stroke: PAL.coolStroke, badgeFill: '#DCEBF7', badgeCol: PAL.blueDark },
  ];
  const loopW = 47, loopY = 39, loopH = 143;
  for (const ls of loopSpecs) {
    L.rect(a, ls.x, loopY, loopW, loopH, { r: 4, fill: ls.fill, stroke: ls.stroke, width: 0.65 });
    L.rect(a, ls.x + 3.5, loopY + 3, loopW - 7, 13.5, { r: 2.5, fill: ls.badgeFill, stroke: ls.stroke, width: 0.45 });
    L.text(a, ls.x + loopW / 2, loopY + 10, `${ls.title} (${ls.sub})`, { size: 5.5, weight: 'bold', anchor: 'middle', valign: 'middle', color: ls.badgeCol });
  }

  // 3. Coda frame
  L.rect(a, 268, 37, 75, 219, { r: 4, fill: PAL.cardBg, stroke: '#D0D7DE', width: 0.55 });

  // Connectors layer (under boxes)
  const aConn = L.group(a, { part: 'connectors' });

  // --- Persistent Top Rails ---
  const yRailP = 21.5; // Blue persistent P_clamp rail
  const yRailZ = 30.0; // Green persistent Basal Z_0 rail
  // Rail labels
  L.text(a, 174, yRailP - 3.2, 'Persistent clamped P_{clamp} rail', { size: 5.5, weight: 'bold', anchor: 'middle', color: PAL.blue });
  L.text(a, 174, yRailZ + 5.6, 'Basal Z_{0} homeostatic rail', { size: 5.5, weight: 'bold', anchor: 'middle', color: PAL.green });

  // Draw persistent rails spanning Prelude -> Loops 1,2,K (and Z0 -> Coda)
  D.wire(aConn, [41, yRailP], [234.5, yRailP], { stroke: PAL.blue, width: 0.95 });
  D.wire(aConn, [75, yRailZ], [305.5, yRailZ], { stroke: PAL.green, width: 0.95 });
  // Taps into each loop from P_clamp (blue) and Z_0 (green)
  for (const ls of loopSpecs) {
    const cxP = ls.x + loopW * 0.34;
    const cxZ = ls.x + loopW * 0.66;
    L.circle(aConn, cxP, yRailP, 1.5, { fill: PAL.blue });
    D.route(aConn, [[cxP, yRailP], [cxP, loopY]], { stroke: PAL.blue, width: 0.75, head: 'fill', headLength: 2.6, headWidth: 1.9 });
    L.circle(aConn, cxZ, yRailZ, 1.5, { fill: PAL.green });
    D.route(aConn, [[cxZ, yRailZ], [cxZ, loopY]], { stroke: PAL.green, width: 0.75, head: 'fill', headLength: 2.6, headWidth: 1.9 });
  }
  // Green Z_0 rail tap down into Coda
  L.circle(aConn, 305.5, yRailZ, 1.5, { fill: PAL.green });
  D.route(aConn, [[305.5, yRailZ], [305.5, 43]], { stroke: PAL.green, width: 0.75, head: 'fill', headLength: 2.6, headWidth: 1.9 });

  // --- Prelude Boxes ---
  const px1 = 9.5, px2 = 44.5, pw = 32;
  D.box(a, px1, 43, pw, 14, { label: 'Genes', fill: PAL.blueDark, stroke: PAL.blueDark, color: PAL.white, weight: 'bold', size: 6, r: 3, F, name: 'genes' });
  D.box(a, px2, 43, pw, 14, { label: 'Cell X_{0}', fill: PAL.greenDark, stroke: PAL.greenDark, color: PAL.white, weight: 'bold', size: 6, r: 3, F, name: 'cellx0' });

  D.box(a, px1, 64, pw, 22, { label: 'Precision\nfusion', fill: PAL.blueFill, stroke: PAL.blue, width: 0.65, size: 5.5, r: 2.5, F, name: 'fuse' });
  D.box(a, px2, 64, pw, 22, { label: 'E_{cell}(X_{0})\nFiLM + LR', fill: PAL.greenFill, stroke: PAL.green, width: 0.65, size: 5.5, r: 2.5, F, name: 'ecell' });

  D.box(a, px1, 93, pw, 22, { label: 'Dosage\nFiLM', fill: PAL.blueFill, stroke: PAL.blue, width: 0.65, size: 5.5, r: 2.5, F, name: 'dfilm' });
  D.box(a, px2, 93, pw, 22, { label: 'M slots\nZ_{0}', fill: PAL.greenFill, stroke: PAL.green, width: 0.65, size: 5.5, r: 2.5, F, name: 'slots' });

  D.box(a, px1, 122, pw, 24, { label: 'u, q →\nP_{clamp}', fill: PAL.blueMid, stroke: PAL.blue, width: 0.8, size: 5.5, weight: 'bold', color: PAL.blueDark, r: 2.5, F, name: 'pclamp' });
  D.box(a, px2, 122, pw, 24, { label: 'S particles\nZ_{0} + τ_{0}ε_{0}', fill: PAL.amberFill, stroke: PAL.amber, width: 0.8, size: 5.5, color: PAL.amberDark, r: 2.5, F, name: 'partinit' });

  D.box(a, px1, 155, 67, 34, { label: 'S × [Z^{(0)}, P_{clamp}]\nantithetic ±ε_{0}\nsym. pair op u_{AB}', fill: PAL.white, stroke: PAL.ink, width: 0.75, size: 5.5, r: 3, F, name: 'initstate' });

  // Prelude internal links
  D.link(aConn, 'genes.bottom', 'fuse.top', { F, stroke: PAL.blue, width: 0.7, outline: 0.65, relate: true });
  D.link(aConn, 'fuse.bottom', 'dfilm.top', { F, stroke: PAL.blue, width: 0.7, outline: 0.65, relate: true });
  D.link(aConn, 'dfilm.bottom', 'pclamp.top', { F, stroke: PAL.blue, width: 0.7, outline: 0.65, relate: true });
  D.link(aConn, 'cellx0.bottom', 'ecell.top', { F, stroke: PAL.green, width: 0.7, outline: 0.65, relate: true });
  D.link(aConn, 'ecell.bottom', 'slots.top', { F, stroke: PAL.green, width: 0.7, outline: 0.65, relate: true });
  D.link(aConn, 'slots.bottom', 'partinit.top', { F, stroke: PAL.green, width: 0.7, outline: 0.65, relate: true });
  D.route(aConn, ['pclamp.bottom', [px1 + pw / 2, 155]], { F, stroke: PAL.blue, width: 0.7, head: 'fill', headLength: 2.6, headWidth: 1.9, relate: true, relFrom: 'pclamp.bottom', relTo: 'initstate.top' });
  D.route(aConn, ['partinit.bottom', [px2 + pw / 2, 155]], { F, stroke: PAL.amber, width: 0.7, head: 'fill', headLength: 2.6, headWidth: 1.9, relate: true, relFrom: 'partinit.bottom', relTo: 'initstate.top' });

  // Upward taps from Prelude to persistent rails (routed cleanly up the vertical margins of Prelude)
  D.route(aConn, ['pclamp.left', [7.5, 134], [7.5, yRailP], [41, yRailP]], { F, stroke: PAL.blue, width: 0.85, radius: 2, head: false });
  L.circle(aConn, 41, yRailP, 1.5, { fill: PAL.blue });
  D.route(aConn, ['slots.right', [78.2, 104], [78.2, yRailZ], [75, yRailZ]], { F, stroke: PAL.green, width: 0.85, radius: 2, head: false });
  L.circle(aConn, 78.2, yRailZ, 1.5, { fill: PAL.green });

  // --- Inside each Loop: 2 stacked weight-tied CellStateBlocks (Principia-S L = 2; L = 1–3) ---
  for (let i = 0; i < loopSpecs.length; i++) {
    const ls = loopSpecs[i];
    const bx = ls.x + 4, bw = loopW - 8;
    const isLast = i === 2;
    for (let blk = 0; blk < 2; blk++) {
      const by = loopY + 21 + blk * 59;
      const bName = `${ls.id}_b${blk + 1}`;
      // Block card
      const isZoomSrc = isLast && blk === 0;
      L.rect(a, bx, by, bw, 51, {
        r: 3, fill: PAL.white,
        stroke: isZoomSrc ? PAL.ink : '#8C959F',
        width: isZoomSrc ? 0.9 : 0.6,
        dash: isZoomSrc ? '2.2 1.4' : undefined,
      });
      F.anchor(`${bName}.top`, a, bx + bw / 2, by);
      F.anchor(`${bName}.bottom`, a, bx + bw / 2, by + 51);
      F.anchor(`${bName}.left`, a, bx, by + 25.5);
      F.anchor(`${bName}.right`, a, bx + bw, by + 25.5);
      if (isZoomSrc) {
        F.anchor('zoom_src.tr', a, bx + bw, by);
        F.anchor('zoom_src.br', a, bx + bw, by + 51);
      }
      // Subtle layer index on Loop 1
      if (i === 0) {
        L.text(a, ls.x + 1.8, by + 25.5, String(blk + 1), { size: 5, anchor: 'middle', valign: 'middle', color: PAL.muted, weight: 'bold' });
      }
      // Sub-band 1: QK-Norm SDPA + Entropy Precision Gate
      L.rect(a, bx + 2.5, by + 3, bw - 5, 21.5, { r: 2, fill: PAL.blueFill, stroke: PAL.blue, width: 0.45 });
      L.text(a, bx + bw / 2, by + 10.5, 'QK-Norm', { size: 5.2, weight: 'bold', anchor: 'middle', valign: 'middle', color: PAL.blueDark });
      L.text(a, bx + bw / 2, by + 18.2, 'SDPA + prec', { size: 5.2, anchor: 'middle', valign: 'middle', color: PAL.amberDark });
      // Sub-band 2: SwiGLU + Homeostatic Z_0
      L.rect(a, bx + 2.5, by + 27.5, bw - 5, 20.5, { r: 2, fill: isLast && blk === 1 ? '#E4F1FA' : PAL.cardBg, stroke: isLast && blk === 1 ? PAL.coolStroke : '#B8C2CC', width: 0.45 });
      L.text(a, bx + bw / 2, by + 34.5, 'SwiGLU', { size: 5.2, anchor: 'middle', valign: 'middle', color: PAL.ink });
      L.text(a, bx + bw / 2, by + 42.0, isLast && blk === 1 ? 'Z_{0} → Z^{∗}' : '+ β_{0}(Z_{0}−Z)', { size: 5.1, anchor: 'middle', valign: 'middle', color: isLast && blk === 1 ? PAL.blueDark : PAL.greenDark, weight: isLast && blk === 1 ? 'bold' : 'normal' });
    }
    // Arrow between Block 1 and Block 2 inside the loop
    D.link(aConn, `${ls.id}_b1.bottom`, `${ls.id}_b2.top`, { F, stroke: PAL.ink, width: 0.7, head: 2.5, outline: 0.6, relate: true });
  }

  // Main flow connectors between Prelude -> Loop 1 -> (+noise) -> Loop 2 -> (...) -> Loop K -> Coda
  // Prelude initstate -> Loop 1 top-left entry
  D.route(aConn, ['initstate.right', [83.5, 172], [83.5, 85.5], 'loop1_b1.left'], {
    F, stroke: PAL.ink, width: 0.85, radius: 2.5, head: 'fill', headLength: 2.8, headWidth: 2.0, relate: true, relFrom: 'initstate.right', relTo: 'loop1_b1.left',
  });

  // Loop 1 exit -> per-loop Langevin cooling noise node -> Loop 2 entry
  const n1x = 142.5, n1y = 144;
  D.opNode(a, n1x, n1y, 4.2, { op: '+', fill: PAL.amberFill, stroke: PAL.amber, width: 0.7, F, name: 'noise1' });
  L.text(a, n1x, n1y + 13, 'τ_{1}ε_{1}', { size: 5.2, anchor: 'middle', valign: 'middle', color: PAL.amberDark, weight: 'bold' });
  D.route(aConn, [[n1x, n1y + 9.2], [n1x, n1y + 4.4]], { stroke: PAL.amber, width: 0.65, dash: '1.5 1.1', head: 'fill', headLength: 2.2, headWidth: 1.6 });
  D.route(aConn, ['loop1_b2.right', [n1x - 4.4, 144]], { F, stroke: PAL.ink, width: 0.8, head: 'fill', headLength: 2.4, headWidth: 1.7, relate: true, relFrom: 'loop1_b2.right', relTo: 'noise1.left' });
  D.route(aConn, [[n1x, n1y - 4.4], [n1x, 85.5], 'loop2_b1.left'], { F, stroke: PAL.ink, width: 0.8, radius: 2.5, head: 'fill', headLength: 2.6, headWidth: 1.9, relate: true, relFrom: 'noise1.top', relTo: 'loop2_b1.left' });

  // Loop 2 exit -> noise2 / ellipsis -> Loop K entry
  const n2x = 203.5, n2y = 144;
  D.opNode(a, n2x, n2y, 4.2, { op: '+', fill: PAL.amberWarm, stroke: '#B8893A', width: 0.7, F, name: 'noise2' });
  L.text(a, n2x, n2y + 13, 'τ_{2}ε_{2}', { size: 5.2, anchor: 'middle', valign: 'middle', color: '#8A6318', weight: 'bold' });
  D.route(aConn, [[n2x, n2y + 9.2], [n2x, n2y + 4.4]], { stroke: '#B8893A', width: 0.65, dash: '1.5 1.1', head: 'fill', headLength: 2.2, headWidth: 1.6 });
  D.route(aConn, ['loop2_b2.right', [n2x - 4.4, 144]], { F, stroke: PAL.ink, width: 0.8, head: 'fill', headLength: 2.4, headWidth: 1.7, relate: true, relFrom: 'loop2_b2.right', relTo: 'noise2.left' });
  D.ellipsis(a, 203.5, 114, { n: 3, r: 0.9, gap: 3.4, dir: 'h', fill: PAL.mid });
  D.route(aConn, [[n2x, n2y - 4.4], [n2x, 121]], { stroke: PAL.ink, width: 0.75, dash: '1.6 1.3', head: false });
  D.route(aConn, [[n2x, 107], [n2x, 85.5], 'loopK_b1.left'], { F, stroke: PAL.ink, width: 0.8, radius: 2.5, head: 'fill', headLength: 2.6, headWidth: 1.9, relate: true, relFrom: 'noise2.top', relTo: 'loopK_b1.left' });

  // --- Aligned Cooling Schedule & Terminal Drift Strip directly beneath Loops 1..K (P1 + P24) ---
  const gx0 = 92, gx1 = 255, gy0 = 191, gy1 = 226;
  L.rect(a, gx0 - 3, gy0 - 3, gx1 - gx0 + 6, gy1 - gy0 + 11, { r: 3, fill: '#F8FAFC', stroke: '#D8E0E8', width: 0.5 });
  // Axes
  L.line(a, [gx0 + 6, gy1], [gx1 - 4, gy1], { stroke: PAL.mid, width: 0.45 });
  L.line(a, [gx0 + 6, gy0 + 2], [gx0 + 6, gy1], { stroke: PAL.mid, width: 0.45 });
  // Exact power-law cooling curve tau_k / tau_max = (1 - s)^1.5
  const tauPts = [];
  for (let j = 0; j <= 24; j++) {
    const s = j / 24;
    const val = Math.pow(1 - s, 1.5);
    tauPts.push([gx0 + 6 + s * (gx1 - gx0 - 12), gy1 - val * (gy1 - gy0 - 5)]);
  }
  // Shaded area under cooling curve
  const tauPoly = [...tauPts, [gx1 - 6, gy1], [gx0 + 6, gy1]];
  L.polygon(a, tauPoly, { fill: PAL.amberFill, opacity: 0.65, stroke: 'none' });
  L.path(a, L.smooth(tauPts, false, 0.2), { stroke: PAL.amber, width: 1.0 });
  // Real Principia-S terminal drift MSE (normalized to K=2 = 0.1269 from results/principia_ttc_scaling.json)
  // K = 2: 0.1269 (1.00), K = 4: 0.0213 (0.168), K = 6: 0.0135 (0.106), K = 8: 0.0110 (0.087), K = 12: 0.0073 (0.058)
  const driftData = [[0.0, 0.96], [0.22, 0.17], [0.46, 0.106], [0.68, 0.087], [1.0, 0.058]];
  const driftPts = driftData.map(([s, v]) => [gx0 + 6 + s * (gx1 - gx0 - 12), gy1 - v * (gy1 - gy0 - 5)]);
  L.path(a, L.smooth(driftPts, false, 0.25), { stroke: PAL.blue, width: 0.9, dash: '2.2 1.4' });
  for (const [px, py] of driftPts) L.circle(a, px, py, 1.3, { fill: PAL.blue });
  // Direct curve labels inside chart
  L.text(a, gx0 + 50, gy0 + 8.5, 'τ_{k} = τ_{max}(1−k/K)^{1.5}', { size: 5.2, color: PAL.amberDark, weight: 'bold' });
  L.text(a, gx1 - 6, gy0 + 21, 'Drift ‖ΔZ‖^{2} → 0', { size: 5.2, anchor: 'end', color: PAL.blueDark, weight: 'bold' });
  L.text(a, gx0 + 18, gy1 + 5.2, 'k = 1', { size: 5, anchor: 'middle', color: PAL.mid });
  L.text(a, gx0 + 82, gy1 + 5.2, 'k = 2', { size: 5, anchor: 'middle', color: PAL.mid });
  L.text(a, gx1 - 14, gy1 + 5.2, 'k = K', { size: 5, anchor: 'middle', color: PAL.blueDark, weight: 'bold' });

  // 2D test-time compute summary bar beneath plot
  L.rect(a, 89, 238, 169, 17.5, { r: 3, fill: PAL.white, stroke: PAL.border, width: 0.55 });
  L.text(a, 173.5, 244.0, 'Weight-tied L-block operator, looped K×', { size: 5.6, weight: 'bold', anchor: 'middle', valign: 'middle', color: PAL.ink });
  L.text(a, 173.5, 251.5, '2D compute: K steps (2–12) × S particles (1–8)', { size: 5.2, anchor: 'middle', valign: 'middle', color: PAL.mid });

  // --- Coda Boxes (Boltzmann Consensus + 2 Observables + Signed Epistasis) ---
  const cx = 272.5, cw = 66;
  D.box(a, cx, 43, cw, 27, {
    label: 'Boltzmann\nconsensus\nsoftmax(−βE_{s})', fill: '#352F2B', stroke: '#352F2B',
    color: PAL.white, size: 5.5, r: 3, F, name: 'boltz',
  });
  D.box(a, cx, 81, cw, 41, {
    label: '**1. Query readout**\n⟨h(Z^{∗}, Z_{0}), q⟩\nExpr, traits\nPhyloG2P',
    fill: PAL.blueFill, stroke: PAL.blue, width: 0.7, size: 5.3, color: PAL.ink, r: 3, F, name: 'obs1',
  });
  D.box(a, cx, 132, cw, 53, {
    label: '**2. Survival Φ**\nΦ(Z_{0}, Z_{0}) = 0\nΔ^{2}Φ (SL) · κ (Buf)\nViab, EvoAtlas, SLB',
    fill: PAL.plumFill, stroke: PAL.plum, width: 0.75, size: 5.3, color: PAL.ink, r: 3, F, name: 'obs2',
  });

  // Signed Output Card with 3 semantic pills
  L.rect(a, cx, 196, cw, 38, { r: 3, fill: PAL.white, stroke: PAL.ink, width: 0.75 });
  F.anchor('signed.top', a, cx + cw / 2, 196);
  L.text(a, cx + cw / 2, 205, 'Signed epistasis', { size: 5.8, weight: 'bold', anchor: 'middle', valign: 'middle', color: PAL.ink });
  const pillY = 213, pillH = 15, pillW = 18.5;
  D.box(a, cx + 3.5, pillY, pillW, pillH, { label: 'SL', fill: PAL.slRed, stroke: PAL.slRed, color: PAL.white, weight: 'bold', size: 5.5, r: 2.5 });
  D.box(a, cx + 23.7, pillY, pillW, pillH, { label: '0', fill: PAL.nullGrey, stroke: PAL.nullGrey, color: PAL.white, weight: 'bold', size: 5.5, r: 2.5 });
  D.box(a, cx + 44.0, pillY, pillW, pillH, { label: 'Buf', fill: PAL.green, stroke: PAL.green, color: PAL.white, weight: 'bold', size: 5.5, r: 2.5 });

  L.text(a, cx + cw / 2, 245, 'Coda (2 observables)', { size: 6, weight: 'bold', anchor: 'middle', color: PAL.ink });

  // Loop K -> Boltzmann Consensus
  D.route(aConn, ['loopK_b2.right', [262.5, 144], [262.5, 56.5], 'boltz.left'], {
    F, stroke: PAL.ink, width: 0.85, radius: 2.5, head: 'fill', headLength: 2.8, headWidth: 2.0, relate: true, relFrom: 'loopK_b2.right', relTo: 'boltz.left',
  });
  // Boltzmann -> parallel tap to Observable 1 & Observable 2
  const tapX = cx - 3;
  D.route(aConn, ['boltz.bottom', [cx + cw / 2, 75], [tapX, 75], [tapX, 101.5], 'obs1.left'], {
    F, stroke: PAL.blue, width: 0.75, radius: 2, head: 'fill', headLength: 2.5, headWidth: 1.8, relate: true, relFrom: 'boltz.bottom', relTo: 'obs1.left',
  });
  D.route(aConn, [[tapX, 101.5], [tapX, 158.5], 'obs2.left'], {
    F, stroke: PAL.plum, width: 0.75, radius: 2, head: 'fill', headLength: 2.5, headWidth: 1.8, relate: true, relFrom: 'boltz.bottom', relTo: 'obs2.left',
  });
  L.circle(aConn, tapX, 101.5, 1.4, { fill: PAL.ink });
  // Observable 2 -> Signed Output
  D.link(aConn, 'obs2.bottom', 'signed.top', { F, stroke: PAL.plum, width: 0.8, outline: 0.75, relate: true });

  // --- Compact Key under Prelude (fills bottom-left cleanly) ---
  L.rect(a, 6, 219, 74, 37, { r: 3, fill: PAL.white, stroke: '#D8E0E8', width: 0.5 });
  const swItems = [
    { x: 10, y: 226.5, fill: PAL.blue, label: 'Perturb' },
    { x: 44, y: 226.5, fill: PAL.green, label: 'Basal Z_{0}' },
    { x: 10, y: 237.5, fill: PAL.amber, label: 'Anneal' },
    { x: 44, y: 237.5, fill: PAL.plum, label: 'Surv. Φ' },
  ];
  for (const s of swItems) {
    L.rect(a, s.x, s.y - 2.6, 5.2, 5.2, { r: 1, fill: s.fill });
    L.text(a, s.x + 7.2, s.y, s.label, { size: 5.2, valign: 'middle', color: PAL.ink });
  }
  D.opNode(a, 13, 248.5, 3.2, { op: '+', fill: PAL.white, stroke: PAL.ink, width: 0.6 });
  L.text(a, 18.5, 248.5, 'add', { size: 5.2, valign: 'middle', color: PAL.mid });
  D.opNode(a, 46.5, 248.5, 3.2, { op: '×', fill: PAL.white, stroke: PAL.ink, width: 0.6 });
  L.text(a, 52, 248.5, 'gate', { size: 5.2, valign: 'middle', color: PAL.mid });

  // ============================================================================================
  // PANEL B — Annealed Cell Block (Exact CellStateBlock Internals + Loop-Exit Noise)
  // ============================================================================================
  const b = F.panel('b', { x: 126, y: 1, w: 56, h: 94 });
  const bW = b.w, bH = b.h; // ~158.7 x 266.5 pt
  L.text(b, 13, 6.2, 'Annealed cell block', { size: 7.5, weight: 'bold', color: PAL.ink, role: 'title' });

  // Outer panel card & inner CellStateBlock container
  L.rect(b, 1.5, 12.5, bW - 3, bH - 14.5, { r: 5, fill: PAL.white, stroke: PAL.border, width: 0.65 });
  L.rect(b, 5.5, 36.5, bW - 11, 189.5, { r: 4.5, fill: PAL.cardBg, stroke: '#AEB8C4', width: 0.65 });

  // Neutral-grey dashed zoom link from Loop K Block 1 (Panel a) to Panel b block container (P9)
  const srcTR = L.toLocal(F, F.root, F.at('zoom_src.tr'));
  const srcBR = L.toLocal(F, F.root, F.at('zoom_src.br'));
  const dstTL = [L.mm(126) + 5.5, L.mm(1) + 36.5];
  const dstBL = [L.mm(126) + 5.5, L.mm(1) + 226.0];
  L.polygon(F.root, [srcTR, dstTL, dstBL, srcBR], { fill: '#9BA3AE', fillOpacity: 0.08, stroke: 'none' });
  L.line(F.root, srcTR, dstTL, { stroke: '#8C959F', width: 0.55, dash: '2.4 1.6' });
  L.line(F.root, srcBR, dstBL, { stroke: '#8C959F', width: 0.55, dash: '2.4 1.6' });

  const bConn = L.group(b, { part: 'connectors' });

  // Horizontal layout inside Panel b (width 158.7 pt):
  // Left residual rail: x = 13
  // Main trunk center: tx = 58 (box x = 23..93, w = 70)
  // P_clamp rail: x = 109
  // u_k AdaLN-Zero bus: x = 128
  // Z_0 homeostatic rail: x = 146
  const tx = 58, bx0 = 23, bw = 70;
  const rxL = 13;
  const xP = 107, xU = 126, xZ0 = 145;

  // Top input pills
  D.box(b, tx - 21, 17, 42, 14, { label: 'State Z^{(k−1)}', fill: PAL.ink, stroke: PAL.ink, color: PAL.white, weight: 'bold', size: 5.5, r: 3, F, name: 'b_zin' });
  D.box(b, xP - 15, 17, 30, 14, { label: 'P_{clamp}', fill: PAL.blue, stroke: PAL.blue, color: PAL.white, weight: 'bold', size: 5.5, r: 3, F, name: 'b_pclamp' });
  D.box(b, xZ0 - 11, 17, 22, 14, { label: 'Z_{0}', fill: PAL.green, stroke: PAL.green, color: PAL.white, weight: 'bold', size: 5.5, r: 3, F, name: 'b_z0' });

  // u_k conditioning pill inside upper right
  D.box(b, xU - 14, 41, 28, 17, { label: 'u_{k}\n(s_{k}, τ_{k})', fill: PAL.amberFill, stroke: PAL.amber, width: 0.65, size: 5.1, weight: 'bold', color: PAL.amberDark, r: 2.5, F, name: 'b_uk' });

  // Main trunk modules (exact CellStateBlock.forward order)
  D.box(b, bx0, 41, bw, 14, { label: 'RMSNorm + AdaLN', fill: '#E9EDF2', stroke: '#7B8794', width: 0.65, size: 5.5, r: 2.5, F, name: 'b_norm1' });
  D.box(b, bx0, 61, bw, 20, { label: '**QK-Norm SDPA**\n[P_{clamp}; h] → K, V', fill: PAL.blueFill, stroke: PAL.blue, width: 0.7, size: 5.3, color: PAL.blueDark, r: 2.5, F, name: 'b_sdpa' });
  D.box(b, bx0, 87, bw, 18, { label: '**Entropy precision**\nH(A) → prec ⊙ Attn', fill: PAL.amberFill, stroke: PAL.amber, width: 0.75, size: 5.3, color: PAL.amberDark, r: 2.5, F, name: 'b_prec' });
  D.opNode(b, tx, 113.5, 4.5, { op: '×', fill: PAL.white, stroke: PAL.ink, width: 0.7, F, name: 'b_g1' });
  D.opNode(b, tx, 126.5, 4.5, { op: '+', fill: PAL.white, stroke: PAL.ink, width: 0.75, F, name: 'b_add1' });

  D.box(b, bx0, 136.5, bw, 14, { label: 'RMSNorm + AdaLN', fill: '#E9EDF2', stroke: '#7B8794', width: 0.65, size: 5.5, r: 2.5, F, name: 'b_norm2' });

  // SwiGLU grouped sub-block
  L.rect(b, bx0, 155.5, bw, 27.5, { r: 3, fill: PAL.white, stroke: '#8C959F', width: 0.6 });
  F.anchor('b_swiglu.top', b, tx, 155.5);
  F.anchor('b_swiglu.bottom', b, tx, 183.0);
  D.box(b, bx0 + 3, 158, 30, 10.5, { label: 'SiLU(W_{1})', fill: '#F0F3F6', stroke: '#8C959F', width: 0.5, size: 5.1, r: 2, F, name: 'b_w1' });
  D.box(b, bx0 + 37, 158, 30, 10.5, { label: 'W_{2}', fill: '#F0F3F6', stroke: '#8C959F', width: 0.5, size: 5.1, r: 2, F, name: 'b_w2' });
  D.box(b, bx0 + 18, 171.5, 34, 9.5, { label: 'W_{3} · SwiGLU', fill: '#E9EDF2', stroke: '#7B8794', width: 0.5, size: 5.1, r: 2, F, name: 'b_w3' });
  D.wire(bConn, [bx0 + 18, 168.5], [bx0 + 18, 170], { stroke: PAL.ink, width: 0.55 });
  D.wire(bConn, [bx0 + 52, 168.5], [bx0 + 52, 170], { stroke: PAL.ink, width: 0.55 });
  D.wire(bConn, [bx0 + 18, 170], [bx0 + 52, 170], { stroke: PAL.ink, width: 0.55 });

  D.opNode(b, tx, 191, 4.5, { op: '×', fill: PAL.white, stroke: PAL.ink, width: 0.7, F, name: 'b_g2' });
  D.opNode(b, tx, 203.5, 4.5, { op: '+', fill: PAL.white, stroke: PAL.ink, width: 0.75, F, name: 'b_add2' });

  // Homeostatic Z_0 contraction inside block
  D.box(b, bx0, 212, bw, 12, { label: 'Z + β_{0}(Z_{0} − Z)', fill: PAL.greenFill, stroke: PAL.green, width: 0.7, size: 5.3, weight: 'bold', color: PAL.greenDark, r: 2.5, F, name: 'b_homeo' });

  // Outer per-loop noise exit (explicitly outside the CellStateBlock container!)
  D.opNode(b, tx, 236, 4.5, { op: '+', fill: PAL.amberFill, stroke: PAL.amber, width: 0.75, F, name: 'b_noise' });
  L.text(b, tx + 39, 236, '(τ_{k}/√K)ε_{k} · per loop', { size: 5.1, anchor: 'middle', valign: 'middle', color: PAL.amberDark, weight: 'bold' });
  D.route(bConn, [[tx + 12, 236], [tx + 4.7, 236]], { stroke: PAL.amber, width: 0.7, dash: '1.6 1.1', head: 'fill', headLength: 2.2, headWidth: 1.6 });

  // Output pill
  D.box(b, tx - 21, 247, 42, 14, { label: 'State Z^{(k)}', fill: PAL.ink, stroke: PAL.ink, color: PAL.white, weight: 'bold', size: 5.5, r: 3, F, name: 'b_zout' });

  // Trunk vertical connections
  D.link(bConn, 'b_zin.bottom', 'b_norm1.top', { F, stroke: PAL.ink, width: 0.75, outline: 0.65, head: 2.5, relate: true });
  D.link(bConn, 'b_norm1.bottom', 'b_sdpa.top', { F, stroke: PAL.ink, width: 0.75, outline: 0.7, head: 2.5, relate: true });
  D.link(bConn, 'b_sdpa.bottom', 'b_prec.top', { F, stroke: PAL.amber, width: 0.75, outline: 0.75, head: 2.5, relate: true });
  D.link(bConn, 'b_prec.bottom', 'b_g1.top', { F, stroke: PAL.ink, width: 0.75, head: 2.4, relate: true });
  D.link(bConn, 'b_g1.bottom', 'b_add1.top', { F, stroke: PAL.ink, width: 0.75, head: 2.4, relate: true });
  D.link(bConn, 'b_add1.bottom', 'b_norm2.top', { F, stroke: PAL.ink, width: 0.75, outline: 0.65, head: 2.5, relate: true });
  D.link(bConn, 'b_norm2.bottom', 'b_swiglu.top', { F, stroke: PAL.ink, width: 0.75, outline: 0.6, head: 2.5, relate: true });
  D.link(bConn, 'b_swiglu.bottom', 'b_g2.top', { F, stroke: PAL.ink, width: 0.75, head: 2.4, relate: true });
  D.link(bConn, 'b_g2.bottom', 'b_add2.top', { F, stroke: PAL.ink, width: 0.75, head: 2.4, relate: true });
  D.link(bConn, 'b_add2.bottom', 'b_homeo.top', { F, stroke: PAL.ink, width: 0.75, outline: 0.7, head: 2.5, relate: true });
  D.link(bConn, 'b_homeo.bottom', 'b_noise.top', { F, stroke: PAL.ink, width: 0.75, head: 2.4, relate: true });
  D.link(bConn, 'b_noise.bottom', 'b_zout.top', { F, stroke: PAL.ink, width: 0.75, outline: 0.65, head: 2.5, relate: true });

  // Left residual rails (sharp, clean)
  D.residual(bConn, [tx, 34], 'b_add1.left', { F, railX: rxL, radius: 0, width: 0.75, stroke: PAL.ink, dot: true, relate: true, relFrom: 'b_zin.bottom' });
  D.residual(bConn, [tx, 132.5], 'b_add2.left', { F, railX: rxL, radius: 0, width: 0.75, stroke: PAL.ink, dot: true, relate: true, relFrom: 'b_add1.bottom' });

  // Right conditioning rails:
  // 1. P_clamp (dashed blue) -> QK-Norm SDPA right edge
  D.route(bConn, ['b_pclamp.bottom', [xP, 71], 'b_sdpa.right'], {
    F, stroke: PAL.blue, width: 0.8, dash: '2.2 1.4', radius: 0, head: 'fill', headLength: 2.6, headWidth: 1.9, relate: true, relFrom: 'b_pclamp.bottom', relTo: 'b_sdpa.right',
  });

  // 2. u_k AdaLN-Zero bus -> sc1/sh1, g1, sc2/sh2, g2, beta0
  D.route(bConn, [[xU - 14, 48], [bx0 + bw, 48]], { stroke: PAL.amber, width: 0.65, head: 'fill', headLength: 2.2, headWidth: 1.6 });
  L.text(b, 102.5, 45.2, 'sc_{1},sh_{1}', { size: 5.0, anchor: 'middle', color: PAL.amberDark });

  D.bus(bConn, xU, 58, [
    { y: 113.5, to: tx + 4.8 },
    { y: 143.5, to: bx0 + bw },
    { y: 191.0, to: tx + 4.8 },
    { y: 215.5, to: bx0 + bw },
  ], { stroke: PAL.amber, width: 0.65, head: 'fill', headLength: 2.2, headWidth: 1.6 });
  L.text(b, 105, 110.5, 'r_{s} g_{1}', { size: 5.0, anchor: 'middle', color: PAL.amberDark });
  L.text(b, 109.5, 140.5, 'sc_{2},sh_{2}', { size: 5.0, anchor: 'middle', color: PAL.amberDark });
  L.text(b, 105, 188.0, 'r_{s} g_{2}', { size: 5.0, anchor: 'middle', color: PAL.amberDark });
  L.text(b, 109.5, 212.5, 'β_{0}', { size: 5.0, anchor: 'middle', color: PAL.greenDark, weight: 'bold' });

  // 3. Z_0 homeostatic rail (solid green) -> Homeostatic Z_0 right edge
  D.route(bConn, ['b_z0.bottom', [xZ0, 219.5], 'b_homeo.right'], {
    F, stroke: PAL.green, width: 0.85, radius: 0, head: 'fill', headLength: 2.6, headWidth: 1.9, relate: true, relFrom: 'b_z0.bottom', relTo: 'b_homeo.right',
  });
}
