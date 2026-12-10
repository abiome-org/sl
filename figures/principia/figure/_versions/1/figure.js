// Principia Architecture Schematic — Final Polished Publication Figure
// Hero: none, neural world-model architecture and block diagram whose routing is inherently 2D flat (P25, P30).
import * as D from '../engine/cs.js';

export const figure = { width: 183, height: 98, name: 'principia', format: 'journal' };

export default function draw(F, L) {
  // Semantic palette (Wong-inspired, colour-blind safe, carried identically across Panels a & b)
  const PAL = {
    ink: '#1F2328',
    mid: '#57606A',
    muted: '#8C959F',
    border: '#C8D1DA',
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
  // PANEL A — Principia World Model
  // ============================================================================================
  const a = F.panel('a', { x: 1, y: 1, w: 121, h: 96 });
  const aW = a.w, aH = a.h; // ~343.0 x 272.1 pt
  L.text(a, 13, 6.2, 'Principia world model', { size: 7.5, weight: 'bold', color: PAL.ink, role: 'title' });

  // Outer panel card
  L.rect(a, 1.5, 13, aW - 3, aH - 14.5, { r: 5, fill: PAL.white, stroke: PAL.border, width: 0.65 });

  // Stage frames (drawn before connectors so wires sit cleanly over background tints)
  // 1. Prelude frame
  L.rect(a, 5.5, 42.5, 74, 158.5, { r: 4, fill: PAL.cardBg, stroke: '#D0D7DE', width: 0.55 });
  L.text(a, 42.5, 209.5, 'Prelude', { size: 6.6, weight: 'bold', anchor: 'middle', color: PAL.ink });

  // 2. Three weight-tied cooling loop frames (warm amber -> pale gold -> cool slate-blue lock)
  const loopSpecs = [
    { id: 'loop1', x: 87.5, title: 'Loop 1', sub: 'τ_{1}', fill: PAL.amberHot, stroke: '#D9864B', badgeFill: PAL.amberFill, badgeCol: PAL.amberDark },
    { id: 'loop2', x: 146.5, title: 'Loop 2', sub: 'τ_{2}', fill: PAL.amberWarm, stroke: '#C8A055', badgeFill: '#FBF1DB', badgeCol: '#8A6318' },
    { id: 'loopK', x: 207.5, title: 'Loop K', sub: 'τ_{K}=0', fill: PAL.coolLock, stroke: PAL.coolStroke, badgeFill: '#DCEBF7', badgeCol: PAL.blueDark },
  ];
  const loopW = 46, loopY = 43.0, loopH = 140.5;
  for (const ls of loopSpecs) {
    L.rect(a, ls.x, loopY, loopW, loopH, { r: 4, fill: ls.fill, stroke: ls.stroke, width: 0.65 });
    L.rect(a, ls.x + 2, loopY + 2.5, loopW - 4, 12.5, { r: 2.5, fill: ls.badgeFill, stroke: ls.stroke, width: 0.45 });
    L.text(a, ls.x + loopW / 2, loopY + 8.9, `${ls.title} · ${ls.sub}`, { size: 5.9, weight: 'bold', anchor: 'middle', valign: 'middle', color: ls.badgeCol });
  }

  // 3. Coda frame
  L.rect(a, 265, 42.5, 74, 219.5, { r: 4, fill: PAL.cardBg, stroke: '#D0D7DE', width: 0.55 });

  // Connectors layer (under boxes)
  const aConn = L.group(a, { part: 'connectors' });

  // --- Dual Persistent Top Rails (Generous vertical clearance: y=24.4 and y=36.8, ZERO collisions) ---
  const yRailP = 24.4; // Blue persistent P_clamp (+ q) rail
  const yRailZ = 36.8; // Green persistent Basal Z_0 rail

  // Labels placed strictly inside clear white horizontal spans
  L.text(a, 152, yRailP - 2.4, 'Persistent P_{clamp} rail', { size: 5.9, weight: 'bold', anchor: 'middle', valign: 'bottom', color: PAL.blue });
  L.text(a, 191, yRailZ - 2.6, 'Basal Z_{0} rail', { size: 5.9, weight: 'bold', anchor: 'middle', valign: 'bottom', color: PAL.green });

  // Blue P_clamp rail: Prelude -> Loops 1, 2, K (solid), plus dashed q extension to Coda Query readout
  D.wire(aConn, [39, yRailP], [223, yRailP], { stroke: PAL.blue, width: 0.95 });
  D.wire(aConn, [223, yRailP], [336.5, yRailP], { stroke: PAL.blue, width: 0.72, dash: '2.2 1.5' });
  L.text(a, 297, yRailP - 2.4, 'query q', { size: 5.8, anchor: 'middle', valign: 'bottom', color: PAL.blue });
  // Dashed q drop along clean right margin of Coda into 1. Query readout
  D.route(aConn, [[336.5, yRailP], [336.5, 106], [331.8, 106]], {
    stroke: PAL.blue, width: 0.72, dash: '2.2 1.5', radius: 2, head: 'fill', headLength: 2.5, headWidth: 1.8,
  });

  // Green Z_0 rail: Prelude -> Loops 1, 2, K -> Coda
  D.wire(aConn, [77.8, yRailZ], [301, yRailZ], { stroke: PAL.green, width: 0.95 });
  for (const ls of loopSpecs) {
    const cxP = ls.x + loopW * 0.33;
    const cxZ = ls.x + loopW * 0.67;
    L.circle(aConn, cxP, yRailP, 1.5, { fill: PAL.blue });
    D.route(aConn, [[cxP, yRailP], [cxP, loopY]], { stroke: PAL.blue, width: 0.75, head: 'fill', headLength: 2.6, headWidth: 1.9 });
    L.circle(aConn, cxZ, yRailZ, 1.5, { fill: PAL.green });
    D.route(aConn, [[cxZ, yRailZ], [cxZ, loopY]], { stroke: PAL.green, width: 0.75, head: 'fill', headLength: 2.6, headWidth: 1.9 });
  }
  L.circle(aConn, 301, yRailZ, 1.5, { fill: PAL.green });
  D.route(aConn, [[301, yRailZ], [301, 47.5]], { stroke: PAL.green, width: 0.75, head: 'fill', headLength: 2.6, headWidth: 1.9 });

  // --- Prelude Boxes ---
  const px1 = 9.0, px2 = 44.0, pw = 32;
  D.box(a, px1, 47.5, pw, 14.5, { label: 'Genes', fill: PAL.blueDark, stroke: PAL.blueDark, color: PAL.white, weight: 'bold', size: 6.3, r: 3, F, name: 'genes' });
  D.box(a, px2, 47.5, pw, 14.5, { label: 'Cell X_{0}', fill: PAL.greenDark, stroke: PAL.greenDark, color: PAL.white, weight: 'bold', size: 6.3, r: 3, F, name: 'cellx0' });

  D.box(a, px1, 68.5, pw, 22, { label: 'Precision\nfusion', fill: PAL.blueFill, stroke: PAL.blue, width: 0.65, size: 6.0, r: 2.5, F, name: 'fuse' });
  D.box(a, px2, 68.5, pw, 22, { label: 'E_{cell}(X_{0})', fill: PAL.greenFill, stroke: PAL.green, width: 0.65, size: 6.0, r: 2.5, F, name: 'ecell' });

  D.box(a, px1, 97, pw, 22, { label: 'Dosage\nFiLM', fill: PAL.blueFill, stroke: PAL.blue, width: 0.65, size: 6.0, r: 2.5, F, name: 'dfilm' });
  D.box(a, px2, 97, pw, 22, { label: 'M slots\nZ_{0}', fill: PAL.greenFill, stroke: PAL.green, width: 0.65, size: 6.0, r: 2.5, F, name: 'slots' });

  D.box(a, px1, 126, pw, 24, { label: 'u_{AB}, q →\nP_{clamp}', fill: PAL.blueMid, stroke: PAL.blue, width: 0.8, size: 6.0, weight: 'bold', color: PAL.blueDark, r: 2.5, F, name: 'pclamp' });
  D.box(a, px2, 126, pw, 24, { label: 'S particles\nZ_{0} + τ_{0}ε_{0}', fill: PAL.amberFill, stroke: PAL.amber, width: 0.8, size: 5.8, color: PAL.amberDark, r: 2.5, F, name: 'partinit' });

  D.box(a, px1, 160, 67, 33, { label: '**S × [Z^{(0)}, P_{clamp}]**\nantithetic ±ε_{0}', fill: PAL.white, stroke: PAL.ink, width: 0.75, size: 6.0, r: 3, F, name: 'initstate' });

  // Prelude links
  D.link(aConn, 'genes.bottom', 'fuse.top', { F, stroke: PAL.blue, width: 0.7, outline: 0.65, relate: true });
  D.link(aConn, 'fuse.bottom', 'dfilm.top', { F, stroke: PAL.blue, width: 0.7, outline: 0.65, relate: true });
  D.link(aConn, 'dfilm.bottom', 'pclamp.top', { F, stroke: PAL.blue, width: 0.7, outline: 0.65, relate: true });
  D.link(aConn, 'cellx0.bottom', 'ecell.top', { F, stroke: PAL.green, width: 0.7, outline: 0.65, relate: true });
  D.link(aConn, 'ecell.bottom', 'slots.top', { F, stroke: PAL.green, width: 0.7, outline: 0.65, relate: true });
  D.link(aConn, 'slots.bottom', 'partinit.top', { F, stroke: PAL.green, width: 0.7, outline: 0.65, relate: true });
  D.route(aConn, ['pclamp.bottom', [px1 + pw / 2, 160]], { F, stroke: PAL.blue, width: 0.7, head: 'fill', headLength: 2.5, headWidth: 1.8, relate: true, relFrom: 'pclamp.bottom', relTo: 'initstate.top' });
  D.route(aConn, ['partinit.bottom', [px2 + pw / 2, 160]], { F, stroke: PAL.amber, width: 0.7, head: 'fill', headLength: 2.5, headWidth: 1.8, relate: true, relFrom: 'partinit.bottom', relTo: 'initstate.top' });

  // Upward Prelude -> persistent rail feeds
  D.route(aConn, ['pclamp.left', [7.2, 138], [7.2, yRailP], [39, yRailP]], { F, stroke: PAL.blue, width: 0.85, radius: 2, head: false });
  L.circle(aConn, 39, yRailP, 1.5, { fill: PAL.blue });
  D.route(aConn, ['slots.right', [77.8, 108], [77.8, yRailZ]], { F, stroke: PAL.green, width: 0.85, radius: 2, head: false });
  L.circle(aConn, 77.8, yRailZ, 1.5, { fill: PAL.green });

  // --- Inside each Loop: 2 crisp stacked weight-tied CellStateBlocks ---
  for (let i = 0; i < loopSpecs.length; i++) {
    const ls = loopSpecs[i];
    const bx = ls.x + 3.5, bw = loopW - 7;
    const isLast = i === 2;
    for (let blk = 0; blk < 2; blk++) {
      const by = loopY + 24.5 + blk * 56.5;
      const bh = 47.5;
      const bName = `${ls.id}_b${blk + 1}`;
      const isZoomSrc = isLast && blk === 0;
      L.rect(a, bx, by, bw, bh, {
        r: 3, fill: PAL.white,
        stroke: isZoomSrc ? PAL.ink : '#8C959F',
        width: isZoomSrc ? 0.95 : 0.6,
        dash: isZoomSrc ? '2.4 1.4' : undefined,
      });
      F.anchor(`${bName}.top`, a, bx + bw / 2, by);
      F.anchor(`${bName}.bottom`, a, bx + bw / 2, by + bh);
      F.anchor(`${bName}.left`, a, bx, by + bh / 2);
      F.anchor(`${bName}.right`, a, bx + bw, by + bh / 2);

      // Sub-band 1: SDPA + prec
      L.rect(a, bx + 2.5, by + 3.0, bw - 5, 19.2, { r: 2, fill: PAL.blueFill, stroke: PAL.blue, width: 0.45 });
      L.text(a, bx + bw / 2, by + 12.6, 'SDPA + prec', { size: 5.8, weight: 'bold', anchor: 'middle', valign: 'middle', color: PAL.blueDark });
      // Sub-band 2: SwiGLU + Z_0 (or Z* on final block)
      L.rect(a, bx + 2.5, by + 25.3, bw - 5, 19.2, { r: 2, fill: isLast && blk === 1 ? '#DFF0FA' : PAL.cardBg, stroke: isLast && blk === 1 ? PAL.coolStroke : '#B8C2CC', width: 0.45 });
      L.text(a, bx + bw / 2, by + 34.9, isLast && blk === 1 ? 'SwiGLU → Z^{∗}' : 'SwiGLU + Z_{0}', {
        size: 5.8, anchor: 'middle', valign: 'middle',
        color: isLast && blk === 1 ? PAL.blueDark : PAL.greenDark,
        weight: isLast && blk === 1 ? 'bold' : 'normal',
      });
      // Clean layer tag L1 / L2 centered in clear 9 pt vertical gap (zero border collision!)
      if (i === 0) {
        L.text(a, bx + 2.0, by - 4.4, `L${blk + 1}`, { size: 5.5, valign: 'middle', color: PAL.amberDark, weight: 'bold' });
      }
    }
    D.link(aConn, `${ls.id}_b1.bottom`, `${ls.id}_b2.top`, { F, stroke: PAL.ink, width: 0.7, head: 2.5, outline: 0.6, relate: true });
  }

  // Crisp dark badge 'b' on Loop K Block 1 (r = 5.0 so text sits fully inside dark fill)
  const bBadgeX = 207.5 + loopW - 3.5, bBadgeY = loopY + 24.5;
  L.circle(a, bBadgeX, bBadgeY, 5.0, { fill: PAL.ink, stroke: PAL.white, width: 0.8 });
  L.text(a, bBadgeX, bBadgeY + 0.2, 'b', { size: 6.0, weight: 'bold', anchor: 'middle', valign: 'middle', color: PAL.white });

  // Inter-stage arrows (Prelude -> Loop 1 -> (+noise) -> Loop 2 -> (...) -> Loop K -> Coda)
  const yB1Mid = loopY + 24.5 + 47.5 / 2;
  const yB2Mid = loopY + 24.5 + 56.5 + 47.5 / 2;
  D.route(aConn, ['initstate.right', [82.5, 176.5], [82.5, yB1Mid], 'loop1_b1.left'], {
    F, stroke: PAL.ink, width: 0.85, radius: 2.5, head: 'fill', headLength: 2.8, headWidth: 2.0, relate: true, relFrom: 'initstate.right', relTo: 'loop1_b1.left',
  });

  // Loop 1 -> noise 1 -> Loop 2
  const n1x = 140, n1y = yB2Mid;
  D.opNode(a, n1x, n1y, 4.4, { op: '+', fill: PAL.amberFill, stroke: PAL.amber, width: 0.75, F, name: 'noise1' });
  L.text(a, n1x, n1y + 13.8, 'τ_{1}ε_{1}', { size: 5.8, anchor: 'middle', valign: 'middle', color: PAL.amberDark, weight: 'bold' });
  D.route(aConn, [[n1x, n1y + 9.4], [n1x, n1y + 4.6]], { stroke: PAL.amber, width: 0.65, dash: '1.5 1.1', head: 'fill', headLength: 2.1, headWidth: 1.5 });
  D.route(aConn, ['loop1_b2.right', [n1x - 4.6, n1y]], { F, stroke: PAL.ink, width: 0.8, head: 'fill', headLength: 2.4, headWidth: 1.7, relate: true, relFrom: 'loop1_b2.right', relTo: 'noise1.left' });
  D.route(aConn, [[n1x, n1y - 4.6], [n1x, yB1Mid], 'loop2_b1.left'], { F, stroke: PAL.ink, width: 0.8, radius: 2.5, head: 'fill', headLength: 2.6, headWidth: 1.9, relate: true, relFrom: 'noise1.top', relTo: 'loop2_b1.left' });

  // Loop 2 -> noise 2 + ellipsis -> Loop K
  const n2x = 200, n2y = yB2Mid;
  D.opNode(a, n2x, n2y, 4.4, { op: '+', fill: PAL.amberWarm, stroke: '#B8893A', width: 0.75, F, name: 'noise2' });
  L.text(a, n2x, n2y + 13.8, 'τ_{2}ε_{2}', { size: 5.8, anchor: 'middle', valign: 'middle', color: '#8A6318', weight: 'bold' });
  D.route(aConn, [[n2x, n2y + 9.4], [n2x, n2y + 4.6]], { stroke: '#B8893A', width: 0.65, dash: '1.5 1.1', head: 'fill', headLength: 2.1, headWidth: 1.5 });
  D.route(aConn, ['loop2_b2.right', [n2x - 4.6, n2y]], { F, stroke: PAL.ink, width: 0.8, head: 'fill', headLength: 2.4, headWidth: 1.7, relate: true, relFrom: 'loop2_b2.right', relTo: 'noise2.left' });
  D.ellipsis(a, n2x, 118, { n: 3, r: 0.9, gap: 3.5, dir: 'h', fill: PAL.mid });
  D.route(aConn, [[n2x, n2y - 4.6], [n2x, 125]], { stroke: PAL.ink, width: 0.75, dash: '1.6 1.3', head: false });
  D.route(aConn, [[n2x, 111], [n2x, yB1Mid], 'loopK_b1.left'], { F, stroke: PAL.ink, width: 0.8, radius: 2.5, head: 'fill', headLength: 2.6, headWidth: 1.9, relate: true, relFrom: 'noise2.top', relTo: 'loopK_b1.left' });

  // --- Aligned Signal-State Strip beneath Loops 1..K: Particle Annealing + Cooling Envelope (P1 + P24) ---
  const gx0 = 87.5, gx1 = 253.5, gy0 = 190.5, gy1 = 230.5;
  L.rect(a, gx0, gy0, gx1 - gx0, gy1 - gy0 + 8.5, { r: 3.5, fill: '#FAFBFD', stroke: '#D4DCE4', width: 0.55 });
  const stripGrad = L.linearGradient(a, [[0, '#FEF2E6', 0.85], [0.55, '#FAF8F1', 0.55], [1, '#E6F1FA', 0.85]], 0);
  L.rect(a, gx0 + 2, gy0 + 2, gx1 - gx0 - 4, gy1 - gy0 - 3, { r: 2, fill: stripGrad, stroke: 'none' });

  const axL = gx0 + 16, axR = gx1 - 12, axB = gy1 - 2, axT = gy0 + 5;
  L.line(a, [axL, axB], [axR + 4, axB], { stroke: PAL.mid, width: 0.45 });

  // Antithetic particle trajectories contracting inside power-law envelope tau_k = tau_max(1 - k/K)^1.5
  const midY = (axT + axB) / 2 + 1;
  const envHi = [], envLo = [];
  for (let j = 0; j <= 24; j++) {
    const s = j / 24;
    const h = 14.2 * Math.pow(1 - s, 1.5) + 1.2;
    const x = axL + s * (axR - axL);
    envHi.push([x, midY - h]);
    envLo.push([x, midY + h]);
  }
  L.polygon(a, [...envHi, ...envLo.slice().reverse()], { fill: PAL.amber, fillOpacity: 0.13, stroke: 'none' });
  L.path(a, L.smooth(envHi, false, 0.2), { stroke: PAL.amber, width: 0.9 });
  L.path(a, L.smooth(envLo, false, 0.2), { stroke: PAL.amber, width: 0.65, dash: '2 1.4' });

  // 4 antithetic particle curves (2 mirrored ± pairs) contracting from Z_0 ± tau_0*eps_0 onto Z*
  const trajs = [
    [0.92, 0.55, 0.30, 0.14, 0.04, 0.0],
    [0.48, 0.72, 0.18, 0.22, 0.05, 0.0],
  ];
  trajs.forEach((amp, idx) => {
    for (const sgn of [1, -1]) {
      const pts = amp.map((v, j) => [axL + (j / (amp.length - 1)) * (axR - axL), midY + sgn * v * 13.2]);
      L.path(a, L.smooth(pts, false, 0.25), { stroke: idx === 0 ? PAL.blue : PAL.green, width: 0.7, opacity: sgn > 0 ? 0.88 : 0.48 });
      L.circle(a, pts[0][0], pts[0][1], 1.3, { fill: idx === 0 ? PAL.blue : PAL.green, opacity: 0.88 });
    }
  });
  // Basal Z_0 marker on left & locked attractor Z* on right
  L.circle(a, axL, midY, 2.0, { fill: PAL.green, stroke: PAL.white, width: 0.6 });
  L.text(a, axL - 3.2, midY, 'Z_{0}', { size: 5.8, weight: 'bold', anchor: 'end', valign: 'middle', color: PAL.greenDark });
  L.circle(a, axR, midY, 2.8, { fill: PAL.blueDark, stroke: PAL.white, width: 0.8 });
  L.text(a, axR, midY - 7.5, 'Z^{∗}', { size: 6.2, weight: 'bold', anchor: 'middle', color: PAL.blueDark, halo: true });
  // Direct curve labels inside strip
  L.text(a, axL + 42, axT + 3.2, 'τ_{k} = τ_{max}(1−k/K)^{1.5}', { size: 5.8, weight: 'bold', color: PAL.amberDark });
  L.text(a, axR - 12, axB - 3.8, 'S particles lock', { size: 5.8, anchor: 'end', color: PAL.blueDark });

  // Shared x-axis ticks aligned directly under Loop 1, Loop 2, Loop K centers
  L.text(a, 110.5, gy1 + 5.2, 'k = 1', { size: 5.7, anchor: 'middle', color: PAL.mid });
  L.text(a, 169.5, gy1 + 5.2, 'k = 2', { size: 5.7, anchor: 'middle', color: PAL.mid });
  L.text(a, 230.5, gy1 + 5.2, 'k = K', { size: 5.7, anchor: 'middle', color: PAL.blueDark, weight: 'bold' });

  // Compact 2D test-time compute summary bar
  L.rect(a, 87.5, 242.5, 166, 19.5, { r: 3, fill: PAL.white, stroke: PAL.border, width: 0.55 });
  L.text(a, 170.5, 249.0, 'Weight-tied L-block operator (×K)', { size: 6.1, weight: 'bold', anchor: 'middle', valign: 'middle', color: PAL.ink });
  L.text(a, 170.5, 257.0, 'K = 2–12 steps · S = 1–8 particles', { size: 5.8, anchor: 'middle', valign: 'middle', color: PAL.mid });

  // --- Coda Boxes (Boltzmann Consensus + 2 Observables + Signed Epistasis) ---
  const cx = 271.0, cw = 60.5;
  D.box(a, cx, 47.5, cw, 28, {
    label: '**Boltzmann**\n**consensus**\nsoftmax(−βE_{s})', fill: '#352F2B', stroke: '#352F2B',
    color: PAL.white, size: 5.8, r: 3, F, name: 'boltz',
  });
  D.box(a, cx, 86, cw, 40, {
    label: '**1. Query readout**\n⟨h(Z^{∗}, Z_{0}), q⟩\nExpr, traits',
    fill: PAL.blueFill, stroke: PAL.blue, width: 0.7, size: 5.8, color: PAL.ink, r: 3, F, name: 'obs1',
  });
  D.box(a, cx, 137, cw, 50, {
    label: '**2. Survival Φ**\nΦ(Z_{0}, Z_{0}) = 0\nΔ^{2}Φ (SL) · κ (Buf)\nViab, EvoAtlas',
    fill: PAL.plumFill, stroke: PAL.plum, width: 0.75, size: 5.7, color: PAL.ink, r: 3, F, name: 'obs2',
  });

  // Signed Epistasis Card with 3 semantic pills
  L.rect(a, cx, 198, cw, 40, { r: 3, fill: PAL.white, stroke: PAL.ink, width: 0.75 });
  F.anchor('signed.top', a, cx + cw / 2, 198);
  L.text(a, cx + cw / 2, 207.5, 'Signed epistasis', { size: 6.1, weight: 'bold', anchor: 'middle', valign: 'middle', color: PAL.ink });
  D.box(a, cx + 2.8, 216.5, 17.0, 15.5, { label: 'SL', fill: PAL.slRed, stroke: PAL.slRed, color: PAL.white, weight: 'bold', size: 6.0, r: 2.5 });
  D.box(a, cx + 21.8, 216.5, 17.0, 15.5, { label: '0', fill: PAL.nullGrey, stroke: PAL.nullGrey, color: PAL.white, weight: 'bold', size: 6.0, r: 2.5 });
  D.box(a, cx + 40.8, 216.5, 17.0, 15.5, { label: 'Buf', fill: PAL.green, stroke: PAL.green, color: PAL.white, weight: 'bold', size: 6.0, r: 2.5 });
  L.text(a, cx + cw / 2, 250.5, 'Coda', { size: 6.6, weight: 'bold', anchor: 'middle', color: PAL.ink });

  // Loop K -> Boltzmann Consensus (routed cleanly at x = 261.2, strictly right of zoom bridge!)
  D.route(aConn, ['loopK_b2.right', [261.2, yB2Mid], [261.2, 61.5], 'boltz.left'], {
    F, stroke: PAL.ink, width: 0.85, radius: 2.5, head: 'fill', headLength: 2.8, headWidth: 2.0, relate: true, relFrom: 'loopK_b2.right', relTo: 'boltz.left',
  });
  // Boltzmann -> parallel tap to Observable 1 & Observable 2 (clean 5 pt stem from junction dot!)
  const tapX = cx - 4.8;
  D.route(aConn, ['boltz.bottom', [cx + cw / 2, 80.5], [tapX, 80.5], [tapX, 106], 'obs1.left'], {
    F, stroke: PAL.blue, width: 0.75, radius: 2, head: 'fill', headLength: 2.5, headWidth: 1.8, relate: true, relFrom: 'boltz.bottom', relTo: 'obs1.left',
  });
  D.route(aConn, [[tapX, 106], [tapX, 162], 'obs2.left'], {
    F, stroke: PAL.plum, width: 0.75, radius: 2, head: 'fill', headLength: 2.5, headWidth: 1.8, relate: true, relFrom: 'boltz.bottom', relTo: 'obs2.left',
  });
  L.circle(aConn, tapX, 106, 1.4, { fill: PAL.ink });
  D.link(aConn, 'obs2.bottom', 'signed.top', { F, stroke: PAL.plum, width: 0.8, outline: 0.75, relate: true });

  // --- Compact Colour & Operator Key under Prelude ---
  L.rect(a, 5.5, 219, 74, 43, { r: 3, fill: PAL.white, stroke: '#D4DCE4', width: 0.55 });
  const swItems = [
    { x: 9.5, y: 227.5, fill: PAL.blue, label: 'Perturb' },
    { x: 43.5, y: 227.5, fill: PAL.green, label: 'Basal Z_{0}' },
    { x: 9.5, y: 239.5, fill: PAL.amber, label: 'Anneal' },
    { x: 43.5, y: 239.5, fill: PAL.plum, label: 'Surv. Φ' },
  ];
  for (const s of swItems) {
    L.rect(a, s.x, s.y - 2.8, 5.6, 5.6, { r: 1.2, fill: s.fill });
    L.text(a, s.x + 7.6, s.y, s.label, { size: 5.8, valign: 'middle', color: PAL.ink });
  }
  D.opNode(a, 12.5, 253, 3.6, { op: '+', fill: PAL.white, stroke: PAL.ink, width: 0.6 });
  L.text(a, 18.2, 253, 'add', { size: 5.8, valign: 'middle', color: PAL.mid });
  D.opNode(a, 45.5, 253, 3.6, { op: '×', fill: PAL.white, stroke: PAL.ink, width: 0.6 });
  L.text(a, 51.0, 253, '/ ⊙ gate', { size: 5.8, valign: 'middle', color: PAL.mid });

  // ============================================================================================
  // PANEL B — Annealed Cell Block (Exact CellStateBlock + Parallel Entropy Precision Gate)
  // ============================================================================================
  const b = F.panel('b', { x: 124, y: 1, w: 58, h: 96 });
  const bW = b.w, bH = b.h; // ~164.4 x 272.1 pt
  L.text(b, 13, 6.2, 'Annealed cell block', { size: 7.5, weight: 'bold', color: PAL.ink, role: 'title' });

  // Outer panel card & dashed CellStateBlock container (matches Loop K Block 1 highlight!)
  L.rect(b, 1.5, 13, bW - 3, bH - 14.5, { r: 5, fill: PAL.white, stroke: PAL.border, width: 0.65 });
  L.rect(b, 5.5, 37.5, bW - 11, 194, { r: 4.5, fill: PAL.cardBg, stroke: '#6B7682', width: 0.85, dash: '2.6 1.6' });

  // ZERO-CROSSING Orthogonal Dashed Zoom Link (lands at x=8.2 left of residual rail at x=11.5 — zero crossing!)
  const pAOrgX = L.mm(1), pAOrgY = L.mm(1);
  const pBOrgX = L.mm(124), pBOrgY = L.mm(1);
  const zPts = [
    [pAOrgX + bBadgeX + 5.0, pAOrgY + bBadgeY],
    [pAOrgX + 256.8, pAOrgY + bBadgeY],
    [pAOrgX + 256.8, pAOrgY + 10.2],
    [pBOrgX + 8.2, pAOrgY + 10.2],
    [pBOrgX + 8.2, pBOrgY + 37.5],
  ];
  D.route(F.root, zPts, { stroke: '#6B7682', width: 0.72, dash: '2.4 1.6', radius: 2.0, head: 'fill', headLength: 2.6, headWidth: 1.9 });

  const bConn = L.group(b, { part: 'connectors' });

  // Clean zero-collision horizontal geometry in Panel b (width 164.4 pt):
  // Left residual rail: x = 11.5
  // Main trunk center: tx = 50 (box x = 17..83, w = 66 pt)
  // P_clamp rail: x = 92.5 (stops cleanly at SDPA y = 72.8!)
  // u_k AdaLN-Zero bus: x = 124.5
  // Z_0 homeostatic rail: x = 151.5
  const tx = 50, bx0 = 17, bw = 66;
  const rxL = 11.5;
  const xP = 92.5, xU = 124.5, xZ0 = 151.5;

  // Four evenly spaced top input pills (y = 17.5..32, >= 5 pt breathing room between EVERY pill!)
  D.box(b, tx - 22, 17.5, 44, 14.5, { label: 'State Z^{(k−1)}', fill: PAL.ink, stroke: PAL.ink, color: PAL.white, weight: 'bold', size: 5.9, r: 3, F, name: 'b_zin' });
  D.box(b, xP - 13.5, 17.5, 27, 14.5, { label: 'P_{clamp}', fill: PAL.blue, stroke: PAL.blue, color: PAL.white, weight: 'bold', size: 5.9, r: 3, F, name: 'b_pclamp' });
  D.box(b, xU - 13.5, 17.5, 27, 14.5, { label: 'u_{k}(τ_{k})', fill: PAL.amberFill, stroke: PAL.amber, width: 0.75, color: PAL.amberDark, weight: 'bold', size: 5.9, r: 3, F, name: 'b_uk' });
  D.box(b, xZ0 - 8.5, 17.5, 17, 14.5, { label: 'Z_{0}', fill: PAL.green, stroke: PAL.green, color: PAL.white, weight: 'bold', size: 5.9, r: 3, F, name: 'b_z0' });

  // Main trunk modules (exact CellStateBlock.forward order)
  D.box(b, bx0, 42.5, bw, 14.5, { label: 'RMSNorm + AdaLN', fill: '#E9EDF2', stroke: '#7B8794', width: 0.65, size: 6.0, r: 2.5, F, name: 'b_norm1' });
  D.box(b, bx0, 62.5, bw, 20.5, { label: '**QK-Norm SDPA**\n[P_{clamp}; h] → K, V', fill: PAL.blueFill, stroke: PAL.blue, width: 0.7, size: 5.8, color: PAL.blueDark, r: 2.5, F, name: 'b_sdpa' });

  // Parallel Attention-Entropy Precision Gate feeding Hadamard ⊙!
  D.opNode(b, tx, 96.5, 4.8, { op: '⊙', fill: PAL.amberFill, stroke: PAL.amber, width: 0.75, F, name: 'b_prec_op' });
  D.box(b, 67.5, 88, 51, 17, { label: '**Entropy gate**\nH(A) → prec', fill: PAL.amberFill, stroke: PAL.amber, width: 0.75, size: 5.7, color: PAL.amberDark, r: 2.5, F, name: 'b_ent' });
  D.route(bConn, [[77.5, 83.0], [77.5, 88]], { stroke: PAL.amber, width: 0.7, head: 'fill', headLength: 2.1, headWidth: 1.5 });
  D.route(bConn, ['b_ent.left', 'b_prec_op.right'], { F, stroke: PAL.amber, width: 0.75, head: 'fill', headLength: 2.3, headWidth: 1.7, relate: true });
  L.text(b, tx - 5, 106.5, 'W_{O}', { size: 5.6, anchor: 'end', valign: 'middle', color: PAL.mid, weight: 'bold' });

  D.opNode(b, tx, 116.5, 4.6, { op: '×', fill: PAL.white, stroke: PAL.ink, width: 0.7, F, name: 'b_g1' });
  D.opNode(b, tx, 129.5, 4.6, { op: '+', fill: PAL.white, stroke: PAL.ink, width: 0.75, F, name: 'b_add1' });

  D.box(b, bx0, 140, bw, 14.5, { label: 'RMSNorm + AdaLN', fill: '#E9EDF2', stroke: '#7B8794', width: 0.65, size: 6.0, r: 2.5, F, name: 'b_norm2' });

  // SwiGLU grouped sub-block (with explicit ⊙ Hadamard gating symbol and visible internal wires!)
  L.rect(b, bx0, 160, bw, 28, { r: 3, fill: PAL.white, stroke: '#8C959F', width: 0.6 });
  F.anchor('b_swiglu.top', b, tx, 160);
  F.anchor('b_swiglu.bottom', b, tx, 188);
  D.box(b, bx0 + 2.5, 162.5, 27.5, 10.5, { label: 'SiLU(W_{1})', fill: '#F0F3F6', stroke: '#8C959F', width: 0.5, size: 5.5, r: 2 });
  L.text(b, bx0 + 34.5, 167.8, '⊙', { size: 5.8, anchor: 'middle', valign: 'middle', color: PAL.ink });
  D.box(b, bx0 + 39.0, 162.5, 24.5, 10.5, { label: 'W_{2}', fill: '#F0F3F6', stroke: '#8C959F', width: 0.5, size: 5.5, r: 2 });
  D.wire(b, [bx0 + 16.2, 173], [bx0 + 16.2, 174.6], { stroke: PAL.ink, width: 0.55 });
  D.wire(b, [bx0 + 51.2, 173], [bx0 + 51.2, 174.6], { stroke: PAL.ink, width: 0.55 });
  D.wire(b, [bx0 + 16.2, 174.6], [bx0 + 51.2, 174.6], { stroke: PAL.ink, width: 0.55 });
  D.wire(b, [tx, 174.6], [tx, 176.0], { stroke: PAL.ink, width: 0.55 });
  D.box(b, bx0 + 13.5, 176, 39, 9.8, { label: 'W_{3} · SwiGLU', fill: '#E9EDF2', stroke: '#7B8794', width: 0.5, size: 5.6, r: 2 });

  D.opNode(b, tx, 196, 4.6, { op: '×', fill: PAL.white, stroke: PAL.ink, width: 0.7, F, name: 'b_g2' });
  D.opNode(b, tx, 208.5, 4.6, { op: '+', fill: PAL.white, stroke: PAL.ink, width: 0.75, F, name: 'b_add2' });

  // Homeostatic Z_0 contraction inside block
  D.box(b, bx0, 217, bw, 12.5, { label: 'Z + β_{0}(Z_{0} − Z)', fill: PAL.greenFill, stroke: PAL.green, width: 0.75, size: 5.8, weight: 'bold', color: PAL.greenDark, r: 2.5, F, name: 'b_homeo' });

  // Outer per-loop noise exit (explicitly outside the CellStateBlock dashed box!)
  D.opNode(b, tx, 242, 4.6, { op: '+', fill: PAL.amberFill, stroke: PAL.amber, width: 0.75, F, name: 'b_noise' });
  L.text(b, 107, 242, '(τ_{k}/√K)ε_{k} · per loop', { size: 5.8, anchor: 'middle', valign: 'middle', color: PAL.amberDark, weight: 'bold' });
  D.route(bConn, [[69, 242], [tx + 4.8, 242]], { stroke: PAL.amber, width: 0.72, dash: '1.6 1.1', head: 'fill', headLength: 2.2, headWidth: 1.6 });

  // Output pill
  D.box(b, tx - 22, 253, 44, 14.5, { label: 'State Z^{(k)}', fill: PAL.ink, stroke: PAL.ink, color: PAL.white, weight: 'bold', size: 5.9, r: 3, F, name: 'b_zout' });

  // Vertical trunk arrows
  D.link(bConn, 'b_zin.bottom', 'b_norm1.top', { F, stroke: PAL.ink, width: 0.75, outline: 0.65, head: 2.5, relate: true });
  D.link(bConn, 'b_norm1.bottom', 'b_sdpa.top', { F, stroke: PAL.ink, width: 0.75, outline: 0.7, head: 2.5, relate: true });
  D.link(bConn, 'b_sdpa.bottom', 'b_prec_op.top', { F, stroke: PAL.ink, width: 0.75, head: 2.4, relate: true });
  D.link(bConn, 'b_prec_op.bottom', 'b_g1.top', { F, stroke: PAL.ink, width: 0.75, head: 2.4, relate: true });
  D.link(bConn, 'b_g1.bottom', 'b_add1.top', { F, stroke: PAL.ink, width: 0.75, head: 2.4, relate: true });
  D.link(bConn, 'b_add1.bottom', 'b_norm2.top', { F, stroke: PAL.ink, width: 0.75, outline: 0.65, head: 2.5, relate: true });
  D.link(bConn, 'b_norm2.bottom', 'b_swiglu.top', { F, stroke: PAL.ink, width: 0.75, outline: 0.6, head: 2.5, relate: true });
  D.link(bConn, 'b_swiglu.bottom', 'b_g2.top', { F, stroke: PAL.ink, width: 0.75, head: 2.4, relate: true });
  D.link(bConn, 'b_g2.bottom', 'b_add2.top', { F, stroke: PAL.ink, width: 0.75, head: 2.4, relate: true });
  D.link(bConn, 'b_add2.bottom', 'b_homeo.top', { F, stroke: PAL.ink, width: 0.75, outline: 0.75, head: 2.5, relate: true });
  D.link(bConn, 'b_homeo.bottom', 'b_noise.top', { F, stroke: PAL.ink, width: 0.75, head: 2.4, relate: true });
  D.link(bConn, 'b_noise.bottom', 'b_zout.top', { F, stroke: PAL.ink, width: 0.75, outline: 0.65, head: 2.5, relate: true });

  // Left residual rails (sharp corners, dot taps)
  D.residual(bConn, [tx, 35], 'b_add1.left', { F, railX: rxL, radius: 0, width: 0.75, stroke: PAL.ink, dot: true, relate: true, relFrom: 'b_zin.bottom' });
  D.residual(bConn, [tx, 135], 'b_add2.left', { F, railX: rxL, radius: 0, width: 0.75, stroke: PAL.ink, dot: true, relate: true, relFrom: 'b_add1.bottom' });

  // Right conditioning rails (ZERO text collisions!):
  // 1. P_clamp dashed blue rail -> SDPA right edge
  D.route(bConn, ['b_pclamp.bottom', [xP, 72.8], 'b_sdpa.right'], {
    F, stroke: PAL.blue, width: 0.8, dash: '2.2 1.4', radius: 0, head: 'fill', headLength: 2.6, headWidth: 1.9, relate: true, relFrom: 'b_pclamp.bottom', relTo: 'b_sdpa.right',
  });

  // 2. u_k AdaLN-Zero vertical bus (x = 124.5) -> sc1/sh1, g1, sc2/sh2, g2, beta0
  D.bus(bConn, xU, 32, [
    { y: 49.8, to: bx0 + bw },
    { y: 116.5, to: tx + 4.8 },
    { y: 147.2, to: bx0 + bw },
    { y: 196.0, to: tx + 4.8 },
    { y: 221.0, to: bx0 + bw },
  ], { stroke: PAL.amber, width: 0.68, head: 'fill', headLength: 2.2, headWidth: 1.6 });

  // Every bus label sits strictly ABOVE its tap line with generous air (valign: 'bottom')
  L.text(b, 108.5, 47.2, 'sc_{1},sh_{1}', { size: 5.6, anchor: 'middle', valign: 'bottom', color: PAL.amberDark });
  L.text(b, 103.5, 114.0, 'r_{s} g_{1}', { size: 5.6, anchor: 'middle', valign: 'bottom', color: PAL.amberDark });
  L.text(b, 104.0, 144.6, 'sc_{2},sh_{2}', { size: 5.6, anchor: 'middle', valign: 'bottom', color: PAL.amberDark });
  L.text(b, 103.5, 193.4, 'r_{s} g_{2}', { size: 5.6, anchor: 'middle', valign: 'bottom', color: PAL.amberDark });
  L.text(b, 105.0, 218.2, 'β_{0}', { size: 5.7, anchor: 'middle', valign: 'bottom', color: PAL.greenDark, weight: 'bold' });

  // 3. Z_0 homeostatic green rail -> Homeostatic Z_0 right edge
  D.route(bConn, ['b_z0.bottom', [xZ0, 225.5], 'b_homeo.right'], {
    F, stroke: PAL.green, width: 0.85, radius: 0, head: 'fill', headLength: 2.6, headWidth: 1.9, relate: true, relFrom: 'b_z0.bottom', relTo: 'b_homeo.right',
  });
}
