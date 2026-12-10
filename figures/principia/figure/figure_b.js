// Principia Architecture Schematic — Draft B (Compact Looped Operator + S-Particle Annealing Funnel + Expanded SDPA/Block Zoom)
// Hero: none, neural world-model architecture and block diagram whose routing is inherently 2D flat (P25, P30).
import * as D from '../engine/cs.js';

export const figure = { width: 183, height: 96, name: 'principia_b', format: 'journal' };

export default function draw(F, L) {
  const PAL = {
    ink: '#1F2328',
    mid: '#57606A',
    muted: '#8C959F',
    border: '#C8D1DA',
    cardBg: '#F4F6F9',
    white: '#FFFFFF',
    blue: '#166699',
    blueDark: '#104A70',
    blueFill: '#E6F2FA',
    blueMid: '#CBE3F4',
    green: '#187B5E',
    greenDark: '#115944',
    greenFill: '#E6F5EF',
    amber: '#C45514',
    amberDark: '#8F3A0B',
    amberFill: '#FDF0E4',
    coolLock: '#EBF3FA',
    coolStroke: '#3876A8',
    plum: '#7A4692',
    plumFill: '#F4ECF8',
    slRed: '#C0392B',
    nullGrey: '#6B7280',
  };

  // ============================================================================================
  // PANEL A — Principia World Model (Compact Looped Operator + S-Particle Annealing Funnel)
  // ============================================================================================
  const a = F.panel('a', { x: 1, y: 1, w: 118, h: 94 });
  const aW = a.w, aH = a.h; // ~334.5 x 266.5 pt
  L.text(a, 13, 6.2, 'Principia world model', { size: 7.5, weight: 'bold', color: PAL.ink, role: 'title' });
  L.text(a, aW - 3, 6.2, 'Annealed energy-relaxation dynamics', { size: 6, anchor: 'end', color: PAL.mid });

  L.rect(a, 1.5, 12.5, aW - 3, aH - 14.5, { r: 5, fill: PAL.white, stroke: PAL.border, width: 0.65 });

  // Stage frames
  L.rect(a, 6, 36, 78, 179, { r: 4, fill: PAL.cardBg, stroke: '#D0D7DE', width: 0.55 });
  L.text(a, 45, 223, 'Prelude', { size: 6.5, weight: 'bold', anchor: 'middle', color: PAL.ink });

  // Center equilibration region frame
  L.rect(a, 91, 36, 158, 219, { r: 4, fill: '#F9FAFC', stroke: '#D0D7DE', width: 0.55 });

  // Coda frame
  L.rect(a, 256, 36, 73, 219, { r: 4, fill: PAL.cardBg, stroke: '#D0D7DE', width: 0.55 });

  const aConn = L.group(a, { part: 'connectors' });

  // Persistent rails
  const yRailP = 21.0, yRailZ = 29.0;
  L.text(a, 170, yRailP - 3.2, 'Persistent clamped P_{clamp} rail', { size: 5.5, weight: 'bold', anchor: 'middle', color: PAL.blue });
  L.text(a, 170, yRailZ + 5.2, 'Basal Z_{0} homeostatic rail', { size: 5.5, weight: 'bold', anchor: 'middle', color: PAL.green });
  D.wire(aConn, [45, yRailP], [160, yRailP], { stroke: PAL.blue, width: 0.95 });
  D.wire(aConn, [80, yRailZ], [292.5, yRailZ], { stroke: PAL.green, width: 0.95 });
  // Taps into central operator and Coda
  L.circle(aConn, 158, yRailP, 1.5, { fill: PAL.blue });
  D.route(aConn, [[158, yRailP], [158, 57]], { stroke: PAL.blue, width: 0.8, head: 'fill', headLength: 2.6, headWidth: 1.9 });
  L.circle(aConn, 182, yRailZ, 1.5, { fill: PAL.green });
  D.route(aConn, [[182, yRailZ], [182, 57]], { stroke: PAL.green, width: 0.8, head: 'fill', headLength: 2.6, headWidth: 1.9 });
  L.circle(aConn, 292.5, yRailZ, 1.5, { fill: PAL.green });
  D.route(aConn, [[292.5, yRailZ], [292.5, 42]], { stroke: PAL.green, width: 0.75, head: 'fill', headLength: 2.6, headWidth: 1.9 });

  // --- Prelude ---
  const px1 = 9.5, px2 = 46.5, pw = 34;
  D.box(a, px1, 42, pw, 14, { label: 'Genes A, B', fill: PAL.blueDark, stroke: PAL.blueDark, color: PAL.white, weight: 'bold', size: 5.8, r: 3, F, name: 'genes' });
  D.box(a, px2, 42, pw, 14, { label: 'Cell X_{0}', fill: PAL.greenDark, stroke: PAL.greenDark, color: PAL.white, weight: 'bold', size: 5.8, r: 3, F, name: 'cellx0' });

  D.box(a, px1, 63, pw, 22, { label: 'Precision\nfusion + FiLM', fill: PAL.blueFill, stroke: PAL.blue, width: 0.65, size: 5.3, r: 2.5, F, name: 'fuse' });
  D.box(a, px2, 63, pw, 22, { label: 'E_{cell}(X_{0})\nM slots Z_{0}', fill: PAL.greenFill, stroke: PAL.green, width: 0.65, size: 5.3, r: 2.5, F, name: 'ecell' });

  D.box(a, px1, 92, pw, 23, { label: 'Sym. pair op\nu_{A}, u_{B} → u_{AB}', fill: PAL.blueFill, stroke: PAL.blue, width: 0.65, size: 5.2, r: 2.5, F, name: 'pair' });
  D.box(a, px2, 92, pw, 23, { label: 'S particles\nZ_{0} + τ_{0}ε_{0}', fill: PAL.amberFill, stroke: PAL.amber, width: 0.7, size: 5.3, color: PAL.amberDark, r: 2.5, F, name: 'partinit' });

  D.box(a, px1, 123, pw, 20, { label: 'P_{clamp}, q', fill: PAL.blueMid, stroke: PAL.blue, width: 0.8, size: 5.6, weight: 'bold', color: PAL.blueDark, r: 2.5, F, name: 'pclamp' });
  D.box(a, px2, 123, pw, 20, { label: '±ε_{0} stencil', fill: PAL.amberFill, stroke: PAL.amber, width: 0.65, size: 5.3, color: PAL.amberDark, r: 2.5, F, name: 'stencil' });

  D.box(a, px1, 152, 71, 24, { label: 'S × [Z^{(0)}, P_{clamp}]\nrollouts A, B, A+B', fill: PAL.white, stroke: PAL.ink, width: 0.75, size: 5.4, r: 3, F, name: 'initstate' });
  // Compact 4-role legend inside Prelude footer
  const swB = [
    { x: 10, y: 187, fill: PAL.blue, label: 'Perturb' },
    { x: 47, y: 187, fill: PAL.green, label: 'Basal Z_{0}' },
    { x: 10, y: 197, fill: PAL.amber, label: 'Anneal' },
    { x: 47, y: 197, fill: PAL.plum, label: 'Surv. Φ' },
  ];
  for (const s of swB) {
    L.rect(a, s.x, s.y - 2.4, 5, 5, { r: 1, fill: s.fill });
    L.text(a, s.x + 6.8, s.y, s.label, { size: 5.1, valign: 'middle', color: PAL.ink });
  }
  L.text(a, 45, 208.5, '⊕ add   × gate', { size: 5.1, anchor: 'middle', valign: 'middle', color: PAL.mid });

  D.link(aConn, 'genes.bottom', 'fuse.top', { F, stroke: PAL.blue, width: 0.7, outline: 0.65, relate: true });
  D.link(aConn, 'fuse.bottom', 'pair.top', { F, stroke: PAL.blue, width: 0.7, outline: 0.65, relate: true });
  D.link(aConn, 'pair.bottom', 'pclamp.top', { F, stroke: PAL.blue, width: 0.7, outline: 0.65, relate: true });
  D.link(aConn, 'cellx0.bottom', 'ecell.top', { F, stroke: PAL.green, width: 0.7, outline: 0.65, relate: true });
  D.link(aConn, 'ecell.bottom', 'partinit.top', { F, stroke: PAL.green, width: 0.7, outline: 0.65, relate: true });
  D.link(aConn, 'partinit.bottom', 'stencil.top', { F, stroke: PAL.amber, width: 0.7, outline: 0.65, relate: true });
  D.route(aConn, ['pclamp.bottom', [px1 + pw / 2, 152]], { F, stroke: PAL.blue, width: 0.7, head: 'fill', headLength: 2.5, headWidth: 1.8, relate: true, relFrom: 'pclamp.bottom', relTo: 'initstate.top' });
  D.route(aConn, ['stencil.bottom', [px2 + pw / 2, 152]], { F, stroke: PAL.amber, width: 0.7, head: 'fill', headLength: 2.5, headWidth: 1.8, relate: true, relFrom: 'stencil.bottom', relTo: 'initstate.top' });
  // Taps to persistent rails
  D.route(aConn, ['pclamp.left', [7.5, 133], [7.5, yRailP], [45, yRailP]], { F, stroke: PAL.blue, width: 0.85, radius: 2, head: false });
  D.route(aConn, ['ecell.right', [82.2, 74], [82.2, yRailZ], [80, yRailZ]], { F, stroke: PAL.green, width: 0.85, radius: 2, head: false });

  // --- Center Hero TOP: Single Crisp Weight-Tied L-Block Operator with K× Feedback Loop ---
  const opX = 116, opY = 57, opW = 108, opH = 74;
  // Repeat frame with K× loop
  D.repeatFrame(a, opX, opY, opW, opH, { label: false, r: 5, fill: PAL.white, stroke: PAL.ink, width: 0.85, dash: '2.6 1.6' });
  L.text(a, opX + opW / 2, opY - 6.5, 'Weight-tied L-block operator (looped K×)', { size: 5.8, weight: 'bold', anchor: 'middle', color: PAL.ink });
  F.anchor('zoom_src.tr', a, opX + opW, opY);
  F.anchor('zoom_src.br', a, opX + opW, opY + opH);

  // Two stacked CellStateBlocks inside the operator frame (horizontally side-by-side or stacked? Stacked vertically matches Panel b!)
  D.box(a, opX + 7, opY + 7, opW - 14, 26, {
    label: '**Block 1:** QK-Norm SDPA + Entropy prec · SwiGLU + Z_{0}',
    fill: PAL.blueFill, stroke: PAL.blue, width: 0.65, size: 5.2, color: PAL.ink, r: 3, F, name: 'op_b1',
  });
  D.box(a, opX + 7, opY + 41, opW - 14, 26, {
    label: '**Block L:** QK-Norm SDPA + Entropy prec · SwiGLU + Z_{0}',
    fill: PAL.coolLock, stroke: PAL.coolStroke, width: 0.65, size: 5.2, color: PAL.ink, r: 3, F, name: 'op_b2',
  });
  D.link(aConn, 'op_b1.bottom', 'op_b2.top', { F, stroke: PAL.ink, width: 0.7, head: 2.5, outline: 0.65, relate: true });

  // Cooling feedback loop (P11: distinct warm amber curved loop from output back to input via cooling noise)
  const loopNodeX = 236, loopNodeY = 111;
  D.opNode(a, loopNodeX, loopNodeY, 4.5, { op: '+', fill: PAL.amberFill, stroke: PAL.amber, width: 0.75, F, name: 'lnoise' });
  L.text(a, loopNodeX, loopNodeY - 12, '+(τ_{k}/√K)ε_{k}', { size: 5.1, anchor: 'middle', color: PAL.amberDark, weight: 'bold' });
  D.route(aConn, [[loopNodeX, loopNodeY - 8.5], [loopNodeX, loopNodeY - 4.7]], { stroke: PAL.amber, width: 0.65, dash: '1.4 1.1', head: 'fill', headLength: 2.1, headWidth: 1.5 });
  // Output of Block L -> noise node -> feedback arc beneath operator back to Block 1 input!
  D.route(aConn, ['op_b2.right', [loopNodeX - 4.7, loopNodeY]], { F, stroke: PAL.ink, width: 0.85, head: 'fill', headLength: 2.5, headWidth: 1.8, relate: true, relFrom: 'op_b2.right', relTo: 'lnoise.left' });
  D.route(aConn, [[loopNodeX, loopNodeY + 4.7], [loopNodeX, 142], [102, 142], [102, 77], 'op_b1.left'], {
    F, stroke: PAL.amber, width: 0.9, radius: 5, head: 'fill', headLength: 2.7, headWidth: 2.0, relate: true, relFrom: 'lnoise.bottom', relTo: 'op_b1.left',
  });
  L.text(a, 170, 147.8, 'k = 1 … K − 1   (cooling τ_{k} = τ_{max}(1 − k/K)^{1.5})', { size: 5.2, weight: 'bold', anchor: 'middle', color: PAL.amberDark });

  // Prelude initstate -> operator entry
  D.route(aConn, ['initstate.right', [96, 164], [96, 77], 'op_b1.left'], {
    F, stroke: PAL.ink, width: 0.85, radius: 3, head: 'fill', headLength: 2.7, headWidth: 2.0, relate: true, relFrom: 'initstate.right', relTo: 'op_b1.left',
  });

  // --- Center Hero BOTTOM: S-Particle Annealing Funnel (Signal State P1!) ---
  const fx0 = 98, fx1 = 242, fy0 = 158, fy1 = 232;
  L.rect(a, fx0 - 2, fy0 - 2, fx1 - fx0 + 4, fy1 - fy0 + 21, { r: 3.5, fill: PAL.white, stroke: '#D8E0E8', width: 0.55 });
  // Soft thermal gradient backdrop inside funnel box
  const gradBg = L.linearGradient(a, [[0, '#FDF1E5', 0.8], [0.55, '#FAF8F0', 0.5], [1, '#E6F1FA', 0.8]], 0);
  L.rect(a, fx0, fy0, fx1 - fx0, fy1 - fy0, { r: 2.5, fill: gradBg, stroke: 'none' });

  // Cooling envelope upper/lower bounds (+/- tau_k)
  const midY = (fy0 + fy1) / 2;
  const envTop = [], envBot = [];
  for (let j = 0; j <= 24; j++) {
    const s = j / 24;
    const spread = 24 * Math.pow(1 - s, 1.35) + 2.2;
    const x = fx0 + 10 + s * (fx1 - fx0 - 24);
    envTop.push([x, midY - spread]);
    envBot.push([x, midY + spread]);
  }
  L.polygon(a, [...envTop, ...envBot.slice().reverse()], { fill: PAL.amber, fillOpacity: 0.12, stroke: 'none' });
  L.path(a, L.smooth(envTop, false, 0.2), { stroke: PAL.amber, width: 0.55, dash: '2 1.5' });
  L.path(a, L.smooth(envBot, false, 0.2), { stroke: PAL.amber, width: 0.55, dash: '2 1.5' });

  // S = 6 antithetic trajectories (3 mirrored ± pairs) contracting onto locked attractor Z*
  const seeds = [
    [1.0, 0.72, 0.42, 0.20, 0.08, 0.015],
    [0.62, 0.92, 0.25, 0.34, 0.10, 0.02],
    [0.32, 0.48, 0.60, 0.15, 0.05, 0.01],
  ];
  const trajCols = [PAL.amber, '#2A78A8', PAL.green];
  seeds.forEach((amp, idx) => {
    for (const sign of [1, -1]) {
      const pts = amp.map((v, j) => {
        const s = j / (amp.length - 1);
        const x = fx0 + 10 + s * (fx1 - fx0 - 24);
        const y = midY + sign * v * 23;
        return [x, y];
      });
      L.path(a, L.smooth(pts, false, 0.25), { stroke: trajCols[idx], width: 0.75, opacity: sign > 0 ? 0.9 : 0.55 });
      L.circle(a, pts[0][0], pts[0][1], 1.5, { fill: trajCols[idx], opacity: 0.85 });
    }
  });
  // Locked attractor Z* dot at right end
  const axStar = fx1 - 14;
  L.circle(a, axStar, midY, 3.6, { fill: PAL.blueDark, stroke: PAL.white, width: 0.9 });
  L.text(a, axStar - 1, midY - 9, 'Z^{∗}', { size: 6.2, weight: 'bold', anchor: 'middle', color: PAL.blueDark });
  L.text(a, fx0 + 10, fy0 + 7.5, 'S antithetic particles (±ε)', { size: 5.2, weight: 'bold', color: PAL.amberDark });
  L.text(a, fx1 - 4, fy0 + 7.5, 'Attractor lock', { size: 5.2, weight: 'bold', anchor: 'end', color: PAL.blueDark });

  // X-axis ticks below funnel
  const ticks = [[fx0 + 10, 'k=0 (τ_{0})'], [fx0 + 48, 'k=1 (τ_{1})'], [fx0 + 90, 'k=2 (τ_{2})'], [axStar, 'k=K (τ_{K}=0)']];
  for (const [txp, lab] of ticks) {
    L.line(a, [txp, fy1], [txp, fy1 + 2.5], { stroke: PAL.mid, width: 0.45 });
    L.text(a, txp, fy1 + 8.5, lab, { size: 4.95, anchor: 'middle', color: lab.includes('K') ? PAL.blueDark : PAL.mid, weight: lab.includes('K') ? 'bold' : 'normal' });
  }
  L.text(a, (fx0 + fx1) / 2, fy1 + 15.8, '2D test-time compute: K steps (2–12) × S particles (1–8)', { size: 5.1, weight: 'bold', anchor: 'middle', color: PAL.ink });

  // --- Coda (right) ---
  const cx = 260, cw = 65;
  D.box(a, cx, 42, cw, 27, {
    label: 'Boltzmann\nconsensus\nsoftmax(−βE_{s})', fill: '#352F2B', stroke: '#352F2B',
    color: PAL.white, size: 5.4, r: 3, F, name: 'boltz',
  });
  D.box(a, cx, 80, cw, 41, {
    label: '**1. Query readout**\n⟨h(Z^{∗}, Z_{0}), q⟩\nExpr, traits\nPhyloG2P',
    fill: PAL.blueFill, stroke: PAL.blue, width: 0.7, size: 5.2, color: PAL.ink, r: 3, F, name: 'obs1',
  });
  D.box(a, cx, 131, cw, 54, {
    label: '**2. Survival Φ**\nΦ(Z_{0}, Z_{0}) = 0\nΔ^{2}Φ (SL) · κ (Buf)\nViab, EvoAtlas, SLB',
    fill: PAL.plumFill, stroke: PAL.plum, width: 0.75, size: 5.2, color: PAL.ink, r: 3, F, name: 'obs2',
  });
  L.rect(a, cx, 196, cw, 38, { r: 3, fill: PAL.white, stroke: PAL.ink, width: 0.75 });
  F.anchor('signed.top', a, cx + cw / 2, 196);
  L.text(a, cx + cw / 2, 205, 'Signed epistasis', { size: 5.7, weight: 'bold', anchor: 'middle', valign: 'middle', color: PAL.ink });
  D.box(a, cx + 3.5, 213, 18, 15, { label: 'SL', fill: PAL.slRed, stroke: PAL.slRed, color: PAL.white, weight: 'bold', size: 5.5, r: 2.5 });
  D.box(a, cx + 23.5, 213, 18, 15, { label: '0', fill: PAL.nullGrey, stroke: PAL.nullGrey, color: PAL.white, weight: 'bold', size: 5.5, r: 2.5 });
  D.box(a, cx + 43.5, 213, 18, 15, { label: 'Buf', fill: PAL.green, stroke: PAL.green, color: PAL.white, weight: 'bold', size: 5.5, r: 2.5 });
  L.text(a, cx + cw / 2, 245, 'Coda (2 observables)', { size: 6, weight: 'bold', anchor: 'middle', color: PAL.ink });

  // Operator k=K exit -> Boltzmann consensus
  D.route(aConn, [[loopNodeX + 4.7, loopNodeY], [251.5, loopNodeY], [251.5, 55.5], 'boltz.left'], {
    F, stroke: PAL.blueDark, width: 0.85, radius: 2.5, head: 'fill', headLength: 2.8, headWidth: 2.0, relate: true, relFrom: 'lnoise.right', relTo: 'boltz.left',
  });
  L.text(a, 249, 86, 'Z^{∗}', { size: 5.5, weight: 'bold', anchor: 'end', color: PAL.blueDark });

  const tapX = cx - 2.5;
  D.route(aConn, ['boltz.bottom', [cx + cw / 2, 74], [tapX, 74], [tapX, 100.5], 'obs1.left'], {
    F, stroke: PAL.blue, width: 0.75, radius: 2, head: 'fill', headLength: 2.5, headWidth: 1.8, relate: true, relFrom: 'boltz.bottom', relTo: 'obs1.left',
  });
  D.route(aConn, [[tapX, 100.5], [tapX, 158], 'obs2.left'], {
    F, stroke: PAL.plum, width: 0.75, radius: 2, head: 'fill', headLength: 2.5, headWidth: 1.8, relate: true, relFrom: 'boltz.bottom', relTo: 'obs2.left',
  });
  L.circle(aConn, tapX, 100.5, 1.4, { fill: PAL.ink });
  D.link(aConn, 'obs2.bottom', 'signed.top', { F, stroke: PAL.plum, width: 0.8, outline: 0.75, relate: true });

  // ============================================================================================
  // PANEL B — Annealed Cell Block (Wider Layout with Parallel Entropy Precision Gate Branch)
  // ============================================================================================
  const b = F.panel('b', { x: 121, y: 1, w: 61, h: 94 });
  const bW = b.w, bH = b.h; // ~172.9 x 266.5 pt
  L.text(b, 13, 6.2, 'Annealed cell block', { size: 7.5, weight: 'bold', color: PAL.ink, role: 'title' });

  L.rect(b, 1.5, 12.5, bW - 3, bH - 14.5, { r: 5, fill: PAL.white, stroke: PAL.border, width: 0.65 });
  L.rect(b, 5.5, 36.5, bW - 11, 189.5, { r: 4.5, fill: PAL.cardBg, stroke: '#AEB8C4', width: 0.65 });

  // Neutral-grey dashed zoom wedge from Panel a operator frame to Panel b block container
  const srcTR = L.toLocal(F, F.root, F.at('zoom_src.tr'));
  const srcBR = L.toLocal(F, F.root, F.at('zoom_src.br'));
  const dstTL = [L.mm(121) + 5.5, L.mm(1) + 36.5];
  const dstBL = [L.mm(121) + 5.5, L.mm(1) + 226.0];
  L.polygon(F.root, [srcTR, dstTL, dstBL, srcBR], { fill: '#9BA3AE', fillOpacity: 0.08, stroke: 'none' });
  L.line(F.root, srcTR, dstTL, { stroke: '#8C959F', width: 0.55, dash: '2.4 1.6' });
  L.line(F.root, srcBR, dstBL, { stroke: '#8C959F', width: 0.55, dash: '2.4 1.6' });

  const bConn = L.group(b, { part: 'connectors' });

  const tx = 60, bx0 = 24, bw = 72;
  const rxL = 13;
  const xP = 114, xU = 137, xZ0 = 158;

  D.box(b, tx - 22, 17, 44, 14, { label: 'State Z^{(k−1)}', fill: PAL.ink, stroke: PAL.ink, color: PAL.white, weight: 'bold', size: 5.5, r: 3, F, name: 'b_zin' });
  D.box(b, xP - 15, 17, 30, 14, { label: 'P_{clamp}', fill: PAL.blue, stroke: PAL.blue, color: PAL.white, weight: 'bold', size: 5.5, r: 3, F, name: 'b_pclamp' });
  D.box(b, xZ0 - 11, 17, 22, 14, { label: 'Z_{0}', fill: PAL.green, stroke: PAL.green, color: PAL.white, weight: 'bold', size: 5.5, r: 3, F, name: 'b_z0' });

  D.box(b, xU - 14.5, 41, 29, 17, { label: 'u_{k}\n(s_{k}, τ_{k})', fill: PAL.amberFill, stroke: PAL.amber, width: 0.65, size: 5.1, weight: 'bold', color: PAL.amberDark, r: 2.5, F, name: 'b_uk' });

  D.box(b, bx0, 41, bw, 14, { label: 'RMSNorm + AdaLN', fill: '#E9EDF2', stroke: '#7B8794', width: 0.65, size: 5.5, r: 2.5, F, name: 'b_norm1' });
  D.box(b, bx0, 61, bw, 20, { label: '**QK-Norm SDPA**\n[P_{clamp}; h] → K, V', fill: PAL.blueFill, stroke: PAL.blue, width: 0.7, size: 5.3, color: PAL.blueDark, r: 2.5, F, name: 'b_sdpa' });

  // Explicit side-branch Attention-Entropy Precision Gate feeding Hadamard ⊙!
  D.opNode(b, tx, 95, 4.8, { op: '⊙', fill: PAL.amberFill, stroke: PAL.amber, width: 0.75, F, name: 'b_prec_op' });
  D.box(b, bx0 + 50, 86.5, 44, 17, { label: 'Entropy gate\n2σ(W_{p}z+α_{H}H)', fill: PAL.amberFill, stroke: PAL.amber, width: 0.7, size: 4.95, color: PAL.amberDark, r: 2.5, F, name: 'b_ent' });
  D.route(bConn, [[bx0 + bw - 8, 81], [bx0 + bw - 8, 86.5]], { stroke: PAL.amber, width: 0.65, head: 'fill', headLength: 2.1, headWidth: 1.5 });
  D.route(bConn, ['b_ent.left', 'b_prec_op.right'], { F, stroke: PAL.amber, width: 0.7, head: 'fill', headLength: 2.2, headWidth: 1.6, relate: true });

  D.opNode(b, tx, 111.5, 4.5, { op: '×', fill: PAL.white, stroke: PAL.ink, width: 0.7, F, name: 'b_g1' });
  D.opNode(b, tx, 125, 4.5, { op: '+', fill: PAL.white, stroke: PAL.ink, width: 0.75, F, name: 'b_add1' });

  D.box(b, bx0, 135.5, bw, 14, { label: 'RMSNorm + AdaLN', fill: '#E9EDF2', stroke: '#7B8794', width: 0.65, size: 5.5, r: 2.5, F, name: 'b_norm2' });

  L.rect(b, bx0, 154.5, bw, 28, { r: 3, fill: PAL.white, stroke: '#8C959F', width: 0.6 });
  F.anchor('b_swiglu.top', b, tx, 154.5);
  F.anchor('b_swiglu.bottom', b, tx, 182.5);
  D.box(b, bx0 + 3, 157, 31, 10.5, { label: 'SiLU(W_{1})', fill: '#F0F3F6', stroke: '#8C959F', width: 0.5, size: 5.1, r: 2 });
  D.box(b, bx0 + 38, 157, 31, 10.5, { label: 'W_{2}', fill: '#F0F3F6', stroke: '#8C959F', width: 0.5, size: 5.1, r: 2 });
  D.box(b, bx0 + 18, 170.5, 36, 9.5, { label: 'W_{3} · SwiGLU', fill: '#E9EDF2', stroke: '#7B8794', width: 0.5, size: 5.1, r: 2 });
  D.wire(bConn, [bx0 + 18.5, 167.5], [bx0 + 18.5, 169.2], { stroke: PAL.ink, width: 0.55 });
  D.wire(bConn, [bx0 + 53.5, 167.5], [bx0 + 53.5, 169.2], { stroke: PAL.ink, width: 0.55 });
  D.wire(bConn, [bx0 + 18.5, 169.2], [bx0 + 53.5, 169.2], { stroke: PAL.ink, width: 0.55 });

  D.opNode(b, tx, 190.5, 4.5, { op: '×', fill: PAL.white, stroke: PAL.ink, width: 0.7, F, name: 'b_g2' });
  D.opNode(b, tx, 203, 4.5, { op: '+', fill: PAL.white, stroke: PAL.ink, width: 0.75, F, name: 'b_add2' });
  D.box(b, bx0, 211.5, bw, 12, { label: 'Z + β_{0}(Z_{0} − Z)', fill: PAL.greenFill, stroke: PAL.green, width: 0.7, size: 5.3, weight: 'bold', color: PAL.greenDark, r: 2.5, F, name: 'b_homeo' });

  D.opNode(b, tx, 236, 4.5, { op: '+', fill: PAL.amberFill, stroke: PAL.amber, width: 0.75, F, name: 'b_noise' });
  L.text(b, tx + 43, 236, '(τ_{k}/√K)ε_{k} · per loop', { size: 5.2, anchor: 'middle', valign: 'middle', color: PAL.amberDark, weight: 'bold' });
  D.route(bConn, [[tx + 12, 236], [tx + 4.7, 236]], { stroke: PAL.amber, width: 0.7, dash: '1.6 1.1', head: 'fill', headLength: 2.2, headWidth: 1.6 });

  D.box(b, tx - 22, 247, 44, 14, { label: 'State Z^{(k)}', fill: PAL.ink, stroke: PAL.ink, color: PAL.white, weight: 'bold', size: 5.5, r: 3, F, name: 'b_zout' });

  // Vertical trunk
  D.link(bConn, 'b_zin.bottom', 'b_norm1.top', { F, stroke: PAL.ink, width: 0.75, outline: 0.65, head: 2.5, relate: true });
  D.link(bConn, 'b_norm1.bottom', 'b_sdpa.top', { F, stroke: PAL.ink, width: 0.75, outline: 0.7, head: 2.5, relate: true });
  D.link(bConn, 'b_sdpa.bottom', 'b_prec_op.top', { F, stroke: PAL.ink, width: 0.75, head: 2.4, relate: true });
  D.link(bConn, 'b_prec_op.bottom', 'b_g1.top', { F, stroke: PAL.ink, width: 0.75, head: 2.4, relate: true });
  D.link(bConn, 'b_g1.bottom', 'b_add1.top', { F, stroke: PAL.ink, width: 0.75, head: 2.4, relate: true });
  D.link(bConn, 'b_add1.bottom', 'b_norm2.top', { F, stroke: PAL.ink, width: 0.75, outline: 0.65, head: 2.5, relate: true });
  D.link(bConn, 'b_norm2.bottom', 'b_swiglu.top', { F, stroke: PAL.ink, width: 0.75, outline: 0.6, head: 2.5, relate: true });
  D.link(bConn, 'b_swiglu.bottom', 'b_g2.top', { F, stroke: PAL.ink, width: 0.75, head: 2.4, relate: true });
  D.link(bConn, 'b_g2.bottom', 'b_add2.top', { F, stroke: PAL.ink, width: 0.75, head: 2.4, relate: true });
  D.link(bConn, 'b_add2.bottom', 'b_homeo.top', { F, stroke: PAL.ink, width: 0.75, outline: 0.7, head: 2.5, relate: true });
  D.link(bConn, 'b_homeo.bottom', 'b_noise.top', { F, stroke: PAL.ink, width: 0.75, head: 2.4, relate: true });
  D.link(bConn, 'b_noise.bottom', 'b_zout.top', { F, stroke: PAL.ink, width: 0.75, outline: 0.65, head: 2.5, relate: true });

  // Residuals
  D.residual(bConn, [tx, 34], 'b_add1.left', { F, railX: rxL, radius: 0, width: 0.75, stroke: PAL.ink, dot: true, relate: true, relFrom: 'b_zin.bottom' });
  D.residual(bConn, [tx, 131], 'b_add2.left', { F, railX: rxL, radius: 0, width: 0.75, stroke: PAL.ink, dot: true, relate: true, relFrom: 'b_add1.bottom' });

  // Right conditioning rails
  D.route(bConn, ['b_pclamp.bottom', [xP, 71], 'b_sdpa.right'], {
    F, stroke: PAL.blue, width: 0.8, dash: '2.2 1.4', radius: 0, head: 'fill', headLength: 2.6, headWidth: 1.9, relate: true, relFrom: 'b_pclamp.bottom', relTo: 'b_sdpa.right',
  });
  D.route(bConn, [[xU - 14.5, 48], [bx0 + bw, 48]], { stroke: PAL.amber, width: 0.65, head: 'fill', headLength: 2.2, headWidth: 1.6 });
  L.text(b, 109, 45.2, 'sc_{1},sh_{1}', { size: 5.0, anchor: 'middle', color: PAL.amberDark });

  D.bus(bConn, xU, 58, [
    { y: 111.5, to: tx + 4.8 },
    { y: 142.5, to: bx0 + bw },
    { y: 190.5, to: tx + 4.8 },
    { y: 215.0, to: bx0 + bw },
  ], { stroke: PAL.amber, width: 0.65, head: 'fill', headLength: 2.2, headWidth: 1.6 });
  L.text(b, 110, 108.5, 'r_{s} g_{1}', { size: 5.0, anchor: 'middle', color: PAL.amberDark });
  L.text(b, 115, 139.5, 'sc_{2},sh_{2}', { size: 5.0, anchor: 'middle', color: PAL.amberDark });
  L.text(b, 110, 187.5, 'r_{s} g_{2}', { size: 5.0, anchor: 'middle', color: PAL.amberDark });
  L.text(b, 115, 212.0, 'β_{0}', { size: 5.0, anchor: 'middle', color: PAL.greenDark, weight: 'bold' });

  D.route(bConn, ['b_z0.bottom', [xZ0, 219], 'b_homeo.right'], {
    F, stroke: PAL.green, width: 0.85, radius: 0, head: 'fill', headLength: 2.6, headWidth: 1.9, relate: true, relFrom: 'b_z0.bottom', relTo: 'b_homeo.right',
  });
}
