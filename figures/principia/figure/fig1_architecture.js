// Principia architecture, top-fed: the full pipeline with three example blocks (a), one block (b), noise schedule (c).
// Hero: none, a neural architecture whose routing is flat (P25).
import * as D from '../engine/cs.js';

export const figure = { width: 183, height: 180, name: 'principia_fig1', format: 'journal' };

export default function draw(F, L) {
  // blue = perturbation (gene operator, clamp, query), green = basal state, amber = noise and entropy, plum = survival
  const C = {
    ink: '#1F2328', mid: '#57606A', muted: '#8C959F', white: '#FFFFFF', frame: '#F3F5F8', line: '#C3CAD2',
    blue: '#166699', blueDark: '#104A70', blueFill: '#E3F0F9',
    green: '#187B5E', greenDark: '#115944', greenFill: '#E2F3EC',
    amber: '#C45514', amberDark: '#8F3A0B', amberFill: '#FCEBDC',
    plum: '#7A4692', plumDark: '#55306A', plumFill: '#F2E9F7', red: '#C0392B', grey: '#6B7280', chip: '#EEF1F4',
  };
  const T = 7, S = 6.3;
  const hd = { head: 'fill', headLength: 3.2, headWidth: 2.5 };
  const pill = (p, x, y, w, h, label, fill, F_, name, o = {}) =>
    D.box(p, x, y, w, h, { label, pill: true, fill, stroke: fill, color: C.white, weight: 'bold', size: T, F: F_, name, ...o });
  const chip = (p, x, y, w, h, label, o = {}) =>
    D.box(p, x, y, w, h, { label, fill: C.white, stroke: C.grey, width: 0.7, size: S, r: 2.5, ...o });

  // ==========================================================================================
  // a: the pipeline
  // ==========================================================================================
  const a = F.panel('a', { x: 0, y: 1.5, w: 121, h: 178 });
  L.text(a, 13, 6.2, 'Principia', { size: 8, weight: 'bold', color: C.ink, role: 'title' });

  // K-step frame with two offset copies behind it for the S parallel particles; drawn first so wires stay on top
  const fr = { x: 92, y: 152, w: 222, h: 236 };
  for (const o of [8, 4]) L.rect(a, fr.x + o, fr.y - o, fr.w, fr.h, { r: 5, fill: C.frame, stroke: C.line, width: 0.6 });
  L.rect(a, fr.x, fr.y, fr.w, fr.h, { r: 5, fill: C.frame, stroke: C.muted, width: 0.8 });
  L.text(a, 292, fr.y - 10, 'S particles', { size: S, anchor: 'end', valign: 'bottom', color: C.mid });
  L.text(a, fr.x + 6, fr.y + 9, '× K steps, same weights', { size: S, weight: 'bold', valign: 'middle', color: C.mid });

  const w = L.group(a, { part: 'connectors' });

  // Inputs and encoders
  pill(a, 14, 14, 54, 16, 'Gene A', C.blueDark, F, 'ga');
  pill(a, 98, 14, 54, 16, 'Gene B', C.blueDark, F, 'gb');
  pill(a, 200, 14, 120, 16, 'Cell line X_{0}', C.greenDark, F, 'cell');
  D.box(a, 14, 42, 138, 26, { label: '**Gene encoder**\nfeature fusion, dosage FiLM', fill: C.blueFill, stroke: C.blue, width: 0.8, size: S, r: 3, F, name: 'genc' });
  D.box(a, 200, 42, 120, 26, { label: '**Cell encoder**\nM slots, FiLM by X_{0}', fill: C.greenFill, stroke: C.green, width: 0.8, size: S, r: 3, F, name: 'cenc' });
  D.route(w, [[41, 30], [41, 41.5]], { F, stroke: C.blue, width: 0.9, ...hd, relate: true, relFrom: 'ga.bottom', relTo: 'genc.top' });
  D.route(w, [[125, 30], [125, 41.5]], { F, stroke: C.blue, width: 0.9, ...hd, relate: true, relFrom: 'gb.bottom', relTo: 'genc.top' });
  D.route(w, [[260, 30], [260, 41.5]], { F, stroke: C.green, width: 0.9, ...hd, relate: true, relFrom: 'cell.bottom', relTo: 'cenc.top' });
  // Per-gene dosage in this cell line modulates the gene operator
  D.route(w, [[200, 22], [176, 22], [176, 55], [152.5, 55]], { F, stroke: C.green, width: 0.7, radius: 2.5, ...hd, headLength: 2.8, relate: true, relFrom: 'cell.left', relTo: 'genc.right' });
  L.text(a, 179, 40, 'dosage', { size: S, valign: 'middle', color: C.greenDark });

  // Operators: each gene alone, and the symmetric pair composition
  const yOp = 104;
  D.route(w, [[41, 68], [41, yOp - 0.5]], { stroke: C.blue, width: 0.9, ...hd });
  D.route(w, [[125, 68], [125, yOp - 0.5]], { stroke: C.blue, width: 0.9, ...hd });
  L.text(a, 37, 80, 'u_{A}', { size: S, anchor: 'end', valign: 'middle', color: C.blueDark });
  L.text(a, 129, 80, 'u_{B}', { size: S, valign: 'middle', color: C.blueDark });
  D.box(a, 56, 74, 54, 20, { label: 'Symmetric\ncomposition', fill: C.white, stroke: C.blue, width: 0.7, size: S, r: 2.5, F, name: 'comp' });
  D.route(w, [[41, 84], [55.5, 84]], { stroke: C.blue, width: 0.7, ...hd, headLength: 2.6 });
  D.route(w, [[125, 84], [110.5, 84]], { stroke: C.blue, width: 0.7, ...hd, headLength: 2.6 });
  D.route(w, [[83, 94], [83, yOp - 0.5]], { stroke: C.blue, width: 0.9, ...hd });
  L.rect(a, 16, yOp - 4, 134, 22, { r: 4, fill: 'none', stroke: C.blue, width: 0.6, dash: '2 1.6' });
  for (const [x, lab] of [[41, 'u_{A}'], [83, 'u_{AB}'], [125, 'u_{B}']]) {
    D.box(a, x - 18, yOp, 36, 14, { label: lab, fill: C.blueFill, stroke: C.blue, width: 0.7, size: T, weight: 'bold', color: C.blueDark, r: 7 });
  }
  L.text(a, 156, yOp + 7, 'one rollout\nper operator u', { size: S, valign: 'middle', color: C.mid });

  // Projections of u that persist through every step
  const yPr = 130;
  D.route(w, [[30, yOp + 18], [30, yPr - 0.5]], { stroke: C.blue, width: 0.9, ...hd });
  D.route(w, [[63, yOp + 18], [63, yPr - 0.5]], { stroke: C.blue, width: 0.9, ...hd });
  pill(a, 12, yPr, 36, 14, 'P_{clamp}', C.blue, F, 'pc');
  pill(a, 50, yPr, 26, 14, 'u_{k}', C.blue, F, 'uk');

  // Cell state: Z_0 as M slots, then S particles
  for (let i = 0; i < 6; i++) L.rect(a, 216 + i * 11, 80, 8, 8, { r: 1.2, fill: C.green });
  L.text(a, 285, 84, '⋯', { size: T, valign: 'middle', color: C.green });
  L.text(a, 211, 84, 'Z_{0}', { size: T, weight: 'bold', anchor: 'end', valign: 'middle', color: C.greenDark });
  D.route(w, [[249, 68], [249, 79.5]], { stroke: C.green, width: 0.9, ...hd });
  for (const o of [6, 3]) L.rect(a, 212 + o, 104 - o, 74, 22, { r: 3, fill: C.white, stroke: C.line, width: 0.6 });
  D.box(a, 212, 104, 74, 22, { label: '**S particles**\nZ_{0} + τ_{0}ε_{s}', fill: C.white, stroke: C.green, width: 0.8, size: S, r: 3, F, name: 'parts' });
  D.route(w, [[249, 88], [249, 97.5]], { stroke: C.green, width: 0.9, ...hd });
  // Z_0 bus, fed from the slot row
  D.wire(w, [292, 84], [298, 84], { stroke: C.green, width: 0.9 });

  // Blocks: three example layers, each with its three sub-layers
  const xT = 215, cx0 = 120, cw = 158, chx = 160, chw = 110, ch = 11, cardH = 51;
  const tops = [170, 234, 314];
  const subs = (y) => [y + 5, y + 20, y + 35];
  D.route(w, ['parts.bottom', [249, 138], [xT, 138], [xT, tops[0] - 0.5]], { F, stroke: C.ink, width: 1, radius: 3, ...hd, relate: true, relFrom: 'parts.bottom', relTo: 'b1.top' });
  L.text(a, xT - 4, 145, 'Z^{(0)}_{s}', { size: S, anchor: 'end', valign: 'middle', color: C.ink, halo: true });
  tops.forEach((y, i) => {
    const nm = `b${i + 1}`;
    D.box(a, cx0, y, cw, cardH, { label: '', fill: C.white, stroke: C.ink, width: 0.9, r: 3 });
    F.anchor(`${nm}.top`, a, xT, y); F.anchor(`${nm}.bottom`, a, xT, y + cardH);
    F.anchor(`${nm}.left`, a, cx0, y + cardH / 2); F.anchor(`${nm}.right`, a, cx0 + cw, y + cardH / 2);
    L.text(a, cx0 + 7, subs(y)[2] + ch / 2, ['Block 1', 'Block 2', 'Block L'][i], { size: T, weight: 'bold', valign: 'middle', color: C.ink });
    const [t1, t2, t3] = subs(y);
    chip(a, chx, t1, chw, ch, 'Attention ⊙ entropy gate', { fill: C.blueFill, stroke: C.blue, color: C.blueDark });
    chip(a, chx, t2, chw, ch, 'SwiGLU', { fill: C.chip });
    chip(a, chx, t3, chw, ch, 'Pull toward Z_{0}', { fill: C.greenFill, stroke: C.green, color: C.greenDark });
  });
  // Wires inside and between cards, drawn over the card fill
  const wo = L.group(a, { part: 'connectors' });
  const xP = 30, xU = 63, xQ = 6, xZ = 298;
  tops.forEach((y, i) => {
    const nm = `b${i + 1}`;
    const [t1, t2, t3] = subs(y);
    D.wire(wo, [xT, t1 + ch], [xT, t2], { stroke: C.ink, width: 0.9 });
    D.wire(wo, [xT, t2 + ch], [xT, t3], { stroke: C.ink, width: 0.9 });
    D.route(wo, [[xP, t1 + ch / 2], [chx - 0.5, t1 + ch / 2]], { F, stroke: C.blue, width: 0.9, ...hd, headLength: 2.8, relate: true, relFrom: 'pc.bottom', relTo: `${nm}.left` });
    L.circle(wo, xP, t1 + ch / 2, 1.5, { fill: C.blue });
    D.route(wo, [[xU, t2 + ch / 2], [cx0 - 0.5, t2 + ch / 2]], { F, stroke: C.blue, width: 0.7, ...hd, headLength: 2.6, relate: true, relFrom: 'uk.bottom', relTo: `${nm}.left` });
    L.circle(wo, xU, t2 + ch / 2, 1.4, { fill: C.blue });
    D.route(wo, [[xZ, t3 + ch / 2], [chx + chw + 0.5, t3 + ch / 2]], { F, stroke: C.green, width: 0.9, ...hd, headLength: 2.8, relate: true, relFrom: 'cenc.bottom', relTo: `${nm}.right` });
    L.circle(wo, xZ, t3 + ch / 2, 1.5, { fill: C.green });
  });
  D.wire(wo, [xP, 144], [xP, subs(tops[2])[0] + ch / 2], { stroke: C.blue, width: 0.9 });
  D.wire(wo, [xU, 144], [xU, subs(tops[2])[1] + ch / 2], { stroke: C.blue, width: 0.7 });
  D.route(wo, [[xT, tops[0] + cardH], [xT, tops[1] - 0.5]], { F, stroke: C.ink, width: 1, ...hd, relate: true, relFrom: 'b1.bottom', relTo: 'b2.top' });
  D.wire(wo, [xT, tops[1] + cardH], [xT, tops[1] + cardH + 6], { stroke: C.ink, width: 1 });
  D.ellipsis(a, xT, tops[1] + cardH + 15, { n: 3, r: 0.9, gap: 3.2, dir: 'v', fill: C.ink });
  D.route(wo, [[xT, tops[2] - 9], [xT, tops[2] - 0.5]], { stroke: C.ink, width: 1, ...hd });

  // Noise after the last block of each step
  const yN = 378;
  D.opNode(a, xT, yN, 5.5, { op: '+', fill: C.amberFill, stroke: C.amber, width: 0.9, F, name: 'noise' });
  D.route(wo, [[xT, tops[2] + cardH], [xT, yN - 6]], { F, stroke: C.ink, width: 1, ...hd, relate: true, relFrom: 'b3.bottom', relTo: 'noise.top' });
  D.route(wo, [[244, yN], [xT + 6, yN]], { stroke: C.amber, width: 0.9, ...hd });
  L.text(a, 247, yN, '(τ_{k}/√K) ε_{k}', { size: S, valign: 'middle', color: C.amberDark });

  // Read out per particle, then weight particles
  const yS = 400, yO = 408, ow = 80, oh = 26;
  L.text(a, xT + 4, yS - 6, 'Z^{∗}_{s}', { size: S, weight: 'bold', valign: 'middle', color: C.ink });
  D.wire(wo, [xT, yN + 5.5], [xT, yS], { stroke: C.ink, width: 1 });
  L.circle(wo, xT, yS, 1.6, { fill: C.ink });
  D.box(a, 112, yO, ow, oh, { label: '**Query readout**\n⟨h(Z^{∗}, Z_{0}), q⟩', fill: C.blueFill, stroke: C.blue, width: 0.8, size: S, r: 3, F, name: 'qr' });
  D.box(a, 214, yO, ow, oh, { label: '**Survival Φ**\nΦ(Z^{∗}, Z_{0})', fill: C.plumFill, stroke: C.plum, width: 0.8, size: S, r: 3, F, name: 'sv' });
  D.route(wo, [[xT, yS], [152, yS], [152, yO - 0.5]], { F, stroke: C.ink, width: 1, radius: 2.5, ...hd, relate: true, relFrom: 'noise.bottom', relTo: 'qr.top' });
  D.route(wo, [[xT, yS], [254, yS], [254, yO - 0.5]], { F, stroke: C.ink, width: 1, radius: 2.5, ...hd, relate: true, relFrom: 'noise.bottom', relTo: 'sv.top' });
  D.route(w, [[xZ, 84], [xZ, yO + oh / 2], [294.5, yO + oh / 2]], { stroke: C.green, width: 0.9, ...hd, headLength: 2.8 });
  // q comes from the gene encoder
  D.route(w, [[13.5, 55], [xQ, 55], [xQ, yO + oh / 2], [111.5, yO + oh / 2]], { F, stroke: C.blue, width: 0.8, dash: '2.4 1.8', radius: 2.5, ...hd, headLength: 2.8, relate: true, relFrom: 'genc.left', relTo: 'qr.left' });
  L.text(a, xQ + 4, yO + oh / 2 - 6, 'query q', { size: S, valign: 'middle', color: C.blueDark });
  D.route(w, [[152, yO + oh], [152, 446]], { stroke: C.blue, width: 0.9, ...hd });
  L.text(a, 152, 452, 'Expression,\ntraits', { size: T, weight: 'bold', anchor: 'middle', valign: 'top', color: C.blueDark });

  D.box(a, 196, 446, 116, 32, { label: '**Pair features**\nΔ^{2}Φ, κ from A, B, A + B\nBoltzmann mean over S', fill: C.white, stroke: C.plum, width: 0.8, size: S, r: 3, F, name: 'pf' });
  D.route(w, ['sv.bottom', [254, 445.5]], { F, stroke: C.plum, width: 0.9, ...hd, relate: true, relFrom: 'sv.bottom', relTo: 'pf.top' });
  D.box(a, 202, 488, 48, 16, { label: 'Pair head', fill: C.plumFill, stroke: C.plum, width: 0.8, size: S, r: 3, F, name: 'ph' });
  D.route(w, [[226, 478], [226, 487.5]], { F, stroke: C.plum, width: 0.9, ...hd, relate: true, relFrom: 'pf.bottom', relTo: 'ph.top' });
  D.route(w, [[250, 496], [256.5, 496]], { stroke: C.plum, width: 0.9, ...hd, headLength: 2.6 });
  [['SL', C.red], ['0', C.grey], ['Buf', C.green]].forEach(([lab, col], i) => {
    D.box(a, 258 + i * 22, 488, 20, 16, { label: lab, fill: col, stroke: col, color: C.white, weight: 'bold', size: T, r: 3 });
  });

  // ==========================================================================================
  // b: one block, top-fed residual stream with every operation
  // ==========================================================================================
  const b = F.panel('b', { x: 123, y: 1.5, w: 60, h: 124 });
  L.text(b, 13, 6.2, 'Cell block', { size: 8, weight: 'bold', color: C.ink, role: 'title' });
  const bw = L.group(b, { part: 'connectors' });
  const t = 66, bx = 24, bwd = 84, rail = 10, xB = 157, r = 5.2;
  const op = (y, sym, name, o = {}) => D.opNode(b, t, y, r, { op: sym, fill: C.white, stroke: C.ink, width: 0.9, F, name, ...o });

  pill(b, 40, 16, 52, 14, 'Z_{in}', C.ink, F, 'zin');
  pill(b, 146, 16, 22, 14, 'u_{k}', C.blue, F, 'buk');
  chip(b, bx, 46, bwd, 14, 'RMSNorm, AdaLN', { F, name: 'n1' });
  D.box(b, bx - 2, 72, bwd + 4, 22, { label: '**Attention**\nK, V from [P_{clamp}; h]', fill: C.blueFill, stroke: C.blue, width: 0.8, size: S, color: C.blueDark, r: 3, F, name: 'att' });
  pill(b, 116, 76, 38, 14, 'P_{clamp}', C.blue, F, 'bpc');
  D.route(bw, [[116, 83], [110.5, 83]], { F, stroke: C.blue, width: 0.9, ...hd, headLength: 2.8, relate: true, relFrom: 'bpc.left', relTo: 'att.right' });
  D.box(b, 114, 104, 48, 20, { label: '**Entropy gate**\nH(A) → prec', fill: C.amberFill, stroke: C.amber, width: 0.8, size: 5.8, color: C.amberDark, r: 3, F, name: 'ent' });
  D.route(bw, [[100, 94], [100, 99], [138, 99], [138, 103.5]], { F, stroke: C.amber, width: 0.8, radius: 2, ...hd, headLength: 2.6, relate: true, relFrom: 'att.bottom', relTo: 'ent.top' });
  op(114, '⊙', 'gate', { fill: C.amberFill, stroke: C.amber });
  D.route(bw, [[113.5, 114], [t + r + 0.5, 114]], { F, stroke: C.amber, width: 0.8, ...hd, headLength: 2.6, relate: true, relFrom: 'ent.left', relTo: 'gate.right' });
  chip(b, t - 16, 128, 32, 12, 'W_{O}', { F, name: 'wo' });
  op(154, '×', 'g1');
  op(172, '+', 'a1');
  chip(b, bx, 190, bwd, 14, 'RMSNorm, AdaLN', { F, name: 'n2' });
  D.box(b, bx - 2, 216, bwd + 4, 24, { label: '**SwiGLU**\nW_{3}(SiLU(W_{1}h) ⊙ W_{2}h)', fill: C.chip, stroke: C.grey, width: 0.8, size: S, r: 3, F, name: 'ffn' });
  op(254, '×', 'g2');
  op(272, '+', 'a2');
  D.box(b, bx - 2, 292, bwd + 4, 18, { label: 'Z + β_{0}(Z_{0} − Z)', fill: C.greenFill, stroke: C.green, width: 0.8, size: S, weight: 'bold', color: C.greenDark, r: 3, F, name: 'pull' });
  pill(b, 116, 294, 26, 14, 'Z_{0}', C.green, F, 'bz0');
  D.route(bw, [[116, 301], [110.5, 301]], { F, stroke: C.green, width: 0.9, ...hd, headLength: 2.8, relate: true, relFrom: 'bz0.left', relTo: 'pull.right' });
  pill(b, 40, 324, 52, 14, 'Z_{out}', C.ink, F, 'zout');

  const chain = ['zin', 'n1', 'att', 'gate', 'wo', 'g1', 'a1', 'n2', 'ffn', 'g2', 'a2', 'pull', 'zout'];
  for (let i = 0; i < chain.length - 1; i++) {
    D.link(bw, `${chain[i]}.bottom`, `${chain[i + 1]}.top`, { F, stroke: C.ink, width: 0.9, head: 2.8, outline: 0.8, relate: true });
  }
  // Skip connections around the two residual sub-layers
  for (const [y0, y1] of [[38, 172], [181, 272]]) {
    L.circle(bw, t, y0, 1.5, { fill: C.ink });
    D.route(bw, [[t, y0], [rail, y0], [rail, y1], [t - r - 0.5, y1]], { stroke: C.ink, width: 0.8, radius: 2.5, ...hd, headLength: 2.8 });
  }
  // u_k sets the norm scale and shift, the residual gates and the pull strength
  D.wire(bw, [xB, 30], [xB, 284], { stroke: C.blue, width: 0.8 });
  const taps = [[53, 108.5, 'sc_{1}, sh_{1}'], [154, t + r + 0.5, 'r_{s}g_{1}'], [197, 108.5, 'sc_{2}, sh_{2}'], [254, t + r + 0.5, 'r_{s}g_{2}']];
  for (const [y, x1, lab] of taps) {
    D.route(bw, [[xB, y], [x1, y]], { stroke: C.blue, width: 0.7, ...hd, headLength: 2.6 });
    L.circle(bw, xB, y, 1.3, { fill: C.blue });
    L.text(b, xB - 3, y - 2.5, lab, { size: S, anchor: 'end', valign: 'bottom', color: C.blueDark });
  }
  D.route(bw, [[xB, 284], [100, 284], [100, 291.5]], { stroke: C.blue, width: 0.7, radius: 2, ...hd, headLength: 2.6 });
  L.text(b, 104, 280.5, 'β_{0}', { size: S, valign: 'bottom', color: C.blueDark });

  // ==========================================================================================
  // c: the per-particle noise schedule at the training horizon (exact values from the config)
  // ==========================================================================================
  const c = F.panel('c', { x: 123, y: 127, w: 60, h: 52.5 });
  L.text(c, 13, 6.2, 'Noise schedule, K = 4', { size: 8, weight: 'bold', color: C.ink, role: 'title' });
  const K = 4, tauMax = 0.045, tau0 = 0.015;
  const vals = [tau0, ...[1, 2, 3, 4].map((k) => tauMax * Math.pow(1 - k / K, 1.5) / Math.sqrt(K))];
  const px0 = 34, px1 = 160, py0 = 114, py1 = 26, ymax = 0.016;
  const X = (k) => px0 + 12 + k * (px1 - px0 - 24) / 4, Y = (v) => py0 - v / ymax * (py0 - py1);
  L.line(c, [px0, py0], [px1, py0], { stroke: C.ink, width: 0.6 });
  L.line(c, [px0, py0], [px0, py1], { stroke: C.ink, width: 0.6 });
  for (const v of [0, 0.005, 0.01, 0.015]) {
    L.line(c, [px0 - 2.5, Y(v)], [px0, Y(v)], { stroke: C.ink, width: 0.6 });
    L.text(c, px0 - 4.5, Y(v), String(v), { size: S, anchor: 'end', valign: 'middle', color: C.ink });
  }
  vals.forEach((v, k) => {
    L.rect(c, X(k) - 8, Y(v), 16, py0 - Y(v), { fill: k === 0 ? C.green : C.amber, opacity: k === 0 ? 0.85 : 1 });
    L.text(c, X(k), py0 + 8, String(k), { size: S, anchor: 'middle', valign: 'middle', color: C.ink });
  });
  L.text(c, X(4), Y(0) - 5, '0', { size: S, anchor: 'middle', valign: 'bottom', color: C.amberDark });
  L.text(c, (px0 + px1) / 2, py0 + 19, 'step k', { size: T, anchor: 'middle', valign: 'middle', color: C.ink });
  L.text(c, 8, (py0 + py1) / 2, 'noise s.d.', { size: T, anchor: 'middle', valign: 'middle', color: C.ink, rotate: -90 });
  L.text(c, X(0) + 10, Y(tau0) - 4, 'τ_{0}', { size: S, valign: 'bottom', color: C.greenDark });
  L.text(c, X(1) + 10, Y(vals[1]) + 2, 'τ_{k}/√K', { size: S, valign: 'top', color: C.amberDark });
}
