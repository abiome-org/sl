// Principia architecture: pipeline with the annealing trajectory (a), one cell block (b).
// Hero: none, a neural architecture whose routing is flat (P25).
import * as D from '../engine/cs.js';

export const figure = { width: 183, height: 137, name: 'principia', format: 'journal' };

export default function draw(F, L) {
  // One colour per role, carried through both panels:
  // blue = perturbation, green = basal state, amber = noise and entropy, plum = survival.
  const C = {
    ink: '#1F2328', mid: '#57606A', muted: '#8C959F', rule: '#C8D1DA', card: '#F3F5F8', white: '#FFFFFF',
    blue: '#166699', blueDark: '#104A70', blueFill: '#E3F0F9',
    green: '#187B5E', greenDark: '#115944', greenFill: '#E2F3EC',
    amber: '#C45514', amberDark: '#8F3A0B', amberFill: '#FCEBDC',
    plum: '#7A4692', plumDark: '#55306A', plumFill: '#F2E9F7',
    red: '#C0392B', grey: '#6B7280', block: '#E9EDF2',
  };
  const T = 7, S = 6.2; // label and secondary text sizes (pt)
  const head = { head: 'fill', headLength: 3.4, headWidth: 2.6 };

  // ------------------------------------------------------------------------------------------
  // a: pipeline. The top lane is the state itself; the lower lane is the operator applied per step.
  // ------------------------------------------------------------------------------------------
  const a = F.panel('a', { x: 0, y: 1.5, w: 183, h: 83 });
  L.text(a, 13, 6.2, 'Principia world model', { size: 8, weight: 'bold', color: C.ink, role: 'title' });

  L.rect(a, 2, 14, 148, 218, { r: 4, fill: C.card, stroke: 'none' });
  L.rect(a, 359, 14, 158, 218, { r: 4, fill: C.card, stroke: 'none' });
  L.text(a, 8, 23, 'Encode', { size: T, weight: 'bold', color: C.mid, valign: 'middle' });
  L.text(a, 176, 23, 'Anneal', { size: T, weight: 'bold', color: C.mid, valign: 'middle' });
  L.text(a, 366, 23, 'Read out', { size: T, weight: 'bold', color: C.mid, valign: 'middle' });

  // Drawn before the connector group so that wires entering the step frame stay visible
  const fx = 196, fy = 126, fw = 158, fh = 88, yS = 160;
  L.rect(a, fx, fy, fw, fh, { r: 4, fill: C.white, stroke: C.muted, width: 0.7 });
  const aw = L.group(a, { part: 'connectors' });
  const yZ0 = 88, yZs = 60, yGene = 204;

  // Encode
  D.box(a, 6, yZ0 - 9, 58, 18, { label: 'Cell line X_{0}', pill: true, fill: C.greenDark, stroke: C.greenDark, color: C.white, weight: 'bold', size: T, F, name: 'cell' });
  D.box(a, 74, yZ0 - 13, 56, 26, { label: 'Cell\nencoder', fill: C.greenFill, stroke: C.green, width: 0.8, size: T, r: 3, F, name: 'cellenc' });
  D.box(a, 6, yGene - 9, 58, 18, { label: 'Gene pair A, B', pill: true, fill: C.blueDark, stroke: C.blueDark, color: C.white, weight: 'bold', size: T, F, name: 'genes' });
  D.box(a, 74, yGene - 13, 56, 26, { label: 'Gene\nencoder', fill: C.blueFill, stroke: C.blue, width: 0.8, size: T, r: 3, F, name: 'geneenc' });
  D.link(aw, 'cell.right', 'cellenc.left', { F, stroke: C.green, width: 0.9, head: 3.2, outline: 0.8, relate: true });
  D.link(aw, 'genes.right', 'geneenc.left', { F, stroke: C.blue, width: 0.9, head: 3.2, outline: 0.8, relate: true });

  // Z_0 as a column of slots
  const sx = 138, sq = 8;
  for (const dy of [-13.5, -4.5]) L.rect(a, sx, yZ0 + dy, sq, sq, { r: 1.2, fill: C.green, stroke: C.white, width: 0.4 });
  D.ellipsis(a, sx + sq / 2, yZ0 + 8, { n: 3, r: 0.75, gap: 2.6, dir: 'v', fill: C.green });
  L.rect(a, sx, yZ0 + 13.5, sq, sq, { r: 1.2, fill: C.green, stroke: C.white, width: 0.4 });
  F.anchor('z0.left', a, sx, yZ0); F.anchor('z0.right', a, sx + sq, yZ0);
  L.text(a, sx + sq / 2, yZ0 - 18, 'Z_{0}', { size: T, weight: 'bold', anchor: 'middle', color: C.greenDark });
  L.text(a, sx + sq / 2, yZ0 + 30, 'M slots', { size: S, anchor: 'middle', color: C.greenDark });
  D.route(aw, ['cellenc.right', [sx - 1, yZ0]], { F, stroke: C.green, width: 0.9, ...head, headLength: 3, relate: true, relFrom: 'cellenc.right', relTo: 'z0.left' });

  // Annealing plot: step k on x, schematic state on y
  const x0 = 192, dx = 26, xK = x0 + 6 * dx, pTop = 48, pBot = 100;
  const X = (s) => x0 + s * (xK - x0);
  L.rect(a, x0 + 3 * dx, pTop, dx, pBot - pTop, { fill: '#E4E8ED', stroke: 'none' }); // the step that is opened below
  // Temperature wedge, exact shape (1 - k/K)^1.5, on the same axis
  const wedge = [];
  for (let j = 0; j <= 30; j++) wedge.push([X(j / 30), 44 - 12 * Math.pow(1 - j / 30, 1.5)]);
  L.polygon(a, [...wedge, [xK, 44], [x0, 44]], { fill: C.amber, fillOpacity: 0.85, stroke: 'none' });
  L.text(a, xK + 4, 35, 'noise τ_{k} = τ_{max}(1 − k/K)^{1.5}', { size: S, anchor: 'end', valign: 'middle', color: C.amberDark });

  L.line(a, [x0 - 8, yZ0], [xK + 4, yZ0], { stroke: C.green, width: 0.5, dash: '1.2 1.6', opacity: 0.7 });
  const mean = (s) => yZ0 + (yZs - yZ0) * (1 - Math.exp(-3.2 * s)) / (1 - Math.exp(-3.2));
  const env = (s) => 1.6 + 1.2 * (1 - s) + 14 * Math.pow(1 - s, 1.5) * Math.min(1, s / 0.2);
  const pairs = [[1.0, 0.18, 2.1, 0.4], [0.62, 0.22, 3.2, 1.9], [0.3, 0.2, 2.6, 4.0]];
  for (const [c, d, f, ph] of pairs) {
    for (const sg of [1, -1]) {
      const pts = [];
      for (let j = 0; j <= 48; j++) {
        const s = j / 48;
        pts.push([X(s), mean(s) + sg * env(s) * (c + d * Math.sin(2 * Math.PI * f * s + ph))]);
      }
      L.path(a, L.smooth(pts, false, 0.2), { stroke: C.mid, width: 0.65, opacity: 0.85 });
      L.circle(a, pts[0][0], pts[0][1], 1.2, { fill: C.green });
      L.circle(a, pts[48][0], pts[48][1], 1.2, { fill: C.blueDark });
    }
  }
  L.text(a, x0 + 1.55 * dx, 53, 'S particles', { size: S, anchor: 'middle', valign: 'middle', color: C.mid });
  L.line(a, [x0 - 8, pBot], [xK + 6, pBot], { stroke: C.ink, width: 0.6 });
  const ticks = ['0', '1', '…', 'k−1', 'k', '…', 'K'];
  ticks.forEach((t, i) => {
    if (t !== '…') L.line(a, [x0 + i * dx, pBot], [x0 + i * dx, pBot + 2.2], { stroke: C.ink, width: 0.6 });
    L.text(a, x0 + i * dx, pBot + 7.5, t, { size: S, anchor: 'middle', valign: 'middle', color: C.ink });
  });
  L.text(a, x0 - 10, pBot + 7.5, 'step', { size: S, anchor: 'end', valign: 'middle', color: C.mid });
  F.anchor('plot.in', a, x0 - 4, yZ0); F.anchor('plot.out', a, xK + 4, yZs);
  D.route(aw, ['z0.right', [x0 - 5, yZ0]], { F, stroke: C.green, width: 0.9, ...head, headLength: 3, relate: true, relFrom: 'z0.right', relTo: 'plot.in' });

  // One step, opened from the shaded interval
  L.bracket(a, [x0 + 3 * dx, pBot + 13], [x0 + 4 * dx, pBot + 13], { side: 'bottom', depth: 3, stroke: C.mid, width: 0.6 });
  L.line(a, [x0 + 3.5 * dx, pBot + 16], [x0 + 3.5 * dx, fy], { stroke: C.mid, width: 0.6 });
  L.text(a, fx + 6, fy + 9, 'One step, weights shared', { size: S, valign: 'middle', color: C.mid });

  const bx = 248, bw = 56, by = 144, bh = 50;
  for (const o of [5, 2.5]) L.rect(a, bx + o, by - o, bw, bh, { r: 3, fill: C.block, stroke: C.muted, width: 0.6 });
  D.box(a, bx, by, bw, bh, { label: '**Cell block**\n× L', fill: C.block, stroke: C.ink, width: 0.9, size: T, r: 3, F, name: 'blk' });
  L.circle(a, bx + bw + 3, by - 3, 5.2, { fill: C.ink, stroke: C.white, width: 0.8 });
  L.text(a, bx + bw + 3, by - 2.8, 'b', { size: T, weight: 'bold', anchor: 'middle', valign: 'middle', color: C.white });

  L.text(a, fx + 34, yS - 6, 'Z^{(k−1)}', { size: T, anchor: 'end', valign: 'middle', color: C.ink });
  D.route(aw, [[fx + 6, yS], [bx - 0.5, yS]], { stroke: C.ink, width: 0.9, ...head });
  D.opNode(a, 328, yS, 6, { op: '+', fill: C.amberFill, stroke: C.amber, width: 0.9, F, name: 'noise' });
  D.route(aw, [[bx + bw, yS], [321.5, yS]], { F, stroke: C.ink, width: 0.9, ...head, relate: true, relFrom: 'blk.right', relTo: 'noise.left' });
  D.route(aw, [[334, yS], [fx + fw - 4, yS]], { stroke: C.ink, width: 0.9, ...head });
  L.text(a, fx + fw - 6, yS - 8, 'Z^{(k)}', { size: T, anchor: 'end', valign: 'middle', color: C.ink });
  L.text(a, 328, 201, '(τ_{k}/√K) ε_{k}', { size: S, anchor: 'middle', valign: 'middle', color: C.amberDark });
  D.route(aw, [[328, 194], [328, yS + 6.5]], { stroke: C.amber, width: 0.8, ...head, headLength: 3 });

  // Persistent inputs to every block: Z_0 (green) and the clamp token (blue)
  L.circle(aw, 162, yZ0, 1.6, { fill: C.green });
  D.route(aw, [[162, yZ0], [162, 182], [bx - 0.5, 182]], { F, stroke: C.green, width: 0.9, radius: 3, ...head, relate: true, relFrom: 'z0.right', relTo: 'blk.left' });
  L.text(a, fx + 34, 176, 'Z_{0}', { size: T, anchor: 'end', valign: 'middle', color: C.greenDark, weight: 'bold' });
  D.route(aw, ['geneenc.right', [bx + bw / 2, yGene], [bx + bw / 2, by + bh + 0.5]], { F, stroke: C.blue, width: 0.9, radius: 3, ...head, relate: true, relFrom: 'geneenc.right', relTo: 'blk.bottom' });
  L.text(a, 136, yGene - 6, 'P_{clamp}, u_{k}', { size: T, valign: 'middle', color: C.blueDark, weight: 'bold' });

  // Read out
  D.box(a, 372, yZs - 15, 138, 30, { label: '**Boltzmann consensus**\nsoftmax(−βE_{s})', fill: '#352F2B', stroke: '#352F2B', color: C.white, size: T, r: 3, F, name: 'boltz' });
  D.route(aw, ['plot.out', 'boltz.left'], { F, stroke: C.ink, width: 0.9, ...head, relate: true });
  const qx = 372, sxp = 446, ow = 64, oy = 104, oh = 32;
  D.box(a, qx, oy, ow, oh, { label: '**Query readout**\n⟨h(Z^{∗}, Z_{0}), q⟩', fill: C.blueFill, stroke: C.blue, width: 0.8, size: S, r: 3, F, name: 'query' });
  D.box(a, sxp, oy, ow, oh, { label: '**Survival Φ**\nΦ(Z^{∗}, Z_{0})', fill: C.plumFill, stroke: C.plum, width: 0.8, size: S, r: 3, F, name: 'surv' });
  const fkx = 441, fky = 89;
  D.wire(aw, [fkx, yZs + 15], [fkx, fky], { stroke: C.ink, width: 0.9 });
  L.text(a, fkx + 4, 82, 'Z^{∗}', { size: T, weight: 'bold', valign: 'middle', color: C.ink });
  D.route(aw, [[fkx, fky], [qx + ow / 2, fky], [qx + ow / 2, oy - 0.5]], { F, stroke: C.ink, width: 0.9, radius: 2.5, ...head, relate: true, relFrom: 'boltz.bottom', relTo: 'query.top' });
  D.route(aw, [[fkx, fky], [sxp + ow / 2, fky], [sxp + ow / 2, oy - 0.5]], { F, stroke: C.ink, width: 0.9, radius: 2.5, ...head, relate: true, relFrom: 'boltz.bottom', relTo: 'surv.top' });

  D.route(aw, [[qx + ow / 2, oy + oh], [qx + ow / 2, 154]], { stroke: C.blue, width: 0.9, ...head });
  L.text(a, qx + ow / 2, 166, 'Expression,\ntraits', { size: T, anchor: 'middle', valign: 'middle', color: C.blueDark });
  D.route(aw, [[sxp + ow / 2, oy + oh], [sxp + ow / 2, 154]], { stroke: C.plum, width: 0.9, ...head });
  L.text(a, sxp + ow / 2, 162, 'Signed epistasis', { size: T, weight: 'bold', anchor: 'middle', valign: 'middle', color: C.ink });
  const pills = [['SL', C.red, 'Δ^{2}Φ'], ['0', C.grey, ''], ['Buf', C.green, 'κ']];
  pills.forEach(([lab, col, src], i) => {
    const px = sxp + i * 22;
    D.box(a, px, 170, 20, 15, { label: lab, fill: col, stroke: col, color: C.white, weight: 'bold', size: T, r: 3 });
    if (src) L.text(a, px + 10, 193, src, { size: S, anchor: 'middle', valign: 'middle', color: C.plumDark });
  });

  // q goes from the gene encoder to the query readout only
  D.route(aw, ['geneenc.bottom', [102, 225], [363, 225], [363, oy + oh / 2], 'query.left'], { F, stroke: C.blue, width: 0.7, dash: '2.4 1.8', radius: 3, ...head, headLength: 3, relate: true, relFrom: 'geneenc.bottom', relTo: 'query.left' });
  L.text(a, 160, 220.5, 'query q', { size: S, valign: 'middle', color: C.blueDark });

  // ------------------------------------------------------------------------------------------
  // b: one cell block, read left to right. Conditioning above the trunk, skips below.
  // ------------------------------------------------------------------------------------------
  const b = F.panel('b', { x: 0, y: 85.5, w: 183, h: 51 });
  L.text(b, 13, 6.2, 'Cell block', { size: 8, weight: 'bold', color: C.ink, role: 'title' });
  L.rect(b, 2, 14, 515, 128, { r: 4, fill: C.block, stroke: C.ink, width: 0.9 });
  const bwr = L.group(b, { part: 'connectors' });
  const yT = 94, yBus = 28, yRail = 128, rr = 5.6;
  const tr = { stroke: C.ink, width: 0.9 };

  L.text(b, 9, yT - 8, 'Z_{in}', { size: T, weight: 'bold', color: C.ink, valign: 'middle' });
  L.text(b, 511, yT - 8, 'Z_{out}', { size: T, weight: 'bold', color: C.ink, valign: 'middle', anchor: 'end' });
  const norm = { fill: C.white, stroke: C.grey, width: 0.8, size: S, r: 3, F };
  D.box(b, 40, yT - 14, 44, 28, { ...norm, label: 'RMSNorm\n+ AdaLN', name: 'n1' });
  D.box(b, 96, yT - 17, 68, 34, { label: '**Attention**\nK, V = [P_{clamp}; h]', fill: C.blueFill, stroke: C.blue, width: 0.8, size: S, color: C.blueDark, r: 3, F, name: 'attn' });
  D.opNode(b, 182, yT, rr, { op: '⊙', fill: C.amberFill, stroke: C.amber, width: 0.9, F, name: 'gate' });
  D.box(b, 196, yT - 10, 24, 20, { label: 'W_{O}', fill: C.white, stroke: C.grey, width: 0.8, size: S, r: 3, F, name: 'wo' });
  D.opNode(b, 234, yT, rr, { op: '×', fill: C.white, stroke: C.ink, width: 0.9, F, name: 'g1' });
  D.opNode(b, 254, yT, rr, { op: '+', fill: C.white, stroke: C.ink, width: 0.9, F, name: 'add1' });
  D.box(b, 276, yT - 14, 44, 28, { ...norm, label: 'RMSNorm\n+ AdaLN', name: 'n2' });
  D.box(b, 332, yT - 14, 44, 28, { label: '**SwiGLU**', fill: C.white, stroke: C.grey, width: 0.8, size: T, r: 3, F, name: 'ffn' });
  D.opNode(b, 392, yT, rr, { op: '×', fill: C.white, stroke: C.ink, width: 0.9, F, name: 'g2' });
  D.opNode(b, 412, yT, rr, { op: '+', fill: C.white, stroke: C.ink, width: 0.9, F, name: 'add2' });
  D.box(b, 426, yT - 14, 62, 28, { label: 'Z + β_{0}(Z_{0} − Z)', fill: C.greenFill, stroke: C.green, width: 0.8, size: S, weight: 'bold', color: C.greenDark, r: 3, F, name: 'homeo' });

  D.route(bwr, [[8, yT], [39.5, yT]], { ...tr, ...head });
  const chain = ['n1', 'attn', 'gate', 'wo', 'g1', 'add1', 'n2', 'ffn', 'g2', 'add2', 'homeo'];
  for (let i = 0; i < chain.length - 1; i++) {
    D.link(bwr, `${chain[i]}.right`, `${chain[i + 1]}.left`, { F, ...tr, head: 3, outline: 0.8, relate: true });
  }
  D.route(bwr, [[488, yT], [512, yT]], { ...tr, ...head });

  // Skip connections
  for (const [xt, node] of [[28, 'add1'], [265, 'add2']]) {
    const xn = node === 'add1' ? 254 : 412;
    L.circle(bwr, xt, yT, 1.6, { fill: C.ink });
    D.route(bwr, [[xt, yT], [xt, yRail], [xn, yRail], [xn, yT + rr + 0.5]], { ...tr, radius: 3, ...head });
  }

  // Entropy gate reads the attention weights and scales the attention output
  D.box(b, 154, 44, 56, 26, { label: '**Entropy gate**\nH(A) → prec', fill: C.amberFill, stroke: C.amber, width: 0.8, size: S, color: C.amberDark, r: 3, F, name: 'ent' });
  D.route(bwr, [[146, yT - 17], [146, 57], [153.5, 57]], { F, stroke: C.amber, width: 0.8, radius: 2.5, ...head, headLength: 3, relate: true, relFrom: 'attn.top', relTo: 'ent.left' });
  D.route(bwr, [[182, 70], [182, yT - rr - 0.5]], { F, stroke: C.amber, width: 0.8, ...head, headLength: 3, relate: true, relFrom: 'ent.bottom', relTo: 'gate.top' });

  // Clamp token joins the keys and values
  D.box(b, 96, 46, 40, 16, { label: 'P_{clamp}', pill: true, fill: C.blue, stroke: C.blue, color: C.white, weight: 'bold', size: T, F, name: 'pc' });
  D.route(bwr, [[116, 62], [116, yT - 17.5]], { F, stroke: C.blue, width: 0.9, ...head, relate: true, relFrom: 'pc.bottom', relTo: 'attn.top' });

  // Step-conditioned operator u_k modulates every sub-layer
  D.box(b, 8, yBus - 8, 26, 16, { label: 'u_{k}', pill: true, fill: C.blue, stroke: C.blue, color: C.white, weight: 'bold', size: T, F, name: 'uk' });
  const taps = [[62, yT - 14.5, 'scale, shift'], [234, yT - rr - 0.5, 'r_{s}g_{1}'], [298, yT - 14.5, 'scale, shift'], [392, yT - rr - 0.5, 'r_{s}g_{2}'], [457, yT - 14.5, 'β_{0}']];
  D.wire(bwr, [34, yBus], [457, yBus], { stroke: C.blue, width: 0.8 });
  for (const [tx, ty, lab] of taps) {
    D.route(bwr, [[tx, yBus], [tx, ty]], { stroke: C.blue, width: 0.8, ...head, headLength: 3 });
    if (tx !== 457) L.circle(bwr, tx, yBus, 1.4, { fill: C.blue });
    L.text(b, tx + 3.5, yBus + 9, lab, { size: S, valign: 'middle', color: C.blueDark });
  }

  // Basal state pulls the output back
  D.box(b, 444, 118, 26, 16, { label: 'Z_{0}', pill: true, fill: C.green, stroke: C.green, color: C.white, weight: 'bold', size: T, F, name: 'bz0' });
  D.route(bwr, [[457, 118], [457, yT + 14.5]], { F, stroke: C.green, width: 0.9, ...head, relate: true, relFrom: 'bz0.top', relTo: 'homeo.bottom' });
}
