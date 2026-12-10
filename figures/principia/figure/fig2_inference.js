// Principia at inference, every mark from the model: one held-out pair (a-c), all pairs of that screen (d),
// test-time steps and particles (e, f). Data: data/example.json, written by data/extract_example.py.
import * as D from '../engine/cs.js';

export const figure = { width: 183, height: 126, name: 'principia_fig2', format: 'journal' };

export default async function draw(F, L) {
  const d = await (await fetch('/data/example.json')).json();
  const ex = d.pairs[0];
  const C = {
    ink: '#1F2328', mid: '#57606A', muted: '#8C959F', rule: '#C8D1DA', white: '#FFFFFF',
    A: '#3E97D1', B: '#6A5FC1', AB: '#0F3554', green: '#187B5E', greenDark: '#115944',
    red: '#C0392B', grey: '#8C959F', plum: '#7A4692', plumDark: '#55306A', plumFill: '#F2E9F7',
  };
  const T = 7, S = 6.2;
  const hd = { head: 'fill', headLength: 3.2, headWidth: 2.4 };
  const title = (p, s) => L.text(p, 13, 6.2, s, { size: 8, weight: 'bold', color: C.ink, role: 'title' });
  const axis = (p, x0, x1, y0, y1) => {
    L.line(p, [x0, y0], [x1, y0], { stroke: C.ink, width: 0.6 });
    L.line(p, [x0, y0], [x0, y1], { stroke: C.ink, width: 0.6 });
  };
  const xtick = (p, x, y0, lab) => {
    L.line(p, [x, y0], [x, y0 + 2.5], { stroke: C.ink, width: 0.6 });
    L.text(p, x, y0 + 8, lab, { size: S, anchor: 'middle', valign: 'middle', color: C.ink });
  };
  const ytick = (p, x0, y, lab) => {
    L.line(p, [x0 - 2.5, y], [x0, y], { stroke: C.ink, width: 0.6 });
    L.text(p, x0 - 4.5, y, lab, { size: S, anchor: 'end', valign: 'middle', color: C.ink });
  };
  const nm = { A: ex.gene_a, B: ex.gene_b, AB: 'both' };

  L.text(F.root, 4, L.mm(2.6), `One held-out pair: ${ex.gene_a} and ${ex.gene_b} knocked out in ${d.context} cells, measured synthetic lethal`,
    { size: S, weight: 'bold', valign: 'middle', color: C.mid });
  L.text(F.root, 4, L.mm(66), 'All held-out pairs of the screen; test-time compute',
    { size: S, weight: 'bold', valign: 'middle', color: C.mid });

  // ------------------------------------------------------------------------------------------
  // a: Z_0 and the three equilibria in the plane spanned by the two single responses (exact, to scale)
  // ------------------------------------------------------------------------------------------
  const a = F.panel('a', { x: 0, y: 5.5, w: 64, h: 58 });
  title(a, 'Equilibria in the response plane');
  const o = [20, 112], k = 1.1;
  const P = ([u, v]) => [o[0] + k * u, o[1] - k * v];
  const pe = Object.fromEntries(Object.entries(ex.plane_end).map(([key, v]) => [key, P(v)]));
  const padd = P(ex.plane_additive);
  for (const key of ['A', 'B']) L.line(a, pe[key], padd, { stroke: C.muted, width: 0.6, dash: '2 1.6' });
  const thB = Math.atan2(o[1] - pe.B[1], pe.B[0] - o[0]);
  const arc = [];
  for (let j = 0; j <= 16; j++) { const t = thB * j / 16; arc.push([o[0] + 15 * Math.cos(t), o[1] - 15 * Math.sin(t)]); }
  L.polyline(a, arc, { stroke: C.ink, width: 0.6, fill: 'none' });
  for (const key of ['A', 'B', 'AB']) {
    const e = pe[key], len = Math.hypot(e[0] - o[0], e[1] - o[1]);
    const tip = [e[0] - (e[0] - o[0]) / len * 3, e[1] - (e[1] - o[1]) / len * 3];
    D.route(a, [o, tip], { stroke: C[key], width: key === 'AB' ? 1.3 : 1.1, ...hd });
    L.circle(a, e[0], e[1], 2.4, { fill: C[key] });
  }
  L.circle(a, padd[0], padd[1], 2.4, { fill: C.white, stroke: C.mid, width: 0.8 });
  D.route(a, [[padd[0] - 3, padd[1] + 0.6], [pe.AB[0] + 3.4, pe.AB[1] - 0.6]], { stroke: C.red, width: 0.9, dash: '2.2 1.4', ...hd, headLength: 3 });
  L.circle(a, o[0], o[1], 3, { fill: C.green, stroke: C.white, width: 0.7 });
  L.text(a, o[0], o[1] + 9, 'Z_{0}', { size: T, weight: 'bold', anchor: 'middle', valign: 'middle', color: C.greenDark });
  L.text(a, pe.A[0] + 4, pe.A[1] + 8, nm.A, { size: T, weight: 'bold', valign: 'middle', color: C.A });
  L.text(a, pe.B[0], pe.B[1] - 7, nm.B, { size: T, weight: 'bold', anchor: 'middle', valign: 'middle', color: C.B });
  L.text(a, pe.AB[0] + 2, pe.AB[1] + 8, nm.AB, { size: T, weight: 'bold', valign: 'middle', color: C.AB });
  L.text(a, padd[0] + 1, padd[1] - 7, 'additive', { size: S, anchor: 'end', valign: 'middle', color: C.mid });
  const mid = [(padd[0] + pe.AB[0]) / 2, (padd[1] + pe.AB[1]) / 2 - 1.5];
  L.line(a, [mid[0] - 6, 47], mid, { stroke: C.red, width: 0.5 });
  L.text(a, mid[0] - 4, 42, 'non-additive part', { size: S, anchor: 'end', valign: 'middle', color: C.red });
  L.text(a, o[0] + 10, o[1] - 15, 'θ', { size: S, anchor: 'middle', valign: 'middle', color: C.ink, halo: true });
  L.text(a, 8, 145, `κ = cos θ = ${ex.kappa.toFixed(2)}`, { size: S, valign: 'middle', color: C.ink });
  // Scale bar in the same units as the plane
  L.line(a, [140, 145], [165, 145], { stroke: C.ink, width: 1 });
  L.text(a, 152.5, 139, '25', { size: S, anchor: 'middle', valign: 'middle', color: C.ink });

  // ------------------------------------------------------------------------------------------
  // b: mean squared state change per step, every particle
  // ------------------------------------------------------------------------------------------
  const b = F.panel('b', { x: 66, y: 5.5, w: 58, h: 58 });
  title(b, 'Relaxation over steps');
  const bx0 = 40, bx1 = 150, by0 = 128, by1 = 26, lo = -3, hi = 3.5;
  const BX = (kk) => bx0 + 10 + (kk - 1) * (bx1 - bx0 - 20) / (d.K - 1);
  const BY = (v) => by0 - (Math.log10(v) - lo) / (hi - lo) * (by0 - by1);
  axis(b, bx0, bx1, by0, by1);
  for (let kk = 1; kk <= d.K; kk++) xtick(b, BX(kk), by0, String(kk));
  for (const [e, lab] of [[-2, '10^{−2}'], [0, '1'], [2, '10^{2}']]) ytick(b, bx0, BY(10 ** e), lab);
  L.text(b, (bx0 + bx1) / 2, by0 + 19, 'step k', { size: T, anchor: 'middle', valign: 'middle', color: C.ink });
  L.text(b, 12, (by0 + by1) / 2, 'mean squared change', { size: T, anchor: 'middle', valign: 'middle', color: C.ink, rotate: -90 });
  for (const key of ['A', 'B', 'AB']) {
    for (const row of ex.step_drift[key]) {
      L.polyline(b, row.map((v, i) => [BX(i + 1), BY(v)]), { stroke: C[key], width: 0.6, opacity: 0.7, fill: 'none' });
    }
    const mean = ex.step_drift[key][0].map((_, i) => ex.step_drift[key].reduce((s, r) => s + r[i], 0) / ex.step_drift[key].length);
    mean.forEach((v, i) => L.circle(b, BX(i + 1), BY(v), 1.7, { fill: C[key], stroke: C.white, width: 0.4 }));
  }
  ['A', 'B', 'AB'].forEach((key, i) => {
    const y = 34 + i * 9;
    L.line(b, [104, y], [114, y], { stroke: C[key], width: 1.2 });
    L.text(b, 117, y, nm[key], { size: S, valign: 'middle', color: C[key] });
  });

  // ------------------------------------------------------------------------------------------
  // c: survival potential at the three equilibria, Boltzmann-weighted over particles
  // ------------------------------------------------------------------------------------------
  const c = F.panel('c', { x: 126, y: 5.5, w: 57, h: 58 });
  title(c, 'Survival readout');
  const cx0 = 34, cy0 = 76, sc = 120;
  const CY = (v) => cy0 - v * sc;
  L.line(c, [cx0, CY(0.35)], [cx0, CY(-0.35)], { stroke: C.ink, width: 0.6 });
  for (const v of [-0.2, 0, 0.2]) ytick(c, cx0, CY(v), v === 0 ? '0' : v.toFixed(1).replace('-', '−'));
  L.text(c, 10, cy0, 'survival potential Φ', { size: T, anchor: 'middle', valign: 'middle', color: C.ink, rotate: -90 });
  L.line(c, [cx0, cy0], [128, cy0], { stroke: C.green, width: 0.8 });
  const bars = [['A', 52], ['B', 82], ['AB', 118]];
  for (const [key, x] of bars) {
    const v = ex.phi_mean[key];
    L.rect(c, x - 9, Math.min(CY(v), cy0), 18, Math.abs(CY(v) - cy0), { fill: C[key] });
    L.text(c, x, v >= 0 ? CY(v) - 5 : CY(v) + 6, nm[key], { size: S, weight: 'bold', anchor: 'middle', valign: 'middle', color: C[key] });
  }
  const yAdd = CY(ex.phi_mean.A + ex.phi_mean.B);
  L.line(c, [43, yAdd], [130, yAdd], { stroke: C.ink, width: 0.7, dash: '2 1.6' });
  L.text(c, 100, yAdd + 6, 'Φ_{A} + Φ_{B}', { size: S, anchor: 'middle', valign: 'middle', color: C.ink });
  const xg = 133, d2 = ex.phi_mean.AB - ex.phi_mean.A - ex.phi_mean.B;
  D.route(c, [[xg, yAdd - 0.5], [xg, CY(ex.phi_mean.AB) + 0.5]], { stroke: C.red, width: 1, ...hd, headLength: 2.8, tail: 'fill' });
  L.text(c, xg + 4, (yAdd + CY(ex.phi_mean.AB)) / 2, `Δ^{2}Φ\n${d2.toFixed(2)}`, { size: S, weight: 'bold', valign: 'middle', color: C.red });
  // Pair head
  D.box(c, 62, 140, 44, 15, { label: 'Pair head', fill: C.plumFill, stroke: C.plum, width: 0.8, size: S, r: 3 });
  D.route(c, [[34, 147.5], [61.5, 147.5]], { stroke: C.plum, width: 0.8, ...hd, headLength: 2.6 });
  L.text(c, 34, 143, 'Δ^{2}Φ, κ, …', { size: S, valign: 'bottom', color: C.plumDark });
  D.route(c, [[106, 147.5], [114.5, 147.5]], { stroke: C.plum, width: 0.8, ...hd, headLength: 2.6 });
  L.text(c, 117, 147.5, `score ${ex.pred.toFixed(2)}`, { size: T, weight: 'bold', valign: 'middle', color: C.red });

  // ------------------------------------------------------------------------------------------
  // d: predicted score of every held-out pair in this screen, by measured class
  // ------------------------------------------------------------------------------------------
  const dp = F.panel('d', { x: 0, y: 69, w: 64, h: 56 });
  title(dp, `Held-out ${d.context} pairs`);
  const dx0 = 60, dx1 = 174, lo2 = -3, hi2 = 5, dy0 = 128;
  const DX = (v) => dx0 + (v - lo2) / (hi2 - lo2) * (dx1 - dx0);
  const rows = [['1', 'SL', C.red, 44], ['0', 'neutral', C.grey, 74], ['-1', 'buffering', C.green, 104]];
  let seed = 7;
  const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  L.line(dp, [dx0, dy0], [dx1, dy0], { stroke: C.ink, width: 0.6 });
  for (const v of [-2, 0, 2, 4]) xtick(dp, DX(v), dy0, v < 0 ? `−${-v}` : String(v));
  L.text(dp, (dx0 + dx1) / 2, dy0 + 19, 'predicted SL score', { size: T, anchor: 'middle', valign: 'middle', color: C.ink });
  for (const [key, lab, col, y] of rows) {
    const vals = d.background[key];
    const spread = key === '0' ? 11 : 7;
    for (const v of vals) L.circle(dp, DX(v), y + (rnd() - 0.5) * 2 * spread, 1.05, { fill: col, opacity: key === '0' ? 0.45 : 0.75 });
    const med = [...vals].sort((p, q) => p - q)[Math.floor(vals.length / 2)];
    L.line(dp, [DX(med), y - spread - 3], [DX(med), y + spread + 3], { stroke: C.ink, width: 1.1 });
    L.text(dp, dx0 - 5, y, `${lab}\n(n = ${vals.length})`, { size: S, anchor: 'end', valign: 'middle', color: col === C.grey ? C.mid : col });
  }
  L.circle(dp, DX(ex.pred), 44, 3.6, { fill: 'none', stroke: C.ink, width: 0.9 });
  L.callout(dp, [DX(ex.pred) + 3, 41], [DX(ex.pred) + 8, 28], `${ex.gene_a}–${ex.gene_b}`, { size: S, anchor: 'start', dot: false });
  L.text(dp, dx0, 22, 'AUROC, SL vs rest: 0.84', { size: S, valign: 'middle', color: C.ink });

  // ------------------------------------------------------------------------------------------
  // e: terminal drift against the number of steps (S = 1), three model sizes
  // ------------------------------------------------------------------------------------------
  const e = F.panel('e', { x: 66, y: 69, w: 58, h: 56 });
  title(e, 'Test-time steps');
  const ex0 = 40, ex1 = 150, ey0 = 120, ey1 = 22;
  const EX = (kk) => ex0 + 8 + (kk - 2) / 10 * (ex1 - ex0 - 16);
  const EY = (v) => ey0 - (Math.log10(v) + 2.3) / 2 * (ey0 - ey1);
  axis(e, ex0, ex1, ey0, ey1);
  for (const kk of d.ttc.k_grid) xtick(e, EX(kk), ey0, String(kk));
  for (const [v, lab] of [[0.01, '0.01'], [0.1, '0.1']]) ytick(e, ex0, EY(v), lab);
  L.text(e, (ex0 + ex1) / 2, ey0 + 19, 'steps K', { size: T, anchor: 'middle', valign: 'middle', color: C.ink });
  L.text(e, 12, (ey0 + ey1) / 2, 'terminal drift', { size: T, anchor: 'middle', valign: 'middle', color: C.ink, rotate: -90 });
  L.line(e, [EX(4), ey0], [EX(4), ey1 + 4], { stroke: C.muted, width: 0.6, dash: '2 2' });
  L.text(e, EX(4) + 3, ey1 + 6, 'trained at K = 4', { size: S, valign: 'middle', color: C.mid });
  for (const [m, col, lab, dy] of [['xs', '#9AA4AF', 'XS', 4], ['m', C.mid, 'M', -3], ['s', C.ink, 'S', 0]]) {
    const pts = d.ttc.drift[m].map((v, i) => [EX(d.ttc.k_grid[i]), EY(v)]);
    L.polyline(e, pts, { stroke: col, width: 1, fill: 'none' });
    for (const q of pts) L.circle(e, q[0], q[1], 1.8, { fill: col, stroke: C.white, width: 0.5 });
    L.text(e, pts[4][0] + 5, pts[4][1] + dy, lab, { size: S, weight: 'bold', valign: 'middle', color: col });
  }

  // ------------------------------------------------------------------------------------------
  // f: cross-species AUROC against steps for S = 1, 4, 8 particles (model S)
  // ------------------------------------------------------------------------------------------
  const f = F.panel('f', { x: 126, y: 69, w: 57, h: 56 });
  title(f, 'Test-time particles');
  const fx0 = 40, fx1 = 150, fy0 = 120, fy1 = 22, flo = 0.674, fhi = 0.686;
  const FX = (kk) => fx0 + 8 + (kk - 2) / 10 * (fx1 - fx0 - 16);
  const FY = (v) => fy0 - (v - flo) / (fhi - flo) * (fy0 - fy1);
  axis(f, fx0, fx1, fy0, fy1);
  for (const kk of d.ttc.k_grid) xtick(f, FX(kk), fy0, String(kk));
  for (const v of [0.676, 0.68, 0.684]) ytick(f, fx0, FY(v), String(v));
  L.text(f, (fx0 + fx1) / 2, fy0 + 19, 'steps K', { size: T, anchor: 'middle', valign: 'middle', color: C.ink });
  L.text(f, 8, (fy0 + fy1) / 2, 'AUROC, cross-species', { size: T, anchor: 'middle', valign: 'middle', color: C.ink, rotate: -90 });
  const sCols = { 1: '#B9C1CA', 4: C.mid, 8: C.ink };
  for (const s of d.ttc.s_grid) {
    const pts = d.ttc.xspecies_auroc_s[String(s)].map((v, i) => [FX(d.ttc.k_grid[i]), FY(v)]);
    L.polyline(f, pts, { stroke: sCols[s], width: 1, fill: 'none' });
    for (const q of pts) L.circle(f, q[0], q[1], 1.7, { fill: sCols[s], stroke: C.white, width: 0.4 });
  }
  L.text(f, FX(12), FY(0.6831) - 9, 'S = 1, 4, 8\n(overlapping)', { size: S, anchor: 'end', valign: 'bottom', color: C.ink });
}
