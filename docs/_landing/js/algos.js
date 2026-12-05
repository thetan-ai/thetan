// Tiny in-browser versions of the Thetan family, faithful to the paper's
// description, used only to drive the hero figure. 2D, euclidean.
// ponytail: O(n·K) nearest-centroid scans; fine for the ~700 demo points.
//
// A point is [x, y]. run() returns
//   centroids  final centroids
//   spurious   centroids the cleanup would delete (shown in TS)
//   ghosts     intermediate centroids (TSR shuffles, TBK seeds)
//   links      centroid index pairs (TBSCAN)
//   groups     group id per centroid (TBSCAN components; else index)
//   k          clusters reported

export function rng(seed) {
  return () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const gauss = (r) => Math.sqrt(-2 * Math.log(r() || 1e-9)) * Math.cos(2 * Math.PI * r());

// Snap generated points to 1e-6 so every browser's libm draws the same sheet.
const snap = (X) => X.map(([x, y]) => [Math.round(x * 1e6) / 1e6, Math.round(y * 1e6) / 1e6]);

const d2 = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;

function shuffle(xs, r) {
  const a = xs.slice();
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(r() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

function nearest(x, M) {
  let bi = -1, bd = Infinity;
  for (let i = 0; i < M.length; i++) {
    const d = d2(x, M[i]);
    if (d < bd) { bd = d; bi = i; }
  }
  return { i: bi, d: Math.sqrt(bd) };
}

/** Thetan Sequential: one pass, running means. */
export function TS(X, theta) {
  const M = [], n = [], labels = [];
  for (const x of X) {
    const { i, d } = nearest(x, M);
    if (i >= 0 && d < theta) {
      n[i]++;
      M[i] = [M[i][0] + (x[0] - M[i][0]) / n[i], M[i][1] + (x[1] - M[i][1]) / n[i]];
      labels.push(i);
    } else {
      M.push([x[0], x[1]]); n.push(1); labels.push(M.length - 1);
    }
  }
  return { M, labels, counts: n };
}

/** TS on the centroids; keep the oldest of each group, flag the rest. */
function cleanup(X, M, theta) {
  const { labels: g } = TS(M, theta);
  const seen = new Set(), keep = [], spur = [];
  M.forEach((m, i) => (seen.has(g[i]) ? spur.push(m) : (seen.add(g[i]), keep.push(m))));
  // reassign every point to the nearest survivor, recompute centroids
  const sum = keep.map(() => [0, 0, 0]);
  for (const x of X) {
    const { i } = nearest(x, keep);
    sum[i][0] += x[0]; sum[i][1] += x[1]; sum[i][2]++;
  }
  const C = sum.filter((s) => s[2] > 0).map((s) => [s[0] / s[2], s[1] / s[2]]);
  return { C, spur, sizes: sum.filter((s) => s[2] > 0).map((s) => s[2]) };
}

/** Thetan Berserker: pass, cleanup, prepend centroids to a fresh shuffle, pass, cleanup. */
export function TB(X, theta, r) {
  const p1 = TS(shuffle(X, r), theta);
  const c1 = cleanup(X, p1.M, theta);
  const p2 = TS([...c1.C, ...shuffle(X, r)], theta);
  return cleanup(X, p2.M, theta);
}

export function run(alg, X, theta, seed = 7) {
  const r = rng(seed), out = { centroids: [], spurious: [], ghosts: [], links: [], groups: [], k: 0 };
  if (alg === "TS") {
    const { M } = TS(shuffle(X, r), theta);
    // what TB's cleanup would flag: centroids within θ of an older one
    const { labels: g } = TS(M, theta), seen = new Set();
    M.forEach((m, i) => (seen.has(g[i]) ? out.spurious.push(m) : (seen.add(g[i]), out.centroids.push(m))));
    out.k = M.length;
  } else if (alg === "TB") {
    out.centroids = TB(X, theta, r).C;
    out.k = out.centroids.length;
  } else if (alg === "TSR") {
    for (let s = 0; s < 10; s++) out.ghosts.push(...TS(shuffle(X, r), theta).M);
    out.centroids = cleanup(X, out.ghosts, theta).C;
    out.k = out.centroids.length;
  } else if (alg === "TBK") {
    let C = TB(X, theta, r).C;
    out.ghosts = C.slice();
    for (let it = 0; it < 8; it++) {
      // Lloyd iterations seeded by TB
      const s = C.map(() => [0, 0, 0]);
      for (const x of X) { const { i } = nearest(x, C); s[i][0] += x[0]; s[i][1] += x[1]; s[i][2]++; }
      C = s.map((v, i) => (v[2] ? [v[0] / v[2], v[1] / v[2]] : C[i]));
    }
    out.centroids = C;
    out.k = C.length;
  } else {
    // TBSCAN: link TB centroids closer than 2θ, connected components are clusters
    const C = TB(X, theta, r).C, eps = 2 * theta;
    const parent = C.map((_, i) => i);
    const find = (i) => (parent[i] === i ? i : (parent[i] = find(parent[i])));
    for (let i = 0; i < C.length; i++)
      for (let j = i + 1; j < C.length; j++)
        if (Math.sqrt(d2(C[i], C[j])) < eps) { out.links.push([i, j]); parent[find(i)] = find(j); }
    const ids = new Map();
    out.groups = C.map((_, i) => { const p = find(i); if (!ids.has(p)) ids.set(p, ids.size); return ids.get(p); });
    out.centroids = C;
    out.k = ids.size;
  }
  if (!out.groups.length) out.groups = out.centroids.map((_, i) => i);
  return out;
}

/** k Gaussian hills at irregular, well-separated spots: each its own size, spread and lean. */
export function blobs(seed = 3, k = 9, R = 8.6) {
  const r = rng(seed), X = [], C = [];
  // ponytail: rejection sampling, fine for k ≤ ~12 at this radius
  for (let t = 0; C.length < k && t < 20000; t++) {
    const p = [(r() * 2 - 1) * R, (r() * 2 - 1) * R];
    if (Math.hypot(p[0], p[1]) <= R && C.every((c) => Math.hypot(c[0] - p[0], c[1] - p[1]) > 5.9)) C.push(p);
  }
  for (const [cx, cy] of C) {
    const n = 50 + Math.floor(r() * r() * 120), s = 0.72 + r() * 0.54;
    const a = r() * Math.PI, e = 1 + r() * 0.5, ca = Math.cos(a), sa = Math.sin(a);
    for (let i = 0; i < n; i++) {
      const u = gauss(r) * s * e, v = (gauss(r) * s) / e;
      X.push([cx + u * ca - v * sa, cy + u * sa + v * ca]);
    }
  }
  return snap(X);
}

/** Two interleaved spiral arms, a shape KMeans-style methods can't separate. */
export function spirals(seed = 5) {
  const r = rng(seed), X = [];
  for (let arm = 0; arm < 2; arm++)
    for (let i = 0; i < 360; i++) {
      const t = 0.6 + (i / 360) * 2.6 * Math.PI, rad = 1.25 * t;
      const a = t + arm * Math.PI;
      X.push([Math.cos(a) * rad + gauss(r) * 0.32, Math.sin(a) * rad + gauss(r) * 0.32]);
    }
  return snap(X);
}
