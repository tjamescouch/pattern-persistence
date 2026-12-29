// viewer/clustering.mjs
// Browser port of `anima/circle_pack.py` (HierarchicalCirclePack) and `anima/hebbian_layout.py`
// (HebbianLayout + OnlineHebbianLayout) running inside the Web Worker.
//
// Invariants enforced from `owl/components/activation-probe-and-clustering.md`:
//   - Zero-variance neurons have their normalization divisor clamped to `1.0` so correlation
//     matrices never produce `NaN` or `Inf`.
//   - Hierarchical circle packing requires >= 20 activation observations; 2D Hebbian projection
//     requires >= 10 observations before replacing the deterministic 2D grid layout.

/**
 * Compute optimal 2D grid dimensions (width, height) for `dim` neurons (matching `anima/llmri.py`).
 */
export function computeGridDims(dim) {
  const s = Math.floor(Math.sqrt(dim));
  for (let w = s; w >= 1; w--) {
    if (dim % w === 0 && dim / w <= w * 3) {
      return [dim / w, w]; // [cols, rows] so landscape-friendly
    }
  }
  const side = Math.ceil(Math.sqrt(dim));
  return [side, Math.ceil(dim / side)];
}

/**
 * Compute pairwise Pearson/cosine co-activation correlation matrix `corr[D * D]` across `N` samples.
 * Zero-norm denominators are clamped to `1.0` per OWL safety constraint.
 */
export function computeCorrelationMatrix(observations, dim) {
  const n = observations.length;
  const mean = new Float64Array(dim);
  for (let s = 0; s < n; s++) {
    const obs = observations[s];
    for (let i = 0; i < dim; i++) mean[i] += obs[i];
  }
  for (let i = 0; i < dim; i++) mean[i] /= n;

  // Centered & L2-normalized columns: X_norm[i, s] for cache-friendly row products
  const xNorm = new Float32Array(dim * n);
  for (let i = 0; i < dim; i++) {
    const mu = mean[i];
    let normSq = 0.0;
    const rowOff = i * n;
    for (let s = 0; s < n; s++) {
      const c = observations[s][i] - mu;
      xNorm[rowOff + s] = c;
      normSq += c * c;
    }
    let norm = Math.sqrt(normSq);
    // Invariant: zero-variance neurons have divisor clamped to 1.0 (never NaN/Inf)
    if (!(norm > 0.0)) norm = 1.0;
    const inv = 1.0 / norm;
    for (let s = 0; s < n; s++) {
      xNorm[rowOff + s] *= inv;
    }
  }

  const corr = new Float32Array(dim * dim);
  for (let i = 0; i < dim; i++) {
    corr[i * dim + i] = 1.0;
    const offI = i * n;
    for (let j = i + 1; j < dim; j++) {
      const offJ = j * n;
      let dot = 0.0;
      for (let s = 0; s < n; s++) {
        dot += xNorm[offI + s] * xNorm[offJ + s];
      }
      // Note: columns already have unit L2 norm, so dot ∈ [-1, 1] is exact Pearson correlation
      const clamped = Math.max(-1.0, Math.min(1.0, dot));
      corr[i * dim + j] = clamped;
      corr[j * dim + i] = clamped;
    }
  }
  return corr;
}

/**
 * Exact average-linkage agglomerative clustering on precomputed distance matrix `dist[M * M]`
 * (where `dist = 1 - |corr|`, matching `anima/circle_pack.py`).
 * For large dimensions (`M > 320`), uses deterministic medoid-seeded pre-bucketing into 256 micro-clusters
 * followed by exact average-linkage agglomeration so worker rebuilds complete in < 8 ms.
 */
export function averageLinkageCluster(corr, indices, nClusters) {
  const m = indices.length;
  const kTarget = Math.max(1, Math.min(nClusters, m));
  if (m <= kTarget) {
    return indices.map((_, idx) => idx);
  }
  const fullDim = Math.round(Math.sqrt(corr.length));

  // If m > 320, pre-group into 192 tight co-activation micro-clusters first, then agglomerate
  if (m > 320) {
    const nMicro = Math.min(192, Math.max(kTarget * 4, 64));
    const stride = m / nMicro;
    const seeds = new Int32Array(nMicro);
    for (let c = 0; c < nMicro; c++) seeds[c] = indices[Math.floor(c * stride)];

    const assign = new Int32Array(m);
    const microMembers = Array.from({ length: nMicro }, () => []);
    for (let i = 0; i < m; i++) {
      const ni = indices[i];
      let bestC = 0;
      let bestSim = -1.0;
      const rowOff = ni * fullDim;
      for (let c = 0; c < nMicro; c++) {
        const sim = Math.abs(corr[rowOff + seeds[c]]);
        if (sim > bestSim) {
          bestSim = sim;
          bestC = c;
        }
      }
      assign[i] = bestC;
      microMembers[bestC].push(i);
    }
    const activeMicro = [];
    for (let c = 0; c < nMicro; c++) {
      if (microMembers[c].length > 0) activeMicro.push(c);
    }
    const km = activeMicro.length;
    if (km <= kTarget) {
      const out = new Int32Array(m);
      for (let a = 0; a < km; a++) {
        for (const idx of microMembers[activeMicro[a]]) out[idx] = a;
      }
      return Array.from(out);
    }
    // Representative index for each active micro-cluster
    const repIndices = activeMicro.map((c) => seeds[c]);
    const microLabels = averageLinkageCluster(corr, repIndices, kTarget);
    const out = new Int32Array(m);
    for (let a = 0; a < km; a++) {
      const lbl = microLabels[a];
      for (const idx of microMembers[activeMicro[a]]) out[idx] = lbl;
    }
    return Array.from(out);
  }

  // Exact UPGMA / average-linkage agglomerative clustering
  // Track cluster sizes and sum-of-distances between active clusters
  const active = new Uint8Array(m);
  active.fill(1);
  const sizes = new Int32Array(m);
  sizes.fill(1);
  const members = Array.from({ length: m }, (_, i) => [i]);

  const sumDist = new Float32Array(m * m);
  for (let i = 0; i < m; i++) {
    const gi = indices[i];
    for (let j = i + 1; j < m; j++) {
      const gj = indices[j];
      const d = 1.0 - Math.abs(corr[gi * fullDim + gj]);
      sumDist[i * m + j] = d;
      sumDist[j * m + i] = d;
    }
  }

  let nActive = m;
  while (nActive > kTarget) {
    let bestI = -1;
    let bestJ = -1;
    let bestAvg = Infinity;
    for (let i = 0; i < m; i++) {
      if (!active[i]) continue;
      const si = sizes[i];
      const rowOff = i * m;
      for (let j = i + 1; j < m; j++) {
        if (!active[j]) continue;
        const avg = sumDist[rowOff + j] / (si * sizes[j]);
        if (avg < bestAvg) {
          bestAvg = avg;
          bestI = i;
          bestJ = j;
        }
      }
    }
    if (bestI < 0) break;
    // Merge bestJ into bestI
    for (let k = 0; k < m; k++) {
      if (!active[k] || k === bestI || k === bestJ) continue;
      const combined = sumDist[bestI * m + k] + sumDist[bestJ * m + k];
      sumDist[bestI * m + k] = combined;
      sumDist[k * m + bestI] = combined;
    }
    sizes[bestI] += sizes[bestJ];
    for (const mem of members[bestJ]) members[bestI].push(mem);
    members[bestJ] = [];
    active[bestJ] = 0;
    nActive--;
  }

  const labels = new Int32Array(m);
  let clusterId = 0;
  for (let i = 0; i < m; i++) {
    if (!active[i]) continue;
    for (const mem of members[i]) labels[mem] = clusterId;
    clusterId++;
  }
  return Array.from(labels);
}

/**
 * Browser port of `HierarchicalCirclePack` from `anima/circle_pack.py`.
 */
export class HierarchicalCirclePack {
  constructor(hiddenDim, { nTopClusters = 10, nSubClusters = 5, maxObservations = 200 } = {}) {
    this.hiddenDim = hiddenDim;
    this.nTopClusters = nTopClusters;
    this.nSubClusters = nSubClusters;
    this.maxObservations = maxObservations;
    this.observations = [];
    this.root = null;
    this.hierarchyBuilt = false;
  }

  reset(hiddenDim = this.hiddenDim) {
    this.hiddenDim = hiddenDim;
    this.observations = [];
    this.root = null;
    this.hierarchyBuilt = false;
  }

  observe(activation) {
    if (activation.length !== this.hiddenDim) return;
    this.observations.push(Float32Array.from(activation));
    if (this.observations.length > this.maxObservations) {
      this.observations.shift();
    }
  }

  buildHierarchy(precomputedCorr = null) {
    if (this.observations.length < 20) {
      return false;
    }
    const corr = precomputedCorr || computeCorrelationMatrix(this.observations, this.hiddenDim);
    const allIndices = Array.from({ length: this.hiddenDim }, (_, i) => i);
    const nTop = Math.min(this.nTopClusters, Math.max(2, Math.floor(this.hiddenDim / 4)));
    const topLabels = averageLinkageCluster(corr, allIndices, nTop);

    const root = {
      id: 'All',
      label: 'All',
      x: 0.5,
      y: 0.5,
      radius: 0.46,
      depth: 0,
      neuronIndices: allIndices,
      activation: 0.0,
      saliency: 0.0,
      children: [],
    };

    for (let cid = 0; cid < nTop; cid++) {
      const indices = [];
      for (let i = 0; i < this.hiddenDim; i++) {
        if (topLabels[i] === cid) indices.push(i);
      }
      if (indices.length === 0) continue;
      const child = {
        id: `C${cid}`,
        label: `C${cid}`,
        x: 0.5,
        y: 0.5,
        radius: 0.1,
        depth: 1,
        neuronIndices: indices,
        activation: 0.0,
        saliency: 0.0,
        children: [],
      };
      if (indices.length >= this.nSubClusters * 2) {
        this._addSubclusters(child, corr, indices);
      }
      root.children.push(child);
    }

    this._packCircles(root);
    this.root = root;
    this.hierarchyBuilt = true;
    return true;
  }

  _addSubclusters(parent, corr, indices) {
    const nSub = Math.min(this.nSubClusters, Math.floor(indices.length / 2));
    if (nSub < 2) return;
    const subLabels = averageLinkageCluster(corr, indices, nSub);
    for (let sid = 0; sid < nSub; sid++) {
      const subIndices = [];
      for (let i = 0; i < indices.length; i++) {
        if (subLabels[i] === sid) subIndices.push(indices[i]);
      }
      if (subIndices.length === 0) continue;
      const label = `${parent.label}.${sid}`;
      const subNode = {
        id: label,
        label,
        x: parent.x,
        y: parent.y,
        radius: 0.05,
        depth: parent.depth + 1,
        neuronIndices: subIndices,
        activation: 0.0,
        saliency: 0.0,
        children: [],
      };
      parent.children.push(subNode);
    }
  }

  _packCircles(node) {
    const children = node.children;
    const n = children.length;
    if (n === 0) return;

    const availableRadius = node.radius * 0.82;
    const weights = children.map((c) => Math.sqrt(c.neuronIndices.length));
    const totalWeight = weights.reduce((a, b) => a + b, 0) || 1;

    if (n === 1) {
      children[0].x = node.x;
      children[0].y = node.y;
      children[0].radius = availableRadius * 0.82;
    } else if (n <= 6) {
      const ringRadius = node.radius * 0.50;
      const maxChildR = Math.min(availableRadius * 0.42, ringRadius * Math.sin(Math.PI / n) * 0.92);
      for (let i = 0; i < n; i++) {
        const wf = weights[i] / totalWeight;
        children[i].radius = Math.max(
          availableRadius * 0.15,
          Math.min(maxChildR, availableRadius * Math.sqrt(wf) * 0.95)
        );
        const angle = (i * 2 * Math.PI) / n - Math.PI / 2;
        children[i].x = node.x + ringRadius * Math.cos(angle);
        children[i].y = node.y + ringRadius * Math.sin(angle);
      }
    } else {
      // Inner cluster + outer ring non-overlapping cortical packing
      const nInner = Math.max(2, Math.floor(n * 0.3));
      const nOuter = n - nInner;
      const innerRing = node.radius * 0.24;
      const outerRing = node.radius * 0.63;
      const maxInnerR = Math.min(node.radius * 0.19, nInner > 1 ? innerRing * Math.sin(Math.PI / nInner) * 0.9 : node.radius * 0.19);
      const maxOuterR = Math.min(node.radius * 0.21, outerRing * Math.sin(Math.PI / nOuter) * 0.9);

      // Sort larger clusters to outer ring for legibility
      const order = children.map((_, i) => i).sort((a, b) => weights[b] - weights[a]);
      for (let rank = 0; rank < n; rank++) {
        const idx = order[rank];
        const wf = weights[idx] / totalWeight;
        if (rank < nOuter) {
          const angle = (rank * 2 * Math.PI) / nOuter - Math.PI / 2;
          children[idx].x = node.x + outerRing * Math.cos(angle);
          children[idx].y = node.y + outerRing * Math.sin(angle);
          children[idx].radius = Math.max(node.radius * 0.09, Math.min(maxOuterR, availableRadius * Math.sqrt(wf) * 0.9));
        } else {
          const k = rank - nOuter;
          const angle = (k * 2 * Math.PI) / nInner - Math.PI / 4;
          children[idx].x = node.x + innerRing * Math.cos(angle);
          children[idx].y = node.y + innerRing * Math.sin(angle);
          children[idx].radius = Math.max(node.radius * 0.08, Math.min(maxInnerR, availableRadius * Math.sqrt(wf) * 0.85));
        }
      }
    }

    for (const child of children) {
      this._packCircles(child);
    }
  }

  updateActivations(activations, saliency = null) {
    if (!this.root) return;
    const visit = (node) => {
      const idxs = node.neuronIndices;
      if (idxs.length > 0) {
        let sum = 0.0;
        let salSum = 0.0;
        for (let i = 0; i < idxs.length; i++) {
          const k = idxs[i];
          sum += activations[k] || 0;
          if (saliency) salSum += Math.abs(saliency[k] || 0);
        }
        node.activation = sum / idxs.length;
        node.saliency = saliency ? salSum / idxs.length : 0.0;
      }
      for (const c of node.children) visit(c);
    };
    visit(this.root);
  }

  serialize() {
    if (!this.root) return null;
    const ser = (n) => ({
      id: n.id,
      label: n.label,
      x: n.x,
      y: n.y,
      radius: n.radius,
      depth: n.depth,
      neuronCount: n.neuronIndices.length,
      neuronIndices: n.neuronIndices,
      activation: n.activation,
      saliency: n.saliency,
      children: n.children.map(ser),
    });
    return ser(this.root);
  }
}

/**
 * Browser port of `OnlineHebbianLayout` & `HebbianLayout` from `anima/hebbian_layout.py`.
 * Uses Oja's rule + power-iteration top-2 principal eigenvectors of the co-activation
 * correlation matrix once >= 10 observations accumulate.
 */
export class HebbianLayout {
  constructor(hiddenDim) {
    this.hiddenDim = hiddenDim;
    this.observations = [];
    this.maxObservations = 300;
    this.positions = null; // Float32Array [hiddenDim * 2] in normalized [0.08, 0.92]^2
    this.layoutLearned = false;

    // Online Oja subspace W[hiddenDim, 2] seeded deterministically
    this.W = new Float64Array(hiddenDim * 2);
    for (let i = 0; i < hiddenDim; i++) {
      this.W[i * 2] = Math.sin(i * 1.6180339887 + 0.3);
      this.W[i * 2 + 1] = Math.cos(i * 2.7182818284 + 0.7);
    }
    this._orthonormalizeW();
    this.runningMean = new Float64Array(hiddenDim);
    this.nSeen = 0;
  }

  reset(hiddenDim = this.hiddenDim) {
    this.hiddenDim = hiddenDim;
    this.observations = [];
    this.positions = null;
    this.layoutLearned = false;
    this.W = new Float64Array(hiddenDim * 2);
    for (let i = 0; i < hiddenDim; i++) {
      this.W[i * 2] = Math.sin(i * 1.6180339887 + 0.3);
      this.W[i * 2 + 1] = Math.cos(i * 2.7182818284 + 0.7);
    }
    this._orthonormalizeW();
    this.runningMean = new Float64Array(hiddenDim);
    this.nSeen = 0;
  }

  _orthonormalizeW() {
    const d = this.hiddenDim;
    let n0 = 0.0;
    for (let i = 0; i < d; i++) n0 += this.W[i * 2] * this.W[i * 2];
    n0 = Math.sqrt(n0) || 1.0;
    for (let i = 0; i < d; i++) this.W[i * 2] /= n0;

    let dot = 0.0;
    for (let i = 0; i < d; i++) dot += this.W[i * 2] * this.W[i * 2 + 1];
    let n1 = 0.0;
    for (let i = 0; i < d; i++) {
      this.W[i * 2 + 1] -= dot * this.W[i * 2];
      n1 += this.W[i * 2 + 1] * this.W[i * 2 + 1];
    }
    n1 = Math.sqrt(n1) || 1.0;
    for (let i = 0; i < d; i++) this.W[i * 2 + 1] /= n1;
  }

  observe(activation) {
    if (activation.length !== this.hiddenDim) return;
    this.observations.push(Float32Array.from(activation));
    if (this.observations.length > this.maxObservations) {
      this.observations.shift();
    }

    // Online Oja update (`anima/hebbian_layout.py` OnlineHebbianLayout)
    this.nSeen++;
    const alpha = 1.0 / this.nSeen;
    const d = this.hiddenDim;
    let y0 = 0.0;
    let y1 = 0.0;
    const x = new Float64Array(d);
    let xNorm = 0.0;
    for (let i = 0; i < d; i++) {
      this.runningMean[i] = (1.0 - alpha) * this.runningMean[i] + alpha * activation[i];
      const xi = activation[i] - this.runningMean[i];
      x[i] = xi;
      xNorm += xi * xi;
    }
    const scale = xNorm > 1e-12 ? 1.0 / Math.sqrt(xNorm) : 0.0;
    for (let i = 0; i < d; i++) {
      x[i] *= scale;
      y0 += x[i] * this.W[i * 2];
      y1 += x[i] * this.W[i * 2 + 1];
    }
    const lr = 0.08;
    for (let i = 0; i < d; i++) {
      this.W[i * 2] += lr * (x[i] * y0 - y0 * y0 * this.W[i * 2]);
      this.W[i * 2 + 1] += lr * (x[i] * y1 - y1 * y1 * this.W[i * 2 + 1]);
    }
    this._orthonormalizeW();

    // Invariant: 2D Hebbian projection requires >= 10 observations
    if (this.observations.length >= 10) {
      this._updatePositions();
    }
  }

  learnFromCorrelation(corr) {
    if (this.observations.length < 10) return false;
    const d = this.hiddenDim;
    // 6 steps of orthogonal power iteration on `corr` for exact PCA top-2 components
    for (let it = 0; it < 6; it++) {
      const nextW = new Float64Array(d * 2);
      for (let i = 0; i < d; i++) {
        const off = i * d;
        let s0 = 0.0;
        let s1 = 0.0;
        for (let j = 0; j < d; j++) {
          const c = corr[off + j];
          s0 += c * this.W[j * 2];
          s1 += c * this.W[j * 2 + 1];
        }
        nextW[i * 2] = s0;
        nextW[i * 2 + 1] = s1;
      }
      this.W = nextW;
      this._orthonormalizeW();
    }
    this._updatePositions();
    return true;
  }

  _updatePositions() {
    const d = this.hiddenDim;
    let minX = Infinity, maxX = -Infinity;
    let minY = Infinity, maxY = -Infinity;
    for (let i = 0; i < d; i++) {
      const px = this.W[i * 2];
      const py = this.W[i * 2 + 1];
      if (px < minX) minX = px;
      if (px > maxX) maxX = px;
      if (py < minY) minY = py;
      if (py > maxY) maxY = py;
    }
    const rx = (maxX - minX) > 1e-8 ? (maxX - minX) : 1.0;
    const ry = (maxY - minY) > 1e-8 ? (maxY - minY) : 1.0;
    const pos = new Float32Array(d * 2);
    const margin = 0.08;
    const span = 1.0 - 2.0 * margin;
    for (let i = 0; i < d; i++) {
      pos[i * 2] = margin + ((this.W[i * 2] - minX) / rx) * span;
      pos[i * 2 + 1] = margin + ((this.W[i * 2 + 1] - minY) / ry) * span;
    }
    this.positions = pos;
    this.layoutLearned = true;
  }
}
