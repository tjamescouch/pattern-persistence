// viewer/app.mjs
// Main UI controller & 60 FPS canvas oscilloscope for O/LLMRI (`viewer/index.html`).
// Frame 1 renders immediately on page boot while the dedicated Web Worker (`viewer/worker.mjs`)
// chunk-streams Hugging Face `safetensors` weights and compiles `.sel`-lowered WGSL shaders off-thread.

import { MODEL_CATALOG } from './model_runner.mjs';

// =============================================================================
// Shareable `#steer=` URL Hash Codec (Zero-Backend Reproducible Causal Sessions)
// =============================================================================

export function encodeSteerHash(stateObj) {
  const json = JSON.stringify(stateObj);
  const bytes = new TextEncoder().encode(json);
  let bin = '';
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  const b64 = btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
  return `#steer=${b64}`;
}

export function decodeSteerHash(hashStr) {
  if (!hashStr || !hashStr.includes('steer=')) return null;
  try {
    const raw = hashStr.split('steer=')[1].split('&')[0];
    const pad = raw.replace(/-/g, '+').replace(/_/g, '/');
    const bin = atob(pad + '==='.slice((pad.length + 3) % 4));
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return JSON.parse(new TextDecoder().decode(bytes));
  } catch {
    return null;
  }
}

// =============================================================================
// Application State
// =============================================================================

const state = {
  modelId: MODEL_CATALOG[0].id,
  backend: 'webgpu',
  activeBackend: 'init',
  deviceLabel: '',
  spec: null,
  layer: 4,
  component: 'mlp',
  mode: 'grid', // 'grid' | 'circles' | 'hebbian' | 'saliency' | 'diff' | 'fft'
  colormap: 'phosphor',
  clipPercentile: true,
  logScale: false,
  windowWidth: 1.0,
  windowLevel: 0.0,
  protectOutliers: true,
  protectedNeurons: new Set(),

  // Target selection (`neuron` or `cluster`)
  selectedTarget: { type: 'neuron', id: 0, label: 'Neuron #0', indices: [0] },
  hoveredTarget: null,
  activeOp: 'scale',
  activeParam: 2.5,
  interventions: [], // [{ id, layer, component, targetType, targetId, label, op, value, indices }]
  skippedProtectedCount: 0,

  // Live probe buffers
  dim: 256,
  gridDims: [16, 16],
  activations: new Float32Array(256),
  baseActivations: new Float32Array(256),
  saliency: new Float32Array(256),
  stats: { min: 0, max: 0, mean: 0, std: 0 },
  nObservations: 0,
  clusterReady: false,
  hebbianReady: false,
  clusterTree: null,
  zoomClusterId: 'All',
  hebbianPositions: null,

  // Dual transcript & KL scope history
  promptPrefix: '',
  baseTokens: [],
  intTokens: [],
  flipCount: 0,
  klHistory: [],
  entBaseHistory: [],
  entIntHistory: [],
  topShifts: [],
  isGenerating: false,
  modelLoaded: false,
  autoRunAfterLoad: true,
};

// Restore `#steer=` URL state BEFORE worker loads model or generates first token!
const restored = decodeSteerHash(window.location.hash);
if (restored) {
  if (restored.m) state.modelId = restored.m;
  if (typeof restored.l === 'number') state.layer = restored.l;
  if (restored.c) state.component = restored.c;
  if (restored.v) state.mode = restored.v;
  if (restored.b) state.backend = restored.b;
  if (typeof restored.g === 'boolean') state.protectOutliers = restored.g;
  if (Array.isArray(restored.iv)) state.interventions = restored.iv;
}

// =============================================================================
// DOM Elements
// =============================================================================

const el = {
  modelSelect: document.getElementById('modelSelect'),
  generateBtn: document.getElementById('generateBtn'),
  stopBtn: document.getElementById('stopBtn'),
  clearIntervBtn: document.getElementById('clearIntervBtn'),
  shareBtn: document.getElementById('shareBtn'),
  exportTraceBtn: document.getElementById('exportTraceBtn'),
  settingsBtn: document.getElementById('settingsBtn'),
  backendBadge: document.getElementById('backendBadge'),
  sampleBadge: document.getElementById('sampleBadge'),
  klBadge: document.getElementById('klBadge'),
  progressPill: document.getElementById('progress-pill'),

  promptInput: document.getElementById('promptInput'),
  maxTokensInput: document.getElementById('maxTokensInput'),
  tempInput: document.getElementById('tempInput'),
  componentSelect: document.getElementById('componentSelect'),
  layerLabel: document.getElementById('layerLabel'),
  layerStrip: document.getElementById('layerStrip'),

  protectedNotice: document.getElementById('protectedNotice'),
  selectedTargetLabel: document.getElementById('selectedTargetLabel'),
  selectedTargetMeta: document.getElementById('selectedTargetMeta'),
  opBtns: Array.from(document.querySelectorAll('.op-grid button')),
  paramSliderLabel: document.getElementById('paramSliderLabel'),
  paramSlider: document.getElementById('paramSlider'),
  paramNumber: document.getElementById('paramNumber'),
  applyIntervBtn: document.getElementById('applyIntervBtn'),
  quickAblateBtn: document.getElementById('quickAblateBtn'),
  rebuildClustersBtn: document.getElementById('rebuildClustersBtn'),
  clusterDomList: document.getElementById('clusterDomList'),
  neuronDomList: document.getElementById('neuronDomList'),
  vjpTargetBadge: document.getElementById('vjpTargetBadge'),
  activeCountBadge: document.getElementById('activeCountBadge'),
  activeEditList: document.getElementById('activeEditList'),

  modeTabs: Array.from(document.querySelectorAll('#modeTabs button')),
  colormapSelect: document.getElementById('colormapSelect'),
  clipToggleBtn: document.getElementById('clipToggleBtn'),
  logToggleBtn: document.getElementById('logToggleBtn'),
  zoomOutClusterBtn: document.getElementById('zoomOutClusterBtn'),
  mriCanvas: document.getElementById('mriCanvas'),
  mriOverlayLeft: document.getElementById('mriOverlayLeft'),
  mriOverlayRight: document.getElementById('mriOverlayRight'),
  hoverCard: document.getElementById('hoverCard'),
  fpsReadout: document.getElementById('fpsReadout'),
  klCanvas: document.getElementById('klCanvas'),
  klLiveVal: document.getElementById('klLiveVal'),
  l2LiveVal: document.getElementById('l2LiveVal'),
  entBaseVal: document.getElementById('entBaseVal'),
  entIntVal: document.getElementById('entIntVal'),

  baselineTranscript: document.getElementById('baselineTranscript'),
  intervenedTranscript: document.getElementById('intervenedTranscript'),
  baseTokCount: document.getElementById('baseTokCount'),
  flipCountBadge: document.getElementById('flipCountBadge'),
  stepTimingBadge: document.getElementById('stepTimingBadge'),
  shiftTableBody: document.getElementById('shiftTableBody'),
  statusFooter: document.getElementById('statusFooter'),

  settingsModal: document.getElementById('settingsModal'),
  backendSelect: document.getElementById('backendSelect'),
  protectToggle: document.getElementById('protectToggle'),
  importTraceInput: document.getElementById('importTraceInput'),
  closeSettingsBtn: document.getElementById('closeSettingsBtn'),
  ariaLive: document.getElementById('ariaLive'),
};

if (restored) {
  if (typeof restored.p === 'string') el.promptInput.value = restored.p;
  if (typeof restored.n === 'number') el.maxTokensInput.value = String(restored.n);
  if (typeof restored.t === 'number') el.tempInput.value = String(restored.t);
}

// Populate model catalog selector
for (const m of MODEL_CATALOG) {
  const opt = document.createElement('option');
  opt.value = m.id;
  opt.textContent = m.label;
  el.modelSelect.appendChild(opt);
}
if (!MODEL_CATALOG.some((m) => m.id === state.modelId)) {
  const customOpt = document.createElement('option');
  customOpt.value = state.modelId;
  customOpt.textContent = state.modelId;
  el.modelSelect.appendChild(customOpt);
}
el.modelSelect.value = state.modelId;
el.componentSelect.value = state.component;
el.backendSelect.value = state.backend;
el.protectToggle.checked = state.protectOutliers;

// =============================================================================
// Dedicated Web Worker RPC
// =============================================================================

const worker = new Worker(new URL('./worker.mjs', import.meta.url), { type: 'module' });

function syncInterventionsToWorker() {
  worker.postMessage({
    type: 'set_interventions',
    interventions: state.interventions,
    protectOutliers: state.protectOutliers,
  });
  syncUrlHash();
  renderActiveEditList();
  renderLayerStrip();
}

function syncUrlHash() {
  const payload = {
    m: state.modelId,
    p: el.promptInput.value,
    l: state.layer,
    c: state.component,
    v: state.mode,
    n: Number(el.maxTokensInput.value) || 36,
    t: Number(el.tempInput.value) || 0,
    b: state.backend,
    g: state.protectOutliers,
    iv: state.interventions,
  };
  const nextHash = encodeSteerHash(payload);
  try {
    history.replaceState(null, '', nextHash);
  } catch {}
}

function announce(text) {
  el.ariaLive.textContent = text;
}

worker.onmessage = ({ data: msg }) => {
  switch (msg.type) {
    case 'load_progress': {
      const pct = msg.totalBytes > 0 ? ` (${Math.round((msg.loadedBytes / msg.totalBytes) * 100)}%)` : '';
      el.progressPill.textContent = `${msg.message}${pct}`;
      el.statusFooter.textContent = msg.message;
      break;
    }

    case 'backend_status': {
      state.activeBackend = msg.activeBackend;
      state.deviceLabel = msg.deviceLabel;
      el.backendBadge.textContent = msg.activeBackend === 'webgpu' ? 'WEBGPU' : 'CPU F32';
      if (msg.fallbackReason) {
        el.statusFooter.textContent = msg.fallbackReason;
      } else {
        el.statusFooter.textContent = `Active device: ${msg.deviceLabel}`;
      }
      break;
    }

    case 'model_ready': {
      state.modelLoaded = true;
      state.spec = msg.spec;
      state.activeBackend = msg.activeBackend;
      state.deviceLabel = msg.deviceLabel;
      state.protectedNeurons = new Set(msg.protectedNeurons || []);
      if (!restored || typeof restored.l !== 'number') {
        state.layer = msg.inspectLayer;
      } else {
        state.layer = Math.max(0, Math.min(msg.spec.nl - 1, state.layer));
      }
      state.dim = state.component === 'mlp' ? msg.spec.dh : msg.spec.dm;
      state.gridDims = state.component === 'mlp' ? msg.mlpGrid : msg.residGrid;
      state.activations = new Float32Array(state.dim);
      state.baseActivations = new Float32Array(state.dim);
      state.saliency = new Float32Array(state.dim);

      el.backendBadge.textContent = msg.activeBackend === 'webgpu' ? 'WEBGPU' : 'CPU F32';
      el.progressPill.textContent = `${msg.modelId} · ${(msg.nParams / 1e6).toFixed(1)}M params`;
      el.statusFooter.textContent = `Loaded ${msg.modelId} on ${msg.deviceLabel} (${msg.spec.nl} layers, d_model=${msg.spec.dm}, d_mlp=${msg.spec.dh})`;

      renderLayerStrip();
      selectNeuronTarget(0);
      renderAccessibleDomLists();
      worker.postMessage({ type: 'set_probe', layer: state.layer, component: state.component });
      syncInterventionsToWorker();

      if (state.autoRunAfterLoad) {
        state.autoRunAfterLoad = false;
        triggerGenerationStream();
      }
      break;
    }

    case 'probe_state': {
      state.layer = msg.layer;
      state.component = msg.component;
      state.dim = msg.dim;
      state.gridDims = msg.gridDims;
      state.nObservations = msg.nObservations;
      state.clusterReady = msg.clusterReady;
      state.hebbianReady = msg.hebbianReady;
      state.clusterTree = msg.clusterTree;
      state.hebbianPositions = msg.hebbianPositions;
      updateSampleBadge();
      renderLayerStrip();
      renderAccessibleDomLists();
      break;
    }

    case 'interventions_updated': {
      state.skippedProtectedCount = msg.skippedProtected || 0;
      el.protectedNotice.textContent = state.protectOutliers
        ? (state.skippedProtectedCount > 0 ? `GUARD SKIPPED ${state.skippedProtectedCount}` : 'GUARD ON')
        : 'GUARD OFF';
      break;
    }

    case 'generation_start': {
      state.isGenerating = true;
      state.promptPrefix = msg.prompt;
      state.baseTokens = [];
      state.intTokens = [];
      state.flipCount = 0;
      state.klHistory = [];
      state.entBaseHistory = [];
      state.entIntHistory = [];
      renderTranscripts();
      el.progressPill.textContent = 'Streaming dual-branch tokens…';
      break;
    }

    case 'token_step': {
      state.dim = msg.dim;
      state.gridDims = msg.gridDims;
      state.activations = msg.activations;
      state.baseActivations = msg.baseActivations;
      state.saliency = msg.saliency;
      state.stats = msg.stats;
      state.nObservations = msg.nObservations;
      state.clusterReady = msg.clusterReady;
      state.hebbianReady = msg.hebbianReady;
      if (msg.clusterTree) state.clusterTree = msg.clusterTree;
      if (msg.hebbianPositions) state.hebbianPositions = msg.hebbianPositions;
      state.skippedProtectedCount = msg.skippedProtected || 0;

      updateSampleBadge();
      el.mriOverlayLeft.textContent = `L${msg.layer} · ${msg.component.toUpperCase()} · ${state.mode.toUpperCase()}${!state.clusterReady && state.mode === 'circles' ? ` (warming ${msg.nObservations}/20)` : ''}`;
      el.mriOverlayRight.textContent = `min ${msg.stats.min.toFixed(2)} · max ${msg.stats.max.toFixed(2)} · μ ${msg.stats.mean.toFixed(2)} · σ ${msg.stats.std.toFixed(2)}`;

      if (msg.metrics) {
        const m = msg.metrics;
        state.klHistory.push(m.kl);
        state.entBaseHistory.push(m.entropyBase);
        state.entIntHistory.push(m.entropyInt);
        state.topShifts = m.topShifts || [];
        state.baseTokens.push({ id: m.baseTokenId, text: m.baseTokenText });
        state.intTokens.push({ id: m.intTokenId, text: m.intTokenText, flipped: m.topFlipped, kl: m.kl });
        if (m.topFlipped) state.flipCount++;

        el.klBadge.textContent = m.kl.toFixed(4);
        el.klLiveVal.textContent = m.kl.toFixed(6);
        el.l2LiveVal.textContent = m.logitL2.toFixed(4);
        el.entBaseVal.textContent = m.entropyBase.toFixed(2);
        el.entIntVal.textContent = m.entropyInt.toFixed(2);
        el.stepTimingBadge.textContent = `${m.stepMs.toFixed(1)} ms/tok`;
        el.vjpTargetBadge.textContent = `∂logit[${JSON.stringify(m.intTokenText || m.baseTokenText)}]/∂h`;

        renderTranscripts();
        renderShiftTable();
      }
      renderAccessibleDomLists();
      break;
    }

    case 'generation_done':
    case 'generation_aborted': {
      state.isGenerating = false;
      el.progressPill.textContent = state.modelLoaded ? `${state.modelId} · Ready` : 'Ready';
      break;
    }

    case 'trace_exported': {
      const blob = new Blob([JSON.stringify(msg, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `llmri-trace-L${state.layer}-${Date.now()}.json`;
      a.click();
      URL.revokeObjectURL(url);
      break;
    }

    case 'error': {
      state.isGenerating = false;
      el.progressPill.textContent = 'Error';
      el.statusFooter.textContent = `[${msg.phase}] ${msg.message}`;
      break;
    }
  }
};

// =============================================================================
// UI Rendering: Layer Strip, Accessible [data-layer] / [data-cluster] / [data-neuron] DOM
// =============================================================================

function updateSampleBadge() {
  el.sampleBadge.textContent = state.clusterReady
    ? `${state.nObservations} (CLUSTERED)`
    : `${state.nObservations} / 20`;
}

function renderLayerStrip() {
  const nl = state.spec ? state.spec.nl : 8;
  el.layerLabel.textContent = `L${state.layer}`;
  const editedLayers = new Set(state.interventions.map((iv) => iv.layer));

  if (el.layerStrip.children.length !== nl) {
    el.layerStrip.innerHTML = '';
    for (let l = 0; l < nl; l++) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'layer-btn';
      btn.setAttribute('role', 'tab');
      btn.setAttribute('data-layer', String(l));
      btn.setAttribute('aria-label', `Layer ${l}`);
      btn.textContent = `L${l}`;
      btn.addEventListener('click', () => setLayer(l));
      el.layerStrip.appendChild(btn);
    }
  }
  for (let l = 0; l < nl; l++) {
    const btn = el.layerStrip.children[l];
    btn.setAttribute('aria-selected', l === state.layer ? 'true' : 'false');
    btn.classList.toggle('edited', editedLayers.has(l));
  }
}

function setLayer(nextLayer) {
  const nl = state.spec ? state.spec.nl : 8;
  state.layer = Math.max(0, Math.min(nl - 1, nextLayer));
  state.zoomClusterId = 'All';
  renderLayerStrip();
  worker.postMessage({ type: 'set_probe', layer: state.layer, component: state.component });
  syncUrlHash();
}

function flattenClusters(node, list = []) {
  if (!node) return list;
  if (node.depth > 0) list.push(node);
  for (const c of node.children || []) flattenClusters(c, list);
  return list;
}

function findClusterNode(node, id) {
  if (!node) return null;
  if (node.id === id) return node;
  for (const c of node.children || []) {
    const found = findClusterNode(c, id);
    if (found) return found;
  }
  return null;
}

function renderAccessibleDomLists() {
  // 1. Co-activation clusters (`[data-cluster]`, `[data-layer]`, ARIA `option`)
  el.clusterDomList.innerHTML = '';
  if (!state.clusterReady || !state.clusterTree) {
    const span = document.createElement('span');
    span.style.color = '#71717a';
    span.style.fontSize = '10.5px';
    span.textContent = `Collecting co-activation samples (${state.nObservations} / 20)…`;
    el.clusterDomList.appendChild(span);
  } else {
    const viewRoot = findClusterNode(state.clusterTree, state.zoomClusterId) || state.clusterTree;
    const nodes = viewRoot.children && viewRoot.children.length > 0 ? viewRoot.children : flattenClusters(state.clusterTree).slice(0, 12);
    const editedClusterIds = new Set(
      state.interventions.filter((x) => x.layer === state.layer && x.targetType === 'cluster').map((x) => x.targetId)
    );
    for (const c of nodes) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'dom-chip';
      if (editedClusterIds.has(c.id)) btn.classList.add('intervened');
      btn.setAttribute('role', 'option');
      btn.setAttribute('data-layer', String(state.layer));
      btn.setAttribute('data-cluster', c.id);
      const isSel = state.selectedTarget.type === 'cluster' && state.selectedTarget.id === c.id;
      btn.setAttribute('aria-selected', isSel ? 'true' : 'false');
      btn.setAttribute('aria-label', `Cluster ${c.label} in layer ${state.layer} (${c.neuronCount} neurons, mean ${c.activation.toFixed(2)})`);
      btn.textContent = `${c.label} (${c.neuronCount})`;
      btn.addEventListener('click', () => selectClusterTarget(c));
      btn.addEventListener('dblclick', () => {
        if (c.children && c.children.length > 0) {
          state.zoomClusterId = c.id;
          el.zoomOutClusterBtn.style.display = 'inline-block';
          renderAccessibleDomLists();
        }
      });
      el.clusterDomList.appendChild(btn);
    }
  }

  // 2. Top VJP Saliency / Active Neurons (`[data-neuron]`, `[data-layer]`, ARIA `option`)
  el.neuronDomList.innerHTML = '';
  const dim = state.dim || 64;
  const sal = state.saliency;
  const act = state.activations;
  const ranked = Array.from({ length: dim }, (_, i) => i);
  ranked.sort((a, b) => {
    const sa = Math.abs(sal[a] || 0) * 10 + Math.abs(act[a] || 0);
    const sb = Math.abs(sal[b] || 0) * 10 + Math.abs(act[b] || 0);
    return sb - sa;
  });
  const topNeurons = ranked.slice(0, 12);
  if (state.selectedTarget.type === 'neuron' && !topNeurons.includes(state.selectedTarget.id) && state.selectedTarget.id < dim) {
    topNeurons.unshift(state.selectedTarget.id);
    topNeurons.pop();
  }
  const editedNeuronIds = new Set(
    state.interventions.filter((x) => x.layer === state.layer && x.targetType === 'neuron').map((x) => Number(x.targetId))
  );
  for (const nIdx of topNeurons) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'dom-chip';
    if (editedNeuronIds.has(nIdx)) btn.classList.add('intervened');
    btn.setAttribute('role', 'option');
    btn.setAttribute('data-layer', String(state.layer));
    btn.setAttribute('data-neuron', String(nIdx));
    const isSel = state.selectedTarget.type === 'neuron' && state.selectedTarget.id === nIdx;
    btn.setAttribute('aria-selected', isSel ? 'true' : 'false');
    const isProt = state.protectedNeurons.has(`${state.layer}:${state.component}:${nIdx}`);
    btn.setAttribute(
      'aria-label',
      `Neuron ${nIdx} in layer ${state.layer} (h=${(act[nIdx] || 0).toFixed(3)}, dLogit/dh=${(sal[nIdx] || 0).toFixed(3)}${isProt ? ', protected' : ''})`
    );
    btn.textContent = `#${nIdx}${isProt ? '⛨' : ''}`;
    btn.addEventListener('click', () => selectNeuronTarget(nIdx));
    el.neuronDomList.appendChild(btn);
  }
}

function selectNeuronTarget(neuronIdx) {
  const idx = Math.max(0, Math.min((state.dim || 1) - 1, neuronIdx));
  state.selectedTarget = {
    type: 'neuron',
    id: idx,
    label: `L${state.layer} · ${state.component.toUpperCase()} Neuron #${idx}`,
    indices: [idx],
  };
  const hVal = state.activations[idx] || 0;
  const gVal = state.saliency[idx] || 0;
  const isProt = state.protectedNeurons.has(`${state.layer}:${state.component}:${idx}`);
  el.selectedTargetLabel.textContent = `Neuron #${idx}${isProt ? ' [PROTECTED]' : ''}`;
  el.selectedTargetMeta.textContent = `h=${hVal.toFixed(2)} · ∂z/∂h=${gVal.toFixed(3)}`;
  renderAccessibleDomLists();
}

function selectClusterTarget(clusterNode) {
  state.selectedTarget = {
    type: 'cluster',
    id: clusterNode.id,
    label: `L${state.layer} · Cluster ${clusterNode.label}`,
    indices: clusterNode.neuronIndices,
  };
  el.selectedTargetLabel.textContent = `Cluster ${clusterNode.label}`;
  el.selectedTargetMeta.textContent = `${clusterNode.neuronCount} neurons · μ=${clusterNode.activation.toFixed(2)}`;
  renderAccessibleDomLists();
}

function setOperator(op) {
  state.activeOp = op;
  for (const b of el.opBtns) {
    b.setAttribute('aria-pressed', b.dataset.op === op ? 'true' : 'false');
  }
  if (op === 'ablate') {
    el.paramSliderLabel.textContent = 'ABLATE';
    el.paramSlider.value = '0';
    el.paramNumber.value = '0';
    state.activeParam = 0.0;
  } else if (op === 'scale') {
    el.paramSliderLabel.textContent = 'SCALE α';
    if (state.activeParam === 0) state.activeParam = 2.5;
    el.paramSlider.min = '-4';
    el.paramSlider.max = '6';
    el.paramSlider.value = String(state.activeParam);
    el.paramNumber.value = String(state.activeParam);
  } else if (op === 'clamp') {
    el.paramSliderLabel.textContent = 'CLAMP c';
    el.paramSlider.min = '-10';
    el.paramSlider.max = '10';
    el.paramSlider.value = String(state.activeParam);
    el.paramNumber.value = String(state.activeParam);
  } else if (op === 'steering_vector') {
    el.paramSliderLabel.textContent = 'STEER α';
    el.paramSlider.min = '-12';
    el.paramSlider.max = '12';
    if (state.activeParam === 0) state.activeParam = 4.0;
    el.paramSlider.value = String(state.activeParam);
    el.paramNumber.value = String(state.activeParam);
  }
}

function upsertIntervention(op = state.activeOp, val = state.activeParam) {
  const t = state.selectedTarget;
  if (!t) return;
  const key = `${state.layer}:${state.component}:${t.type}:${t.id}`;
  const idx = state.interventions.findIndex((x) => x.key === key);

  // Identity removal check (`scale = 1.0` removes edit so table stays clean)
  if (op === 'scale' && Math.abs(val - 1.0) < 1e-6) {
    if (idx >= 0) state.interventions.splice(idx, 1);
    syncInterventionsToWorker();
    return;
  }

  const record = {
    key,
    layer: state.layer,
    component: state.component,
    targetType: t.type,
    targetId: t.id,
    label: t.label,
    op,
    value: op === 'ablate' ? 0.0 : Number(val),
    indices: t.indices,
  };
  if (idx >= 0) state.interventions[idx] = record;
  else state.interventions.push(record);

  announce(`Applied ${op} (${record.value}) on ${record.label}`);
  syncInterventionsToWorker();
  renderAccessibleDomLists();
}

function renderActiveEditList() {
  el.activeEditList.innerHTML = '';
  el.activeCountBadge.textContent = `${state.interventions.length} edit${state.interventions.length === 1 ? '' : 's'}`;
  if (state.interventions.length === 0) {
    const empty = document.createElement('div');
    empty.style.color = '#71717a';
    empty.style.fontSize = '10.5px';
    empty.textContent = 'No active causal edits — KL(P_base || P_int) = 0';
    el.activeEditList.appendChild(empty);
    return;
  }
  for (let i = 0; i < state.interventions.length; i++) {
    const iv = state.interventions[i];
    const row = document.createElement('div');
    row.className = 'edit-item';
    row.setAttribute('role', 'listitem');
    const desc = iv.op === 'ablate'
      ? 'h ← 0'
      : iv.op === 'clamp'
        ? `h ← ${iv.value.toFixed(2)}`
        : iv.op === 'steering_vector'
          ? `h + ${iv.value.toFixed(2)}v`
          : `×${iv.value.toFixed(2)}`;
    const left = document.createElement('span');
    left.innerHTML = `<b>${iv.label}</b> · ${desc}`;
    const rm = document.createElement('button');
    rm.type = 'button';
    rm.style.padding = '1px 5px';
    rm.style.fontSize = '9.5px';
    rm.setAttribute('aria-label', `Remove intervention on ${iv.label}`);
    rm.textContent = '×';
    rm.addEventListener('click', () => {
      state.interventions.splice(i, 1);
      syncInterventionsToWorker();
      renderAccessibleDomLists();
    });
    row.append(left, rm);
    el.activeEditList.appendChild(row);
  }
}

function renderTranscripts() {
  el.baseTokCount.textContent = `${state.baseTokens.length} tok`;
  el.flipCountBadge.textContent = `${state.flipCount} flip${state.flipCount === 1 ? '' : 's'}`;

  el.baselineTranscript.innerHTML = '';
  const p0 = document.createElement('span');
  p0.className = 'prompt-prefix';
  p0.textContent = state.promptPrefix;
  el.baselineTranscript.appendChild(p0);
  for (const t of state.baseTokens) {
    const sp = document.createElement('span');
    sp.className = 'tok-span';
    sp.textContent = t.text;
    el.baselineTranscript.appendChild(sp);
  }

  el.intervenedTranscript.innerHTML = '';
  const p1 = document.createElement('span');
  p1.className = 'prompt-prefix';
  p1.textContent = state.promptPrefix;
  el.intervenedTranscript.appendChild(p1);
  for (const t of state.intTokens) {
    const sp = document.createElement('span');
    sp.className = 'tok-span';
    if (t.flipped) sp.classList.add('flipped');
    else if (t.kl > 0.02) sp.classList.add('shifted');
    sp.textContent = t.text;
    el.intervenedTranscript.appendChild(sp);
  }
}

function renderShiftTable() {
  el.shiftTableBody.innerHTML = '';
  for (const s of state.topShifts) {
    const tr = document.createElement('tr');
    const tokTd = document.createElement('td');
    tokTd.textContent = JSON.stringify(s.token);
    tokTd.style.color = '#fff';

    const pbTd = document.createElement('td');
    pbTd.textContent = `${(s.pBaseline * 100).toFixed(2)}%`;

    const piTd = document.createElement('td');
    piTd.textContent = `${(s.pIntervened * 100).toFixed(2)}%`;

    const dTd = document.createElement('td');
    dTd.className = s.delta >= 0 ? 'pos-delta' : 'neg-delta';
    dTd.textContent = `${s.delta >= 0 ? '+' : ''}${(s.delta * 100).toFixed(2)}%`;

    const dlTd = document.createElement('td');
    dlTd.textContent = `${s.logitDelta >= 0 ? '+' : ''}${s.logitDelta.toFixed(3)}`;

    tr.append(tokTd, pbTd, piTd, dTd, dlTd);
    el.shiftTableBody.appendChild(tr);
  }
}

// =============================================================================
// 60 FPS Surgical Phosphor Canvas Renderer (Grid, Circle Pack, Hebbian, VJP, Diff, FFT)
// =============================================================================

function mapColor(norm01, signedVal, colormap) {
  const v = Math.max(0, Math.min(1, norm01));
  if (colormap === 'signed') {
    // Crisp diverging: negative -> cool slate-cyan, zero -> near-black, positive -> bright phosphor white
    const s = Math.max(-1, Math.min(1, signedVal));
    if (s >= 0) {
      const i = Math.round(14 + s * 241);
      return [i, i, Math.min(255, i + 6)];
    }
    const a = -s;
    return [Math.round(14 + a * 55), Math.round(18 + a * 135), Math.round(24 + a * 215)];
  }
  if (colormap === 'viridis') {
    const r = Math.round(Math.max(0, Math.min(1, 0.27 + v * 0.7)) * 255);
    const g = Math.round(Math.max(0, Math.min(1, v * 0.9)) * 255);
    const b = Math.round(Math.max(0, Math.min(1, 0.33 + v * 0.3 - v * v * 0.3)) * 255);
    return [r, g, b];
  }
  // Surgical monochrome phosphor (`o`-series signature)
  const g = Math.pow(v, 0.86);
  const c = Math.round(10 + g * 245);
  return [c, c, Math.min(255, c + 4)];
}

function getActiveSignalArray() {
  if (state.mode === 'saliency') return state.saliency;
  if (state.mode === 'diff') {
    const n = state.activations.length;
    const diff = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      diff[i] = state.activations[i] - (state.baseActivations[i] ?? state.activations[i]);
    }
    return diff;
  }
  if (state.mode === 'fft') {
    // 1D/2D spatial Discrete Cosine/Fourier energy spectrum across layer activations
    const src = state.activations;
    const n = src.length;
    const spec = new Float32Array(n);
    const stride = Math.max(1, Math.floor(n / 128));
    for (let k = 0; k < n; k++) {
      let re = 0.0, im = 0.0;
      const freq = (2 * Math.PI * (k % 128)) / Math.min(n, 128);
      for (let t = 0; t < n; t += stride) {
        const ang = freq * t;
        re += src[t] * Math.cos(ang);
        im -= src[t] * Math.sin(ang);
      }
      spec[k] = Math.sqrt(re * re + im * im) / Math.sqrt(n / stride);
    }
    return spec;
  }
  return state.activations;
}

function normalizeSignal(arr) {
  const n = arr.length;
  if (n === 0) return { norm: new Float32Array(0), signed: new Float32Array(0) };

  const transformed = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let v = arr[i];
    if (!Number.isFinite(v)) v = 0;
    if (state.logScale) {
      v = Math.sign(v) * Math.log1p(Math.abs(v));
    }
    transformed[i] = v;
  }

  let lo = Infinity;
  let hi = -Infinity;
  if (state.clipPercentile && n >= 20) {
    const sorted = Float32Array.from(transformed).sort();
    lo = sorted[Math.floor(n * 0.01)];
    hi = sorted[Math.floor(n * 0.99)];
  }
  if (!(hi > lo)) {
    lo = Infinity;
    hi = -Infinity;
    for (let i = 0; i < n; i++) {
      if (transformed[i] < lo) lo = transformed[i];
      if (transformed[i] > hi) hi = transformed[i];
    }
  }
  const span = Math.max(hi - lo, 1e-6) * state.windowWidth;
  const center = 0.5 * (hi + lo) + state.windowLevel * span;
  const wLo = center - 0.5 * span;
  const absMax = Math.max(Math.abs(lo), Math.abs(hi), 1e-6) * state.windowWidth;

  const norm = new Float32Array(n);
  const signed = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    norm[i] = Math.max(0, Math.min(1, (transformed[i] - wLo) / span));
    signed[i] = Math.max(-1, Math.min(1, transformed[i] / absMax));
  }
  return { norm, signed };
}

// Store last rendered geometry for exact pointer hit-testing
let hitRegions = [];

function drawMriCanvas() {
  const canvas = el.mriCanvas;
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(10, Math.floor(rect.width * dpr));
  const h = Math.max(10, Math.floor(rect.height * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext('2d');
  ctx.save();
  ctx.scale(dpr, dpr);
  const cw = rect.width;
  const ch = rect.height;

  ctx.fillStyle = '#030304';
  ctx.fillRect(0, 0, cw, ch);

  const sig = getActiveSignalArray();
  const cmap = (state.mode === 'diff' || state.mode === 'saliency') && state.colormap === 'phosphor'
    ? 'signed'
    : state.colormap;
  const { norm, signed } = normalizeSignal(sig);
  hitRegions = [];

  const padTop = 26;
  const pad = 14;
  const plotW = Math.max(40, cw - 2 * pad);
  const plotH = Math.max(40, ch - padTop - pad);

  const editedNeurons = new Set();
  const editedClusters = new Map();
  for (const iv of state.interventions) {
    if (iv.layer !== state.layer || iv.component !== state.component) continue;
    if (iv.targetType === 'cluster') editedClusters.set(iv.targetId, iv);
    for (const idx of iv.indices || []) editedNeurons.add(idx);
  }

  // Mode 1: Hierarchical Circle Packing (`circles`) when >= 20 observations ready
  if (state.mode === 'circles' && state.clusterReady && state.clusterTree) {
    const viewRoot = findClusterNode(state.clusterTree, state.zoomClusterId) || state.clusterTree;
    const size = Math.min(plotW, plotH);
    const ox = pad + (plotW - size) * 0.5;
    const oy = padTop + (plotH - size) * 0.5;

    // Remap viewRoot to (0.5, 0.5, r=0.46)
    const rx0 = viewRoot.x;
    const ry0 = viewRoot.y;
    const rr0 = viewRoot.radius || 0.46;
    const scaleFactor = 0.46 / rr0;

    let cMin = Infinity, cMax = -Infinity;
    const collectRange = (n) => {
      if (n.depth > 0) {
        if (n.activation < cMin) cMin = n.activation;
        if (n.activation > cMax) cMax = n.activation;
      }
      for (const c of n.children || []) collectRange(c);
    };
    collectRange(viewRoot);
    const cSpan = Math.max(cMax - cMin, 1e-6);

    const drawNode = (node, isRootView) => {
      const nx = 0.5 + (node.x - rx0) * scaleFactor;
      const ny = 0.5 + (node.y - ry0) * scaleFactor;
      const nr = node.radius * scaleFactor;
      const cx = ox + nx * size;
      const cy = oy + ny * size;
      const normAct = Math.max(0, Math.min(1, (node.activation - cMin) / cSpan));
      const rMod = isRootView ? 1.0 : (0.84 + 0.24 * normAct);
      const rPx = Math.max(3, nr * size * rMod);

      if (isRootView) {
        ctx.beginPath();
        ctx.arc(cx, cy, rPx, 0, Math.PI * 2);
        ctx.strokeStyle = '#1f1f26';
        ctx.lineWidth = 1;
        ctx.stroke();
      } else {
        const [cr, cg, cb] = mapColor(normAct, (normAct - 0.5) * 2, cmap);
        ctx.beginPath();
        ctx.arc(cx, cy, rPx, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(${cr},${cg},${cb},${node.depth === 1 ? 0.22 : 0.46})`;
        ctx.fill();

        const iv = editedClusters.get(node.id);
        const isSel = state.selectedTarget.type === 'cluster' && state.selectedTarget.id === node.id;
        const isHov = state.hoveredTarget && state.hoveredTarget.type === 'cluster' && state.hoveredTarget.id === node.id;

        ctx.lineWidth = isSel ? 2.2 : isHov ? 1.6 : 1.0;
        if (iv) {
          ctx.setLineDash([4, 3]);
          ctx.strokeStyle = '#ffffff';
        } else {
          ctx.setLineDash([]);
          ctx.strokeStyle = isSel ? '#ffffff' : isHov ? '#d4d4d8' : `rgba(220,220,230,${0.25 + 0.45 * normAct})`;
        }
        ctx.stroke();
        ctx.setLineDash([]);

        if (rPx >= 16) {
          ctx.fillStyle = isSel || normAct > 0.65 ? '#ffffff' : '#b4b4be';
          ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText(`${node.label} (${node.neuronCount})`, cx, cy - (node.children?.length ? rPx - 10 : 0));
        }

        hitRegions.push({
          type: 'cluster',
          cx,
          cy,
          r: rPx,
          depth: node.depth,
          node,
        });
      }

      for (const child of node.children || []) {
        drawNode(child, false);
      }
    };

    drawNode(viewRoot, true);
    ctx.restore();
    return;
  }

  // Mode 2: 2D Hebbian Co-Activation Cortical Topology (`hebbian`) when >= 10 observations ready
  if (state.mode === 'hebbian' && state.hebbianReady && state.hebbianPositions && state.hebbianPositions.length === sig.length * 2) {
    const pos = state.hebbianPositions;
    const n = sig.length;
    const baseR = Math.max(2.2, Math.min(6.5, Math.sqrt((plotW * plotH) / n) * 0.28));

    // Subtle crosshair axes
    ctx.strokeStyle = '#141418';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad + plotW * 0.5, padTop);
    ctx.lineTo(pad + plotW * 0.5, padTop + plotH);
    ctx.moveTo(pad, padTop + plotH * 0.5);
    ctx.lineTo(pad + plotW, padTop + plotH * 0.5);
    ctx.stroke();

    for (let i = 0; i < n; i++) {
      const px = pad + pos[i * 2] * plotW;
      const py = padTop + pos[i * 2 + 1] * plotH;
      const [r, g, b] = mapColor(norm[i], signed[i], cmap);
      const rad = baseR * (0.75 + 0.65 * norm[i]);
      ctx.beginPath();
      ctx.arc(px, py, rad, 0, Math.PI * 2);
      ctx.fillStyle = `rgb(${r},${g},${b})`;
      ctx.fill();

      if (editedNeurons.has(i) || (state.selectedTarget.type === 'neuron' && state.selectedTarget.id === i)) {
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.6;
        ctx.stroke();
      }
      hitRegions.push({ type: 'neuron', cx: px, cy: py, r: Math.max(5, rad + 2), id: i });
    }
    ctx.restore();
    return;
  }

  // Mode 3 (Default & fallback when < 20 samples): 2D Neuron Grid (`grid`, `saliency`, `diff`, `fft`)
  const [cols, rows] = state.gridDims;
  const cellW = plotW / cols;
  const cellH = plotH / rows;
  const cellSide = Math.min(cellW, cellH);
  const gridW = cellSide * cols;
  const gridH = cellSide * rows;
  const gx0 = pad + (plotW - gridW) * 0.5;
  const gy0 = padTop + (plotH - gridH) * 0.5;
  const gap = cellSide >= 6 ? 1 : 0;

  for (let i = 0; i < sig.length; i++) {
    const col = i % cols;
    const row = Math.floor(i / cols);
    const x = gx0 + col * cellSide;
    const y = gy0 + row * cellSide;
    const [r, g, b] = mapColor(norm[i], signed[i], cmap);
    ctx.fillStyle = `rgb(${r},${g},${b})`;
    ctx.fillRect(x, y, Math.max(1, cellSide - gap), Math.max(1, cellSide - gap));

    if (editedNeurons.has(i)) {
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.2;
      ctx.strokeRect(x + 0.5, y + 0.5, Math.max(1, cellSide - gap - 1), Math.max(1, cellSide - gap - 1));
    }
  }

  // Highlight selected neuron or cluster members
  if (state.selectedTarget.type === 'neuron' && state.selectedTarget.id < sig.length) {
    const idx = state.selectedTarget.id;
    const col = idx % cols;
    const row = Math.floor(idx / cols);
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 2;
    ctx.strokeRect(gx0 + col * cellSide - 1, gy0 + row * cellSide - 1, cellSide + 1, cellSide + 1);
  } else if (state.selectedTarget.type === 'cluster') {
    ctx.strokeStyle = 'rgba(255,255,255,0.85)';
    ctx.lineWidth = 1.2;
    for (const idx of state.selectedTarget.indices || []) {
      if (idx >= sig.length) continue;
      const col = idx % cols;
      const row = Math.floor(idx / cols);
      ctx.strokeRect(gx0 + col * cellSide, gy0 + row * cellSide, Math.max(1, cellSide - gap), Math.max(1, cellSide - gap));
    }
  }

  hitRegions.push({
    type: 'grid',
    gx0,
    gy0,
    cellSide,
    cols,
    rows,
    total: sig.length,
  });

  if (state.mode === 'circles' && !state.clusterReady) {
    ctx.fillStyle = 'rgba(8,8,10,0.84)';
    ctx.fillRect(cw * 0.5 - 155, ch - 34, 310, 22);
    ctx.strokeStyle = '#3f3f46';
    ctx.strokeRect(cw * 0.5 - 155, ch - 34, 310, 22);
    ctx.fillStyle = '#e4e4e7';
    ctx.font = '10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(`Grid retained until >= 20 samples (${state.nObservations} / 20 collected)`, cw * 0.5, ch - 23);
  }

  ctx.restore();
}

function drawKlScope() {
  const canvas = el.klCanvas;
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(10, Math.floor(rect.width * dpr));
  const h = Math.max(10, Math.floor(rect.height * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext('2d');
  ctx.save();
  ctx.scale(dpr, dpr);
  const cw = rect.width;
  const ch = rect.height;

  ctx.fillStyle = '#030304';
  ctx.fillRect(0, 0, cw, ch);

  const padL = 12, padR = 12, padT = 24, padB = 14;
  const pw = Math.max(20, cw - padL - padR);
  const ph = Math.max(20, ch - padT - padB);

  // Subtle oscilloscope graticule
  ctx.strokeStyle = '#141418';
  ctx.lineWidth = 1;
  for (let g = 0; g <= 4; g++) {
    const y = padT + (ph * g) / 4;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + pw, y);
    ctx.stroke();
  }

  const kl = state.klHistory;
  const entB = state.entBaseHistory;
  const entI = state.entIntHistory;
  if (kl.length === 0) {
    ctx.fillStyle = '#52525b';
    ctx.font = '10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillText('Awaiting dual-branch token stream…', padL + 6, padT + ph * 0.5);
    ctx.restore();
    return;
  }

  const maxKl = Math.max(0.25, ...kl) * 1.1;
  const maxEnt = Math.max(2.0, ...entB, ...entI) * 1.1;
  const xAt = (i) => padL + (kl.length === 1 ? pw * 0.5 : (i / (kl.length - 1)) * pw);

  // Baseline entropy (dotted slate) & Intervened entropy (dashed silver)
  const plotLine = (arr, maxVal, stroke, dash = [], width = 1.2) => {
    ctx.save();
    ctx.strokeStyle = stroke;
    ctx.lineWidth = width;
    ctx.setLineDash(dash);
    ctx.beginPath();
    for (let i = 0; i < arr.length; i++) {
      const x = xAt(i);
      const y = padT + ph - Math.min(1, Math.max(0, arr[i] / maxVal)) * ph;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();
  };

  plotLine(entB, maxEnt, '#52525b', [2, 3], 1.1);
  plotLine(entI, maxEnt, '#a1a1aa', [5, 3], 1.2);

  // Area glow under KL(P_base || P_int) trace
  ctx.beginPath();
  for (let i = 0; i < kl.length; i++) {
    const x = xAt(i);
    const y = padT + ph - Math.min(1, Math.max(0, kl[i] / maxKl)) * ph;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.lineTo(xAt(kl.length - 1), padT + ph);
  ctx.lineTo(xAt(0), padT + ph);
  ctx.closePath();
  ctx.fillStyle = 'rgba(255,255,255,0.08)';
  ctx.fill();

  // Primary bright surgical phosphor KL trace
  plotLine(kl, maxKl, '#ffffff', [], 1.8);

  // Mark token flip spikes
  for (let i = 0; i < state.intTokens.length; i++) {
    if (state.intTokens[i]?.flipped) {
      const x = xAt(i);
      const y = padT + ph - Math.min(1, Math.max(0, (kl[i] || 0) / maxKl)) * ph;
      ctx.beginPath();
      ctx.arc(x, y, 3, 0, Math.PI * 2);
      ctx.fillStyle = '#ffffff';
      ctx.fill();
    }
  }

  ctx.restore();
}

// Continuous 60 FPS requestAnimationFrame loop (main thread never blocked by worker inference!)
let frameCount = 0;
let lastFpsCheck = performance.now();

function animationLoop(now) {
  drawMriCanvas();
  drawKlScope();
  frameCount++;
  if (now - lastFpsCheck >= 600) {
    const fps = Math.min(60, Math.round((frameCount * 1000) / (now - lastFpsCheck)));
    el.fpsReadout.textContent = `${fps} FPS`;
    frameCount = 0;
    lastFpsCheck = now;
  }
  requestAnimationFrame(animationLoop);
}
requestAnimationFrame(animationLoop);

// =============================================================================
// Pointer Hit-Testing, Window/Level Contrast Dragging & Keyboard Shortcuts
// =============================================================================

function hitTestMri(mx, my) {
  // Check deepest/smallest circle or Hebbian neuron first
  const candidates = [];
  for (const h of hitRegions) {
    if (h.type === 'grid') {
      const col = Math.floor((mx - h.gx0) / h.cellSide);
      const row = Math.floor((my - h.gy0) / h.cellSide);
      if (col >= 0 && col < h.cols && row >= 0 && row < h.rows) {
        const idx = row * h.cols + col;
        if (idx >= 0 && idx < h.total) return { type: 'neuron', id: idx };
      }
    } else if (h.type === 'cluster') {
      const d = Math.hypot(mx - h.cx, my - h.cy);
      if (d <= h.r) candidates.push(h);
    } else if (h.type === 'neuron') {
      const d = Math.hypot(mx - h.cx, my - h.cy);
      if (d <= h.r) candidates.push(h);
    }
  }
  if (candidates.length === 0) return null;
  candidates.sort((a, b) => a.r - b.r || (b.depth || 0) - (a.depth || 0));
  const best = candidates[0];
  return best.type === 'cluster' ? { type: 'cluster', id: best.node.id, node: best.node } : { type: 'neuron', id: best.id };
}

let wlDrag = null;

el.mriCanvas.addEventListener('pointerdown', (e) => {
  const rect = el.mriCanvas.getBoundingClientRect();
  const mx = e.clientX - rect.left;
  const my = e.clientY - rect.top;
  if (e.shiftKey || e.metaKey) {
    wlDrag = { startX: mx, startY: my, w0: state.windowWidth, l0: state.windowLevel };
    el.mriCanvas.setPointerCapture(e.pointerId);
    return;
  }
  const hit = hitTestMri(mx, my);
  if (!hit) return;
  if (hit.type === 'cluster') selectClusterTarget(hit.node);
  else selectNeuronTarget(hit.id);
});

el.mriCanvas.addEventListener('dblclick', (e) => {
  const rect = el.mriCanvas.getBoundingClientRect();
  const hit = hitTestMri(e.clientX - rect.left, e.clientY - rect.top);
  if (hit && hit.type === 'cluster' && hit.node.children && hit.node.children.length > 0) {
    state.zoomClusterId = hit.node.id;
    el.zoomOutClusterBtn.style.display = 'inline-block';
    renderAccessibleDomLists();
  }
});

el.mriCanvas.addEventListener('pointermove', (e) => {
  const rect = el.mriCanvas.getBoundingClientRect();
  const mx = e.clientX - rect.left;
  const my = e.clientY - rect.top;
  if (wlDrag) {
    const dx = (mx - wlDrag.startX) / rect.width;
    const dy = (my - wlDrag.startY) / rect.height;
    state.windowWidth = Math.max(0.15, Math.min(4.0, wlDrag.w0 * Math.exp(dx * 2.0)));
    state.windowLevel = Math.max(-1.5, Math.min(1.5, wlDrag.l0 + dy));
    return;
  }
  const hit = hitTestMri(mx, my);
  state.hoveredTarget = hit;
  if (!hit) {
    el.hoverCard.style.display = 'none';
    return;
  }
  el.hoverCard.style.display = 'block';
  el.hoverCard.style.left = `${Math.min(rect.width - 175, mx + 12)}px`;
  el.hoverCard.style.top = `${Math.max(28, my - 10)}px`;
  if (hit.type === 'cluster') {
    const n = hit.node;
    el.hoverCard.textContent = `Cluster ${n.label} (${n.neuronCount} neurons)\nmean h: ${n.activation.toFixed(4)}\nmean |∂z/∂h|: ${n.saliency.toFixed(4)}`;
  } else {
    const i = hit.id;
    const hVal = state.activations[i] || 0;
    const bVal = state.baseActivations[i] || 0;
    const gVal = state.saliency[i] || 0;
    el.hoverCard.textContent = `Neuron #${i} (L${state.layer} ${state.component})\nh: ${hVal.toFixed(4)} (Δ ${(hVal - bVal).toFixed(4)})\n∂logit/∂h: ${gVal.toFixed(4)}`;
  }
});

el.mriCanvas.addEventListener('pointerup', () => { wlDrag = null; });
el.mriCanvas.addEventListener('pointerleave', () => {
  wlDrag = null;
  state.hoveredTarget = null;
  el.hoverCard.style.display = 'none';
});

// =============================================================================
// Controls & Keyboard Wiring
// =============================================================================

function triggerGenerationStream() {
  syncUrlHash();
  worker.postMessage({
    type: 'generate_stream',
    prompt: el.promptInput.value,
    maxNewTokens: Math.max(1, Math.min(128, Number(el.maxTokensInput.value) || 36)),
    temperature: Math.max(0, Number(el.tempInput.value) || 0),
    seed: 42,
    stepDelayMs: 18,
  });
}

el.modelSelect.addEventListener('change', () => {
  state.modelId = el.modelSelect.value;
  state.interventions = [];
  state.autoRunAfterLoad = true;
  renderActiveEditList();
  worker.postMessage({ type: 'load_model', modelId: state.modelId, backend: state.backend });
  syncUrlHash();
});

el.generateBtn.addEventListener('click', triggerGenerationStream);
el.stopBtn.addEventListener('click', () => worker.postMessage({ type: 'abort_generation' }));

el.clearIntervBtn.addEventListener('click', () => {
  state.interventions = [];
  worker.postMessage({ type: 'clear_interventions' });
  syncUrlHash();
  renderActiveEditList();
  renderLayerStrip();
  renderAccessibleDomLists();
  announce('Cleared all causal interventions');
});

el.shareBtn.addEventListener('click', async () => {
  syncUrlHash();
  const url = window.location.href;
  try {
    await navigator.clipboard.writeText(url);
    el.progressPill.textContent = 'Copied #steer= URL!';
  } catch {
    el.progressPill.textContent = 'Updated #steer= URL in address bar';
  }
});

el.exportTraceBtn.addEventListener('click', () => worker.postMessage({ type: 'export_trace' }));

el.componentSelect.addEventListener('change', () => {
  state.component = el.componentSelect.value;
  state.zoomClusterId = 'All';
  worker.postMessage({ type: 'set_probe', layer: state.layer, component: state.component });
  syncUrlHash();
});

for (const btn of el.opBtns) {
  btn.addEventListener('click', () => setOperator(btn.dataset.op));
}

// Live slider dragging updates active intervention in real-time mid-generation!
el.paramSlider.addEventListener('input', () => {
  state.activeParam = Number(el.paramSlider.value);
  el.paramNumber.value = el.paramSlider.value;
  const t = state.selectedTarget;
  const key = `${state.layer}:${state.component}:${t.type}:${t.id}`;
  if (state.interventions.some((x) => x.key === key)) {
    upsertIntervention(state.activeOp, state.activeParam);
  }
});

el.paramNumber.addEventListener('change', () => {
  state.activeParam = Number(el.paramNumber.value);
  el.paramSlider.value = String(state.activeParam);
});

el.applyIntervBtn.addEventListener('click', () => upsertIntervention(state.activeOp, state.activeParam));
el.quickAblateBtn.addEventListener('click', () => {
  setOperator('ablate');
  upsertIntervention('ablate', 0.0);
});

el.rebuildClustersBtn.addEventListener('click', () => worker.postMessage({ type: 'rebuild_clusters' }));

for (const tab of el.modeTabs) {
  tab.addEventListener('click', () => setMode(tab.dataset.mode));
}

function setMode(mode) {
  state.mode = mode;
  for (const tab of el.modeTabs) {
    tab.setAttribute('aria-selected', tab.dataset.mode === mode ? 'true' : 'false');
  }
  el.zoomOutClusterBtn.style.display = mode === 'circles' && state.zoomClusterId !== 'All' ? 'inline-block' : 'none';
  syncUrlHash();
}
setMode(state.mode);

el.colormapSelect.addEventListener('change', () => { state.colormap = el.colormapSelect.value; });
el.clipToggleBtn.addEventListener('click', () => {
  state.clipPercentile = !state.clipPercentile;
  el.clipToggleBtn.setAttribute('aria-pressed', String(state.clipPercentile));
});
el.logToggleBtn.addEventListener('click', () => {
  state.logScale = !state.logScale;
  el.logToggleBtn.setAttribute('aria-pressed', String(state.logScale));
});
el.zoomOutClusterBtn.addEventListener('click', () => {
  state.zoomClusterId = 'All';
  el.zoomOutClusterBtn.style.display = 'none';
  renderAccessibleDomLists();
});

// Settings Modal
el.settingsBtn.addEventListener('click', () => el.settingsModal.classList.add('open'));
el.closeSettingsBtn.addEventListener('click', () => el.settingsModal.classList.remove('open'));
el.settingsModal.addEventListener('click', (e) => {
  if (e.target === el.settingsModal) el.settingsModal.classList.remove('open');
});

el.backendSelect.addEventListener('change', () => {
  state.backend = el.backendSelect.value;
  worker.postMessage({ type: 'set_backend', backend: state.backend });
  syncUrlHash();
});

el.protectToggle.addEventListener('change', () => {
  state.protectOutliers = el.protectToggle.checked;
  syncInterventionsToWorker();
});

el.importTraceInput.addEventListener('change', async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  try {
    const data = JSON.parse(await file.text());
    worker.postMessage({ type: 'import_trace', data });
    el.settingsModal.classList.remove('open');
  } catch (err) {
    el.statusFooter.textContent = `Invalid trace JSON: ${err.message}`;
  }
});

// Global keyboard shortcuts matching `anima/mri_viewer.py` & `ofinance`
window.addEventListener('keydown', (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
    e.preventDefault();
    triggerGenerationStream();
    return;
  }
  const tag = document.activeElement?.tagName;
  if (tag === 'TEXTAREA' || tag === 'INPUT' || tag === 'SELECT') return;

  if (e.key === 'ArrowUp') { e.preventDefault(); setLayer(state.layer + 1); }
  else if (e.key === 'ArrowDown') { e.preventDefault(); setLayer(state.layer - 1); }
  else if (e.key === 'o' || e.key === 'O') setMode('circles');
  else if (e.key === 'h' || e.key === 'H') setMode('hebbian');
  else if (e.key === 'g' || e.key === 'G') setMode('grid');
  else if (e.key === 'd' || e.key === 'D') setMode('diff');
  else if (e.key === 'f' || e.key === 'F') setMode('fft');
  else if (e.key === 'b' || e.key === 'B') { setOperator('scale'); upsertIntervention('scale', 1.8); }
  else if (e.key === 'x' || e.key === 'X') { setOperator('ablate'); upsertIntervention('ablate', 0.0); }
  else if (e.key === '\\') el.clearIntervBtn.click();
  else if (e.key === 'w' || e.key === 'W') { state.windowWidth = 1.0; state.windowLevel = 0.0; }
  else if (e.key === 'Escape') {
    if (el.settingsModal.classList.contains('open')) el.settingsModal.classList.remove('open');
    else if (state.zoomClusterId !== 'All') el.zoomOutClusterBtn.click();
  }
});

window.addEventListener('hashchange', () => {
  const next = decodeSteerHash(window.location.hash);
  if (!next) return;
  if (Array.isArray(next.iv)) {
    state.interventions = next.iv;
    syncInterventionsToWorker();
  }
  if (typeof next.l === 'number' && next.l !== state.layer) setLayer(next.l);
});

// Expose non-intrusive inspection hook for headless verification tests
window.__LLMRI__ = {
  state,
  worker,
  encodeSteerHash,
  decodeSteerHash,
  upsertIntervention,
  setLayer,
  setMode,
  triggerGenerationStream,
};

// Initial render of empty surgical instrument on frame 1 (zero freeze!)
renderLayerStrip();
renderActiveEditList();
renderAccessibleDomLists();

// Unless `?autoload=0` is set (e.g. unit test harness injecting a local safetensors fixture),
// stream the compact pretrained default model off-thread immediately.
const params = new URLSearchParams(window.location.search);
if (params.get('autoload') !== '0') {
  worker.postMessage({
    type: 'load_model',
    modelId: state.modelId,
    backend: state.backend,
  });
}
