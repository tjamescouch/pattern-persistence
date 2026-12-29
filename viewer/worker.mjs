// viewer/worker.mjs
// Dedicated off-thread Web Worker running:
//   - Chunked Hugging Face `safetensors` + `tokenizer.json` streaming & Cache API storage
//   - `.sel`-lowered WebGPU WGSL forward + symbolic VJP (`∂logit/∂h`) shaders (with automatic
//     and manual Settings toggle to deterministic `CPU Float32Array` fallback)
//   - Synchronized Dual-Branch Causal Intervention Engine (Baseline vs. Intervened branches
//     sharing prompt KV-cache, computing per-token `KL(P_base || P_int)`, top-k shifts, and VJP saliency)
//   - Online cosine/Pearson co-activation hierarchical clustering (`HierarchicalCirclePack`)
//     and 2D `HebbianLayout` projection (`anima/circle_pack.py` & `anima/hebbian_layout.py`)

import { fetchCachedJson, streamSafetensors, parseSafetensorsBuffer } from './safetensors.mjs';
import { HFTokenizer } from './tokenizer.mjs';
import {
  HierarchicalCirclePack,
  HebbianLayout,
  computeCorrelationMatrix,
  computeGridDims,
} from './clustering.mjs';
import {
  MAX_SEQ_LEN,
  normalizeModelConfig,
  WeightStore,
  CpuFloat32Runner,
  WebGPURunner,
  probeWebGPUDevice,
  compileInterventionBuffers,
  compareLogitDistributions,
} from './model_runner.mjs';

let activeModelId = null;
let activeSpec = null;
let activeWeights = null;
let activeTokenizer = null;
let protectedRegistry = new Set();

let preferredBackend = 'webgpu'; // 'webgpu' | 'cpu-float32'
let gpuContext = undefined;      // null if unavailable, { device, label } if ready
let runner = null;

// Live probe state
let inspectLayer = 0;
let inspectComponent = 'mlp'; // 'mlp' | 'resid' | 'attn'
let interventions = [];
let protectOutliers = true;

// Clustering state keyed by `${layer}:${component}`
const clusterPackers = new Map();
const hebbianLayouts = new Map();

// Generation cancellation & trace history
let loadAbort = null;
let genRunId = 0;
let isGenerating = false;
let lastScanRecord = null;
let traceHistory = []; // exported/imported offline replay scans

const yieldThread = () => new Promise((r) => setTimeout(r, 0));

function post(type, payload = {}, transfer = []) {
  globalThis.postMessage({ type, ...payload }, transfer);
}

function getProbeDim(component = inspectComponent) {
  if (!activeSpec) return 64;
  return component === 'mlp' ? activeSpec.dh : activeSpec.dm;
}

function getClusterState(layer = inspectLayer, component = inspectComponent) {
  const key = `${layer}:${component}`;
  const dim = getProbeDim(component);
  if (!clusterPackers.has(key) || clusterPackers.get(key).hiddenDim !== dim) {
    clusterPackers.set(key, new HierarchicalCirclePack(dim));
    hebbianLayouts.set(key, new HebbianLayout(dim));
  }
  return {
    key,
    dim,
    packer: clusterPackers.get(key),
    hebbian: hebbianLayouts.get(key),
  };
}

function summarizeStats(arr) {
  if (!arr || arr.length === 0) return { min: 0, max: 0, mean: 0, std: 0, l2: 0 };
  let min = Infinity;
  let max = -Infinity;
  let sum = 0.0;
  let sq = 0.0;
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    if (v < min) min = v;
    if (v > max) max = v;
    sum += v;
    sq += v * v;
  }
  const mean = sum / arr.length;
  let varSum = 0.0;
  for (let i = 0; i < arr.length; i++) {
    const d = arr[i] - mean;
    varSum += d * d;
  }
  return {
    min,
    max,
    mean,
    std: Math.sqrt(varSum / arr.length),
    l2: Math.sqrt(sq),
  };
}

async function instantiateRunner() {
  if (!activeSpec || !activeWeights) return;
  if (runner) {
    runner.destroy();
    runner = null;
  }

  let fallbackReason = '';
  if (preferredBackend === 'webgpu') {
    if (gpuContext === undefined) {
      gpuContext = await probeWebGPUDevice();
    }
    if (gpuContext && gpuContext.device) {
      try {
        const gpuRunner = new WebGPURunner(gpuContext.device, gpuContext.label, activeSpec, activeWeights, MAX_SEQ_LEN);
        await gpuRunner.init();
        runner = gpuRunner;
      } catch (err) {
        fallbackReason = `WebGPU init failed (${err.message}); fell back to CPU Float32Array`;
        gpuContext = null;
      }
    } else {
      fallbackReason = 'WebGPU unavailable in this browser; using deterministic CPU Float32Array worker fallback';
    }
  }

  if (!runner) {
    runner = new CpuFloat32Runner(activeSpec, activeWeights, MAX_SEQ_LEN);
  }

  post('backend_status', {
    activeBackend: runner.backend,
    preferredBackend,
    deviceLabel: runner.deviceLabel,
    fallbackReason,
  });
}

async function handleLoadModel({ modelId, baseUrl, customPayload, backend }) {
  genRunId++;
  isGenerating = false;
  if (loadAbort) loadAbort.abort();
  loadAbort = new AbortController();
  const signal = loadAbort.signal;

  if (backend) preferredBackend = backend;

  try {
    post('load_progress', { modelId, phase: 'config', loadedBytes: 0, totalBytes: 0, message: `Fetching ${modelId} config & tokenizer…` });

    let rawCfg, tokJson, weightStore;

    if (customPayload) {
      // Used by automated verification fixtures or local drag-and-drop safetensors
      rawCfg = customPayload.config;
      tokJson = customPayload.tokenizer;
      const spec = normalizeModelConfig(rawCfg, modelId || 'fixture');
      weightStore = new WeightStore(spec);
      const { tensors } = parseSafetensorsBuffer(customPayload.safetensors);
      for (const [k, t] of Object.entries(tensors)) {
        weightStore.ingestTensor(k, t.shape, t.data);
      }
      weightStore.finalize();
      activeSpec = spec;
    } else {
      const root = baseUrl || `https://huggingface.co/${modelId}/resolve/main`;
      [rawCfg, tokJson] = await Promise.all([
        fetchCachedJson(`${root}/config.json`, signal),
        fetchCachedJson(`${root}/tokenizer.json`, signal),
      ]);
      const spec = normalizeModelConfig(rawCfg, modelId);
      weightStore = new WeightStore(spec);

      // Check for single model.safetensors or sharded index
      let shardFiles = ['model.safetensors'];
      try {
        // Probe header or index when needed for >1 shard checkpoints
        if (modelId.includes('SmolVLM')) {
          try {
            const idx = await fetchCachedJson(`${root}/model.safetensors.index.json`, signal);
            shardFiles = Array.from(new Set(Object.values(idx.weight_map || {}))).sort();
          } catch {
            shardFiles = ['model.safetensors'];
          }
        }
      } catch {}

      let completedBytes = 0;
      for (let sIdx = 0; sIdx < shardFiles.length; sIdx++) {
        const shardUrl = `${root}/${shardFiles[sIdx]}`;
        await streamSafetensors(shardUrl, {
          signal,
          onHeader: (_meta, totalBytes, fromCache) => {
            post('load_progress', {
              modelId,
              phase: 'weights',
              loadedBytes: completedBytes,
              totalBytes: completedBytes + totalBytes,
              fromCache,
              message: `${fromCache ? 'Restoring cached' : 'Streaming'} ${shardFiles[sIdx]}…`,
            });
          },
          onProgress: ({ loadedBytes, totalBytes, fromCache }) => {
            post('load_progress', {
              modelId,
              phase: 'weights',
              loadedBytes: completedBytes + loadedBytes,
              totalBytes: completedBytes + totalBytes,
              fromCache,
              message: `${fromCache ? 'Cached' : 'Streaming'} ${modelId} (${((completedBytes + loadedBytes) / 1e6).toFixed(1)} / ${((completedBytes + totalBytes) / 1e6).toFixed(1)} MB)`,
            });
          },
          onTensor: async (tName, tShape, tData) => {
            weightStore.ingestTensor(tName, tShape, tData);
          },
        });
      }
      weightStore.finalize();
      activeSpec = spec;
    }

    activeModelId = modelId;
    activeWeights = weightStore;
    activeTokenizer = new HFTokenizer(tokJson, rawCfg);
    protectedRegistry = weightStore.identifyProtectedNeurons();
    clusterPackers.clear();
    hebbianLayouts.clear();
    traceHistory = [];

    if (inspectLayer >= activeSpec.nl) {
      inspectLayer = Math.floor(activeSpec.nl / 2);
    } else if (activeModelId !== modelId) {
      inspectLayer = Math.floor(activeSpec.nl / 2);
    }

    await instantiateRunner();

    const mlpGrid = computeGridDims(activeSpec.dh);
    const residGrid = computeGridDims(activeSpec.dm);

    post('model_ready', {
      modelId: activeModelId,
      spec: activeSpec,
      nParams: activeWeights.nParams,
      inspectLayer,
      inspectComponent,
      mlpGrid,
      residGrid,
      protectedNeurons: Array.from(protectedRegistry),
      activeBackend: runner.backend,
      deviceLabel: runner.deviceLabel,
      padTokenId: activeTokenizer.padTokenId,
      eosTokenId: activeTokenizer.eosTokenId,
    });
  } catch (err) {
    if (signal.aborted) return;
    post('error', { phase: 'load_model', message: err.message || String(err) });
  }
}

function sampleToken(logits, temperature = 0.0, seed = 42, stepIdx = 0) {
  let bestId = 0;
  let bestVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > bestVal) {
      bestVal = logits[i];
      bestId = i;
    }
  }
  if (!(temperature > 1e-4)) return bestId;

  // Deterministic seeded top-k=40 sampling when temperature > 0
  const top = [];
  for (let i = 0; i < logits.length; i++) {
    const v = logits[i];
    if (top.length < 40 || v > top[top.length - 1].v) {
      top.push({ id: i, v });
      top.sort((a, b) => b.v - a.v);
      if (top.length > 40) top.pop();
    }
  }
  const maxV = top[0].v;
  let sum = 0.0;
  const probs = top.map((x) => {
    const p = Math.exp((x.v - maxV) / temperature);
    sum += p;
    return p;
  });
  // Deterministic PCG/Murmur draw from (seed, stepIdx)
  let h = (seed ^ (stepIdx * 0x9e3779b9)) >>> 0;
  h ^= h >>> 16;
  h = Math.imul(h, 0x85ebca6b) >>> 0;
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35) >>> 0;
  h ^= h >>> 16;
  const u = ((h >>> 0) / 4294967296) * sum;
  let acc = 0.0;
  for (let i = 0; i < top.length; i++) {
    acc += probs[i];
    if (u <= acc) return top[i].id;
  }
  return top[0].id;
}

function recordAndBroadcastObservation(stepIndex, tokenPos, tokenId, tokenText, baseRes, intRes, compiledInterv, metrics) {
  const chosenRes = compiledInterv.hasAny && intRes ? intRes : baseRes;
  const baseTap = baseRes.tapped;
  const intTap = intRes ? intRes.tapped : baseTap;
  const activeTap = chosenRes.tapped;
  const activeVjp = chosenRes.vjp;

  if (!activeTap) return;

  const compVec = activeTap[inspectComponent] || activeTap.mlp;
  const baseCompVec = baseTap ? (baseTap[inspectComponent] || baseTap.mlp) : compVec;
  const vjpVec = activeVjp ? (activeVjp[inspectComponent] || activeVjp.mlp) : new Float32Array(compVec.length);

  // Update online co-activation clustering & Hebbian 2D layout
  const cs = getClusterState(activeTap.layer, inspectComponent);
  cs.packer.observe(baseCompVec); // Observe baseline activations so cluster topology stays consistent!
  cs.hebbian.observe(baseCompVec);

  const nSamples = cs.packer.observations.length;
  // Rebuild hierarchy automatically upon reaching 20 tokens, and refresh every 12 tokens thereafter
  if (nSamples === 20 || (nSamples > 20 && (!cs.packer.hierarchyBuilt || nSamples % 12 === 0))) {
    const corr = computeCorrelationMatrix(cs.packer.observations, cs.dim);
    cs.packer.buildHierarchy(corr);
    cs.hebbian.learnFromCorrelation(corr);
  }
  if (cs.packer.hierarchyBuilt) {
    cs.packer.updateActivations(compVec, vjpVec);
  }

  const scanPayload = {
    stepIndex,
    tokenPos,
    tokenId,
    tokenText,
    layer: activeTap.layer,
    component: inspectComponent,
    dim: compVec.length,
    gridDims: computeGridDims(compVec.length),
    activations: Float32Array.from(compVec),
    baseActivations: Float32Array.from(baseCompVec),
    saliency: Float32Array.from(vjpVec),
    attnProbs: Float32Array.from(activeTap.attnProbs || []),
    stats: summarizeStats(compVec),
    saliencyStats: summarizeStats(vjpVec),
    nObservations: nSamples,
    clusterReady: cs.packer.hierarchyBuilt,
    hebbianReady: cs.hebbian.layoutLearned,
    clusterTree: cs.packer.serialize(),
    hebbianPositions: cs.hebbian.positions ? Float32Array.from(cs.hebbian.positions) : null,
    skippedProtected: compiledInterv.skippedProtected,
    activeInterventions: compiledInterv.activeCount,
    metrics,
  };

  lastScanRecord = scanPayload;
  traceHistory.push({
    stepIndex,
    tokenPos,
    tokenId,
    tokenText,
    layer: activeTap.layer,
    component: inspectComponent,
    activations: Array.from(compVec),
    saliency: Array.from(vjpVec),
    kl: metrics ? metrics.kl : 0,
  });
  if (traceHistory.length > 256) traceHistory.shift();

  post('token_step', scanPayload);
}

/**
 * Run synchronized dual-branch autoregressive generation (`generate_stream`):
 *   1. Prefills prompt tokens `[0 .. P-2]` once on the baseline KV-cache, collecting layer
 *      co-activation observations along the prompt so long prompts immediately populate the
 *      20-sample cluster window!
 *   2. Copies the prompt prefix KV-cache `[0 .. P-2]` to the intervened branch (`cloneBaseCacheToInt`).
 *   3. Steps both Baseline (unperturbed) and Intervened (applying dynamic user edits) side-by-side
 *      for `maxNewTokens`, dynamically re-reading `interventions` between every token step so live
 *      mid-generation slider drags / cluster ablations / steering vectors take effect on the very next token!
 */
async function handleGenerateStream({
  prompt,
  maxNewTokens = 48,
  temperature = 0.0,
  seed = 42,
  stepDelayMs = 20,
}) {
  if (!runner || !activeTokenizer || !activeSpec) {
    post('error', { phase: 'generate_stream', message: 'Model is not loaded yet' });
    return;
  }

  const myRunId = ++genRunId;
  isGenerating = true;
  runner.resetCaches();

  try {
    let promptIds = activeTokenizer.encode(prompt || 'Once upon a time');
    if (promptIds.length === 0) {
      promptIds = [activeTokenizer.bosTokenId ?? 1];
    }
    const maxPrompt = MAX_SEQ_LEN - Math.min(maxNewTokens, 128) - 2;
    if (promptIds.length > maxPrompt) {
      promptIds = promptIds.slice(promptIds.length - maxPrompt);
    }

    const promptClean = activeTokenizer.decode(promptIds, { skipSpecialTokens: true });
    post('generation_start', {
      runId: myRunId,
      prompt: promptClean,
      promptTokenCount: promptIds.length,
      maxNewTokens,
      backend: runner.backend,
    });

    // 1. Prefill prompt prefix [0 .. P-2] on baseline branch, tapping inspectLayer to warm co-activation buffer
    for (let p = 0; p < promptIds.length - 1; p++) {
      if (myRunId !== genRunId) return;
      const res = await runner.stepToken(promptIds[p], p, {
        branch: 'base',
        compiledInterv: null,
        inspectLayer,
        computeVjp: false,
      });
      if (res.tapped) {
        const vec = res.tapped[inspectComponent] || res.tapped.mlp;
        const cs = getClusterState(res.tapped.layer, inspectComponent);
        cs.packer.observe(vec);
        cs.hebbian.observe(vec);
      }
      if (p % 4 === 3) await yieldThread();
    }

    // Share prompt prefix KV-cache [0 .. P-2] with intervened branch
    runner.cloneBaseCacheToInt(promptIds.length - 1);

    let baseCurTok = promptIds[promptIds.length - 1];
    let intCurTok = promptIds[promptIds.length - 1];
    const baseGeneratedIds = [];
    const intGeneratedIds = [];

    const stepsLimit = Math.min(maxNewTokens, MAX_SEQ_LEN - promptIds.length);
    for (let step = 0; step < stepsLimit; step++) {
      if (myRunId !== genRunId) return;
      const pos = promptIds.length - 1 + step;
      const curLayer = inspectLayer;

      // Re-compile active intervention table atomically before this token step!
      const compiled = compileInterventionBuffers(activeSpec, interventions, protectedRegistry, protectOutliers);

      // Baseline unperturbed forward step (+ VJP if no intervention is active)
      const t0 = performance.now();
      const baseRes = await runner.stepToken(baseCurTok, pos, {
        branch: 'base',
        compiledInterv: null,
        inspectLayer: curLayer,
        computeVjp: !compiled.hasAny,
      });

      let intRes = null;
      let metrics = null;

      // If interventions are active OR branches have already diverged, step the intervened branch
      const branchesDiverged = baseCurTok !== intCurTok || baseGeneratedIds.some((id, idx) => id !== intGeneratedIds[idx]);
      if (compiled.hasAny || branchesDiverged) {
        intRes = await runner.stepToken(intCurTok, pos, {
          branch: 'int',
          compiledInterv: compiled.hasAny ? compiled : null,
          inspectLayer: curLayer,
          computeVjp: true,
        });
        metrics = compareLogitDistributions(
          baseRes.logits,
          intRes.logits,
          (tid) => activeTokenizer.formatTokenLabel(tid),
          8
        );
      } else {
        // Keep intervened KV cache synchronized at zero-intervention identity (exact KL == 0.0!)
        runner.cloneBaseCacheToInt(pos + 1);
        intRes = baseRes;
        metrics = compareLogitDistributions(
          baseRes.logits,
          baseRes.logits,
          (tid) => activeTokenizer.formatTokenLabel(tid),
          8
        );
      }
      const stepMs = performance.now() - t0;

      const nextBaseId = sampleToken(baseRes.logits, temperature, seed, step);
      const nextIntId = compiled.hasAny || branchesDiverged
        ? sampleToken(intRes.logits, temperature, seed, step)
        : nextBaseId;

      baseGeneratedIds.push(nextBaseId);
      intGeneratedIds.push(nextIntId);

      const basePiece = activeTokenizer.decodeToken(nextBaseId);
      const intPiece = activeTokenizer.decodeToken(nextIntId);

      metrics.stepMs = stepMs;
      metrics.baseTokenId = nextBaseId;
      metrics.intTokenId = nextIntId;
      metrics.baseTokenText = basePiece;
      metrics.intTokenText = intPiece;
      metrics.baseFullText = activeTokenizer.decode([...promptIds, ...baseGeneratedIds], { skipSpecialTokens: true });
      metrics.intFullText = activeTokenizer.decode([...promptIds, ...intGeneratedIds], { skipSpecialTokens: true });

      recordAndBroadcastObservation(
        step,
        pos,
        nextIntId,
        intPiece || activeTokenizer.formatTokenLabel(nextIntId),
        baseRes,
        intRes,
        compiled,
        metrics
      );

      baseCurTok = nextBaseId;
      intCurTok = nextIntId;

      if (nextBaseId === activeTokenizer.eosTokenId && nextIntId === activeTokenizer.eosTokenId) {
        break;
      }

      if (stepDelayMs > 0) {
        await new Promise((r) => setTimeout(r, stepDelayMs));
      } else {
        await yieldThread();
      }
    }

    if (myRunId === genRunId) {
      isGenerating = false;
      post('generation_done', { runId: myRunId, steps: baseGeneratedIds.length });
    }
  } catch (err) {
    isGenerating = false;
    post('error', { phase: 'generate_stream', message: err.message || String(err) });
  }
}

/**
 * Single deterministic dual-branch evaluation on fixed token IDs (`step_token` RPC) — used both
 * when the user clicks "Step 1 Token" and by the differential verification test suite!
 */
async function handleStepTokensRpc({
  reqId,
  tokenIds,
  customInterventions = null,
  layer = inspectLayer,
  component = inspectComponent,
  vjpTargetToken = -1,
  backendOverride = null,
}) {
  try {
    if (backendOverride && (!runner || runner.backend !== backendOverride)) {
      preferredBackend = backendOverride;
      await instantiateRunner();
    }
    if (!runner || !activeSpec) throw new Error('Model not initialized');

    runner.resetCaches();
    const ids = Array.from(tokenIds);
    for (let p = 0; p < ids.length - 1; p++) {
      await runner.stepToken(ids[p], p, {
        branch: 'base',
        compiledInterv: null,
        inspectLayer: -1,
        computeVjp: false,
      });
    }
    runner.cloneBaseCacheToInt(ids.length - 1);

    const lastPos = ids.length - 1;
    const lastTok = ids[lastPos];
    const activeIv = customInterventions !== null ? customInterventions : interventions;
    const compiled = compileInterventionBuffers(activeSpec, activeIv, protectedRegistry, protectOutliers);

    const baseRes = await runner.stepToken(lastTok, lastPos, {
      branch: 'base',
      compiledInterv: null,
      inspectLayer: layer,
      computeVjp: true,
      vjpTargetToken,
    });

    const intRes = await runner.stepToken(lastTok, lastPos, {
      branch: 'int',
      compiledInterv: compiled.hasAny ? compiled : null,
      inspectLayer: layer,
      computeVjp: true,
      vjpTargetToken,
    });

    const metrics = compareLogitDistributions(
      baseRes.logits,
      intRes.logits,
      activeTokenizer ? (tid) => activeTokenizer.formatTokenLabel(tid) : null,
      10
    );

    post('step_token_result', {
      reqId,
      backend: runner.backend,
      layer,
      component,
      baseLogits: baseRes.logits,
      intLogits: intRes.logits,
      baseTapped: baseRes.tapped,
      intTapped: intRes.tapped,
      baseVjp: baseRes.vjp,
      intVjp: intRes.vjp,
      metrics,
      skippedProtected: compiled.skippedProtected,
    });
  } catch (err) {
    post('step_token_result', { reqId, error: err.message || String(err) });
  }
}

globalThis.onmessage = async ({ data: msg }) => {
  if (!msg || !msg.type) return;

  switch (msg.type) {
    case 'load_model':
      await handleLoadModel(msg);
      break;

    case 'set_backend':
      if (msg.backend === 'webgpu' || msg.backend === 'cpu-float32') {
        preferredBackend = msg.backend;
        await instantiateRunner();
      }
      break;

    case 'set_probe':
      if (typeof msg.layer === 'number' && activeSpec) {
        inspectLayer = Math.max(0, Math.min(activeSpec.nl - 1, Math.floor(msg.layer)));
      }
      if (msg.component) {
        inspectComponent = msg.component;
      }
      {
        const cs = getClusterState(inspectLayer, inspectComponent);
        post('probe_state', {
          layer: inspectLayer,
          component: inspectComponent,
          dim: cs.dim,
          gridDims: computeGridDims(cs.dim),
          nObservations: cs.packer.observations.length,
          clusterReady: cs.packer.hierarchyBuilt,
          hebbianReady: cs.hebbian.layoutLearned,
          clusterTree: cs.packer.serialize(),
          hebbianPositions: cs.hebbian.positions ? Float32Array.from(cs.hebbian.positions) : null,
        });
      }
      break;

    case 'set_interventions':
      interventions = Array.isArray(msg.interventions) ? msg.interventions : [];
      if (typeof msg.protectOutliers === 'boolean') {
        protectOutliers = msg.protectOutliers;
      }
      if (activeSpec) {
        const compiled = compileInterventionBuffers(activeSpec, interventions, protectedRegistry, protectOutliers);
        post('interventions_updated', {
          activeCount: compiled.activeCount,
          skippedProtected: compiled.skippedProtected,
          hasAny: compiled.hasAny,
        });
      }
      break;

    case 'clear_interventions':
      interventions = [];
      post('interventions_updated', { activeCount: 0, skippedProtected: 0, hasAny: false });
      break;

    case 'rebuild_clusters':
      {
        const cs = getClusterState(inspectLayer, inspectComponent);
        if (cs.packer.observations.length >= 20) {
          const corr = computeCorrelationMatrix(cs.packer.observations, cs.dim);
          cs.packer.buildHierarchy(corr);
          cs.hebbian.learnFromCorrelation(corr);
          if (lastScanRecord && lastScanRecord.activations.length === cs.dim) {
            cs.packer.updateActivations(lastScanRecord.activations, lastScanRecord.saliency);
          }
        }
        post('probe_state', {
          layer: inspectLayer,
          component: inspectComponent,
          dim: cs.dim,
          gridDims: computeGridDims(cs.dim),
          nObservations: cs.packer.observations.length,
          clusterReady: cs.packer.hierarchyBuilt,
          hebbianReady: cs.hebbian.layoutLearned,
          clusterTree: cs.packer.serialize(),
          hebbianPositions: cs.hebbian.positions ? Float32Array.from(cs.hebbian.positions) : null,
        });
      }
      break;

    case 'generate_stream':
      await handleGenerateStream(msg);
      break;

    case 'abort_generation':
      genRunId++;
      isGenerating = false;
      post('generation_aborted', {});
      break;

    case 'step_token':
      await handleStepTokensRpc(msg);
      break;

    case 'read_activation_tap':
      post('activation_tap', {
        reqId: msg.reqId,
        scan: lastScanRecord,
      });
      break;

    case 'export_trace':
      post('trace_exported', {
        modelId: activeModelId,
        spec: activeSpec,
        interventions,
        traces: traceHistory,
      });
      break;

    case 'import_trace':
      if (msg.data && Array.isArray(msg.data.traces) && msg.data.traces.length > 0) {
        const scans = msg.data.traces;
        const first = scans[0];
        const dim = first.activations.length;
        const layer = Number(first.layer ?? inspectLayer);
        const comp = first.component || inspectComponent;
        const packer = new HierarchicalCirclePack(dim);
        const heb = new HebbianLayout(dim);
        for (const sc of scans) {
          if (sc.activations && sc.activations.length === dim) {
            const arr = Float32Array.from(sc.activations);
            packer.observe(arr);
            heb.observe(arr);
          }
        }
        if (packer.observations.length >= 20) {
          const corr = computeCorrelationMatrix(packer.observations, dim);
          packer.buildHierarchy(corr);
          heb.learnFromCorrelation(corr);
        }
        clusterPackers.set(`${layer}:${comp}`, packer);
        hebbianLayouts.set(`${layer}:${comp}`, heb);
        const last = scans[scans.length - 1];
        const actArr = Float32Array.from(last.activations);
        const salArr = last.saliency ? Float32Array.from(last.saliency) : new Float32Array(dim);
        if (packer.hierarchyBuilt) packer.updateActivations(actArr, salArr);
        post('token_step', {
          stepIndex: scans.length - 1,
          tokenPos: last.tokenPos ?? scans.length - 1,
          tokenId: last.tokenId ?? 0,
          tokenText: last.tokenText ?? '[replayed]',
          layer,
          component: comp,
          dim,
          gridDims: computeGridDims(dim),
          activations: actArr,
          baseActivations: actArr,
          saliency: salArr,
          attnProbs: new Float32Array(0),
          stats: summarizeStats(actArr),
          saliencyStats: summarizeStats(salArr),
          nObservations: packer.observations.length,
          clusterReady: packer.hierarchyBuilt,
          hebbianReady: heb.layoutLearned,
          clusterTree: packer.serialize(),
          hebbianPositions: heb.positions ? Float32Array.from(heb.positions) : null,
          skippedProtected: 0,
          activeInterventions: (msg.data.interventions || []).length,
          metrics: null,
          importedReplay: true,
        });
      }
      break;
  }
};
