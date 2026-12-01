// In-browser QZero engine (module Web Worker).
//
// Speaks the same line protocol as the Python engine server (setposition,
// makemove, go, go ponder, stop, legalmoves, setoption ... -> info / bestmove),
// so the board UI talks to either one the same way.
//
// Tree search runs in WebAssembly (Rust core); the network runs with
// onnxruntime-web on WebGPU when available, otherwise on WebAssembly.

import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.webgpu.min.mjs";
import init, { Engine } from "./pkg/qzero_wasm.js";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

// "go ponder" stops at opts.ponderLimit visits. The tree needs about 1.4 KB per visit,
// so 500k visits is ~700 MB; MEMORY_LIMIT_MB stops the search before the tab runs out.
const MAX_PONDER_LIMIT = 500000;
const MEMORY_LIMIT_MB = 1536;
const opts = { visits: 400, multipv: 5, glendenning: false, batch: 0, ponderLimit: 100000 };
let engine = null;
let session = null;
let backend = "";
let numPlanes = 12;
let current = null; // running search: { stopped, done }
let queue = Promise.resolve();

const post = (line) => self.postMessage(line);

// Let queued messages (e.g. "stop") run. Awaiting onnxruntime is not enough on the
// WebAssembly backend: it can resolve without returning to the event loop.
const channel = new MessageChannel();
const wakers = [];
channel.port1.onmessage = () => wakers.shift()();
const yieldToEvents = () => new Promise((resolve) => { wakers.push(resolve); channel.port2.postMessage(0); });
const log = (level, msg) => post(`log ${level}: ${msg}`);

// Network versions, best first. model-check.json holds reference outputs of the
// full-precision network; a version is used only if it reproduces them closely.
const CANDIDATES = [
  { ep: "webgpu", file: "model-fp16.onnx", label: "GPU (WebGPU, 16-bit)", precision: "fp16", needs: "shader-f16" },
  { ep: "webgpu", file: "model.onnx", label: "GPU (WebGPU)", precision: "fp32" },
  { ep: "wasm", file: "model-int8.onnx", label: "CPU (WebAssembly, 8-bit)", precision: "int8" },
  { ep: "wasm", file: "model.onnx", label: "CPU (WebAssembly)", precision: "fp32" },
];
const params = new URL(self.location.href).searchParams; // e.g. ?backend=wasm&model=fp32 (testing)

async function loadCheck() {
  try {
    const r = await fetch("model-check.json", { cache: "no-cache" });
    return r.ok ? await r.json() : null;
  } catch (e) {
    return null;
  }
}

// Mean |logit difference| and max |value difference| against the reference outputs.
async function verify(sess, check) {
  const x = new ort.Tensor("float32", Float32Array.from(check.planes), check.shape);
  const out = await sess.run({ planes: x });
  const l = out.logits.data, v = out.value.data;
  let dl = 0, dv = 0;
  for (let i = 0; i < l.length; i++) dl += Math.abs(l[i] - check.logits[i]);
  for (let i = 0; i < v.length; i++) dv = Math.max(dv, Math.abs(v[i] - check.value[i]));
  dl /= l.length;
  if (!(dl <= 0.5 && dv <= 0.2)) throw new Error(`outputs differ (logits ${dl.toFixed(3)}, value ${dv.toFixed(3)})`);
  return { dl, dv };
}

// Evaluations per second of a session on a batch like the search uses.
async function measure(sess, batch) {
  const x = new ort.Tensor("float32", new Float32Array(batch * numPlanes * 81), [batch, numPlanes, 9, 9]);
  await sess.run({ planes: x });
  const t = performance.now();
  for (let i = 0; i < 3; i++) await sess.run({ planes: x });
  return (3 * batch * 1000) / (performance.now() - t);
}
const MIN_GPU_EVALS_PER_S = 150; // below this the 8-bit CPU network is faster

async function gpuInfo() {
  try {
    if (!(self.navigator && navigator.gpu)) return null;
    const a = await navigator.gpu.requestAdapter();
    if (!a) return null;
    const fallback = a.info ? !!a.info.isFallbackAdapter : !!a.isFallbackAdapter;
    return { fallback, features: a.features };
  } catch (e) {
    return null;
  }
}

async function setup() {
  await init();
  engine = new Engine((Math.random() * 2 ** 32) >>> 0);
  engine.set_memory_limit_mb(MEMORY_LIMIT_MB);
  numPlanes = Engine.num_planes();
  const check = await loadCheck();
  // Shown in the page's status line, e.g. "network main-iter0031".
  const netName = check && check.name && check.name !== "web/model.onnx" ? ` · network ${check.name.replace(/^net-/, "")}` : "";
  const gpu = await gpuInfo();
  const forced = params.get("backend") || params.get("model");
  let lastError = null;
  for (const c of CANDIDATES) {
    if (params.get("backend") && params.get("backend") !== c.ep) continue;
    if (c.ep === "webgpu") {
      if (!gpu) continue;
      if (gpu.fallback && !forced) {
        if (!gpu.noted) log("Info", "WebGPU adapter is a software fallback: using the CPU instead");
        gpu.noted = true;
        continue;
      }
      if (c.needs && !gpu.features.has(c.needs)) {
        log("Info", `${c.label} not used: GPU lacks ${c.needs}`);
        continue;
      }
    }
    if (params.get("model") && params.get("model") !== c.precision) continue;
    try {
      const url = check && check.version ? `${c.file}?v=${check.version}` : c.file;
      session = await ort.InferenceSession.create(url, { executionProviders: [c.ep], graphOptimizationLevel: "all" });
      if (check) {
        const d = await verify(session, check);
        log("Info", `${c.label}: ${c.file} matches reference (logits ${d.dl.toFixed(4)}, value ${d.dv.toFixed(4)})`);
        if (c.ep === "webgpu" && !forced) {
          const rate = await measure(session, 32);
          if (rate < MIN_GPU_EVALS_PER_S) throw new Error(`too slow (${rate.toFixed(0)} evaluations/s)`);
          log("Info", `${c.label}: ${rate.toFixed(0)} evaluations/s`);
        }
      } else {
        const x = new ort.Tensor("float32", new Float32Array(numPlanes * 81), [1, numPlanes, 9, 9]);
        await session.run({ planes: x }); // catch backends that load but cannot run the model
      }
      backend = c.ep;
      post(`ready ${c.ep} ${c.label}${ort.env.wasm.numThreads > 1 && c.ep === "wasm" ? ", " + ort.env.wasm.numThreads + " threads" : ""}${netName}`);
      break;
    } catch (e) {
      lastError = e;
      log("Info", `${c.label} with ${c.file} not used: ${e && e.message ? e.message : e}`);
      session = null;
    }
  }
  if (!session) throw lastError || new Error("could not load the network");
  // Largest batch per network call: GPUs need big batches to be efficient; on the
  // CPU larger batches gain little. The batch grows with the tree up to this size.
  if (!opts.batch) opts.batch = backend === "webgpu" ? 512 : 16;
}
const ready = setup().catch((e) => {
  log("Warning", "engine failed to start: " + (e && e.message ? e.message : e));
  post("ready failed");
  throw e;
});

async function stopSearch() {
  if (current) {
    current.stopped = true;
    await current.done;
    current = null;
  }
}

function winProb(q) {
  return Math.min(1, Math.max(0, (q + 1) / 2));
}

// `startVisits`: visits already in the (reused) tree when this search began, so
// nps counts only the work done by this search.
// Recent (time, visits) samples of the current search, for the current speed.
let speedSamples = [];
const SPEED_WINDOW_MS = 2000;

// Visits per second over the last ~2 s (since the start of the search until then).
function currentSpeed(now, visits, t0, startVisits) {
  speedSamples.push([now, visits]);
  while (speedSamples.length > 2 && speedSamples[1][0] <= now - SPEED_WINDOW_MS) speedSamples.shift();
  const [t, v] = speedSamples[0];
  if (now - t >= 500) return Math.round(((visits - v) * 1000) / (now - t));
  return now > t0 ? Math.round(((visits - startVisits) * 1000) / (now - t0)) : 0;
}

function report(t0, startVisits) {
  const visits = Math.max(engine.visits(), 1);
  const now = performance.now();
  const ms = Math.round(now - t0);
  const nps = currentSpeed(now, engine.visits(), t0, startVisits);
  post(`info playertomove ${engine.to_move() + 1} score ${winProb(engine.best_value()).toFixed(4)} ` +
    `visits ${engine.visits()} depth ${engine.depth()} time ${ms} nps ${nps}`);
  const top = JSON.parse(engine.top_moves(opts.multipv, opts.glendenning, 12));
  top.forEach((m, i) => {
    if (m.visits === 0) return;
    post(`info multipv ${i + 1} score ${winProb(m.q).toFixed(4)} visits ${m.visits} ` +
      `visitspct ${(m.visits / visits).toFixed(4)} pv ${m.pv.join(" ")}`);
  });
}

// Leaves per network call: about 2*sqrt(visits in the tree), so each leaf in a batch
// is still chosen with good information, up to opts.batch and the visit budget.
function batchSize(target, remaining) {
  const byTarget = Math.floor(Math.sqrt(target) * 2);
  // Long searches start with big batches (as Ishtar's Medium/Long do): ~1 per 400
  // visits of the budget, between 8 and 256.
  const floor = Math.min(256, Math.max(8, Math.floor(target / 400)));
  const byTree = Math.max(floor, Math.floor(Math.sqrt(Math.max(engine.visits(), 1)) * 2));
  return Math.max(1, Math.min(opts.batch, byTarget, byTree, remaining));
}

async function search(target, reportBest, ctx) {
  const startVisits = engine.start_search(); // keeps the explored part of the previous tree
  const t0 = performance.now();
  speedSamples = [[t0, startVisits]];
  let lastInfo = t0;
  let lastYield = t0;
  let stalls = 0;
  // onnxruntime-web runs one evaluation at a time, so the overlap is: while the
  // network evaluates batch k, the search prepares batch k+1 (virtual loss keeps
  // them apart); batch k+1 starts as soon as batch k's results are applied.
  let running = null; // { promise } of the batch being evaluated
  let ready = null; // prepared batch waiting to be evaluated
  const prepareBatch = () => {
    const remaining = target - engine.visits() - engine.pending();
    if (remaining <= 0 || engine.is_full()) return null;
    const planes = engine.prepare(batchSize(target, remaining));
    const n = planes.length / (numPlanes * 81);
    return n > 0 ? { planes, n } : null;
  };
  const start = (b) => session.run({ planes: new ort.Tensor("float32", b.planes, [b.n, numPlanes, 9, 9]) });
  const finish = async () => {
    const out = await running;
    running = null;
    engine.apply(out.logits.data, out.value.data);
  };
  try {
    while (!ctx.stopped && engine.visits() < target) {
      if (engine.is_full() && !running && !ready) {
        log("Info", `search stopped at ${engine.visits()} visits: memory limit (${Math.round(engine.memory_mb())} MB)`);
        break;
      }
      if (!running) {
        const b = ready || prepareBatch();
        ready = null;
        if (!b) {
          if (++stalls > 3) break; // nothing left to search
          continue;
        }
        running = start(b);
      }
      if (!ready) ready = prepareBatch(); // overlaps with the evaluation in progress
      await finish();
      const now = performance.now();
      if (now - lastInfo > 300) {
        report(t0, startVisits);
        lastInfo = now;
      }
      if (now - lastYield > 15) {
        await yieldToEvents();
        lastYield = performance.now();
      }
    }
  } finally {
    // Evaluate whatever was handed out so the tree stays consistent.
    if (running) await finish();
    if (ready) {
      running = start(ready);
      ready = null;
      await finish();
    }
  }
  report(t0, startVisits);
  if (reportBest) {
    const best = engine.best_move(opts.glendenning) || engine.legal_moves(opts.glendenning).split(" ")[0];
    post(`bestmove ${best}`);
  }
}

function startSearch(target, reportBest) {
  const ctx = { stopped: false };
  ctx.done = search(target, reportBest, ctx).catch((e) => log("Warning", "search failed: " + e));
  current = ctx;
}

async function handle(line) {
  line = line.trim();
  if (!line || line.startsWith("{")) return;
  const [cmd, ...rest] = line.split(/\s+/);
  const arg = line.slice(cmd.length).trim();
  try {
    switch (cmd) {
      case "setoption": {
        const words = arg.split(/\s+/);
        const name = (words[words.indexOf("name") + 1] || "").toLowerCase();
        const value = words.slice(words.indexOf("value") + 1).join(" ");
        if (name === "visits") opts.visits = Math.max(1, parseInt(value, 10) || 1);
        else if (name === "multipv") opts.multipv = Math.max(1, parseInt(value, 10) || 1);
        else if (name === "parallelism" || name === "batch") opts.batch = Math.max(1, Math.min(256, parseInt(value, 10) || 1));
        else if (name === "notation") opts.glendenning = value.toLowerCase().startsWith("glend");
        else if (name === "ponderlimit" || name === "analysislimit")
          opts.ponderLimit = Math.max(1000, Math.min(MAX_PONDER_LIMIT, parseInt(value, 10) || 100000));
        break;
      }
      case "setposition":
        await stopSearch();
        engine.set_position(arg, opts.glendenning);
        break;
      case "makemove":
      case "makemoves":
        await stopSearch();
        for (const mv of rest) engine.play(mv, opts.glendenning);
        break;
      case "newgame":
        await stopSearch();
        engine.set_position("/ / e1 e9 / 10 10 / 1", false);
        break;
      case "go": {
        await stopSearch();
        if (engine.winner() >= 0 || !engine.legal_moves(false)) {
          log("Info", "game is over");
          break;
        }
        const ponder = rest.includes("ponder") || rest.includes("infinite");
        let target = opts.visits;
        if (rest.includes("visits")) target = parseInt(rest[rest.indexOf("visits") + 1], 10) || target;
        startSearch(ponder ? opts.ponderLimit : target, !ponder);
        break;
      }
      case "stop":
        await stopSearch();
        break;
      case "legalmoves":
        post("legalmoves " + engine.legal_moves(opts.glendenning));
        break;
      case "isready":
        post("readyok");
        break;
      default:
        log("Warning", `unknown command '${cmd}'`);
    }
  } catch (e) {
    log("Warning", String(e && e.message ? e.message : e));
  }
}

self.onmessage = (e) => {
  const lines = String(e.data).split("\n");
  queue = queue.then(() => ready).then(async () => {
    for (const l of lines) await handle(l);
  }).catch(() => {});
};
