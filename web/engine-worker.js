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

async function setup() {
  await init();
  engine = new Engine((Math.random() * 2 ** 32) >>> 0);
  engine.set_memory_limit_mb(MEMORY_LIMIT_MB);
  numPlanes = Engine.num_planes();
  const providers = [];
  if (self.navigator && navigator.gpu) providers.push("webgpu");
  providers.push("wasm");
  let lastError = null;
  for (const ep of providers) {
    try {
      session = await ort.InferenceSession.create("model.onnx", { executionProviders: [ep] });
      // Warm up (and catch backends that load but cannot run the model).
      const x = new ort.Tensor("float32", new Float32Array(numPlanes * 81), [1, numPlanes, 9, 9]);
      await session.run({ planes: x });
      backend = ep;
      break;
    } catch (e) {
      lastError = e;
      session = null;
    }
  }
  if (!session) throw lastError || new Error("could not load the network");
  if (!opts.batch) opts.batch = backend === "webgpu" ? 32 : 8;
  post(`ready ${backend}`);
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

function report(t0) {
  const visits = Math.max(engine.visits(), 1);
  const ms = Math.round(performance.now() - t0);
  post(`info playertomove ${engine.to_move() + 1} score ${winProb(engine.best_value()).toFixed(4)} ` +
    `visits ${engine.visits()} depth ${engine.depth()} time ${ms}`);
  const top = JSON.parse(engine.top_moves(opts.multipv, opts.glendenning, 12));
  top.forEach((m, i) => {
    if (m.visits === 0) return;
    post(`info multipv ${i + 1} score ${winProb(m.q).toFixed(4)} visits ${m.visits} ` +
      `visitspct ${(m.visits / visits).toFixed(4)} pv ${m.pv.join(" ")}`);
  });
}

async function search(target, reportBest, ctx) {
  engine.start_search(); // keeps the explored part of the previous tree
  const t0 = performance.now();
  let lastInfo = t0;
  let lastYield = t0;
  let stalls = 0;
  while (!ctx.stopped && engine.visits() < target) {
    const remaining = target - engine.visits();
    const bs = Math.max(1, Math.min(opts.batch, Math.floor(Math.sqrt(target) * 2), remaining));
    if (engine.is_full()) {
      log("Info", `search stopped at ${engine.visits()} visits: memory limit (${Math.round(engine.memory_mb())} MB)`);
      break;
    }
    const planes = engine.prepare(bs);
    const n = planes.length / (numPlanes * 81);
    if (n === 0) {
      if (++stalls > 3) break; // nothing left to search
      continue;
    }
    const out = await session.run({ planes: new ort.Tensor("float32", planes, [n, numPlanes, 9, 9]) });
    engine.apply(out.logits.data, out.value.data);
    const now = performance.now();
    if (now - lastInfo > 300) {
      report(t0);
      lastInfo = now;
    }
    if (now - lastYield > 15) {
      await yieldToEvents();
      lastYield = performance.now();
    }
  }
  report(t0);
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
