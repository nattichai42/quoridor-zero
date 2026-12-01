"""Run the engine over WebSocket (with the local analysis board) or stdin/stdout.

    qzero-engine --model runs/main/latest.pt                 # http://localhost:8765
    qzero-engine --model runs/main/latest.pt --stdio         # line protocol on stdin

On a GPU (NVIDIA CUDA or Apple MPS) the engine times the available precisions
at start-up and uses the fastest, evaluates up to 512 positions per call and
prepares the next batch while the GPU works. The website
(https://nattichai42.github.io/quoridor-zero/) can use this engine through its
"Engine: this computer" setting.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import threading
from http import HTTPStatus
from pathlib import Path

from .engine import EngineSession
from .net import Evaluator, UniformEvaluator, benchmark_inference_modes, inference_copy, load_model, pick_device

# Web pages (besides this machine's own) allowed to use the engine over WebSocket.
DEFAULT_ORIGINS = ("https://nattichai42.github.io",)

WEB_DIR = Path(__file__).resolve().parent / "web"


def build_evaluator(model: str | None, device: str, infer_mode: str = "auto"):
    if not model:
        print("No --model given: using a uniform policy (pure MCTS, weak).", file=sys.stderr)
        return UniformEvaluator()
    dev = pick_device(device)
    net, _ = load_model(model, dev)
    if infer_mode == "auto":
        if dev.type in ("cuda", "mps"):
            modes = ("autocast", "fp16") if dev.type == "cuda" else ("fp32", "autocast", "fp16")
            print(f"Choosing inference mode on {dev}:", file=sys.stderr)
            infer_mode = benchmark_inference_modes(net, dev, batch=256, modes=modes,
                                                   log=lambda m: print(m, file=sys.stderr))
        else:
            infer_mode = "fp32"
    print(f"Network on {dev}, inference {infer_mode}", file=sys.stderr)
    return Evaluator(inference_copy(net, dev, infer_mode), dev, mode=infer_mode)


def origin_allowed(origin: str | None, extra: tuple[str, ...]) -> bool:
    """Pages served by this machine (localhost) and the configured sites may connect."""
    if not origin or origin == "null":
        return True  # not a browser page (scripts, the site's own tools)
    from urllib.parse import urlparse

    host = urlparse(origin).hostname or ""
    return host in ("localhost", "127.0.0.1", "::1") or origin.rstrip("/") in extra


def run_stdio(args, evaluator) -> None:
    lock = threading.Lock()

    def send(msg: str) -> None:
        with lock:
            print(msg, flush=True)

    session = EngineSession(evaluator, send, visits=args.visits, batch=args.batch, glendenning=args.notation == "glendenning")
    for line in sys.stdin:
        if line.strip() == "quit":
            break
        session.handle(line)
    session.stop()


async def run_websocket(args, evaluator) -> None:
    from websockets.asyncio.server import serve
    from websockets.datastructures import Headers
    from websockets.http11 import Response

    loop = asyncio.get_running_loop()

    async def handler(ws):
        def send(msg: str) -> None:
            asyncio.run_coroutine_threadsafe(ws.send(msg), loop)

        session = EngineSession(
            evaluator, send, visits=args.visits, batch=args.batch, glendenning=args.notation == "glendenning"
        )
        try:
            async for message in ws:
                text = message if isinstance(message, str) else message.decode()
                for line in text.splitlines():
                    # Commands that stop a search block until it ends; keep the loop free.
                    await asyncio.to_thread(session.handle, line)
        finally:
            await asyncio.to_thread(session.stop)

    allowed = tuple(o.rstrip("/") for o in args.allow_origin)

    def process_request(connection, request):
        if request.headers.get("Upgrade", "").lower() == "websocket":
            origin = request.headers.get("Origin")
            if not origin_allowed(origin, allowed):
                print(f"Refused WebSocket from origin {origin} (allow it with --allow-origin)", file=sys.stderr)
                return connection.respond(HTTPStatus.FORBIDDEN, "Origin not allowed\n")
            return None
        path = request.path.split("?")[0]
        if path in ("/", "/index.html"):
            body = (WEB_DIR / "index.html").read_bytes()
            headers = Headers([("Content-Type", "text/html; charset=utf-8"), ("Content-Length", str(len(body)))])
            return Response(HTTPStatus.OK, "OK", headers, body)
        return connection.respond(HTTPStatus.NOT_FOUND, "Not found\n")

    async with serve(handler, args.host, args.port, process_request=process_request, max_size=2**20):
        print(f"Engine listening on ws://{args.host}:{args.port}  (analysis board: http://{args.host}:{args.port}/)", flush=True)
        await asyncio.Future()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="checkpoint (.pt); omit for a network-free MCTS")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--visits", type=int, default=800, help="visits per move for 'go'")
    ap.add_argument("--batch", type=int, default=None,
                    help="largest number of positions per network call (default: 512 on a GPU, 32 on CPU)")
    ap.add_argument("--infer-mode", default="auto", choices=["auto", "fp32", "autocast", "fp16"],
                    help="network precision; auto times the options on the GPU and keeps the fastest")
    ap.add_argument("--allow-origin", action="append", default=list(DEFAULT_ORIGINS),
                    help="web page origin allowed to use the engine (repeatable); localhost is always allowed")
    ap.add_argument("--notation", choices=["official", "glendenning"], default="official")
    ap.add_argument("--stdio", action="store_true", help="speak the protocol on stdin/stdout")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args(argv)
    evaluator = build_evaluator(args.model, args.device, args.infer_mode)
    if args.stdio:
        run_stdio(args, evaluator)
    else:
        try:
            asyncio.run(run_websocket(args, evaluator))
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
