"""Run the engine over WebSocket (with the local analysis board) or stdin/stdout.

    qzero-engine --model runs/main/latest.pt                 # http://localhost:8765
    qzero-engine --model runs/main/latest.pt --stdio         # line protocol on stdin
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import threading
from http import HTTPStatus
from pathlib import Path

from .engine import EngineSession
from .net import Evaluator, UniformEvaluator

WEB_DIR = Path(__file__).resolve().parent / "web"


def build_evaluator(model: str | None, device: str):
    if not model:
        print("No --model given: using a uniform policy (pure MCTS, weak).", file=sys.stderr)
        return UniformEvaluator()
    return Evaluator.from_checkpoint(model, device)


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

    def process_request(connection, request):
        if request.headers.get("Upgrade", "").lower() == "websocket":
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
    ap.add_argument("--batch", type=int, default=64, help="leaves evaluated per network call")
    ap.add_argument("--notation", choices=["official", "glendenning"], default="official")
    ap.add_argument("--stdio", action="store_true", help="speak the protocol on stdin/stdout")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args(argv)
    evaluator = build_evaluator(args.model, args.device)
    if args.stdio:
        run_stdio(args, evaluator)
    else:
        try:
            asyncio.run(run_websocket(args, evaluator))
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
