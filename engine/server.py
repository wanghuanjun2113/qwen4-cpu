"""Single-owner generation. Control operations commit only at request boundaries."""

import argparse
import json
import os
import selectors
import signal
import socketserver
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from prefix import Prefix
from runtime import Engine
from tokens import Tokens
from tool_calls import InvalidCall, ToolCalls, check_history

MODEL = "Qwen4-35B-A3B"


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()


class Service:
    def __init__(self, args):
        started = time.monotonic()
        self.tokens = Tokens(args.model)
        self.e = e = Engine(
            args.model,
            threads=args.threads,
            nodes=args.nodes,
            capacity=args.capacity,
            chunk=args.chunk,
            bits=args.bits,
            dense=args.dense,
            hc=args.hc,
            touch=not args.lazy_ple,
            kv_dir=args.kv_dir,
            draft=args.draft,
        )
        e.switch(e.stage())
        e.set_threshold(args.draft_probability)
        self.cache = Prefix(
            e, args.block, args.dram_mib << 20, args.ssd_mib << 20, args.ssd_dir, overlap_write=True
        )
        self.load_s = time.monotonic() - started
        self.high_water = 0

    def health(self):
        e = self.e
        return dict(
            status="ok",
            model=MODEL,
            model_id=e.model_id,
            backend="cpu",
            pid=os.getpid(),
            cores=e.cores if hasattr(os, "sched_setaffinity") else [],
            worker_threads=len(e.cores),
            cpu_kernel=e.kernel,
            capacity=e.capacity,
            chunk=e.chunk,
            expert_bits=e.bits,
            prefill_kernel=e.kernel.upper() if 16 not in (e.bits, e.dense, e.hc) else "mixed or BF16",
            prefill_bits=[16 if b == 16 else 8 for b in (e.bits, e.dense, e.hc)],
            kv_dtype="K8_V8",
            index_dtype="FP32",
            recurrent_dtype="FP32",
            prefill_head_bits=max(e.dense, 8),
            output_head="W4 with W8 refinement" if e.dense == 4 else f"W{e.dense}",
            attention_query_bits=8,
            proposed_drafts=e.proposed,
            checked_drafts=e.checked,
            suffix_steps=e.suffix_steps,
            draft_depth=e.draft,
            draft_probability=e.threshold,
            advanced_tokens=sum(e.last_steps),
            matched_drafts=sum(n - 1 for n in e.last_steps),
            verify_steps=len(e.last_steps),
            dense_bits=e.dense,
            gdn_output_bits=max(8, e.dense),
            hc_bits=e.hc,
            kv_bytes_per_token=e.kv_bytes,
            recurrent_bytes=e.rec_bytes,
            kv_storage=e.kv_storage,
            epoch=e.epoch,
            build=e.active[0],
            abi=e.abi.decode(),
            resident_id=e.resident_id,
            resident=hex(e.handle),
            load_s=self.load_s,
            cache=self.cache.report(),
        )

    def control(self, req):
        action, e = req["action"], self.e
        if action == "status":
            return self.health()
        start = time.perf_counter()
        if action == "flush":
            self.cache.flush()
        else:
            if req.get("epoch", e.epoch) != e.epoch:
                raise ValueError("stale epoch")
            if action == "rollback":
                if not e.previous:
                    raise ValueError("no previous version")
                candidate = e.previous
            elif action == "reload":
                candidate = e.stage(expected=req.get("sha256"))
            else:
                raise ValueError("unsupported action")
            e.switch(candidate)
        return dict(self.health(), update_ms=(time.perf_counter() - start) * 1000)

    def prepare(self, body):
        if "messages" in body:
            messages = body["messages"]
            if not isinstance(messages, list) or not messages:
                raise ValueError("messages must be a nonempty list")
            options = body.get("chat_template_kwargs") or {}
            if not isinstance(options, dict):
                raise ValueError("chat_template_kwargs must be an object")
            thinking = options.get("enable_thinking", False)
            check_history(messages)
            calls = ToolCalls(body, self.tokens, thinking)
            ids = self.tokens.prompt(messages, thinking, calls.tools)
            ids.extend(calls.prefix)
            return ids, calls if calls.tools else None
        prompt = body["prompt"]
        if isinstance(prompt, str):
            return self.tokens.enc.encode_ordinary(prompt), None
        if isinstance(prompt, list) and all(type(i) is int and 0 <= i < 248320 for i in prompt):
            return prompt, None
        raise ValueError("expected text or token ids")

    def generate(self, ids, count, ignore_eos):
        e = self.e
        token = self.cache.prefill(ids)
        piece = self.tokens.decoder()
        for j, token in enumerate(e.generate_ids(token, len(ids), count)):
            finish = None
            if token in self.tokens.eos and not ignore_eos:
                finish = "stop"
            elif j + 1 == count:
                finish = "length"
            self.high_water = max(self.high_water, len(ids) + j)
            yield token, piece(token, bool(finish)), finish
            if finish:
                return


class API(BaseHTTPRequestHandler):
    timeout = 30

    def log_message(self, *args):
        pass

    def respond(self, obj, code=200):
        data = encode(obj)
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        try:
            self._get()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _get(self):
        app = self.server.app
        if self.path == "/health":
            self.respond(app.health())
        elif self.path == "/v1/models":
            self.respond(dict(object="list", data=[dict(id=MODEL, object="model", owned_by="local")]))
        elif self.path == "/metrics":
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(
                f"cpu_kv_capacity_tokens {app.e.capacity}\ncpu_kv_high_water_tokens {app.high_water}\n".encode()
            )
        else:
            self.respond(dict(error="unknown endpoint"), 404)

    def do_POST(self):
        self.sse = False
        try:
            self.complete()
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as err:
            data = {"error": {"message": str(err)}}
            if isinstance(err, InvalidCall):
                data["error"]["type"] = "invalid_tool_call"
            if self.sse:
                self.wfile.write(b"data: " + encode(data) + b"\n\ndata: [DONE]\n\n")
            else:
                self.respond(data, 400 if isinstance(err, (KeyError, ValueError, TypeError)) else 500)

    def complete(self):
        app = self.server.app
        if self.path not in ("/tokenize", "/v1/chat/completions", "/v1/completions"):
            self.respond(dict(error="unknown endpoint"), 404)
            return
        size = int(self.headers["Content-Length"])
        if not 1 <= size <= 32 << 20:
            raise ValueError("invalid body size")
        body = json.loads(self.rfile.read(size))
        if not isinstance(body, dict):
            raise ValueError("request must be a JSON object")
        chat = self.path == "/v1/chat/completions"
        if any(k in body for k in ("tools", "tool_choice", "parallel_tool_calls")) and (
            "messages" not in body or self.path == "/v1/completions"
        ):
            raise ValueError("tools require chat messages")
        ids, calls = app.prepare(body)
        if self.path == "/tokenize":
            self.respond(dict(count=len(ids), tokens=ids))
            return
        if body.get("temperature", 0) != 0 or body.get("n", 1) != 1:
            raise ValueError("only greedy, single-sequence generation is supported")
        count = body.get("max_tokens", body.get("max_completion_tokens", 256))
        if type(count) is not int or count < 1 or not ids or len(ids) + count > app.e.capacity:
            raise ValueError("invalid length or capacity exceeded")
        self.sse = bool(body.get("stream"))
        obj = ("chat.completion.chunk" if self.sse else "chat.completion") if chat else "text_completion"
        meta = dict(id="cmpl-" + uuid.uuid4().hex, object=obj, created=int(time.time()), model=MODEL)
        if self.sse:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
        result = []

        def emit(choices, **extra):
            self.wfile.write(b"data: " + encode(dict(meta, choices=choices, **extra)) + b"\n\n")

        for i, (token, text, finish) in enumerate(
            app.generate(ids, count, body.get("ignore_eos", False)), 1
        ):
            call = None
            if calls:
                text, call, finish = calls.feed(token, text, finish)
            if self.sse:
                choice = dict(index=0, finish_reason=finish)
                if chat:
                    delta = dict(content=text, token_id=token)
                    if calls and not text:
                        del delta["content"]
                    if call:
                        delta["tool_calls"] = [dict(index=len(calls.calls) - 1, **call)]
                    if i == 1:
                        delta["role"] = "assistant"
                    choice["delta"] = delta
                else:
                    choice.update(text=text, token_id=token)
                emit([choice])
            else:
                result.append(text)
            if finish:
                break
        usage = dict(prompt_tokens=len(ids), completion_tokens=i, total_tokens=i + len(ids))
        if self.sse:
            if body.get("stream_options", {}).get("include_usage"):
                emit([], usage=usage)
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            choice = dict(index=0, finish_reason=finish)
            if chat:
                content = "".join(result)
                message = dict(role="assistant", content=content)
                if calls and calls.calls:
                    message.update(content=content or None, tool_calls=calls.calls)
                choice["message"] = message
            else:
                choice["text"] = "".join(result)
            self.respond(dict(meta, choices=[choice], usage=usage))


class Control(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(5)
        try:
            result = self.server.app.control(json.loads(self.rfile.readline(4096)))
        except Exception as exc:
            result = dict(error=str(exc))
        self.wfile.write(encode(result) + b"\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--threads", type=int)
    p.add_argument("--nodes", type=lambda v: list(map(int, v.split(","))))
    p.add_argument("--draft", type=int, default=0)
    p.add_argument("--draft-probability", type=float, default=0.25)
    p.add_argument("--bits", type=int, default=8)
    p.add_argument("--hc", type=int)
    p.add_argument("--dense", type=int, default=8)
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--capacity", type=int, default=40960)
    p.add_argument("--lazy-ple", action="store_true")
    p.add_argument("--port", type=int, default=18329)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--socket", type=Path)
    p.add_argument("--block", type=int, default=1024)
    p.add_argument("--dram-mib", type=int, default=0)
    p.add_argument("--ssd-mib", type=int, default=0)
    p.add_argument("--ssd-dir", type=Path)
    p.add_argument("--kv-dir", type=Path, help="File-backed live KV, independent of the prefix cache")
    args = p.parse_args()
    sock = args.socket or Path(f"/tmp/q4cpu-{os.getuid()}-{args.port}.sock")
    os.umask(0o077)
    with (
        HTTPServer((args.host, args.port), API) as http,
        socketserver.UnixStreamServer(str(sock), Control) as admin,
    ):
        try:
            app = http.app = admin.app = Service(args)
            print(json.dumps(app.health()), flush=True)
            with selectors.DefaultSelector() as sel:
                for server in (http, admin):
                    sel.register(server, selectors.EVENT_READ)
                stop = False

                def shutdown(*_):
                    nonlocal stop
                    stop = True

                signal.signal(signal.SIGTERM, shutdown)
                signal.signal(signal.SIGINT, shutdown)
                while not stop:
                    for key, _ in sel.select(1):
                        key.fileobj.handle_request()
            app.cache.close()
            app.e.close()
        finally:
            sock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
