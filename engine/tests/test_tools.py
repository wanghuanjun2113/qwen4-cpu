"""Chat tools over real HTTP, with deterministic token sequences and no weights."""

import json
import sys
import threading
import unittest
from http.server import HTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server import API, Service
from tokens import Tokens
from tool_calls import InvalidCall, parse_call

CHAT = "/v1/chat/completions"
MESSAGES = [{"role": "user", "content": "查一下"}]
FN = dict(
    name="lookup",
    parameters=dict(type="object", properties={"code": {"type": "string"}}, required=["code"]),
)
TOOLS = [dict(type="function", function=FN)]
OPEN, CLOSE, THINK_END, EOS = 248058, 248059, 248069, 248046


def call(code):
    body = f"\n<function=lookup>\n<parameter=code>\n{code}\n</parameter>\n</function>\n"
    return [OPEN, *body.encode(), CLOSE]


class Model:
    capacity = 40960

    def __init__(self):
        self.tokens = Tokens.__new__(Tokens)
        self.tokens.tool_open, self.tokens.tool_close, self.tokens.think_end = OPEN, CLOSE, THINK_END
        self.tokens.skip = {OPEN, CLOSE, THINK_END, EOS}
        self.tokens.eos = {EOS}
        self.tokens.enc = SimpleNamespace(
            encode_ordinary=lambda s: list(s.encode()), decode_single_token_bytes=lambda v: bytes([v])
        )
        self.tokens.chat = SimpleNamespace(render_tokens=self.render)
        self.output = [EOS]

    def render(self, messages, tools, **options):
        self.messages, self.tools = messages, tools
        return [1, 2, 3] if tools else [1, 2]

    def prefill(self, ids):
        self.ids = ids
        return self.output[0]

    def generate_ids(self, first, start, count):
        return iter(self.output[:count])


class ChatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.http = HTTPServer(("127.0.0.1", 0), API)
        cls.thread = threading.Thread(target=cls.http.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.http.shutdown()
        cls.thread.join()
        cls.http.server_close()

    def setUp(self):
        self.model = Model()
        app = Service.__new__(Service)
        app.e = app.cache = self.model
        app.tokens, app.high_water = self.model.tokens, 0
        self.http.app = app

    def post(self, path=CHAT, **extra):
        payload = dict(messages=MESSAGES, tools=TOOLS)
        payload.update(extra)
        req = Request(f"http://127.0.0.1:{self.http.server_port}{path}", json.dumps(payload).encode())
        with build_opener(ProxyHandler({})).open(req, timeout=4) as response:
            if not extra.get("stream"):
                return json.load(response)
            events = [line[6:].strip() for line in response if line.startswith(b"data: ")]
            self.assertEqual(events.pop(), b"[DONE]")
            return [json.loads(raw) for raw in events]

    def test_auto_round_trip(self):
        self.model.output = call("00123") + [EOS]
        prompt = self.post("/tokenize")
        data = self.post()
        self.assertEqual(self.model.ids, prompt["tokens"])
        self.assertEqual(self.model.tools, TOOLS)
        choice = data["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        msg = choice["message"]
        self.assertIsNone(msg["content"])
        (tc,) = msg["tool_calls"]
        self.assertEqual(tc["type"], "function")
        self.assertEqual(json.loads(tc["function"]["arguments"]), {"code": "00123"})
        self.assertEqual(data["usage"]["completion_tokens"], len(self.model.output))
        history = [*MESSAGES, msg, dict(role="tool", tool_call_id=tc["id"], content="有货")]
        self.model.output = [*"有货".encode(), EOS]
        self.assertEqual(self.post(messages=history)["choices"][0]["message"]["content"], "有货")
        self.assertEqual(self.model.messages, history)

    def test_stream_parallel(self):
        self.model.output = [*"查询".encode(), *call("广州"), *call("上海"), EOS]
        events = self.post(stream=True, stream_options={"include_usage": True})
        self.assertEqual(events.pop()["usage"]["completion_tokens"], len(self.model.output))
        choices = [ev["choices"][0] for ev in events]
        self.assertEqual(choices[-1]["finish_reason"], "tool_calls")
        deltas = [c["delta"] for c in choices]
        self.assertEqual(deltas[0]["role"], "assistant")
        self.assertEqual([d["token_id"] for d in deltas], self.model.output)
        self.assertEqual("".join(d.get("content", "") for d in deltas), "查询")
        calls = [c for d in deltas for c in d.get("tool_calls", [])]
        self.assertEqual([c["index"] for c in calls], [0, 1])
        self.assertEqual(len({c["id"] for c in calls}), 2)
        self.assertEqual([json.loads(c["function"]["arguments"])["code"] for c in calls], ["广州", "上海"])

    def test_one_call_only(self):
        self.model.output = call("A") + call("B") + [EOS]
        data = self.post(parallel_tool_calls=False)
        self.assertEqual(len(data["choices"][0]["message"]["tool_calls"]), 1)
        self.assertEqual(data["usage"]["completion_tokens"], len(call("A")))

    def test_force(self):
        tools = TOOLS + [dict(type="function", function=dict(name="time"))]
        named = dict(type="function", function=dict(name="time"))
        self.model.output = [*b"</function>\n", CLOSE, EOS]
        data = self.post(tools=tools, tool_choice=named)
        self.assertEqual(self.model.ids, [1, 2, 3, OPEN, *b"\n<function=time>\n"])
        self.assertEqual(self.model.tools, tools[1:])
        self.assertEqual(
            data["choices"][0]["message"]["tool_calls"][0]["function"], dict(name="time", arguments="{}")
        )
        self.assertEqual(
            self.post("/tokenize", tools=tools, tool_choice=named)["count"], data["usage"]["prompt_tokens"]
        )
        self.model.output = call("001")[1:] + [EOS]
        self.assertEqual(
            self.post(tools=tools, tool_choice="required")["choices"][0]["finish_reason"], "tool_calls"
        )

    def test_plain_text_and_literal_markup(self):
        text = "这是正文 <tool_call>。"
        self.model.output = [*text.encode(), EOS]
        for options in ({}, {"tool_choice": "none"}, {"tools": None}):
            choice = self.post(**options)["choices"][0]
            self.assertEqual(choice["message"], dict(role="assistant", content=text))
            self.assertEqual(choice["finish_reason"], "stop")
        self.assertFalse(self.model.tools)

    def test_reasoning_is_not_a_call(self):
        self.model.output = [*call("wrong"), THINK_END, *call("right"), EOS]
        msg = self.post(chat_template_kwargs={"enable_thinking": True})["choices"][0]["message"]
        (tc,) = msg["tool_calls"]
        self.assertEqual(json.loads(tc["function"]["arguments"])["code"], "right")

    def test_cut_and_bad_output(self):
        self.model.output = call("123") + [EOS]
        short = self.post(max_tokens=4)["choices"][0]
        self.assertEqual(short["finish_reason"], "length")
        self.assertNotIn("tool_calls", short["message"])
        self.assertNotIn("<", short["message"]["content"])
        self.model.output = [OPEN, *b"\n<function=other>\n</function>\n", CLOSE, EOS]
        self.assertEqual(self.post(stream=True)[-1]["error"]["type"], "invalid_tool_call")
        with self.assertRaises(HTTPError) as err:
            self.post()
        with err.exception as response:
            self.assertEqual(json.load(response)["error"]["type"], "invalid_tool_call")

    def test_bad_requests(self):
        for data in [
            dict(tools=TOOLS * 2),
            dict(tools=[], tool_choice="required"),
            dict(tool_choice={"type": "function", "function": {"name": "absent"}}),
            dict(tool_choice="unsupported"),
            dict(tool_choice="required", chat_template_kwargs={"enable_thinking": True}),
            dict(tools=[{"type": "function", "function": dict(FN, strict=True)}]),
            dict(tools=[{"type": "function", "function": dict(name="bad\nname")}]),
            dict(parallel_tool_calls=1),
            dict(tools=[{"type": "image"}]),
            dict(messages=[dict(role="tool", tool_call_id="bad", content="x")]),
        ]:
            with self.subTest(data=data), self.assertRaises(HTTPError) as exc:
                self.post(**data)
            with exc.exception as response:
                self.assertEqual(response.code, 400)

    def test_missing_and_duplicate_results(self):
        self.model.output = call("A") + call("B") + [EOS]
        msg = self.post()["choices"][0]["message"]
        first = dict(role="tool", tool_call_id=msg["tool_calls"][0]["id"], content="ok")
        for results in ([], [first], [first, first]):
            with self.assertRaises(HTTPError) as err:
                self.post("/tokenize", messages=[*MESSAGES, msg, *results])
            err.exception.close()

    def test_truncated_stream(self):
        self.model.output = call("A") + [EOS]
        chunks = self.post(stream=True, max_tokens=8, tool_choice="auto")
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "length")
        for event in chunks:
            delta = event["choices"][0]["delta"]
            self.assertNotIn("tool_calls", delta)
            self.assertFalse(delta.get("content"))

    def test_regular_completions(self):
        self.model.output = [*b"42", EOS]
        endpoint = "/v1/completions"
        with self.assertRaises(HTTPError) as err:
            self.post(endpoint)
        err.exception.close()
        req = Request(f"http://127.0.0.1:{self.http.server_port}{endpoint}", b'{"prompt":"question"}')
        with build_opener(ProxyHandler({})).open(req, timeout=4) as response:
            self.assertEqual(json.load(response)["choices"][0]["text"], "42")

    def test_types(self):
        props = {
            "ok": "boolean",
            "n": "integer",
            "val": "number",
            "items": "array",
            "meta": "object",
            "note": "string",
        }
        params = {
            "ok": "True",
            "n": "3",
            "val": "4.5",
            "items": "[true,2]",
            "meta": '{"a":null}',
            "note": "a\nb",
        }
        fn = dict(parameters=dict(properties={k: dict(type=v) for k, v in props.items()}))
        text = (
            "<function=save>\n"
            + "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
            + "</function>"
        )
        result = parse_call(text, {"save": fn})
        self.assertEqual(
            json.loads(result["function"]["arguments"]),
            dict(ok=True, n=3, val=4.5, items=[True, 2], meta={"a": None}, note="a\nb"),
        )
        for broken in (
            text.replace("True", "maybe"),
            text.replace("4.5", "NaN"),
            text.replace("=val>", "=n>"),
            text[:-1],
        ):
            with self.assertRaises(InvalidCall):
                parse_call(broken, {"save": fn})


if __name__ == "__main__":
    unittest.main()
