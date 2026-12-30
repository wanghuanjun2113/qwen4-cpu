"""OpenAI function calls on top of Qwen4's dedicated tool boundary tokens."""

import json
import re
import uuid


class InvalidCall(RuntimeError):
    """Generated tool markup cannot safely be returned as a function call."""


def function_name(fn):
    name = fn.get("name") if isinstance(fn, dict) else None
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
        raise ValueError("expected a function name of 1-64 letters, digits, '_' or '-'")
    return name


def check_history(messages):
    # Qwen's encoder reorders parallel results by ID, then discards the IDs.
    # Reject missing or unmatched results before that information is lost.
    pending = set()
    for m in messages:
        if not isinstance(m, dict):
            raise ValueError("each message must be an object")
        if m.get("role") == "tool":
            key = m.get("tool_call_id")
            if not isinstance(key, str) or key not in pending:
                raise ValueError("unknown or duplicate tool_call_id")
            if m.get("content") is None:
                raise ValueError("missing tool result content")
            pending.remove(key)
            continue
        if pending:
            raise ValueError("missing tool result")
        if m.get("tool_calls"):
            if m.get("role") != "assistant" or not isinstance(m["tool_calls"], list):
                raise ValueError("expected assistant tool_calls array")
            for call in m["tool_calls"]:
                if not isinstance(call, dict) or call.get("type") != "function":
                    raise ValueError("expected a function call")
                function_name(call.get("function"))
                key = call.get("id")
                if not isinstance(key, str) or not key or key in pending:
                    raise ValueError("missing or duplicate tool call id")
                pending.add(key)
    if pending:
        raise ValueError("missing tool result")


def decode_value(raw, schema):
    # The template emits strings without JSON quotes, including strings
    # that look like numbers, booleans or JSON objects.
    kind = schema.get("type") if isinstance(schema, dict) else None
    types = kind if isinstance(kind, list) else [kind]
    if "string" in types and not (raw == "null" and "null" in types):
        return raw
    if "boolean" in types and raw.strip().lower() in ("true", "false"):
        return raw.strip().lower() == "true"
    try:
        value = json.loads(raw)
    except ValueError:
        value = raw
    if kind is None:
        return value
    if type(value) is float and value.is_integer() and "integer" in types:
        value = int(value)
    actual = {
        bool: "boolean",
        int: "integer",
        float: "number",
        list: "array",
        dict: "object",
        type(None): "null",
        str: "string",
    }[type(value)]
    if actual not in types and not (actual == "integer" and "number" in types):
        raise InvalidCall("function argument does not match its declared type")
    return value


def parse_call(text, functions):
    # Only parse the body between actual control IDs. Literal XML in ordinary
    # text is not a call. Require a complete match, including every parameter.
    text = text.replace("\r\n", "\n").strip()
    first, _, rest = text.partition("\n")
    match = re.fullmatch(r"<function=([^>\n]+)>", first)
    if not match or match[1] not in functions:
        raise InvalidCall("malformed or undeclared function")
    name = match[1]
    schema = functions[name].get("parameters") or {}
    props = schema.get("properties", {})
    args = {}
    while rest != "</function>":
        header, _, rest = rest.partition("\n")
        param = re.fullmatch(r"<parameter=([^>\n]+)>", header)
        raw, closed, rest = rest.partition("\n</parameter>\n")
        if not param or not closed or param[1] in args or "\n<parameter=" in raw:
            raise InvalidCall("malformed or duplicate function parameter")
        key = param[1]
        if schema.get("additionalProperties") is False and key not in props:
            raise InvalidCall("unexpected function parameter")
        args[key] = decode_value(raw, props.get(key))
    if any(k not in args for k in schema.get("required", [])):
        raise InvalidCall("missing required function parameter")
    try:
        arguments = json.dumps(args, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    except ValueError as exc:
        raise InvalidCall("invalid JSON function arguments") from exc
    return dict(
        id="call_" + uuid.uuid4().hex, type="function", function=dict(name=name, arguments=arguments)
    )


class ToolCalls:
    """Per-request tool policy and incremental decoder, shared by JSON and SSE."""

    def __init__(self, body, tokens, thinking):
        tools = body.get("tools")
        if tools is None:
            tools = []
        if not isinstance(tools, list) or len(tools) > 128:
            raise ValueError("tools must be an array of at most 128 functions")
        self.functions = {}
        for tool in tools:
            if not isinstance(tool, dict) or tool.get("type") != "function":
                raise ValueError("only function tools are supported")
            fn = tool.get("function")
            name = function_name(fn)
            if name in self.functions:
                raise ValueError("duplicate function name")
            if fn.get("strict"):
                raise ValueError("strict schema-constrained generation is not supported")
            schema = fn.get("parameters", {})
            if not isinstance(schema, dict) or schema.get("type", "object") != "object":
                raise ValueError("function parameters must be an object schema")
            required = schema.get("required", [])
            if (
                not isinstance(schema.get("properties", {}), dict)
                or not isinstance(required, list)
                or not all(isinstance(k, str) for k in required)
            ):
                raise ValueError("invalid function properties or required fields")
            self.functions[name] = fn

        choice = body.get("tool_choice")
        if choice is None:
            choice = "auto" if tools else "none"
        self.parallel = body.get("parallel_tool_calls", True)
        if not isinstance(self.parallel, bool):
            raise ValueError("parallel_tool_calls must be boolean")
        if isinstance(choice, dict) and choice.get("type") == "function":
            name = function_name(choice.get("function"))
            if name not in self.functions:
                raise ValueError("tool_choice refers to an undeclared function")
            self.functions = {name: self.functions[name]}
            tools = [t for t in tools if t["function"]["name"] == name]
            choice = "required"
            self.parallel = False
        if choice not in ("none", "auto", "required") or (choice != "none" and not tools):
            raise ValueError("invalid tool_choice or missing tools")
        self.tools = tools if choice != "none" else []
        self.tokens = tokens
        self.thinking = thinking
        self.calls = []
        self.parts = None
        self.prefix = []
        if choice == "required":
            if thinking:
                raise ValueError("forced tool calls require enable_thinking=false")
            # Prefill the native opening, including the selected name if fixed.
            start = f"\n<function={next(iter(self.functions))}>\n" if len(tools) == 1 else ""
            self.prefix = [tokens.tool_open, *tokens.tokenize_segment(start)]
            self.parts = [start]

    def feed(self, token, text, finish):
        call = None
        if self.thinking:
            self.thinking = token != self.tokens.think_end
            return "", None, finish
        if token == self.tokens.tool_open:
            if self.parts is not None:
                raise InvalidCall("nested tool call")
            self.parts = []
            text = ""
        elif token == self.tokens.tool_close:
            if self.parts is None:
                raise InvalidCall("unexpected tool-call terminator")
            call = parse_call("".join(self.parts), self.functions)
            self.calls.append(call)
            self.parts = None
            text = ""
            if not self.parallel:
                finish = "tool_calls"
        elif self.parts is not None:
            self.parts.append(text)
            text = ""
        elif self.calls and not text.strip():
            text = ""
        if finish:
            if self.parts is not None:
                if finish != "length":
                    raise InvalidCall("unterminated tool call")
            elif self.calls:
                finish = "tool_calls"
        return text, call, finish
