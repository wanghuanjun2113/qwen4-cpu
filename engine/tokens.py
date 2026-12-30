"""Text-only Qwen4 chat adapter for the reviewed checkpoint encoder."""

import base64
import codecs
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import tiktoken


class Tokens:
    def __init__(self, model):
        root = Path(model)
        cfg = json.loads((root / "tokenizer_config.json").read_text())
        with (root / "tiktoken.model").open("rb") as f:
            ranks = {
                base64.b64decode(piece): int(rank)
                for piece, rank in (line.split() for line in f if line.strip())
            }
        extra = cfg["added_tokens_decoder"]
        special = {
            extra.get(str(i), {}).get("content", f"<|reserved_token_{i}|>"): i
            for i in range(len(ranks), 248320)
        }
        self.enc = tiktoken.Encoding(
            "qwen4", pat_str=cfg["pretokenize_regex"], mergeable_ranks=ranks, special_tokens=special
        )
        self.eos = set(json.loads((root / "generation_config.json").read_text())["eos_token_id"])
        names = set(cfg["additional_special_tokens"]) | set(cfg["extra_special_tokens"].values())
        self.tool_open = special["<tool_call>"]
        self.tool_close = special["</tool_call>"]
        self.think_end = special["</think>"]
        self.skip = {special[x] for x in names} | self.eos
        path = root / "encoding_qwen4.py"
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        if (
            hashlib.sha256(raw).hexdigest()
            != "eb8360a87317b04d53d219b6fdad84424c97af352f7787ede0148855c4cb439b"
        ):
            raise ValueError("unknown chat encoder, review the checkpoint revision")
        spec = importlib.util.spec_from_file_location("_q4_encoder", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        exec(compile(raw, str(path), "exec"), mod.__dict__)
        self.chat = mod.Qwen4ChatEncoder(self)

    def tokenize_segment(self, text, *, allow_special=False):
        return (
            self.enc.encode(text, allowed_special="all")
            if allow_special
            else self.enc.encode_ordinary(text)
        )

    def prompt(self, messages, thinking=False, tools=None):
        return self.chat.render_tokens(
            messages, tools=tools, add_generation_prompt=True, enable_thinking=thinking, preserve_thinking=True
        )

    def decoder(self):
        decode = codecs.getincrementaldecoder("utf-8")(errors="replace").decode

        def piece(token, final=False):
            data = b"" if token in self.skip else self.enc.decode_single_token_bytes(token)
            return decode(data, final=final)

        return piece
