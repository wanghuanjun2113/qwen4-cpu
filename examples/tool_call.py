"""Run with the optional OpenAI Python SDK against a local CPU83 service."""

import argparse
import json

from openai import OpenAI


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:18329/v1")
    parser.add_argument("--stream", action="store_true")
    args = parser.parse_args()
    client = OpenAI(base_url=args.base_url, api_key="unused")
    messages = [{"role": "user", "content": "请查询北京天气，简短回答。"}]
    function = {
        "name": "get_weather",
        "description": "Look up the current weather in a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "中文城市名"}},
            "required": ["city"],
            "additionalProperties": False,
        },
    }
    request = {
        "model": "Qwen4-35B-A3B",
        "messages": messages,
        "tools": [{"type": "function", "function": function}],
        "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
        "temperature": 0,
        "max_tokens": 128,
    }
    if args.stream:
        with client.chat.completions.stream(**request) as stream:
            for event in stream:
                if event.type == "chunk":
                    for choice in event.chunk.choices:
                        if choice.delta.tool_calls:
                            print(choice.delta.tool_calls)
            result = stream.get_final_completion()
    else:
        result = client.chat.completions.create(**request)

    choice = result.choices[0]
    calls = choice.message.tool_calls or []
    if choice.finish_reason != "tool_calls" or len(calls) != 1:
        raise RuntimeError("Expected a single complete tool call")
    call = calls[0]
    # Check the exact action before using any model-provided data.
    if call.function.name != "get_weather" or json.loads(call.function.arguments) != {"city": "北京"}:
        raise ValueError("This demo only permits looking up 北京")

    # The client supplies a simulated result. No external weather API is called.
    messages.append(choice.message)
    messages.append({"role": "tool", "tool_call_id": call.id, "content": '{"city":"北京","temp_c":23}'})
    request["tool_choice"] = "none"
    reply = client.chat.completions.create(**request)
    print(reply.choices[0].message.content)


if __name__ == "__main__":
    main()
