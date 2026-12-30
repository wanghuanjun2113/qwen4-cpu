"""Verify real tool calls, streamed token IDs and simulated results on a running server."""

import argparse
import json

from client import Client
from openai import DefaultHttpxClient, OpenAI


def tool(name, description, **properties):
    schema = dict(
        type="object", properties=properties, required=list(properties), additionalProperties=False
    )
    return dict(type="function", function=dict(name=name, description=description, parameters=schema))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18329)
    parser.add_argument("--kernel", help="Fail if the server is running a different CPU kernel")
    args = parser.parse_args()
    http = Client(args.port)
    health = http.get("/health")
    assert health["backend"] == "cpu"
    if args.kernel:
        assert health["cpu_kernel"] == args.kernel, health["cpu_kernel"]
    sdk = OpenAI(
        api_key="unused",
        base_url=http.url + "/v1",
        http_client=DefaultHttpxClient(trust_env=False),
        max_retries=0,
        timeout=60,
    )
    chat = sdk.chat.completions
    question = (
        "请同时调用 get_weather 两次，分别查询北京和上海的实时气温，每个城市一次。"
        "收到结果后只需依次列出这两个城市和各自的温度。"
    )
    messages = [dict(role="user", content=question)]
    tools = [
        tool("get_weather", "查询一个城市的当前气温。city 只填中文城市名。", city={"type": "string"}),
        tool("current_time", "读取当前时间，无参数。"),
    ]
    options = dict(model=health["model"], max_tokens=160, temperature=0)
    query = dict(**options, messages=messages, tools=tools, tool_choice="required")
    prompt = http.get("/tokenize", query)["tokens"]
    plain = chat.create(**query)
    assert plain.usage.prompt_tokens == len(prompt)
    with chat.stream(**query) as stream:
        ids = [
            choice.delta.token_id
            for event in stream
            if event.type == "chunk"
            for choice in event.chunk.choices
        ]
        streamed = stream.get_final_completion()
    assert len(ids) == plain.usage.completion_tokens
    raw_ids, _, _ = http.run(prompt, len(ids), "raw")
    assert ids == raw_ids

    seen = set()
    for result in (plain, streamed):
        choice = result.choices[0]
        calls = choice.message.tool_calls
        assert choice.finish_reason == "tool_calls" and len(calls) == 2
        results = []
        # Only return fixed local fixtures. Never execute a function supplied by the model.
        for call, city, temp in zip(calls, ["北京", "上海"], [20, 21]):
            assert call.id and call.id not in seen
            seen.add(call.id)
            assert call.function.name == "get_weather"
            assert json.loads(call.function.arguments) == {"city": city}
            value = json.dumps(dict(city=city, temp_c=temp), ensure_ascii=False)
            results.append(dict(role="tool", tool_call_id=call.id, content=value))
        history = [*messages, choice.message, *reversed(results)]
        reply = chat.create(**options, messages=history, tools=tools, tool_choice="none")
        text = reply.choices[0].message.content
        assert 0 <= text.find("北京") < text.find("20") < text.find("上海") < text.find("21"), text

    single = chat.create(**query, parallel_tool_calls=False)
    assert len(single.choices[0].message.tool_calls) == 1
    cut = chat.create(**{**query, "max_tokens": 1}).choices[0]
    assert cut.finish_reason == "length" and not cut.message.tool_calls
    print(f"{health['cpu_kernel']}: JSON, SSE, {len(ids)} raw IDs, reversed results and truncation OK")


if __name__ == "__main__":
    main()
