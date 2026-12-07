import os
import json
import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI
from openai.types.responses import FunctionToolParam, ResponseInputParam

import asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from validate_lab import value_of
from mcp_bridge import execute_tool
from host import SYSTEM

load_dotenv()

api_key = os.environ["DEEPSEEK_API_KEY"]

llm_client = AsyncOpenAI(
    base_url="https://api.deepseek.com",
    api_key=api_key,
)


async def main():
    async with stdio_client(
        StdioServerParameters(
            command="/usr/bin/ssh",
            args=[
                "-T",
                "-o",
                "BatchMode=yes",
                "oslab",
                "~/oslab2403/src/.venv/bin/python",
                "~/oslab2403/src/server.py",
            ],
        ),
    ) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()

            listed = await s.list_tools()
            tools: list[FunctionToolParam] = []
            definitions = {}

            for t in listed.tools:
                schema = dict(t.inputSchema)
                schema["additionalProperties"] = False
                tools.append(
                    {
                        "type": "function",
                        "name": t.name,
                        "description": t.description or "",
                        "parameters": schema,
                        "strict": False,
                    }
                )
                definitions[t.name] = {"name": t.name, "parameters": schema}

            history: list = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": args.question},
            ]
            trace, usage_log, known_pids = [], [], set()
            answer, status = "", "incomplete"

            for round_num in range(1, args.max_rounds + 1):
                response = await llm_client.responses.create(
                    model="deepseek-flash",
                    input=history,
                    tools=tools,
                    tool_choice="auto",
                )
                if response.usage:
                    usage_log.append(response.usage.model_dump(mode="json"))
                history.extend(response.output)

                calls = [
                    item for item in response.output if item.type == "function_call"
                ]
                if not calls:
                    answer = response.output_text.strip()
                    status = (
                        "completed"
                        if trace and all(t["result"].get("ok") for t in trace)
                        else "partial"
                    )
                    break

                for item in calls:
                    bridge_call = {
                        "type": "function",
                        "function": {"name": item.name, "arguments": item.arguments},
                    }
                    value = await execute_tool(
                        s, bridge_call, definitions, 16384, known_pids
                    )
                    print(
                        f"[round {round_num}] MCP {item.name}: ok={value.get('ok')} error={value.get('error')}",
                        file=sys.stderr,
                    )
                    trace.append(
                        {
                            "round": round_num,
                            "tool_call_id": item.call_id,
                            "tool": item.name,
                            "arguments": item.arguments,
                            "result": value,
                        }
                    )
                    history.append(
                        {
                            "type": "function_call_output",
                            "call_id": item.call_id,
                            "output": json.dumps(value, ensure_ascii=False),
                        }
                    )

            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            report = {
                "mode": "cloud_llm_real_mcp",
                "model_requests": len(usage_log),
                "model_usage": usage_log,
                "question": args.question,
                "model": "deepseek-flash",
                "status": status,
                "tool_calls": len(trace),
                "usage": usage_log,
                "trace": trace,
                "answer": answer,
            }
            out_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(answer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--output", default="evidence/task3-run.json")
    parser.add_argument("--max-rounds", type=int, default=6)
    args = parser.parse_args()

    asyncio.run(main())
