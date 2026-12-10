import asyncio
import sys
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, TypedDict

import mcp_types
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool, ToolException
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from mcp import Client, StdioServerParameters

from answer import ANSWER_MODEL, PROMPT_V2, citations

ROOT = Path(__file__).resolve().parent.parent
SERVER = StdioServerParameters(command="uv", args=["run", "--directory", str(ROOT), "python", "src/mcp_server.py"])
RECURSION_LIMIT = 12


def system_prompt() -> str:
    base = PROMPT_V2.split("Fragmenty:")[0]
    for old, new in [
        ("podanych niżej", "zwróconych przez narzędzia search_law i get_article"),
        ("w formie z nagłówka fragmentu", "w formie pola ref z wyników narzędzi"),
        ("Cytuj tylko fragmenty z listy.", "Cytuj tylko fragmenty zwrócone przez narzędzia."),
    ]:
        assert old in base, old
        base = base.replace(old, new)
    return base + """Jak szukać:
- Indeks jest po polsku. Zanim wywołasz search_law, sam przetłumacz pytanie na polski, używając terminów ustawy (np. ПМЖ → zezwolenie na pobyt stały, карта побыту → karta pobytu, Карта поляка → Karta Polaka).
- Jeśli wyniki nie odpowiadają na pytanie, szukaj ponownie innymi słowami.
- Jeśli ustęp odsyła do innych przepisów («o którym mowa w art. N»), przeczytaj wskazany artykuł w całości przez get_article.
- Gdy masz dość fragmentów, odpowiedz bez dalszych wywołań narzędzi."""


SYSTEM = system_prompt()


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def mcp_tool(client: Client, spec: mcp_types.Tool) -> BaseTool:
    async def call(**args: Any) -> tuple[str, list[dict]]:
        r = await client.call_tool(spec.name, args)
        text = "\n".join(c.text for c in r.content if isinstance(c, mcp_types.TextContent))
        if r.is_error:
            raise ToolException(text)
        return text or "[]", (r.structured_content or {}).get("result", [])

    return StructuredTool.from_function(
        coroutine=call, name=spec.name, description=spec.description or "",
        args_schema=spec.input_schema, response_format="content_and_artifact",
    )


@asynccontextmanager
async def law_tools() -> AsyncIterator[list[BaseTool]]:
    async with Client(SERVER) as client:
        yield [mcp_tool(client, t) for t in (await client.list_tools()).tools]


def build_graph(model: BaseChatModel, tools: list[BaseTool]) -> CompiledStateGraph:
    llm = model.bind_tools(tools)

    async def call_model(state: State) -> dict:
        return {"messages": [await llm.ainvoke([SystemMessage(SYSTEM), *state["messages"]])]}

    def route(state: State) -> str:
        last = state["messages"][-1]
        return "tools" if isinstance(last, AIMessage) and last.tool_calls else END

    g = StateGraph(State)
    g.add_node("model", call_model)
    g.add_node("tools", ToolNode(tools))
    g.add_edge(START, "model")
    g.add_conditional_edges("model", route, ["tools", END])
    g.add_edge("tools", "model")
    return g.compile()


def chat_model() -> ChatAnthropic:
    return ChatAnthropic(model_name=ANSWER_MODEL, max_tokens_to_sample=4096, timeout=60, max_retries=2, stop=None)


async def run_agent(question: str, graph: CompiledStateGraph | None = None) -> dict:
    if graph is None:
        async with law_tools() as tools:
            return await run_agent(question, build_graph(chat_model(), tools))
    start = time.perf_counter()
    messages: list[AnyMessage] = [HumanMessage(question)]
    hit_limit = False
    try:
        async for state in graph.astream({"messages": messages}, {"recursion_limit": RECURSION_LIMIT}, stream_mode="values"):
            messages = state["messages"]
    except GraphRecursionError:
        hit_limit = True
    ais = [m for m in messages if isinstance(m, AIMessage)]
    last = ais[-1] if ais else None
    text = last.text.strip() if last and not last.tool_calls else ""
    calls: list[dict[str, Any]] = [{"name": c["name"], "args": c["args"]} for m in ais for c in m.tool_calls]
    context = list(dict.fromkeys(
        item["ref"] for m in messages if isinstance(m, ToolMessage) and isinstance(m.artifact, list)
        for item in m.artifact if "ref" in item
    ))
    cited = citations(text)
    return {
        "answer": text,
        "query": [c["args"].get("query") for c in calls if c["name"] == "search_law"],
        "context": context,
        "cited": cited,
        "not_retrieved": [c for c in cited if c not in context],
        "tool_calls": calls,
        "hit_limit": hit_limit,
        "input_tokens": sum(m.usage_metadata["input_tokens"] for m in ais if m.usage_metadata),
        "output_tokens": sum(m.usage_metadata["output_tokens"] for m in ais if m.usage_metadata),
        "seconds": round(time.perf_counter() - start, 1),
    }


if __name__ == "__main__":
    r = asyncio.run(run_agent(sys.argv[1]))
    print(r["answer"] or "(нет ответа: упёрся в recursion_limit)")
    print("\ntool calls:")
    for i, c in enumerate(r["tool_calls"], 1):
        print(f"  {i}. {c['name']}({c['args']})")
    print("в контексте:", ", ".join(r["context"]))
    if r["not_retrieved"]:
        print("⚠ цитаты не из найденного:", ", ".join(r["not_retrieved"]))
    print(f"токены: {r['input_tokens']} in / {r['output_tokens']} out, {r['seconds']} с")
