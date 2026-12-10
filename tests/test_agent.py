import asyncio

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool

from agent import SYSTEM, build_graph, run_agent


CALLS: list[str] = []


class FakeModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def fake_search_law(query: str) -> tuple[str, list[dict]]:
    """Search the law."""
    CALLS.append(query)
    hits = [{"ref": "art. 195 ust. 1", "text": "Karta Polaka"}, {"ref": "art. 197 ust. 1", "text": "odmowa"}]
    return str(hits), hits


def make_graph():
    model = FakeModel(messages=iter([
        AIMessage("", tool_calls=[{"name": "search_law", "args": {"query": "Karta Polaka pobyt stały"}, "id": "t1"}],
                  usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}),
        AIMessage("Да, можно [art. 195 ust. 1], но откажут по [art. 197 ust. 1] и [art. 5].",
                  usage_metadata={"input_tokens": 300, "output_tokens": 20, "total_tokens": 320}),
    ]))
    tool = StructuredTool.from_function(fake_search_law, name="search_law", response_format="content_and_artifact")
    return build_graph(model, [tool])


def test_graph_calls_tool_then_answers():
    CALLS.clear()
    r = asyncio.run(run_agent("Можно ли получить ПМЖ по Карте поляка?", make_graph()))
    assert CALLS == ["Karta Polaka pobyt stały"]
    assert r["tool_calls"] == [{"name": "search_law", "args": {"query": "Karta Polaka pobyt stały"}}]
    assert r["answer"].startswith("Да, можно")
    assert r["context"] == ["art. 195 ust. 1", "art. 197 ust. 1"]
    assert r["cited"] == ["art. 195 ust. 1", "art. 197 ust. 1", "art. 5"]
    assert r["not_retrieved"] == ["art. 5"]
    assert (r["input_tokens"], r["output_tokens"]) == (400, 30)
    assert r["hit_limit"] is False


def test_run_agent_keys():
    r = asyncio.run(run_agent("x", make_graph()))
    assert set(r) == {"answer", "query", "context", "cited", "not_retrieved", "tool_calls",
                      "hit_limit", "input_tokens", "output_tokens", "seconds"}
    assert r["query"] == ["Karta Polaka pobyt stały"]


def test_system_prompt_adapted_from_v2():
    assert "{context}" not in SYSTEM and "{question}" not in SYSTEM
    assert "zwróconych przez narzędzia" in SYSTEM
    assert "В найденных статьях ответа нет" in SYSTEM
