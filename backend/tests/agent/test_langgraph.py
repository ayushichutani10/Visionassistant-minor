"""B2 graph compatibility only. No production graph or ML execution."""

from typing import Literal, TypedDict

import pytest


class SmokeState(TypedDict):
    image_available: bool
    action: str
    finished: bool


@pytest.mark.parametrize(("available", "expected"), [(True, "ready"), (False, "request_image")])
def test_typed_conditional_graph_terminates_without_tracing(monkeypatch, available, expected):
    from langgraph.graph import END, START, StateGraph
    from langsmith import tracing_context

    # The explicit context must override externally enabled tracing.
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")

    def prepare(state: SmokeState):
        return {"finished": False}

    def route(state: SmokeState) -> Literal["ready", "request_image"]:
        return "ready" if state["image_available"] else "request_image"

    def ready(state: SmokeState):
        return {"action": "ready", "finished": True}

    def request_image(state: SmokeState):
        return {"action": "request_image", "finished": True}

    builder = StateGraph(SmokeState)
    builder.add_node("prepare", prepare)
    builder.add_node("ready", ready)
    builder.add_node("request_image", request_image)
    builder.add_edge(START, "prepare")
    builder.add_conditional_edges("prepare", route)
    builder.add_edge("ready", END)
    builder.add_edge("request_image", END)
    graph = builder.compile()
    with tracing_context(enabled=False):
        result = graph.invoke({"image_available": available, "action": "", "finished": False},
                              config={"recursion_limit": 4, "callbacks": []})
    assert result == {"image_available": available, "action": expected, "finished": True}
