from langgraph.graph import StateGraph, END
from app.graph.state import AgentState
from app.graph.nodes import resolver_node, router_node, searcher_node, coder_node, reviewer_node


def _route_after_router(state: AgentState):
    route = state.get("route", "finalize")
    if route == "search":
        return "searcher"
    if route == "calculate":
        return "coder"
    return "reviewer"


def _route_after_worker(state: AgentState):
    # keep draining tasks, then finalize
    if state.get("sub_tasks"):
        return "router"
    return "reviewer"


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("resolver", resolver_node)
    g.add_node("router", router_node)
    g.add_node("searcher", searcher_node)
    g.add_node("coder", coder_node)
    g.add_node("reviewer", reviewer_node)

    g.set_entry_point("resolver")
    g.add_edge("resolver", "router")
    g.add_conditional_edges("router", _route_after_router, {
        "searcher": "searcher",
        "coder": "coder",
        "reviewer": "reviewer",
    })
    g.add_conditional_edges("searcher", _route_after_worker, {"router": "router", "reviewer": "reviewer"})
    g.add_conditional_edges("coder", _route_after_worker, {"router": "router", "reviewer": "reviewer"})
    g.add_edge("reviewer", END)
    return g.compile()
