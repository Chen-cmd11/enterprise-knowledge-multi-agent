import json
from typing import List, Dict, Tuple
from app.llm_client import get_client
from app.config import CHAT_MODEL
from app.retrieval import retrieve_hybrid

client = get_client()


def _append_trace(state, node: str, data: dict):
    trace = state.get("trace", [])
    trace.append({"node": node, **data})
    state["trace"] = trace


def _dedupe_contexts(items: List[Dict]) -> List[Dict]:
    seen = set()
    out = []
    for c in items:
        key: Tuple[str, int] = (c.get("source", "unknown"), int(c.get("chunk_id", -1)))
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def _is_evidence_sufficient(question: str, contexts: List[Dict]) -> bool:
    if not contexts:
        return False

    q_prompt = (
        "判断证据是否足以回答问题，输出JSON：{\"sufficient\": true/false, \"reason\": \"...\"}。\n"
        f"问题: {question}\n"
        f"证据条数: {len(contexts)}\n"
        f"证据预览: {json.dumps([{'source': c.get('source'), 'chunk': c.get('chunk','')[:220]} for c in contexts[:4]], ensure_ascii=False)}"
    )
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": q_prompt}],
        temperature=0,
    )
    text = (resp.choices[0].message.content or "").strip()
    try:
        data = json.loads(text)
        return bool(data.get("sufficient", False))
    except Exception:
        return any(float(c.get("score", 0.0)) >= 0.5 for c in contexts)


def resolver_node(state):
    q = state["question"]
    prompt = (
        "将问题拆分为子任务，输出JSON，字段: intent, sub_tasks。"
        "sub_tasks每项包含type(search/calculate/finalize)和instruction。\n"
        f"问题: {q}"
    )
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    text = (resp.choices[0].message.content or "").strip()
    intent = "general"
    sub_tasks = [{"type": "search", "instruction": q}, {"type": "finalize", "instruction": "answer"}]
    try:
        data = json.loads(text)
        intent = data.get("intent", intent)
        parsed = data.get("sub_tasks", sub_tasks)
        if isinstance(parsed, list) and parsed:
            sub_tasks = parsed
    except Exception:
        pass
    state["intent"] = intent
    state["sub_tasks"] = sub_tasks
    _append_trace(state, "resolver", {"intent": intent, "tasks": len(sub_tasks)})
    return state


def router_node(state):
    if state.get("insufficient_evidence"):
        state["route"] = "finalize"
        _append_trace(state, "router", {"route": "finalize", "reason": "insufficient_evidence"})
        return state

    tasks = state.get("sub_tasks", [])
    if not tasks:
        state["route"] = "finalize"
        return state

    current = tasks.pop(0)
    state["sub_tasks"] = tasks
    t = current.get("type", "search")
    state["current_task"] = current

    if t == "calculate":
        state["route"] = "calculate"
    elif t == "finalize":
        state["route"] = "finalize"
    else:
        state["route"] = "search"
    _append_trace(state, "router", {"route": state["route"]})
    return state


def searcher_node(state):
    task = state.get("current_task", {})
    query = task.get("instruction", state["question"])
    role = state.get("role", "employee")
    dept = state.get("dept", "general")
    contexts = retrieve_hybrid(query, role=role, dept=dept)

    existing = state.get("contexts", [])
    merged = _dedupe_contexts(existing + contexts)
    state["contexts"] = merged

    _append_trace(state, "searcher", {"query": query, "hits": len(contexts), "merged_hits": len(merged)})
    return state


def coder_node(state):
    # No early evidence gate here; evaluate sufficiency once in reviewer.
    task = state.get("current_task", {})
    instruction = task.get("instruction", "")
    prompt = f"请只做结构化计算并简洁输出结果，不要编造数据。任务: {instruction}"
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    state["calc_result"] = (resp.choices[0].message.content or "").strip()
    _append_trace(state, "coder", {"done": True})
    return state


def reviewer_node(state):
    question = state["question"]
    contexts = _dedupe_contexts(state.get("contexts", []))
    detail = bool(state.get("detail", False))
    state["contexts"] = contexts

    sufficient = _is_evidence_sufficient(question, contexts)
    state["insufficient_evidence"] = not sufficient
    if not sufficient:
        state["final_answer"] = "拒答：当前知识库证据与问题相关性不足，请补充目标领域文档后再试。"
        state["review"] = "结论：通过\n建议：证据相关性不足，已执行拒答，建议补充文档并重建索引。"
        _append_trace(state, "reviewer", {"contexts": len(contexts), "rejected": True, "reason": "insufficient_relevance"})
        return state

    calc_result = state.get("calc_result", "")
    context_text = "\n\n".join([f"[来源:{c.get('source','unknown')}]\n{c.get('chunk','')[:800]}" for c in contexts[:8]])

    if detail:
        format_instruction = "输出详细分析版：包含结论、关键数据对比、主要归因、不可推断项、下一步建议。"
    else:
        format_instruction = (
            "输出简洁业务版，控制在180-260字。"
            "仅保留：结论、关键数据(最多3条)、主要原因(最多3点)、下一步建议(1条)。"
            "禁止输出大段表格、变量定义、方法学说明。"
        )

    prompt = (
        "基于给定证据回答问题；无证据时明确拒答。\n"
        f"{format_instruction}\n"
        f"问题: {question}\n"
        f"计算结果: {calc_result}\n"
        f"证据: \n{context_text}"
    )
    ans = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    final_answer = (ans.choices[0].message.content or "").strip()

    review_prompt = (
        "判断答案是否有幻觉/是否覆盖问题，输出：结论(通过/需补充)+一句建议。\n"
        f"问题: {question}\n答案: {final_answer}"
    )
    rv = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": review_prompt}],
        temperature=0,
    )
    state["final_answer"] = final_answer
    state["review"] = (rv.choices[0].message.content or "").strip()
    _append_trace(state, "reviewer", {"contexts": len(contexts), "rejected": False, "detail": detail})
    return state
