from typing import TypedDict, List, Dict, Literal


class AgentState(TypedDict, total=False):
    question: str
    user_id: str
    role: str
    dept: str
    detail: bool
    intent: str
    sub_tasks: List[Dict]
    route: Literal["search", "calculate", "finalize"]
    current_task: Dict
    contexts: List[Dict]
    calc_result: str
    draft_answer: str
    final_answer: str
    review: str
    trace: List[Dict]
    reject_reason: str
    insufficient_evidence: bool
