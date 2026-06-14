from typing import Dict, Set


def _split_acl(raw: str) -> Set[str]:
    # Normalize separators/spaces and drop empty tokens.
    return {token.strip() for token in (raw or "*").split("|") if token.strip()}


def parse_acl(meta: Dict) -> Dict[str, Set[str]]:
    roles = _split_acl(meta.get("acl_roles", "*"))
    depts = _split_acl(meta.get("acl_depts", "*"))
    # Defensive fallback
    if not roles:
        roles = {"*"}
    if not depts:
        depts = {"*"}
    return {"roles": roles, "depts": depts}


def is_allowed(meta: Dict, role: str, dept: str) -> bool:
    acl = parse_acl(meta)
    role_ok = "*" in acl["roles"] or role in acl["roles"]
    dept_ok = "*" in acl["depts"] or dept in acl["depts"]
    return role_ok and dept_ok
