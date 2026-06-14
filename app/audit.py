import json
from datetime import datetime
from pathlib import Path
from app.config import AUDIT_LOG_PATH


def write_audit(event: dict) -> None:
    Path(AUDIT_LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
    payload = {"ts": datetime.utcnow().isoformat() + "Z", **event}
    with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")
