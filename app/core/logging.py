import json
import logging
from datetime import datetime
from typing import Any, Dict, Optional

logger = logging.getLogger("ai_gateway")

def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(level=level, format="%(message)s")

def log_event(
    *,
    level: str,
    message: str,
    request_id: Optional[str] = None,
    **fields: Any
) -> None:
    payload: Dict[str, Any] = {
        "ts": datetime.utcnow().isoformat() + "Z",
        "level": level.upper(),
        "msg": message,
    }
    if request_id:
        payload["request_id"] = request_id
    if fields:
        payload.update(fields)

    text = json.dumps(payload, ensure_ascii=False)

    if level.lower() == "error":
        logger.error(text)
    elif level.lower() == "warning":
        logger.warning(text)
    else:
        logger.info(text)
