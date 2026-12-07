"""Per-turn token telemetry (JSONL) for local inference backends.

One record per model turn: model, prompt_eval_count, eval_count, total_duration
(Ollama reports these in the final streamed chunk; durations are nanoseconds).
"""

from __future__ import annotations
import json
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

_lock = threading.Lock()


@dataclass
class TurnUsage:
    model: str
    backend: str
    prompt_eval_count: int
    eval_count: int
    total_duration_ns: int
    wall_sec: float
    num_ctx: Optional[int] = None
    num_predict: Optional[int] = None
    done_reason: Optional[str] = None
    timestamp: float = 0.0

    @classmethod
    def from_ollama_final(cls, data: Dict[str, Any], model: str, wall_sec: float,
                          num_ctx: Optional[int], num_predict: Optional[int]) -> "TurnUsage":
        return cls(
            model=model,
            backend="ollama",
            prompt_eval_count=int(data.get("prompt_eval_count") or 0),
            eval_count=int(data.get("eval_count") or 0),
            total_duration_ns=int(data.get("total_duration") or 0),
            wall_sec=round(wall_sec, 3),
            num_ctx=num_ctx,
            num_predict=num_predict,
            done_reason=data.get("done_reason"),
            timestamp=time.time(),
        )


def append_jsonl(path: Optional[Path], usage: TurnUsage) -> None:
    """Append one usage record; no-op when path is None."""
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock, path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(asdict(usage)) + "\n")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
