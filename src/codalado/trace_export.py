"""Local JSONL trace export (homework 9): one file per day under ``.codalado/traces/``.

Adapter layer: it writes files. ``.codalado`` is never indexed or attached to an external
request (``codalado.security.is_forbidden_path``); records are already redacted by the
tracer, which also catches every error raised here.
"""

import json
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any


class JsonlTraceExporter:
    def __init__(self, directory: Path, *, today: Callable[[], date] = date.today) -> None:
        self.directory = directory
        self._today = today

    def path(self) -> Path:
        return self.directory / f"traces-{self._today().isoformat()}.jsonl"

    def export(self, records: Sequence[Mapping[str, Any]]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        lines = "".join(
            json.dumps(record, ensure_ascii=False, default=str) + "\n" for record in records
        )
        with self.path().open("a", encoding="utf-8") as file:
            file.write(lines)
