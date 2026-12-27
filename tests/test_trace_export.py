"""Local JSONL trace export."""

import json
from datetime import date

from codalado.trace_export import JsonlTraceExporter


def test_records_are_appended_as_json_lines_per_day(tmp_path) -> None:
    exporter = JsonlTraceExporter(tmp_path / "traces", today=lambda: date(2026, 12, 24))

    exporter.export([{"name": "a", "attributes": {"text": "привет"}}])
    exporter.export([{"name": "b"}])

    path = tmp_path / "traces" / "traces-2026-12-24.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["name"] for line in lines] == ["a", "b"]
    assert "привет" in lines[0]
