"""Regression tests for direct Qwen timeline generation and publication."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data" / "qwen"))
try:
    from pipeline import direct_events, draft_schema
    from publish_chunks import collect
finally:
    sys.path.pop(0)


def event(a, b):
    return dict(start_time=a, end_time=b, scene="table", left_hand="still", right_hand="moving")


class Timeline(unittest.TestCase):
    def test_empty_boundary(self):
        raw = dict(first=event(0, 0), remaining=[event(0, 1), event(1, 1), event(1, 2)])
        self.assertEqual(direct_events(raw, 0, 2), [event(0, 1), event(1, 2)])
        schema = draft_schema([], 0, 1, rich=True)
        self.assertEqual(schema["properties"]["first"]["properties"]["end_time"]["enum"], [1])

    def test_reject_discontinuities(self):
        for a, b in [(1.1, 2), (.9, 2), (1, 1.9), (1, 2.1), (1, .8)]:
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                direct_events(dict(first=event(0, 1), remaining=[event(a, b)]), 0, 2)

    def test_existing_window(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            (root / "windows").mkdir()
            (root / "annotation.json").write_text(json.dumps(dict(description="pick")))
            job = dict(output=path, training_chunks_us=[[0, 1999999]])
            for start, expected in [(1, 1), (1.2, 0)]:
                events = [event(0, 0), event(0, 1), event(start, 2)]
                window = dict(start_time=0, end_time=2, final=dict(subtasks=events))
                (root / "windows" / "w0.json").write_text(json.dumps(window))
                self.assertEqual(collect(job)[2], expected)
