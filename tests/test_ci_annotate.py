"""CI helper: JUnit failures become GitHub annotations."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ci_annotate.py"


def test_failures_become_escaped_annotations(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("ci_annotate", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    junit = tmp_path / "j.xml"
    junit.write_text(
        '<testsuites><testsuite><testcase classname="t.a" name="ok"/>'
        '<testcase classname="t.a" name="bad"><failure message="assert 1 == 2">line1\n50%</failure>'
        "</testcase></testsuite></testsuites>"
    )
    lines = mod.annotations(str(junit))
    assert len(lines) == 1 and lines[0].startswith("::error title=failure: t.a.bad::")
    assert "%0A" in lines[0] and "50%25" in lines[0]
