"""Turn a pytest JUnit XML report into GitHub Actions annotations (one per failed test).

Annotations are public on public repositories, so failures can be read without signing in.
Usage: ``python scripts/ci_annotate.py junit.xml``
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET


def _escape(text: str) -> str:
    """GitHub workflow-command escaping for annotation messages."""
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def annotations(junit_path: str, limit: int = 20) -> list[str]:
    """``::error`` lines for failed or errored test cases (at most ``limit``)."""
    out: list[str] = []
    for case in ET.parse(junit_path).getroot().iter("testcase"):
        for kind in ("failure", "error"):
            node = case.find(kind)
            if node is None:
                continue
            name = f"{case.get('classname', '')}.{case.get('name', '')}"
            detail = (node.get("message") or "") + "\n" + (node.text or "")[-1500:]
            out.append(f"::error title={kind}: {name}::{_escape(detail.strip())}")
    return out[:limit]


if __name__ == "__main__":
    for line in annotations(sys.argv[1]):
        print(line)
