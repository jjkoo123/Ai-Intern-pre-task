"""Research Assistant Agent built with LangGraph.

Files in this package:
- state.py  : what the agent remembers
- tools.py  : web search, document search, factory database
- nodes.py  : planner, researcher, responder
- graph.py  : connects the nodes with edges
"""

import hashlib
from pathlib import Path


def code_fingerprint() -> str:
    """A fingerprint of the agent code ON DISK; it changes when agent/*.py changes."""
    files = sorted(Path(__file__).resolve().parent.glob("*.py"))
    return hashlib.md5(b"".join(f.read_bytes() for f in files)).hexdigest()


# The fingerprint of the code that is LOADED IN MEMORY right now. app.py
# compares it with the one on disk to notice new code after a push.
LOADED_FINGERPRINT = code_fingerprint()
