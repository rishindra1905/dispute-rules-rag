"""One command per common task, on Windows, macOS and Linux alike.

    python run.py setup      create .venv and install everything (no API key needed)
    python run.py demo       build the index on the sample corpus, ask two questions, run the eval
    python run.py test       lint + unit tests
    python run.py eval       run the eval and fail if a gated metric fell below the baseline
    python run.py ask "..."  answer one question with citations (sample corpus)
    python run.py serve      API and web page on http://localhost:8000
    python run.py live       download the public documents and index them (needs internet)
    python run.py ask-live "..."  answer one question from the public documents

(Plain Python instead of a Makefile, because `make` is not installed on Windows.)
"""

from __future__ import annotations

import os
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
BIN = VENV / ("Scripts" if os.name == "nt" else "bin")
PY = BIN / ("python.exe" if os.name == "nt" else "python")
SAMPLE = {"SOURCE_MODE": "sample", "DUCKDB_PATH": str(ROOT / "index.duckdb")}
LIVE = {"SOURCE_MODE": "live", "DUCKDB_PATH": str(ROOT / "live_index.duckdb")}


def sh(*cmd, env=None):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=ROOT, env={**os.environ, **(env or {})}, check=True)


def require_venv():
    if not PY.exists():
        sys.exit("Run `python run.py setup` first (on Windows: `py run.py setup`).")


def setup():
    if not PY.exists():
        venv.create(VENV, with_pip=True)
    sh(PY, "-m", "pip", "install", "--upgrade", "pip")
    sh(PY, "-m", "pip", "install", "-r", "requirements-dev.txt")


def demo():
    require_venv()
    (ROOT / "index.duckdb").unlink(missing_ok=True)
    sh(PY, "-m", "dispute_rag", "build", env=SAMPLE)
    sh(PY, "-m", "dispute_rag", "check", env=SAMPLE)
    sh(PY, "-m", "dispute_rag", "ask", "What evidence wins a Visa 13.1 merchandise not received dispute?", env=SAMPLE)
    sh(PY, "-m", "dispute_rag", "ask", "How does Visa Compelling Evidence 3.0 work?", env=SAMPLE)
    sh(PY, "-m", "dispute_rag", "eval", "--matrix", env=SAMPLE)


def serve():
    """API and web page on http://localhost:8000 (build the page first: cd web, npm ci, npm run build)."""
    require_venv()
    sh(PY, "-m", "uvicorn", "dispute_rag.api:app", "--port", "8000", env=SAMPLE)


def test():
    require_venv()
    sh(PY, "-m", "ruff", "check", ".")
    sh(PY, "-m", "ruff", "format", "--check", ".")
    sh(PY, "-m", "pytest", "-q")


def evaluate():
    require_venv()
    env = {**SAMPLE, "EMBEDDER": "onnx"}  # the baseline is recorded with the embedder that ships
    sh(PY, "-m", "dispute_rag", "build", env=env)
    sh(PY, "-m", "dispute_rag", "eval", "--check-baseline", env=env)


def _question() -> str:
    if len(sys.argv) < 3:
        sys.exit(f'Usage: python run.py {sys.argv[1]} "your question"')
    return " ".join(sys.argv[2:])


def ask():
    require_venv()
    sh(PY, "-m", "dispute_rag", "ask", _question(), env=SAMPLE)


def live():
    require_venv()
    sh(PY, "-m", "dispute_rag", "fetch", env=LIVE)
    sh(PY, "-m", "dispute_rag", "build", env=LIVE)
    sh(PY, "-m", "dispute_rag", "check", env=LIVE)
    sh(PY, "-m", "dispute_rag", "ask", "What evidence wins a Visa 13.1 merchandise not received dispute?", env=LIVE)


def ask_live():
    require_venv()
    sh(PY, "-m", "dispute_rag", "ask", _question(), env=LIVE)


TASKS = {
    "setup": setup,
    "demo": demo,
    "test": test,
    "eval": evaluate,
    "ask": ask,
    "serve": serve,
    "live": live,
    "ask-live": ask_live,
}
TAKES_QUESTION = {"ask", "ask-live"}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in TASKS or (sys.argv[1] not in TAKES_QUESTION and len(sys.argv) != 2):
        sys.exit(__doc__)
    TASKS[sys.argv[1]]()
