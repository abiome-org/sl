"""CLI entrypoint for the Principia world model package (`src/principia/`)."""

from __future__ import annotations

from pathlib import Path
import sys

# Avoid shadowing the installed `principia` package when run as `python models/principia.py`.
_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path = [p for p in sys.path if Path(p or ".").resolve() != _SCRIPT_DIR]

from principia.cli import main

if __name__ == "__main__":
    main()
