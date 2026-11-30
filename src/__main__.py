"""Entry point: ``uv run python -m src`` or the portable executable."""

import multiprocessing
import os
import sys
from pathlib import Path

if __name__ == "__main__":
    # Worker processes must exit here before importing the UI or parsing arguments.
    multiprocessing.freeze_support()
    if getattr(sys, "frozen", False):
        application_dir = Path(sys.executable).resolve().parent
        os.environ.setdefault(
            "OPENAI_CONFIG_PATH", str(application_dir / "config" / "openai_config.yaml")
        )
    from src.app import main

    main()
