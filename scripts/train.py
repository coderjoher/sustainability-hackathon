"""Train the model, evaluate it and write the submission.  Usage: python scripts/train.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dustcore.pipeline import run  # noqa: E402

if __name__ == "__main__":
    run()
