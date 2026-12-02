"""Entry point for the CPU smoke test (see src/smoke_test.py)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.smoke_test import run_smoke_test

if __name__ == "__main__":
    run_smoke_test()
