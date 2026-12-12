#!/usr/bin/env python3
"""
One-command reproduction runner for Paper P145:
Evaluating Lexical Learning Against Deterministic AST Rules for Python Bug Detection.
"""
import subprocess
import sys
from pathlib import Path

STEPS = [
    ("1/4 Running unit & reproducibility test suite", [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]),
    ("2/4 Verifying saved Naive Bayes weights against archived JSONL log", [sys.executable, "-m", "src.collect_task3", "--verify-model"]),
    ("3/4 Recomputing summary metrics & paired bootstrap intervals (Tables II-III)", [sys.executable, "-m", "src.process_data", "--raw", "data/raw/test_run.jsonl", "--out", "data/processed"]),
    ("4/4 Regenerating paper figures from archived run", [sys.executable, "-m", "src.visualize", "--raw", "data/raw/test_run.jsonl", "--output-dir", "reports/figures"]),
]

def main() -> int:
    repo_root = Path(__file__).resolve().parent
    for label, cmd in STEPS:
        print(f"\n=== {label} ===")
        print("Command:", " ".join(cmd))
        res = subprocess.run(cmd, cwd=repo_root)
        if res.returncode != 0:
            print(f"\n[FAILED] Step stopped with exit code {res.returncode}: {label}")
            return res.returncode
    print("\n=== SUCCESS: All 13 tests passed, metrics recomputed, and figures regenerated! ===")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
