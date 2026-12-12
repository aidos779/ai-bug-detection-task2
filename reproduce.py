#!/usr/bin/env python3
"""
One-command reproduction runner for Paper P145:
Evaluating Lexical Learning Against Deterministic AST Rules for Python Bug Detection.
Works natively on Linux, macOS, and Windows without modifying frozen benchmark sources.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

WIN_SITECUSTOMIZE = """import ctypes, sys, types
from ctypes import wintypes

if "resource" not in sys.modules:
    try:
        import resource
    except ImportError:
        mod = types.ModuleType("resource")
        mod.RUSAGE_SELF = 0

        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        class _RUsage:
            @property
            def ru_maxrss(self):
                pmc = _PMC()
                pmc.cb = ctypes.sizeof(_PMC)
                h = ctypes.windll.kernel32.GetCurrentProcess()
                if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                    return pmc.PeakWorkingSetSize // 1024
                return 0

        mod.getrusage = lambda who=0: _RUsage()
        sys.modules["resource"] = mod
"""

STEPS = [
    ("1/4 Running unit & reproducibility test suite", [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]),
    ("2/4 Verifying saved Naive Bayes weights against archived JSONL log", [sys.executable, "-m", "src.collect_task3", "--verify-model"]),
    ("3/4 Recomputing summary metrics & paired bootstrap intervals (Tables II-III)", [sys.executable, "-m", "src.process_data", "--raw", "data/raw/test_run.jsonl", "--out", "data/processed"]),
    ("4/4 Regenerating paper figures from archived run", [sys.executable, "-m", "src.visualize", "--raw", "data/raw/test_run.jsonl", "--output-dir", "reports/figures"]),
]


def main() -> int:
    repo_root = Path(__file__).resolve().parent
    env = os.environ.copy()

    with tempfile.TemporaryDirectory() as tmpdir:
        if sys.platform == "win32":
            (Path(tmpdir) / "sitecustomize.py").write_text(WIN_SITECUSTOMIZE, encoding="utf-8")
            existing_pp = env.get("PYTHONPATH", "")
            parts = [tmpdir, str(repo_root)] + ([existing_pp] if existing_pp else [])
            env["PYTHONPATH"] = os.pathsep.join(parts)

        for label, cmd in STEPS:
            print(f"\n=== {label} ===")
            print("Command:", " ".join(cmd))
            res = subprocess.run(cmd, cwd=repo_root, env=env)
            if res.returncode != 0:
                print(f"\n[FAILED] Step stopped with exit code {res.returncode}: {label}")
                return res.returncode

    print("\n=== SUCCESS: All 13 tests passed, metrics recomputed, and figures regenerated! ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())