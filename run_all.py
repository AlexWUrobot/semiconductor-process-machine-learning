"""Regenerate every figure and GIF, running the demos in parallel.

    python run_all.py              # everything
    python run_all.py 04 07        # only the demos whose names start with these
"""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEMOS = sorted((Path(__file__).resolve().parent / "demos").glob("[0-9]*.py"))


def run(path):
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    start = time.time()
    p = subprocess.run([sys.executable, str(path)], env=env, text=True, capture_output=True)
    print(f"[{time.time() - start:5.1f}s] {path.name}: {(p.stdout if p.returncode == 0 else p.stderr).strip()}",
          flush=True)
    return p.returncode


if __name__ == "__main__":
    wanted = [d for d in DEMOS if len(sys.argv) < 2 or d.name.startswith(tuple(sys.argv[1:]))]
    if not wanted:
        sys.exit("no demo matches")
    with ThreadPoolExecutor(max(1, min(8, (os.cpu_count() or 2) - 1))) as pool:
        sys.exit(any(list(pool.map(run, wanted))))
