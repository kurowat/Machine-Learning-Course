#!/usr/bin/env python3
"""Run the whole pipeline end to end, one script after another.

Output:
    results/*.csv / *.pkl, figures/*.png
"""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = [
    "load_data.py",
    "preprocess.py",
    "tune_knn.py",
    "train_knn.py",
    "evaluation.py",
    "plot_result.py",
]


def main():
    for name in SCRIPTS:
        print(f"--- Running {name} ---", flush=True)
        subprocess.run([sys.executable, str(HERE / name)], check=True)
    print("--- Pipeline finished ---", flush=True)


if __name__ == "__main__":
    main()
