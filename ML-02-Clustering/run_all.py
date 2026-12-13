#!/usr/bin/env python3
"""Run the whole pipeline end to end, one script after another.

What it does:
    Runs each pipeline step with the current Python interpreter and stops on
    the first failure. Order:
        load_data -> preprocess -> k_mean -> evaluation -> tune_k_mean -> plot_result

Input:
    None directly; each step reads the files produced by the previous steps
    (starting from datasets/household_power_consumption.txt).

Output:
    results/*.csv  (raw, daily features, elbow, clusters, evaluation, tuning)
    figures/*.png  (numbered plots 01_..14_)
"""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = [
    "load_data.py",
    "preprocess.py",
    "k_mean.py",
    "evaluation.py",
    "tune_k_mean.py",
    "plot_result.py",
]


def main():
    for name in SCRIPTS:
        print(f"--- Running {name} ---", flush=True)
        subprocess.run([sys.executable, str(HERE / name)], check=True)
    print("--- Pipeline finished ---", flush=True)


if __name__ == "__main__":
    main()
