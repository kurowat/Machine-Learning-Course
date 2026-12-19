#!/usr/bin/env python3
"""Run the whole pipeline end to end, one script after another.

What it does:
    Runs each step in SCRIPTS (below) with the current Python interpreter
    and stops on the first failure. Each step reads the previous step's
    files, starting from datasets/household_power_consumption.txt.

Output:
    results/*.csv  (raw, daily features, features+label, tuning, predictions,
                    metrics, importances)
    results/*.pkl  (tuned + baseline Decision Tree models)
    figures/*.png  (numbered plots 01_..08_)
"""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = [
    "load_data.py",
    "preprocess.py",
    "build_features.py",
    "tune_decision_tree.py",
    "train_decision_tree.py",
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
