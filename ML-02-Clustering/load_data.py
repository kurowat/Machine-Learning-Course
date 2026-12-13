#!/usr/bin/env python3
"""Load the raw household power dataset and keep only the needed columns.

What it does:
    Reads the UCI "household_power_consumption" text file (semicolon separated)
    and keeps only Date, Time and the three sub-metering columns, so the rest
    of the pipeline has a small, clean starting CSV.

Input:
    datasets/household_power_consumption.txt
        Raw UCI data, ";"-separated, "?" marks missing values.

Output:
    results/raw.csv
        Columns: Date, Time, Sub_metering_1, Sub_metering_2, Sub_metering_3
        (missing values kept verbatim as "?").
"""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
INPUT_FILE = HERE / "datasets" / "household_power_consumption.txt"
OUTPUT_FILE = HERE / "results" / "raw.csv"

COLUMNS = ["Date", "Time", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]


def main():
    df = pd.read_csv(INPUT_FILE, sep=";", usecols=COLUMNS, low_memory=False)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print(f"Saved: {OUTPUT_FILE}")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {list(df.columns)}")


if __name__ == "__main__":
    main()
