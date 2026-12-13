#!/usr/bin/env python3
"""Clean the raw minute data and turn it into 12 daily period features.

What it does:
    1. Loads results/raw.csv (Date, Time, Sub_metering_1-3).
    2. Removes days with >= 10 missing sub-metering minutes.
    3. Forward-fills the remaining missing minutes.
    4. Drops partial days (anything without a full 24 h = 1440 minutes).
    5. Renames meters: Sub_metering_1 -> Kitchen, Sub_metering_2 -> Laundry_Room,
       Sub_metering_3 -> HVAC_WaterHeater.
    6. Splits each day into periods:
           Night:     00:00 - 05:59
           Morning:   06:00 - 11:59
           Afternoon: 12:00 - 17:59
           Evening:   18:00 - 23:59
    7. Sums the minutes into one value per meter per period (12 features).

Input:
    results/raw.csv
        Columns: Date, Time, Sub_metering_1, Sub_metering_2, Sub_metering_3

Output:
    results/daily_features.csv
        One row per complete day (~1,411 days).
        Columns: Date, Kitchen_Night, Kitchen_Morning, Kitchen_Afternoon,
                 Kitchen_Evening, Laundry_Room_Night, ..., HVAC_WaterHeater_Evening
"""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
INPUT_FILE = HERE / "results" / "raw.csv"
OUTPUT_FILE = HERE / "results" / "daily_features.csv"

RAW_COLS = ["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]
RENAME = {
    "Sub_metering_1": "Kitchen",
    "Sub_metering_2": "Laundry_Room",
    "Sub_metering_3": "HVAC_WaterHeater",
}
BASE_COLS = ["Kitchen", "Laundry_Room", "HVAC_WaterHeater"]
PERIODS = ["Night", "Morning", "Afternoon", "Evening"]
MISSING_THRESHOLD = 10
MINUTES_PER_DAY = 1440


def get_period(hour):
    if hour <= 5:
        return "Night"
    if hour <= 11:
        return "Morning"
    if hour <= 17:
        return "Afternoon"
    return "Evening"


def main():
    # 1. Load
    df = pd.read_csv(INPUT_FILE, na_values=["?", ""])
    df["datetime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S", errors="coerce"
    )
    df = df.dropna(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)
    df = df.rename(columns=RENAME)
    df["day"] = df["datetime"].dt.date

    # 2. Remove days with >= 10 missing sub-metering minutes
    missing_row = df[BASE_COLS].isna().any(axis=1)
    missing_per_day = missing_row.groupby(df["day"]).sum()
    bad_days = missing_per_day[missing_per_day >= MISSING_THRESHOLD].index
    df = df[~df["day"].isin(bad_days)].copy()

    # 3. Forward-fill remaining missing minutes
    missing_before = int(df[BASE_COLS].isna().any(axis=1).sum())
    df[BASE_COLS] = df[BASE_COLS].ffill()

    # 4. Drop partial days (not a full 24 hours)
    rows_per_day = df.groupby("day").size()
    full_days = rows_per_day[rows_per_day == MINUTES_PER_DAY].index
    df = df[df["day"].isin(full_days)].copy()

    # 5-6. Split into periods (meters were renamed above)
    df["period"] = df["datetime"].dt.hour.apply(get_period)

    # 7. Aggregate to daily-period features
    daily_period = df.groupby(["day", "period"], as_index=False)[BASE_COLS].sum(min_count=1)
    wide = daily_period.pivot(index="day", columns="period", values=BASE_COLS)
    wide.columns = [f"{meter}_{period}" for meter, period in wide.columns]
    wide = wide.reset_index()

    wide["Date"] = pd.to_datetime(wide["day"]).dt.strftime("%Y-%m-%d")
    out_cols = ["Date"] + [f"{meter}_{period}" for meter in BASE_COLS for period in PERIODS]
    for col in out_cols:
        if col not in wide.columns:
            wide[col] = float("nan")
    wide = wide[out_cols].sort_values("Date").reset_index(drop=True)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    wide.to_csv(OUTPUT_FILE, index=False)

    print(f"Saved: {OUTPUT_FILE}")
    print(f"Days: {len(wide)}")
    print(f"Missing rows before ffill: {missing_before}")
    print(f"Columns: {list(wide.columns)}")


if __name__ == "__main__":
    main()
