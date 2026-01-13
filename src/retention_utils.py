"""
src/retention_utils.py
--------------------------------------------------------
Retention Computation Utilities for PlayGame Funnel + Churn Project

This module computes:
  - Day-wise retention (D0..D30)
  - Weekly cohort retention tables
  - Retention curve plots

Input:
  data/raw/daily_metrics.csv
  data/raw/players.csv

Outputs:
  data/processed/daily_retention.csv
  data/processed/cohort_retention.csv
  data/plots/daily_retention_curve.png

Usage:
    from src.retention_utils import compute_and_save_retention
    compute_and_save_retention()
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["figure.dpi"] = 120


# --------------------------------------------------------
# PATH HANDLING
# --------------------------------------------------------
def get_paths():
    PROJECT_ROOT = os.path.abspath(os.path.join(os.getcwd(), ".."))
    RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
    PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
    PLOTS_DIR = os.path.join(PROJECT_ROOT, "data", "plots")

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    return PROJECT_ROOT, RAW_DIR, PROCESSED_DIR, PLOTS_DIR


# --------------------------------------------------------
# LOAD RAW TELEMETRY
# --------------------------------------------------------
def load_raw():
    _, RAW_DIR, _, _ = get_paths()

    players = pd.read_csv(
        os.path.join(RAW_DIR, "players.csv"),
        parse_dates=["install_date"]
    )

    daily = pd.read_csv(
        os.path.join(RAW_DIR, "daily_metrics.csv"),
        parse_dates=["day"]
    )

    return players, daily


# --------------------------------------------------------
# ADD DAY INDEX (days since install)
# --------------------------------------------------------
def attach_day_index(players, daily):
    """
    Adds a column:
        day_index = (activity_date - install_date).days
    """

    df = daily.merge(players[["player_id", "install_date"]], on="player_id", how="left")

    df["day_index"] = (
        df["day"].dt.floor("D") - df["install_date"]
    ).dt.days

    return df


# --------------------------------------------------------
# DAILY RETENTION (D0..Dmax)
# --------------------------------------------------------
def compute_daily_retention(players, daily_indexed, max_days=30):
    """
    Returns a table like:

    day, retention
    0,   1.00
    1,   0.42
    2,   0.31
    ...
    """

    install_count = len(players)
    rows = []

    for d in range(0, max_days + 1):

        active_users = daily_indexed[daily_indexed["day_index"] == d]["player_id"].nunique()
        retention = active_users / install_count

        rows.append({"day": d, "retention": retention})

    return pd.DataFrame(rows)


# --------------------------------------------------------
# COHORT RETENTION (weekly)
# --------------------------------------------------------
def compute_weekly_cohort_retention(players, daily_indexed, max_days=14):
    """
    Produces a table like:

    cohort_start | cohort_size | d0 | d1 | ... d14

    Each cohort is players who installed in the same calendar week.
    """

    players = players.copy()
    daily_indexed = daily_indexed.copy()

    # Cohort week = week start date
    players["install_week"] = players["install_date"].dt.to_period("W").apply(lambda r: r.start_time)
    daily_indexed = daily_indexed.merge(players[["player_id", "install_week"]], on="player_id", how="left")

    cohorts = players.groupby("install_week")["player_id"].apply(list).reset_index()

    output_rows = []

    for _, row in cohorts.iterrows():
        cohort_start = row["install_week"]
        pids = set(row["player_id"])
        cohort_size = len(pids)

        if cohort_size == 0:
            continue

        rec = {
            "cohort_start": cohort_start,
            "cohort_size": cohort_size
        }

        # Compute D0..D14 retention for this cohort
        for d in range(0, max_days + 1):
            active = daily_indexed[
                (daily_indexed["player_id"].isin(pids)) &
                (daily_indexed["day_index"] == d)
            ]["player_id"].nunique()

            rec[f"d{d}"] = active / cohort_size

        output_rows.append(rec)

    return pd.DataFrame(output_rows).sort_values("cohort_start")


# --------------------------------------------------------
# PLOTTING UTILITIES
# --------------------------------------------------------
def plot_daily_retention(df_daily):
    _, _, _, PLOTS_DIR = get_paths()

    plt.figure(figsize=(7, 4))
    plt.plot(df_daily["day"], df_daily["retention"], marker="o")
    plt.title("Daily Retention Curve (D0–D30)")
    plt.xlabel("Day")
    plt.ylabel("Retention")
    plt.grid(True)
    plt.tight_layout()

    out = os.path.join(PLOTS_DIR, "daily_retention_curve.png")
    plt.savefig(out)
    plt.show()

    print("Saved:", out)


# --------------------------------------------------------
# MAIN PIPELINE
# --------------------------------------------------------
def compute_and_save_retention(max_days_daily=30, max_days_cohort=14):
    """
    Full pipeline:
     - loads raw players + daily
     - computes day_index
     - computes:
         daily_retention.csv
         cohort_retention.csv
     - saves plots
    """

    players, daily = load_raw()
    daily_indexed = attach_day_index(players, daily)

    # --- Daily Retention ---
    daily_ret = compute_daily_retention(players, daily_indexed, max_days_daily)
    _, _, PROCESSED_DIR, _ = get_paths()
    daily_ret.to_csv(os.path.join(PROCESSED_DIR, "daily_retention.csv"), index=False)
    print("Saved: daily_retention.csv")

    # --- Weekly Cohort Retention ---
    cohort_ret = compute_weekly_cohort_retention(players, daily_indexed, max_days_cohort)
    cohort_ret.to_csv(os.path.join(PROCESSED_DIR, "cohort_retention.csv"), index=False)
    print("Saved: cohort_retention.csv")

    # --- Plot retention curve ---
    plot_daily_retention(daily_ret)

    return daily_ret, cohort_ret


# --------------------------------------------------------
# Script entry
# --------------------------------------------------------
if __name__ == "__main__":
    compute_and_save_retention()
