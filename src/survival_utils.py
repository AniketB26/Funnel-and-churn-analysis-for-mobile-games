"""
src/survival_utils.py
--------------------------------------------------------
Survival Analysis Utilities for PlayGame Funnel + Churn Project

This module computes:
    - Kaplan–Meier Survival Curve (S(t))
    - Discrete Hazard Function (h(t))
    - Survival/Hazard tables saved to CSV
    - Plot of Survival Curve

Survival definition:
    time = last_active_day
    event = 1 if churn before the end of observation window, else 0

Input:
    data/raw/players.csv
    data/raw/daily_metrics.csv

Outputs:
    data/processed/survival_curve.csv
    data/processed/discrete_hazard.csv
    data/plots/survival_curve.png

Usage:
    from src.survival_utils import compute_and_save_survival
    compute_and_save_survival()
"""

import os
import numpy as np
import pandas as pd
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
# LOAD RAW DATA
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
# ATTACH DAY INDEX
# --------------------------------------------------------
def attach_day_index(players, daily):
    """
    Adds `day_index` = days since install date.
    """
    d = daily.merge(players[["player_id", "install_date"]], on="player_id", how="left")
    d["day_index"] = (d["day"].dt.floor("D") - d["install_date"]).dt.days
    return d



# --------------------------------------------------------
# COMPUTE LAST ACTIVE DAY
# --------------------------------------------------------
def compute_last_active_day(players, daily_indexed, observation_limit=30):
    """
    Computes each player's last_active_day.

    last_active_day = max(day_index)

    If a player NEVER returns (no rows in daily_metrics): last_active_day = -1

    event = 1 if player churned before observation_limit
            0 if they survived through the window
    """

    last_active = (
        daily_indexed.groupby("player_id")["day_index"]
        .max()
        .reset_index()
        .rename(columns={"day_index": "last_active_day"})
    )

    df = players.merge(last_active, on="player_id", how="left")
    df["last_active_day"] = df["last_active_day"].fillna(-1).astype(int)

    # event = churn before observation window
    df["event"] = (df["last_active_day"] < observation_limit).astype(int)

    return df[["player_id", "last_active_day", "event"]]



# --------------------------------------------------------
# KAPLAN-MEIER SURVIVAL ESTIMATOR
# --------------------------------------------------------
def compute_kaplan_meier(surv_df):
    """
    Computes Kaplan–Meier survival table:
        t | n_at_risk | n_churned | survival

    where:
        survival(t) = Π (1 - d_i / n_i)

    d_i = churns at time i
    n_i = number at risk at time i
    """

    # Only churn events count (event=1)
    events = surv_df.copy()

    max_time = events["last_active_day"].max()

    rows = []
    n_total = len(events)
    survival_prob = 1.0

    for t in range(-1, max_time + 1):
        # at risk: players whose last_active_day >= t
        n_at_risk = (events["last_active_day"] >= t).sum()

        # churns exactly at time t
        d_t = ((events["last_active_day"] == t) & (events["event"] == 1)).sum()

        if n_at_risk > 0:
            survival_prob *= (1 - d_t / n_at_risk)

        rows.append({
            "time": t,
            "n_at_risk": n_at_risk,
            "n_churned": d_t,
            "survival": survival_prob
        })

    return pd.DataFrame(rows)



# --------------------------------------------------------
# DISCRETE HAZARD FUNCTION
# --------------------------------------------------------
def compute_discrete_hazard(km_df):
    """
    hazard(t) = (S(t-1) - S(t)) / S(t-1)

    Note: hazard defined only where S(t-1) > 0.
    """

    km = km_df.copy()
    km["survival_prev"] = km["survival"].shift(1)

    km["hazard"] = (km["survival_prev"] - km["survival"]) / km["survival_prev"]
    km["hazard"] = km["hazard"].fillna(0)

    return km[["time", "hazard"]]



# --------------------------------------------------------
# PLOTTING UTILITIES
# --------------------------------------------------------
def plot_survival_curve(km_df):
    """
    Saves Kaplan–Meier survival curve.
    """
    _, _, _, PLOTS_DIR = get_paths()

    plt.figure(figsize=(7, 4))
    plt.plot(km_df["time"], km_df["survival"], lw=2)
    plt.title("Kaplan–Meier Survival Curve")
    plt.xlabel("Days Since Install (t)")
    plt.ylabel("Survival Probability S(t)")
    plt.grid(True)
    plt.tight_layout()

    out = os.path.join(PLOTS_DIR, "survival_curve.png")
    plt.savefig(out)
    plt.close()

    print("Saved:", out)



# --------------------------------------------------------
# MAIN PIPELINE
# --------------------------------------------------------
def compute_and_save_survival(observation_limit=30):
    """
    Full pipeline:
        - loads raw
        - computes day_index
        - computes last_active_day + event
        - computes KM survival table
        - computes discrete hazard table
        - saves CSV + plot
    """

    print("Loading raw data...")
    players, daily = load_raw()

    print("Computing day indexes...")
    daily_idx = attach_day_index(players, daily)

    print("Computing last active day + event...")
    surv_df = compute_last_active_day(players, daily_idx, observation_limit)

    print("Computing Kaplan–Meier survival table...")
    km_df = compute_kaplan_meier(surv_df)

    print("Computing discrete hazard function...")
    hazard_df = compute_discrete_hazard(km_df)

    _, _, PROCESSED_DIR, _ = get_paths()

    # Save survival table
    km_df.to_csv(os.path.join(PROCESSED_DIR, "survival_curve.csv"), index=False)
    print("Saved: survival_curve.csv")

    # Save hazard table
    hazard_df.to_csv(os.path.join(PROCESSED_DIR, "discrete_hazard.csv"), index=False)
    print("Saved: discrete_hazard.csv")

    # Plot survival curve
    plot_survival_curve(km_df)

    print("Survival computation completed.")
    return km_df, hazard_df



# --------------------------------------------------------
# SCRIPT ENTRY
# --------------------------------------------------------
if __name__ == "__main__":
    compute_and_save_survival()
