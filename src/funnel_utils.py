"""
src/funnel_utils.py
----------------------------------------
Compute and save a consistent 7-day funnel:
 - installed
 - opened         (sessions_first_7d > 0)
 - tutorial       (tutorial_done_first_7d > 0)
 - played_level   (levels_first_7d > 0)
 - paid           (rev_first_7d > 0)
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

def get_paths():
    PROJECT_ROOT = os.path.abspath(os.path.join(os.getcwd(), ".."))
    PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
    PLOTS_DIR = os.path.join(PROJECT_ROOT, "data", "plots")
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    return PROJECT_ROOT, PROCESSED_DIR, PLOTS_DIR

def load_player_features():
    _, PROCESSED_DIR, _ = get_paths()
    path = os.path.join(PROCESSED_DIR, "players_features.csv")
    df = pd.read_csv(path, parse_dates=["install_date"])
    return df

def compute_funnel():
    df = load_player_features()

    # Use 7-day features for all funnel steps
    df["installed"] = 1
    df["opened_flag"] = (df["sessions_first_7d"] > 0).astype(int)
    df["tutorial_flag"] = (df["tutorial_done_first_7d"] > 0).astype(int)
    df["played_level_flag"] = (df["levels_first_7d"] > 0).astype(int)
    df["paid_flag"] = (df["rev_first_7d"] > 0).astype(int)

    counts = [
        ("installed", int(df["installed"].sum())),
        ("opened", int(df["opened_flag"].sum())),
        ("tutorial", int(df["tutorial_flag"].sum())),
        ("played_level", int(df["played_level_flag"].sum())),
        ("paid", int(df["paid_flag"].sum()))
    ]

    funnel_df = pd.DataFrame(counts, columns=["step", "count"])
    funnel_df["conversion_from_prev"] = funnel_df["count"].pct_change().fillna(1.0)
    return funnel_df

def save_funnel_summary(funnel_df):
    _, PROCESSED_DIR, _ = get_paths()
    out = os.path.join(PROCESSED_DIR, "funnel_summary.csv")
    funnel_df.to_csv(out, index=False)
    print("Saved funnel_summary.csv to:", out)

def plot_funnel(funnel_df):
    _, _, PLOTS_DIR = get_paths()
    plt.figure(figsize=(7,4))
    plt.bar(funnel_df["step"], funnel_df["count"])
    plt.title("7-day Funnel")
    plt.tight_layout()
    out = os.path.join(PLOTS_DIR, "funnel_counts.png")
    plt.savefig(out)
    plt.show()
    print("Saved funnel plot to:", out)

if __name__ == "__main__":
    fdf = compute_funnel()
    print(fdf)
    save_funnel_summary(fdf)
    plot_funnel(fdf)
