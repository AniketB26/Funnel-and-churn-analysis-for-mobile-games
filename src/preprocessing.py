"""
src/preprocessing.py
--------------------------------------------------------
Builds player-level feature table for churn + funnel analysis.

Input (from data/raw/):
  players.csv
  sessions.csv
  events.csv
  daily_metrics.csv
  revenue.csv

Output (to data/processed/):
  players_features.csv
"""

import os
import pandas as pd
import numpy as np


# ------------------------------------------------------------
# PATH HANDLING
# ------------------------------------------------------------
def get_paths():
    PROJECT_ROOT = os.path.abspath(os.path.join(os.getcwd(), ".."))
    RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
    PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    return PROJECT_ROOT, RAW_DIR, PROCESSED_DIR


# ------------------------------------------------------------
# LOAD RAW CSVs
# ------------------------------------------------------------
def load_raw_data():
    _, RAW_DIR, _ = get_paths()

    players = pd.read_csv(os.path.join(RAW_DIR, "players.csv"), parse_dates=["install_date"])
    sessions = pd.read_csv(os.path.join(RAW_DIR, "sessions.csv"), parse_dates=["session_start"])
    events = pd.read_csv(os.path.join(RAW_DIR, "events.csv"))
    daily = pd.read_csv(os.path.join(RAW_DIR, "daily_metrics.csv"), parse_dates=["day"])
    revenue = pd.read_csv(os.path.join(RAW_DIR, "revenue.csv"), parse_dates=["day"])

    return players, sessions, events, daily, revenue


# ------------------------------------------------------------
# DAY INDEX COMPUTATION
# ------------------------------------------------------------
def add_day_index(players, sessions, events, daily, revenue):
    players_small = players[["player_id", "install_date"]]

    # daily
    daily = daily.merge(players_small, on="player_id", how="left")
    daily["day_index"] = (daily["day"].dt.floor("D") - daily["install_date"]).dt.days

    # sessions
    sessions = sessions.merge(players_small, on="player_id", how="left")
    sessions["session_day_index"] = (
        sessions["session_start"].dt.floor("D") - sessions["install_date"]
    ).dt.days

    # events
    sessions_small = sessions[["session_id", "session_start"]]
    events = events.merge(sessions_small, on="session_id", how="left")
    events = events.merge(players_small, on="player_id", how="left")
    events["event_day_index"] = (
        events["session_start"].dt.floor("D") - events["install_date"]
    ).dt.days

    # revenue
    revenue = revenue.merge(players_small, on="player_id", how="left")
    revenue["day_index"] = (revenue["day"].dt.floor("D") - revenue["install_date"]).dt.days

    return sessions, events, daily, revenue


# ------------------------------------------------------------
# FIRST 2 DAYS FEATURES
# ------------------------------------------------------------
def compute_first2d_features(daily, events):
    first2d = daily[daily["day_index"].between(0, 1)]

    agg = first2d.groupby("player_id").agg(
        sessions_first_2d=("day_index", "count"),
        minutes_first_2d=("minutes_played", "sum"),
        ads_first_2d=("ads_watched", "sum"),
    ).reset_index()

    # Tutorial completion in first 2 days
    tut2d = (
        events[events["event_day_index"].between(0, 1)]
        .groupby("player_id")["tutorial_complete"]
        .max()
        .reset_index()
        .rename(columns={"tutorial_complete": "tutorial_done_first_2d"})
    )

    return agg, tut2d


# ------------------------------------------------------------
# FIRST 7 DAYS FEATURES
# ------------------------------------------------------------
def compute_first7d_features(sessions, events, revenue):
    # levels
    levels7 = (
        events[events["event_day_index"].between(0, 6)]
        .groupby("player_id")["levels_completed"]
        .sum()
        .reset_index()
        .rename(columns={"levels_completed": "levels_first_7d"})
    )

    # sessions
    ses7 = (
        sessions[sessions["session_day_index"].between(0, 6)]
        .groupby("player_id")["session_id"]
        .count()
        .reset_index()
        .rename(columns={"session_id": "sessions_first_7d"})
    )

    # revenue
    rev7 = (
        revenue[revenue["day_index"].between(0, 6)]
        .groupby("player_id")["amount"]
        .sum()
        .reset_index()
        .rename(columns={"amount": "rev_first_7d"})
    )

    # tutorial (7d)
    tut7d = (
        events[events["event_day_index"].between(0, 6)]
        .groupby("player_id")["tutorial_complete"]
        .max()
        .reset_index()
        .rename(columns={"tutorial_complete": "tutorial_done_first_7d"})
    )

    return levels7, ses7, rev7, tut7d


# ------------------------------------------------------------
# MERGE ALL FEATURES INTO ONE DATAFRAME
# ------------------------------------------------------------
def build_player_features():
    print("Loading raw data...")
    players, sessions, events, daily, revenue = load_raw_data()
    _, _, PROCESSED_DIR = get_paths()

    print("Computing day indexes...")
    sessions, events, daily, revenue = add_day_index(players, sessions, events, daily, revenue)

    print("Computing first-2-day features...")
    first2d, tut2d = compute_first2d_features(daily, events)

    print("Computing first-7-day features...")
    levels7, ses7, rev7, tut7d = compute_first7d_features(sessions, events, revenue)

    print("Merging...")
    df = (
        players
        .merge(first2d, on="player_id", how="left")
        .merge(tut2d, on="player_id", how="left")
        .merge(tut7d, on="player_id", how="left")
        .merge(levels7, on="player_id", how="left")
        .merge(ses7, on="player_id", how="left")
        .merge(rev7, on="player_id", how="left")
    )

    # fill missing numeric
    fill_cols = [
        "sessions_first_2d", "minutes_first_2d", "ads_first_2d",
        "tutorial_done_first_2d", "tutorial_done_first_7d",
        "levels_first_7d", "sessions_first_7d", "rev_first_7d"
    ]
    for c in fill_cols:
        if c in df.columns:
            df[c] = df[c].fillna(0)

    # cast tutorial to int
    df["tutorial_done_first_2d"] = df["tutorial_done_first_2d"].astype(int)
    df["tutorial_done_first_7d"] = df["tutorial_done_first_7d"].astype(int)

    print("Saving players_features.csv...")
    out = os.path.join(PROCESSED_DIR, "players_features.csv")
    df.to_csv(out, index=False)
    print("Saved:", out)
    print(df.head())

    return df


if __name__ == "__main__":
    build_player_features()
