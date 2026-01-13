"""
src/data_generation.py  (VERY STRONG SIGNAL VERSION)
---------------------------------------------------
Generates synthetic but intentionally informative mobile-game telemetry.

Outputs (saved into <project_root>/data/raw/):
 - players.csv            (player_id, install_date, country, device, latent traits...)
 - sessions.csv           (player_id, session_id, session_start, session_length)
 - events.csv             (player_id, session_id, tutorial_complete, levels_completed, ads_watched, iap_purchase)
 - daily_metrics.csv      (player_id, day, minutes_played, ads_watched)
 - revenue.csv            (player_id, day, amount)

Design goals:
 - Create a strong, realistic causal link between early behavior and churn_by_7.
 - Model uses latent traits to generate behavior, then compute last_active_day from behavior.
 - Tutorial completion, sessions_first_2d, sessions_first_7d, levels_first_7d, rev_first_7d
   will be highly predictive of churn_by_7.
 - Keep outputs compatible with the rest of your pipeline.
"""

import os
import math
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

# -----------------------------
# CONFIG
# -----------------------------
N_PLAYERS = 50000
START_DATE = datetime(2024, 1, 1)
END_DATE = datetime(2024, 3, 31)
OBSERVATION_DAYS = 30            # tracking window after install
RANDOM_SEED = 42

COUNTRY_CHOICES = ["IN", "US", "BR", "ID", "MX"]
COUNTRY_PROBS = [0.45, 0.20, 0.15, 0.10, 0.10]
DEVICE_CHOICES = ["Android", "iOS"]
DEVICE_PROBS = [0.75, 0.25]

IAP_PRICES = [0.99, 1.99, 4.99, 9.99]
IAP_PRICE_PROBS = [0.45, 0.30, 0.20, 0.05]

# -----------------------------
# UTILITIES
# -----------------------------
def clamp_int(x, low=0, high=None):
    if pd.isna(x):
        x = 0
    x = int(round(x))
    if x < low:
        x = low
    if (high is not None) and (x > high):
        x = high
    return x

def project_raw_dir():
    PROJECT_ROOT = os.path.abspath(os.path.join(os.getcwd(), ".."))
    return os.path.join(PROJECT_ROOT, "data", "raw")

# -----------------------------
# LATENT-TO-RISK MAPPING (VERY STRONG SIGNAL)
# -----------------------------
def compute_true_churn_risk(engagement, patience, skill, spend_prop, country, device):
    """
    Compose a deterministic churn risk in [0,1] from latent traits and market effects.
    We scale coefficients so that churn risk meaningfully depends on these traits.
    Returns float risk where higher means more likely to churn before day 7.
    """
    # base influence (weights chosen to produce strong signal)
    w_eng = 0.55   # engagement is the biggest negative factor (higher engagement reduces risk)
    w_pat = 0.20
    w_skill = 0.15
    w_spend = -0.35  # spend propensity reduces churn

    # country/device small effects (make market predictive)
    country_effects = {"IN": 0.03, "US": -0.03, "BR": 0.02, "ID": 0.05, "MX": 0.01}
    device_effect = -0.02 if device == "iOS" else 0.02  # iOS slightly lower churn

    base = (
        w_eng * (1 - engagement) +
        w_pat * (1 - patience) +
        w_skill * (1 - skill) +
        w_spend * spend_prop
    )

    # apply market/device nudges
    risk = base + country_effects.get(country, 0.0) + device_effect

    # Small floor & ceiling
    risk = float(np.clip(risk, 0.02, 0.98))
    return risk

# -----------------------------
# SESSION LENGTH SAMPLER
# -----------------------------
def sample_session_length(engagement):
    # engagement increases session lengths
    base = np.random.normal(240, 120)  # base around 4 minutes
    multiplier = 0.8 + 1.2 * engagement
    length = abs(base * multiplier)
    return clamp_int(length, 10, 7200)

# -----------------------------
# GENERATOR
# -----------------------------
def generate_data():
    np.random.seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)

    OUTPUT_DIR = project_raw_dir()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("Saving raw CSVs to:", OUTPUT_DIR)

    # -----------------------------
    # 1) Players + latent traits
    # -----------------------------
    date_range_days = (END_DATE - START_DATE).days
    beta_samples = np.random.beta(a=2, b=5, size=N_PLAYERS)  # skew early installs
    install_offsets = (beta_samples * date_range_days).astype(int)
    install_dates = [START_DATE + timedelta(days=int(d)) for d in install_offsets]

    countries = np.random.choice(COUNTRY_CHOICES, size=N_PLAYERS, p=COUNTRY_PROBS)
    devices = np.random.choice(DEVICE_CHOICES, size=N_PLAYERS, p=DEVICE_PROBS)

    # Latent traits (strongly varied)
    engagement = np.clip(np.random.beta(2.5, 2.0, size=N_PLAYERS), 0.01, 0.99)   # higher => more engaged
    patience = np.clip(np.random.normal(0.8, 0.18, size=N_PLAYERS), 0.01, 0.99)
    skill = np.clip(np.random.beta(2.0, 2.5, size=N_PLAYERS), 0.01, 0.99)
    spend_prop = np.clip(np.random.beta(1.2, 6.0, size=N_PLAYERS), 0.0, 0.9)

    players = pd.DataFrame({
        "player_id": np.arange(1, N_PLAYERS + 1),
        "install_date": install_dates,
        "country": countries,
        "device": devices,
        "engagement": engagement,
        "patience": patience,
        "skill": skill,
        "spend_prop": spend_prop
    })

    players["obs_end"] = players["install_date"] + pd.Timedelta(days=OBSERVATION_DAYS)

    # Compute the ground-truth churn risk per player (probability of churning before day 7)
    players["true_churn_risk"] = players.apply(
        lambda r: compute_true_churn_risk(
            r["engagement"], r["patience"], r["skill"], r["spend_prop"], r["country"], r["device"]
        ), axis=1
    )

    # We'll also create a latent "churn_decision" that deterministically labels who will churn early
    # to guarantee learnability: churn_by_7 = 1 if random < true_churn_risk (stochastic but signalful)
    players["will_churn_by_7"] = (np.random.rand(N_PLAYERS) < players["true_churn_risk"]).astype(int)

    # -----------------------------
    # 2) Simulate behavior COND. on will_churn_by_7 and traits
    # -----------------------------
    session_rows = []
    event_rows = []
    daily_rows = []
    revenue_rows = []

    for _, p in players.iterrows():
        pid = int(p.player_id)
        install = p.install_date
        eng = float(p.engagement)
        pat = float(p.patience)
        skl = float(p.skill)
        spend = float(p.spend_prop)
        country = p.country
        device = p.device
        will_churn = int(p.will_churn_by_7)

        # Behavior policy changes strongly with will_churn (ensures learnable signal)
        # High-risk players have lower probability to do early sessions/tutorial/IAP/levels.
        # We'll simulate day-by-day but enforce that if will_churn==1, they are more likely to stop early.

        # Day0 session probability influenced by engagement and risk
        day0_prob = np.clip(0.95 * eng - 0.35 * will_churn + 0.05, 0.02, 0.99)
        # Day1 prob depends on patience and engagement
        day1_prob = np.clip(0.8 * eng + 0.12 * pat - 0.25 * will_churn, 0.01, 0.99)

        # first session flag
        had_session_day0 = (np.random.rand() < day0_prob)
        had_session_day1 = (np.random.rand() < day1_prob)

        # We'll track whether tutorial completed early (strong protective factor)
        tutorial_completed = False
        bought_any = False

        # Simulate day 0 and day 1 with deterministic policies to create strong signals
        day_sim_days = list(range(0, OBSERVATION_DAYS))
        for d in day_sim_days:
            day_date = install + timedelta(days=d)

            # For days beyond 1, probability decays for churners and stable for non-churners
            if d == 0:
                returned = had_session_day0
            elif d == 1:
                # if didn't come on D0, might come on D1 with base small prob
                returned = had_session_day1
            else:
                # For days >=2, non-churners have decent chance to keep returning
                if will_churn:
                    # high-risk: very low chance after day1
                    returned = (np.random.rand() < (0.05 * eng * np.exp(-0.6 * (d - 2) / max(pat, 0.3))))
                else:
                    # low-risk: slower decay
                    returned = (np.random.rand() < (0.3 * eng * np.exp(-0.08 * (d - 2) / max(pat, 0.4))))

            if not returned:
                continue  # no session this day

            # create a single session for this day
            seconds_into_day = np.random.randint(0, 86400)
            session_start = day_date + pd.Timedelta(seconds=int(seconds_into_day))
            sess_len = sample_session_length(eng)

            session_id = f"{pid}_{d}"
            session_rows.append((pid, session_id, session_start, sess_len))

            # Tutorial: Very likely on first session for low-risk players; low-risk => strong positive
            if not tutorial_completed:
                # probability depends on engagement and risk; non-churners almost always do tutorial in first session
                tutorial_prob = np.clip(0.9 * eng + 0.2 * (1 - will_churn), 0.05, 0.99)
                tutorial_flag = int(np.random.rand() < tutorial_prob)
                if tutorial_flag:
                    tutorial_completed = True
            else:
                tutorial_flag = 0

            # Levels completed: depend on tutorial and skill and engagement
            if tutorial_completed:
                # non-churners progress more
                base_levels = 1 + int(3 * eng + 2 * skl)
                if will_churn:
                    levels_completed = clamp_int(np.random.poisson(max(0.5, base_levels * 0.35)), 0, 200)
                else:
                    levels_completed = clamp_int(np.random.poisson(max(1, base_levels * 1.0)), 0, 200)
            else:
                levels_completed = 0

            # Ads watched: a bit higher for engaged players and non-churners
            base_ads = max(0, int(sess_len / 180))
            ads_watched = clamp_int(np.random.poisson(base_ads * (0.5 + 0.8 * eng)), 0, 50)

            # IAP: make purchases rare but heavily protective. Non-churners more likely to buy.
            iap_flag = 0
            buy_prob = spend * (0.08 + 0.05 * skl) * (0.5 + 0.6 * (1 - will_churn))
            if np.random.rand() < buy_prob:
                iap_flag = 1
                bought_any = True
                price = float(np.random.choice(IAP_PRICES, p=IAP_PRICE_PROBS))
                revenue_rows.append((pid, day_date.date(), price))
            else:
                price = 0.0

            event_rows.append((pid, session_id, int(tutorial_flag), int(levels_completed), int(ads_watched), int(iap_flag)))
            daily_rows.append((pid, day_date.date(), clamp_int(sess_len / 60), int(ads_watched)))

        # End per-player days loop

    # -----------------------------
    # 3) Convert to DataFrames & Save
    # -----------------------------
    sessions_df = pd.DataFrame(session_rows, columns=["player_id", "session_id", "session_start", "session_length"])
    events_df = pd.DataFrame(event_rows, columns=["player_id", "session_id", "tutorial_complete", "levels_completed", "ads_watched", "iap_purchase"])
    daily_df = pd.DataFrame(daily_rows, columns=["player_id", "day", "minutes_played", "ads_watched"])
    revenue_df = pd.DataFrame(revenue_rows, columns=["player_id", "day", "amount"])

    # Ensure datetimes
    if not sessions_df.empty:
        sessions_df["session_start"] = pd.to_datetime(sessions_df["session_start"])
    if not daily_df.empty:
        daily_df["day"] = pd.to_datetime(daily_df["day"])
    if not revenue_df.empty:
        revenue_df["day"] = pd.to_datetime(revenue_df["day"])

    # Save players (omit latent traits to mimic 'raw' players table)
    players_out = players[["player_id", "install_date", "country", "device", "obs_end"]].copy()
    players_out.to_csv(os.path.join(OUTPUT_DIR, "players.csv"), index=False)
    sessions_df.to_csv(os.path.join(OUTPUT_DIR, "sessions.csv"), index=False)
    events_df.to_csv(os.path.join(OUTPUT_DIR, "events.csv"), index=False)
    daily_df.to_csv(os.path.join(OUTPUT_DIR, "daily_metrics.csv"), index=False)
    revenue_df.to_csv(os.path.join(OUTPUT_DIR, "revenue.csv"), index=False)

    # -----------------------------
    # Quick sanity prints
    # -----------------------------
    print("Generation complete.")
    print("Players:", len(players_out))
    print("Sessions rows:", len(sessions_df))
    print("Events rows:", len(events_df))
    print("Daily rows:", len(daily_df))
    print("Revenue rows:", len(revenue_df))
    if not events_df.empty:
        print("Tutorial events total:", int(events_df["tutorial_complete"].sum()))
        print("Unique players with levels:", int((events_df.groupby("player_id")["levels_completed"].sum() > 0).sum()))
        # Show churn rates in generated data (approx)
        # compute last_active_day quickly for a sanity check
        last_active = None
        try:
            df_daily = daily_df.copy()
            df_daily = df_daily.merge(players_out[["player_id", "install_date"]], on="player_id", how="left")
            df_daily["day_index"] = (df_daily["day"].dt.floor("D") - df_daily["install_date"]).dt.days
            last_active = df_daily.groupby("player_id")["day_index"].max().reset_index().rename(columns={"day_index": "last_active_day"})
            merged = players.join(last_active.set_index("player_id"), on="player_id", how="left")
            merged["last_active_day"] = merged["last_active_day"].fillna(-1).astype(int)
            merged["churn_by_7"] = (merged["last_active_day"] < 7).astype(int)
            churn_rate = merged["churn_by_7"].mean()
            print(f"Approx churn_by_7 rate in generated data: {churn_rate:.3f}")
        except Exception:
            pass

# -----------------------------
# ENTRY POINT
# -----------------------------
if __name__ == "__main__":
    generate_data()
