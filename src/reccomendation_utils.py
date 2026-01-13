"""
src/recommendations_utils.py
--------------------------------------------------------
Automated recommendations engine for PlayGame Funnel + Churn Project.

What it does:
  - Loads processed artifacts:
      data/processed/players_features.csv
      data/processed/funnel_summary.csv
      data/processed/cohort_retention.csv
      data/processed/permutation_importances_model.csv
      data/processed/churn_metrics.csv
  - Produces prioritized, actionable recommendations with rationale and suggested A/B tests.
  - Saves:
      data/processed/recommendations.csv
      report/recommendations.md
      data/plots/recommendation_summary.png

Design philosophy:
  - Combine model-driven signals (permutation importance) with funnel/cohort signals.
  - Produce short, prioritized recommendations that a Business Analyst at PlaySimple could present.
  - Keep decisions auditable and parameterized.
"""

import os
import json
from datetime import datetime
from textwrap import dedent

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["figure.dpi"] = 120

# ----------------------------
# PATH HELPERS
# ----------------------------
def get_paths():
    PROJECT_ROOT = os.path.abspath(os.path.join(os.getcwd(), ".."))
    PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
    PLOTS_DIR = os.path.join(PROJECT_ROOT, "data", "plots")
    REPORT_DIR = os.path.join(PROJECT_ROOT, "report")

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

    return PROJECT_ROOT, PROCESSED_DIR, PLOTS_DIR, REPORT_DIR

# ----------------------------
# UTILS
# ----------------------------
def safe_read_csv(path, parse_dates=None):
    if not os.path.exists(path):
        print(f"Warning: missing file {path}")
        return None
    return pd.read_csv(path, parse_dates=parse_dates)

# ----------------------------
# Load artifacts
# ----------------------------
def load_artifacts():
    _, PROCESSED_DIR, _, REPORT_DIR = get_paths()

    players_feat = safe_read_csv(os.path.join(PROCESSED_DIR, "players_features.csv"), parse_dates=["install_date"])
    funnel = safe_read_csv(os.path.join(PROCESSED_DIR, "funnel_summary.csv"))
    cohort = safe_read_csv(os.path.join(PROCESSED_DIR, "cohort_retention.csv"), parse_dates=["cohort_start"])
    perm = safe_read_csv(os.path.join(PROCESSED_DIR, "permutation_importances_model.csv"))
    churn_metrics = safe_read_csv(os.path.join(PROCESSED_DIR, "churn_metrics.csv"))

    return {
        "players_feat": players_feat,
        "funnel": funnel,
        "cohort": cohort,
        "perm": perm,
        "churn_metrics": churn_metrics
    }

# ----------------------------
# Helper: derive top features
# ----------------------------
def get_top_features(perm_df, top_n=8):
    """
    Return list of top_n features sorted by importance_mean.
    Handles null/None perm_df gracefully.
    """
    if perm_df is None or perm_df.empty:
        return []
    df = perm_df.copy()
    # defensive renaming if different naming
    if "importance_mean" not in df.columns:
        # try older naming
        for candidate in ["importance", "perm_importance_mean", "importances_mean"]:
            if candidate in df.columns:
                df = df.rename(columns={candidate: "importance_mean"})
                break
    df = df.sort_values("importance_mean", ascending=False)
    return df["feature"].tolist()[:top_n]

# ----------------------------
# Business rules -> recommendation templates
# ----------------------------
RECOMMENDATION_TEMPLATES = {
    "tutorial": {
        "title": "Increase Tutorial Completion Rate",
        "what": "Improve tutorial completion through a shorter, interactive onboarding and optional skip reminders.",
        "why": "Players who complete the tutorial show significantly lower churn and higher progression (levels_first_7d).",
        "experiment": "A/B test: current tutorial (control) vs shortened interactive tutorial with checkpoint guidance (treatment).",
        "metric": "D7 retention, tutorial_done_first_7d, levels_first_7d"
    },
    "sessions_boost": {
        "title": "Drive More Early Sessions (D0–D7)",
        "what": "Deploy push notifications / time-limited rewards that encourage a second session within D0–D1.",
        "why": "sessions_first_7d is a top predictor for retention — players with >1 session in the first week are far less likely to churn.",
        "experiment": "A/B test: push + reward vs control. Measure lift in sessions_first_7d and D7 retention.",
        "metric": "sessions_first_7d, D7 retention"
    },
    "level_progression": {
        "title": "Smooth Level Difficulty To Improve Early Progression",
        "what": "Tune early levels to improve the 'aha' moment and reduce early difficulty spikes; add soft assists for low-skill players.",
        "why": "levels_first_7d is the strongest model predictor — early progression is directly protective against churn.",
        "experiment": "A/B test: adaptive difficulty for level 1-5 vs control.",
        "metric": "levels_first_7d, D7 retention, avg session length"
    },
    "iap_nudge": {
        "title": "Targeted IAP Offers for High-Engagement Segments",
        "what": "Offer a small priced starter pack to high-engagement, high-skill players in D1–D3; buyers show low early churn.",
        "why": "Purchasing is strongly correlated with retention; even small purchases indicate commitment.",
        "experiment": "Personalized offers to high-engage segment vs generic store exposure.",
        "metric": "rev_first_7d, churn_by_7"
    },
    "ads_experience": {
        "title": "Optimize Ad Frequency and Placement",
        "what": "Experiment with ad placement and rewarded ad frequency to keep ad-watching positive (rewarded), not punitive.",
        "why": "ads_first_2d shows small predictive value; well-designed rewarded ads can improve retention while monetizing.",
        "experiment": "Rewarded ad frequency test vs control.",
        "metric": "ads_first_2d, D7 retention, ARPDAU"
    },
    "geo_device": {
        "title": "Geo / Device-Specific Tuning",
        "what": "Localize onboarding content and offers for geos/devices with worse retention (A/B test localized tutorial).",
        "why": "country and device features show non-zero importance — small market-specific tweaks can increase retention.",
        "experiment": "Localized tutorial copy + minor UI tweaks for targeted geo.",
        "metric": "cohort retention for affected geos, churn_by_7"
    }
}

# ----------------------------
# Make recommendations
# ----------------------------
def build_recommendations(artifacts, top_k=6):
    """
    Create prioritized recommendations using:
      - model permutation importances
      - funnel drop-offs
      - cohort retention signals (if available)

    Returns a DataFrame with columns:
      rank, key, title, score, rationale, experiment, metric
    """

    perm = artifacts.get("perm")
    funnel = artifacts.get("funnel")
    cohort = artifacts.get("cohort")
    feat = artifacts.get("players_feat")
    churn_metrics = artifacts.get("churn_metrics")

    top_features = get_top_features(perm, top_n=12)

    # base scoring: features earlier in top_features get higher model score
    model_score = {}
    for i, f in enumerate(top_features):
        model_score[f] = max(0, (len(top_features) - i)) / len(top_features)

    # map feature names to recommendation keys (heuristic)
    mapping = {
        "tutorial_done_first_7d": "tutorial",
        "tutorial_done_first_2d": "tutorial",
        "sessions_first_7d": "sessions_boost",
        "sessions_first_2d": "sessions_boost",
        "levels_first_7d": "level_progression",
        "rev_first_7d": "iap_nudge",
        "ads_first_2d": "ads_experience",
        "device_iOS": "geo_device",
        "country_US": "geo_device",
        "country_IN": "geo_device",
        "country_ID": "geo_device",
        "minutes_first_2d": "sessions_boost"
    }

    # seed recommendation list with templates influenced by model features
    rec_scores = {}
    rationale = {}

    # Start from model top features
    for f in top_features:
        key = mapping.get(f)
        if not key:
            continue
        rec_scores[key] = rec_scores.get(key, 0.0) + model_score.get(f, 0.0)
        rationale.setdefault(key, []).append(f)

    # Funnel-driven signals: detect big drop between steps (high conversion loss)
    funnel_drivers = []
    if funnel is not None and not funnel.empty:
        # compute absolute drop percentages from prev step
        funnel_local = funnel.copy()
        funnel_local["conversion_from_prev"] = funnel_local["count"].pct_change().fillna(1.0)
        # find largest negative conversion values
        funnel_local["drop_abs"] = funnel_local["count"].diff().fillna(0) * -1
        # If tutorial or opened has big drop, boost tutorial rec
        for idx, row in funnel_local.iterrows():
            step = row["step"]
            drop = row["drop_abs"]
            if step.lower() in ["opened", "tutorial"] and drop > 0:
                funnel_drivers.append((step, drop))

        # if large drop at tutorial scale, increase tutorial score
        for step, drop in funnel_drivers:
            if "tutorial" in step.lower():
                rec_scores["tutorial"] = rec_scores.get("tutorial", 0) + (min(drop, funnel_local["count"].max()) / funnel_local["count"].max()) * 1.2

    # Cohort signals: if recent cohorts have weak day7 retention, boost sessions/tutorial
    if cohort is not None and not cohort.empty:
        # compute average d7 across cohorts if d7 exists
        d7_cols = [c for c in cohort.columns if c.startswith("d7")]
        if d7_cols:
            avg_d7 = cohort[d7_cols[0]].mean()
            if avg_d7 < 0.20:
                # low D7 retention -> priority to sessions and tutorial
                rec_scores["sessions_boost"] = rec_scores.get("sessions_boost", 0) + 0.8
                rec_scores["tutorial"] = rec_scores.get("tutorial", 0) + 0.5

    # Add small bonus if churn AUC is strong (so emphasize model-driven experiments)
    model_auc = None
    if churn_metrics is not None and not churn_metrics.empty:
        try:
            row = churn_metrics[churn_metrics["metric"] == "roc_auc"]
            if not row.empty:
                model_auc = float(row["value"].values[0])
        except Exception:
            model_auc = None

    if model_auc and model_auc > 0.65:
        # increase weight of model-driven recs
        for k in list(rec_scores.keys()):
            rec_scores[k] = rec_scores[k] * (1.0 + min((model_auc - 0.65), 0.25))

    # Create final prioritized list
    rec_list = []
    for key, score in rec_scores.items():
        tpl = RECOMMENDATION_TEMPLATES.get(key, None)
        if tpl is None:
            continue
        rec_list.append({
            "key": key,
            "title": tpl["title"],
            "score": float(score),
            "rationale": "; ".join(rationale.get(key, [])),
            "what": tpl["what"],
            "why": tpl["why"],
            "experiment": tpl["experiment"],
            "metric": tpl["metric"]
        })

    # Add fallback recommendations if list is empty
    if not rec_list:
        for k, tpl in RECOMMENDATION_TEMPLATES.items():
            rec_list.append({
                "key": k,
                "title": tpl["title"],
                "score": 0.1,
                "rationale": "",
                "what": tpl["what"],
                "why": tpl["why"],
                "experiment": tpl["experiment"],
                "metric": tpl["metric"]
            })

    # Build DataFrame and rank
    rec_df = pd.DataFrame(rec_list)
    if rec_df.empty:
        return rec_df

    rec_df = rec_df.sort_values("score", ascending=False).reset_index(drop=True)
    rec_df["rank"] = rec_df.index + 1

    # Keep top_k
    rec_df = rec_df.head(top_k)
    columns = ["rank", "key", "title", "score", "rationale", "what", "why", "experiment", "metric"]
    rec_df = rec_df[columns]

    return rec_df

# ----------------------------
# Save outputs: csv + markdown report + visualization
# ----------------------------
def save_recommendations(rec_df):
    _, PROCESSED_DIR, PLOTS_DIR, REPORT_DIR = get_paths()

    # CSV
    out_csv = os.path.join(PROCESSED_DIR, "recommendations.csv")
    rec_df.to_csv(out_csv, index=False)
    print("Saved recommendations CSV:", out_csv)

    # Markdown report
    md_lines = []
    md_lines.append(f"# Recommendations Report — PlayGame Funnel & Churn\n")
    md_lines.append(f"Generated: {datetime.utcnow().isoformat()} UTC\n")
    md_lines.append("\n## Top Recommendations\n")

    for _, row in rec_df.iterrows():
        md_lines.append(f"### {int(row['rank'])}. {row['title']}\n")
        md_lines.append(f"**Short rationale:** {row['rationale'] or row['why']}\n")
        md_lines.append(f"**What:** {row['what']}\n")
        md_lines.append(f"**Suggested experiment:** {row['experiment']}\n")
        md_lines.append(f"**Primary metrics:** {row['metric']}\n")
        md_lines.append("\n---\n")

    md_content = "\n".join(md_lines)
    out_md = os.path.join(REPORT_DIR, "recommendations.md")
    with open(out_md, "w", encoding="utf8") as f:
        f.write(md_content)
    print("Saved report:", out_md)

    # Small visualization: bar of scores
    try:
        plt.figure(figsize=(8, 4))
        plt.barh(rec_df["title"].astype(str), rec_df["score"])
        plt.gca().invert_yaxis()
        plt.xlabel("Priority score (higher = more impactful)")
        plt.title("Top Recommendations — Priority Scores")
        plt.tight_layout()
        out_plot = os.path.join(PLOTS_DIR, "recommendation_summary.png")
        plt.savefig(out_plot)
        plt.close()
        print("Saved plot:", out_plot)
    except Exception as e:
        print("Failed to save recommendation plot:", e)

# ----------------------------
# Main convenience wrapper
# ----------------------------
def generate_and_save_recommendations():
    artifacts = load_artifacts()
    rec_df = build_recommendations(artifacts, top_k=6)
    save_recommendations(rec_df)
    return rec_df

# ----------------------------
# Script entry
# ----------------------------
if __name__ == "__main__":
    recs = generate_and_save_recommendations()
    print("\nTop recommendations:")
    if recs is not None and not recs.empty:
        print(recs[["rank", "title", "score"]].to_string(index=False))
    else:
        print("No recommendations generated.")
