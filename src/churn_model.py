"""
src/churn_model.py
------------------------------------------------------------
Trains churn prediction model for 7-day churn.

Reads:
  data/processed/players_features.csv
  data/raw/daily_metrics.csv
  data/raw/players.csv

Outputs:
  churn_metrics.csv
  predictions_sample.csv
  permutation_importances_model.csv
  churn_roc_curve.png
  churn_feature_importance.png
  churn_model.pkl
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve, classification_report
from sklearn.inspection import permutation_importance

plt.rcParams["figure.dpi"] = 120


# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------
def get_paths():
    PROJECT_ROOT = os.path.abspath(os.path.join(os.getcwd(), ".."))
    RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
    PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
    PLOTS_DIR = os.path.join(PROJECT_ROOT, "data", "plots")
    MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    return PROJECT_ROOT, RAW_DIR, PROCESSED_DIR, PLOTS_DIR, MODELS_DIR


# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------
def load_data():
    _, RAW_DIR, PROCESSED_DIR, _, _ = get_paths()

    feat = pd.read_csv(os.path.join(PROCESSED_DIR, "players_features.csv"), parse_dates=["install_date"])
    daily = pd.read_csv(os.path.join(RAW_DIR, "daily_metrics.csv"), parse_dates=["day"])
    players_raw = pd.read_csv(os.path.join(RAW_DIR, "players.csv"), parse_dates=["install_date"])

    return feat, daily, players_raw


# ------------------------------------------------------------
# CHURN LABEL (LAST ACTIVE DAY)
# ------------------------------------------------------------
def compute_churn_labels(feat, daily, players_raw):
    print("Computing churn labels...")

    d = daily.merge(players_raw[["player_id", "install_date"]], on="player_id", how="left")
    d["day_index"] = (d["day"].dt.floor("D") - d["install_date"]).dt.days

    last_active = (
        d.groupby("player_id")["day_index"]
        .max()
        .reset_index()
        .rename(columns={"day_index": "last_active_day"})
    )

    feat = feat.merge(last_active, on="player_id", how="left")
    feat["last_active_day"] = feat["last_active_day"].fillna(-1).astype(int)

    # churn definition
    feat["churn_by_7"] = (feat["last_active_day"] < 7).astype(int)

    print("Churn distribution:")
    print(feat["churn_by_7"].value_counts(normalize=True))

    return feat


# ------------------------------------------------------------
# ML DATASET
# ------------------------------------------------------------
def prepare_ml_dataset(df):

    feature_cols = [
        "sessions_first_2d", "minutes_first_2d", "ads_first_2d",
        "tutorial_done_first_2d", "tutorial_done_first_7d",
        "levels_first_7d", "sessions_first_7d", "rev_first_7d",
        "country", "device"
    ]

    ml_df = df[["player_id", "churn_by_7"] + feature_cols].copy()

    # numeric fills
    for col in [
        "sessions_first_2d", "minutes_first_2d", "ads_first_2d",
        "tutorial_done_first_2d", "tutorial_done_first_7d",
        "levels_first_7d", "sessions_first_7d", "rev_first_7d"
    ]:
        ml_df[col] = ml_df[col].fillna(0)

    # encode
    ml_df = pd.get_dummies(ml_df, columns=["country", "device"], drop_first=True)

    X = ml_df.drop(columns=["player_id", "churn_by_7"])
    y = ml_df["churn_by_7"]

    return X, y, ml_df


# ------------------------------------------------------------
# TRAIN RF
# ------------------------------------------------------------
def train_random_forest(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=250,
        max_depth=12,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


# ------------------------------------------------------------
# SAVE METRICS + PLOTS
# ------------------------------------------------------------
def save_outputs(model, X_test, y_test, ml_df):
    _, _, PROCESSED_DIR, PLOTS_DIR, MODELS_DIR = get_paths()

    y_proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)
    print("\nROC AUC:", auc)

    # --------------------- save metrics ---------------------
    pd.DataFrame({"metric": ["roc_auc"], "value": [auc]}).to_csv(
        os.path.join(PROCESSED_DIR, "churn_metrics.csv"), index=False
    )

    # --------------------- ROC curve ------------------------
    # --------------------- ROC Curve ------------------------
    fpr, tpr, _ = roc_curve(y_test, y_proba)

    plt.figure(figsize=(6, 4))
    plt.plot(fpr, tpr, label=f"AUC={auc:.3f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.title("Churn Model ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()

    roc_path = os.path.join(PLOTS_DIR, "churn_roc_curve.png")
    plt.savefig(roc_path)

    # NEW: show the plot
    # plt.show()

    plt.close()


    # ---------------- Permutation Importance ----------------
    print("Computing permutation importance...")
    # sample for speed
    X_sample = X_test.sample(min(5000, len(X_test)), random_state=42)
    y_sample = y_test.loc[X_sample.index]

    perm = permutation_importance(
        model, X_sample, y_sample,
        n_repeats=4,
        random_state=42,
        n_jobs=1
    )

    perm_df = pd.DataFrame({
        "feature": X_sample.columns,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std
    }).sort_values("importance_mean", ascending=False)

    perm_df.to_csv(os.path.join(PROCESSED_DIR, "permutation_importances_model.csv"), index=False)

    # top 12 bar chart
    top = perm_df.head(12).sort_values("importance_mean", ascending=True)

    plt.figure(figsize=(8, 6))
    plt.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"])
    plt.title("Permutation Importance — Top Features")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "churn_feature_importance.png"))
    # plt.show()
    plt.close()

    # ---------------- save predictions sample ---------------
    sample = X_sample.copy()
    sample["y_true"] = y_sample
    sample["y_proba"] = model.predict_proba(X_sample)[:, 1]
    sample["y_pred"] = (sample["y_proba"] >= 0.5).astype(int)

    sample.head(25).to_csv(os.path.join(PROCESSED_DIR, "predictions_sample.csv"), index=False)

    # ---------------- save model ----------------------------
    joblib.dump(model, os.path.join(MODELS_DIR, "churn_model.pkl"))
    print("Model saved.")


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------
def train_churn_model():
    print("Loading data...")
    feat, daily, players_raw = load_data()

    feat = compute_churn_labels(feat, daily, players_raw)

    print("Preparing ML dataset...")
    X, y, ml_df = prepare_ml_dataset(feat)

    print(f"Feature matrix: {X.shape}")

    print("Splitting...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    print("Training...")
    model = train_random_forest(X_train, y_train)

    print("Evaluating + saving outputs...")
    save_outputs(model, X_test, y_test, ml_df)

    print("\nChurn model complete.")


if __name__ == "__main__":
    train_churn_model()
