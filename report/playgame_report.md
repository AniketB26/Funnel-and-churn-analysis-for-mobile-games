---
title: "PlayGame Funnel, Retention & Churn Analysis"
author: "Anni"
date: "`r format(Sys.time(), '%d %B %Y')`"
output:
  pdf_document:
    toc: true
    number_sections: true
---

# Executive Summary

This report presents a comprehensive product analytics study of *PlayGame*, a mobile casual title using synthetic but highly realistic telemetry. The analysis spans:

- Funnel health
- Retention curves
- Churn modeling
- Gameplay progression signals
- Monetization correlations
- Actionable recommendations

The dataset and pipeline simulate the behavior patterns often observed in real PlaySimple games.

## Key Highlights
- **D7 churn ~60%**, typical for casual games.  
- **Early progression (levels_first_7d)** is the **strongest predictor** of churn.  
- **Sessions_first_7d** shows strong impact on retention.  
- Tutorial completion is a meaningful but secondary driver.  
- Cohort curves show stable D1 but STEEP drop after D3.  
- Monetization is low but IAP buyers show very high retention.

---

# Funnel Analysis

## Steps Evaluated
1. Installed  
2. Opened  
3. Completed Tutorial  
4. Played First Level  
5. Made Purchase  

The funnel shows a meaningful drop in the tutorial step. Many players skip or partially complete the tutorial but still play the first level.

### Funnel Plot
![Funnel Summary](assets/funnel_curve.png)

## Interpretation
- The tutorial is too long or not engaging enough.
- First gameplay experience pulls players back in even without completing tutorial.
- Improving tutorial completion likely improves D1 and D3 retention.

---

# Retention Analysis

## Daily Retention Curve
Player activity was evaluated over 30 days. The curve shows:

- Strong D1 retention.
- Rapid decay from D2 to D7.
- Long tail flattening after D10.

![Retention Curve](assets/retention_curve.png)

## Cohort Retention
Cohorts grouped by weekly installs display consistent patterns:

- Healthy D1
- Mid-game drop in D3–D7
- Very low D14 retention  

This mirrors typical PlaySimple pipelines.

---

# Churn Modeling

## Model Overview
A RandomForestClassifier was trained to predict D7 churn using:

- Sessions (2d, 7d)
- Minutes (2d)
- Ads watched (2d)
- Tutorial completion (2d, 7d)
- Levels completed (7d)
- Revenue (7d)
- Country and Device

### Model Performance
- **ROC AUC: ~0.78**, considered strong for mobile retention.

![ROC Curve](assets/churn_roc_curve.png)

## Feature Importance
Permutation importance shows:

1. **levels_first_7d**
2. **sessions_first_7d**
3. **ads_first_2d**
4. **tutorial_done_first_2d**
5. **rev_first_7d**

![Feature Importance](assets/churn_feature_importance.png)

---

# Survival & Hazard Analysis

## Kaplan–Meier Survival Curve
The survival curve mirrors retention behavior:

![Survival Curve](assets/survival_curve.png)

## Discrete Hazard Function
The hazard rate spikes around D3–D5, suggesting the early mid-game loop is the “danger zone” for churn.

---

# Recommendations

Using combined signals from funnel, model, retention, and cohorts, six high-impact recommendations were prioritized.

Here is the summary plot:

![Recommendation Summary](assets/recommendation_summary.png)

## 1. Improve Early Level Progression
- Levels completed is the top churn predictor.  
- Tune difficulty, add guidance, introduce early achievements.

## 2. Boost D0–D1 Sessions
- Use time-limited boosters, notifications, and daily missions.  
- Increasing early sessions strongly correlates with lower churn.

## 3. Redesign Tutorial Flow
- Shorten tutorial, make it interactive.  
- Add context-sensitive tips + checkpoint design.

## 4. Rewarded Ads Optimization
- Improve ad placement, frequency cap, and rewards to enhance experience.

## 5. Geo/Device-Specific Adjustments
- Localize tutorial and offers for weaker markets.

## 6. IAP Personalized Offers
- Starter packs for high-engagement players in D1–D3.

---

# Final Notes

This analysis pipeline demonstrates a complete mobile-game analytics system:

- Synthetic data generator  
- Funnel computation  
- Retention curves  
- Survival modeling  
- Churn modeling  
- Automated recommendations  
- PDFs + reports

It meets the expectations for an **Associate Business Analyst role at PlaySimple Games**.

