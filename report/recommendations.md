# Recommendations Report — PlayGame Funnel & Churn

Generated: 2025-11-30T06:58:45.988368 UTC


## Top Recommendations

### 1. Drive More Early Sessions (D0–D7)

**Short rationale:** sessions_first_7d; sessions_first_2d; minutes_first_2d

**What:** Deploy push notifications / time-limited rewards that encourage a second session within D0–D1.

**Suggested experiment:** A/B test: push + reward vs control. Measure lift in sessions_first_7d and D7 retention.

**Primary metrics:** sessions_first_7d, D7 retention


---

### 2. Geo / Device-Specific Tuning

**Short rationale:** device_iOS; country_US; country_ID; country_IN

**What:** Localize onboarding content and offers for geos/devices with worse retention (A/B test localized tutorial).

**Suggested experiment:** Localized tutorial copy + minor UI tweaks for targeted geo.

**Primary metrics:** cohort retention for affected geos, churn_by_7


---

### 3. Increase Tutorial Completion Rate

**Short rationale:** tutorial_done_first_7d; tutorial_done_first_2d

**What:** Improve tutorial completion through a shorter, interactive onboarding and optional skip reminders.

**Suggested experiment:** A/B test: current tutorial (control) vs shortened interactive tutorial with checkpoint guidance (treatment).

**Primary metrics:** D7 retention, tutorial_done_first_7d, levels_first_7d


---

### 4. Smooth Level Difficulty To Improve Early Progression

**Short rationale:** levels_first_7d

**What:** Tune early levels to improve the 'aha' moment and reduce early difficulty spikes; add soft assists for low-skill players.

**Suggested experiment:** A/B test: adaptive difficulty for level 1-5 vs control.

**Primary metrics:** levels_first_7d, D7 retention, avg session length


---

### 5. Optimize Ad Frequency and Placement

**Short rationale:** ads_first_2d

**What:** Experiment with ad placement and rewarded ad frequency to keep ad-watching positive (rewarded), not punitive.

**Suggested experiment:** Rewarded ad frequency test vs control.

**Primary metrics:** ads_first_2d, D7 retention, ARPDAU


---
