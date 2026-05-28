# 💳 American Express Campus Challenge 2025: Intelligent Offer Ranking

**Boosting Customer Engagement Through Advanced Learning-to-Rank Models**

## 📌 Project Overview
Traditional offer prediction models treat each offer independently using binary classification ("Will the customer click?"). This project shifts the paradigm to a **Learning-to-Rank** approach, optimizing for the actual business need: ranking the most relevant offers in the top positions for each user. This pipeline achieved a **195% improvement** in recommendation quality (MAP@7) over the baseline model.

## 🛠️ Architecture & Data Pipeline

### 1. Advanced Feature Engineering
Engineered a robust feature space combining user behavior, metadata, and transactional insights:
* **Behavioral & Fatigue Signals:** Calculated `offer_fatigue_user`, `campaign_fatigue_user`, and the critical `session_impression_gap_secs` (the time gap between consecutive impressions).
* **Temporal Dynamics:** Captured optimal timing using `offer_age_days`, `offer_duration_days`, day-of-week, and hour-of-day variables.
* **Semantic Representations:** Applied **TF-IDF Vectorization** on offer categories and spend data to capture shifting customer preferences.
* **Target Encoding:** Implemented safe, `GroupKFold`-based target encoding on categorical identifiers (e.g., offer IDs) to map historical success rates without data leakage.

### 2. Smart Negative Sampling Strategy
Addressed massive class imbalance without destroying user behavior integrity:
* Rejected traditional SMOTE (which creates fake clicks) and random undersampling (which loses valuable context).
* **Innovation:** Kept 100% of positive (clicked) interactions while strategically sampling negative offers at a 5:1 ratio. This preserved authentic user session continuity and drastically reduced training noise.

### 3. Model Training & Optimization
* **Algorithm:** Trained a **LightGBM Ranker** utilizing the `LambdaRank` objective. This algorithm uses pairwise preference gradients to directly optimize the correct ordering of items rather than absolute probabilities.
* **Validation Strategy:** Enforced rigorous 5-Fold `GroupKFold` cross-validation grouped by customer IDs (`id2`) to prevent temporal leakage and simulate realistic offline evaluation.
* **Hyperparameter Tuning:** Conducted hundreds of trials using **Optuna (TPE Sampler)** with early stopping to optimally tune `max_depth`, `num_leaves`, and regularizations (`lambda_l1`, `lambda_l2`). 

## 📈 Key Results & Business Impact
* **Performance:** Increased the Out-of-Sample **MAP@7 score from 0.180 (Baseline) to 0.531**, marking a 195% overall improvement.
* **Top Predictors:** SHAP and feature importance analysis revealed that *Session Impression Gap*, *Customer Offer Frequency*, and *Target Encoded Identifiers* were the strongest drivers of recommendation quality.
* **Business Translation:** Ensures the top 7 recommendations consistently align with user intent, directly boosting predicted CTR and customer lifetime value.

## 💻 Tech Stack
* **Language:** Python 3
* **Machine Learning:** LightGBM, Scikit-Learn
* **Optimization:** Optuna (Bayesian Optimization)
* **Data Processing:** Pandas, NumPy, Parquet
* **NLP:** TF-IDF Vectorization
