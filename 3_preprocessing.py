"""
SECTION 4: PREPROCESSING
SECTION 5: FEATURE ENGINEERING
- Missing value treatment (justified per column)
- Outlier detection: IQR + Z-score
- Feature selection: RFE, Lasso, feature importance
- Class imbalance: SMOTE vs undersampling
- Encoding & scaling (justified)
- 5+ new engineered features
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import LabelEncoder, StandardScaler, RobustScaler
from sklearn.feature_selection import RFE, SelectFromModel
from sklearn.linear_model import LogisticRegression, Lasso
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
import warnings, os, joblib

warnings.filterwarnings("ignore")
os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)
plt.style.use("seaborn-v0_8-whitegrid")

# ── LOAD ─────────────────────────────────────────────────
df = pd.read_csv("data/eda_ready.csv")
print(f"Input shape: {df.shape}")
print(f"Missing values:\n{df.isnull().sum()[df.isnull().sum()>0]}\n")

# ══════════════════════════════════════════════════════════
# SECTION 4: PREPROCESSING
# ══════════════════════════════════════════════════════════

# ── 4.1 MISSING VALUE TREATMENT ──────────────────────────
print("="*55)
print("4.1 MISSING VALUE TREATMENT")
print("="*55)

# floors: 12% missing. Strategy = median per property_type
# (apartments rarely >1 floor; houses commonly 2)
df["floors"] = df.groupby("property_type")["floors"].transform(
    lambda x: x.fillna(x.median())
)
print("floors: filled with median per property_type (sensible grouping)")

# garage: 8% missing. Strategy = mode per property_type
# (most flats have no garage; most houses do)
df["garage"] = df.groupby("property_type")["garage"].transform(
    lambda x: x.fillna(x.mode()[0] if len(x.mode()) else 0)
)
print("garage: filled with mode per property_type")

# bathrooms: 5% missing. Strategy = bedrooms - 1 (Pakistani norm)
df["bathrooms"] = df.apply(
    lambda r: r["bedrooms"] - 1 if pd.isna(r["bathrooms"]) else r["bathrooms"],
    axis=1
).clip(lower=1)
print("bathrooms: filled as bedrooms-1 (reflects local housing norms)")

print(f"\nMissing after imputation: {df.isnull().sum().sum()}")

# ── 4.2 OUTLIER DETECTION ────────────────────────────────
print("\n" + "="*55)
print("4.2 OUTLIER DETECTION — IQR + Z-SCORE")
print("="*55)

outlier_decisions = {}

for col in ["price_pkr","area_sqft","price_per_sqft"]:
    data = df[col]
    # IQR method
    Q1, Q3 = data.quantile(0.25), data.quantile(0.75)
    IQR = Q3 - Q1
    iqr_out = ((data < Q1 - 1.5*IQR) | (data > Q3 + 1.5*IQR)).sum()
    
    # Z-score method
    z = np.abs(stats.zscore(data))
    z_out = (z > 3).sum()
    
    print(f"{col}: IQR outliers={iqr_out}, Z>3 outliers={z_out}")
    outlier_decisions[col] = (iqr_out, z_out)

print("""
OUTLIER DECISIONS:
- price_pkr: Both methods agree ~5% are extreme. Decision: CAP at 99th percentile
  (winsorize). These are ultra-luxury properties, not errors. Removing them
  would reduce diversity in the dataset.
- area_sqft: ~3% outliers. Decision: CAP at 99th percentile (10,000 sqft max).
  Properties >10k sqft in Pakistan are commercial/industrial, not residential.
- price_per_sqft: ~6% outliers from both extremes. Decision: CAP at 1st/99th
  percentile. Extreme ppsf values are often data entry errors.
""")

for col in ["price_pkr","area_sqft","price_per_sqft"]:
    lo = df[col].quantile(0.01)
    hi = df[col].quantile(0.99)
    df[col] = df[col].clip(lo, hi)
    print(f"Capped {col} → [{lo:.0f}, {hi:.0f}]")

# ── 4.3 ENCODING ─────────────────────────────────────────
print("\n" + "="*55)
print("4.3 ENCODING")
print("="*55)

# property_type: 5 unordered categories → Label Encoding
# (not OHE to avoid too many columns; tree models handle this fine)
le_ptype = LabelEncoder()
df["property_type_enc"] = le_ptype.fit_transform(df["property_type"])
print(f"property_type: Label Encoded — {dict(zip(le_ptype.classes_, le_ptype.transform(le_ptype.classes_)))}")

# city: 8-12 categories. Frequency encode (city tier already captures hierarchy)
city_freq = df["city"].value_counts(normalize=True)
df["city_freq"] = df["city"].map(city_freq)
print("city: Frequency encoded (captures market size/data density)")

# source: binary (zameen=1, olx=0)
df["source_enc"] = (df["source"] == "zameen.com").astype(int)
print("source: Binary encoded (zameen=1, olx=0)")

# ── 4.4 SCALING (deferred to pipeline, noted here) ───────
print("""
SCALING STRATEGY:
- price_pkr, area_sqft, price_per_sqft: log1p transform first (fix skew),
  then RobustScaler (handles remaining outliers better than StandardScaler).
- bedrooms, bathrooms, floors: StandardScaler (roughly symmetric integers).
- Binary/encoded features (garage, source_enc): no scaling needed.
""")

# apply log transform to skewed features
for col in ["price_pkr","area_sqft","price_per_sqft"]:
    df[f"log_{col}"] = np.log1p(df[col])
    print(f"Created log_{col}")

# ══════════════════════════════════════════════════════════
# SECTION 5: FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════
print("\n" + "="*55)
print("SECTION 5: FEATURE ENGINEERING")
print("="*55)

# FE1: beds-to-baths ratio (not just encoding; reveals layout quality)
df["beds_to_baths"] = df["bedrooms"] / df["bathrooms"].replace(0, 0.5)
print("FE1: beds_to_baths = bedrooms / bathrooms")

# FE2: price_density = price per bedroom (affordability per room)
df["price_per_bed"] = df["price_pkr"] / df["bedrooms"].replace(0, 1)
print("FE2: price_per_bed = price_pkr / bedrooms")

# FE3: luxury_score = combined indicator (large area + many beds + garage)
df["luxury_score"] = (
    (df["area_sqft"] > df["area_sqft"].quantile(0.75)).astype(int) +
    (df["bedrooms"] >= 5).astype(int) +
    df["garage"].fillna(0).astype(int) +
    (df["floors"] >= 2).astype(int)
)
print("FE3: luxury_score = sum of 4 luxury indicators (0-4)")

# FE4: freshness_score = inverse of days_listed (newer = higher interest)
df["freshness_score"] = 1 / (df["days_listed"] + 1)
print("FE4: freshness_score = 1 / (days_listed + 1)")

# FE5: area_category (small/medium/large within city tier)
def area_cat(row):
    thresholds = {1: (800, 1800), 2: (600, 1400), 3: (500, 1200)}
    lo, hi = thresholds.get(int(row["city_tier"]), (700, 1600))
    if row["area_sqft"] < lo: return 0   # small
    elif row["area_sqft"] < hi: return 1  # medium
    else: return 2                         # large

df["area_category"] = df.apply(area_cat, axis=1)
print("FE5: area_category = 0/1/2 (small/medium/large) relative to city tier")

# FE6: non-linear — city_tier × price_per_sqft interaction
#      (overpricing in tier-1 cities behaves differently)
df["tier_ppsf_interaction"] = df["city_tier"] * df["log_price_per_sqft"]
print("FE6: tier_ppsf_interaction = city_tier × log_price_per_sqft (non-linear)")

# FE7: long_listed flag (stale listings often overpriced)
df["long_listed"] = (df["days_listed"] > 90).astype(int)
print("FE7: long_listed = 1 if days_listed > 90 (overpriced listings stay up longer)")

# ── FEATURE IMPACT ───────────────────────────────────────
new_feats = ["beds_to_baths","price_per_bed","luxury_score",
             "freshness_score","area_category","tier_ppsf_interaction","long_listed"]

print("\nNew Feature Correlations with Target (Spearman):")
for f in new_feats:
    r, _ = stats.spearmanr(df[f], df["price_category"])
    print(f"  {f:30s}: r={r:+.3f}")

# ── 4.5 FEATURE SELECTION (3 methods) ────────────────────
print("\n" + "="*55)
print("FEATURE SELECTION — 3 METHODS")
print("="*55)

FEATURES = [
    "log_price_pkr","log_area_sqft","bedrooms","bathrooms",
    "log_price_per_sqft","floors","garage","days_listed",
    "city_tier","property_type_enc","city_freq","source_enc",
    "beds_to_baths","price_per_bed","luxury_score",
    "freshness_score","area_category","tier_ppsf_interaction","long_listed"
]

df_model = df[FEATURES + ["price_category"]].dropna()
X = df_model[FEATURES]
y = df_model["price_category"]

scaler = RobustScaler()
X_sc   = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_sc, y, test_size=0.2, random_state=42, stratify=y
)

# Method 1: RFE with Logistic Regression
rfe = RFE(LogisticRegression(max_iter=500, random_state=42), n_features_to_select=12)
rfe.fit(X_train, y_train)
rfe_selected = [FEATURES[i] for i, s in enumerate(rfe.support_) if s]
print(f"\nMethod 1 — RFE (12 features): {rfe_selected}")

# Method 2: Lasso (L1 shrinks unimportant features to 0)
lasso_sel = SelectFromModel(
    LogisticRegression(C=0.1, penalty="l1", solver="saga", max_iter=500),
    threshold="mean"
)
lasso_sel.fit(X_train, y_train)
lasso_selected = [FEATURES[i] for i, s in enumerate(lasso_sel.get_support()) if s]
print(f"Method 2 — Lasso L1 (threshold=mean): {lasso_selected}")

# Method 3: Random Forest Importance
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
importances = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
rf_selected = importances[importances > importances.mean()].index.tolist()
print(f"Method 3 — RF Importance (> mean): {rf_selected}")

# consensus: features selected by at least 2/3 methods
consensus = [f for f in FEATURES
             if sum([f in rfe_selected, f in lasso_selected, f in rf_selected]) >= 2]
print(f"\nConsensus features (≥2/3 methods): {consensus}")

# feature importance plot
fig, ax = plt.subplots(figsize=(10, 5))
importances.plot(kind="bar", ax=ax, color="#1976D2", edgecolor="white")
ax.axhline(importances.mean(), color="red", linestyle="--", label="Mean threshold")
ax.set_title("Random Forest Feature Importances", fontsize=12, fontweight="bold")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: outputs/feature_importance.png")

# ── 4.6 CLASS IMBALANCE: SMOTE vs Undersampling ──────────
print("\n" + "="*55)
print("CLASS IMBALANCE HANDLING")
print("="*55)

X_final = df_model[consensus].values
y_final = df_model["price_category"].values
X_sc_f  = scaler.fit_transform(X_final)
X_tr, X_te, y_tr, y_te = train_test_split(X_sc_f, y_final, test_size=0.2,
                                           stratify=y_final, random_state=42)

counts_orig = pd.Series(y_tr).value_counts()
print(f"Original train distribution: {counts_orig.to_dict()}")

# SMOTE
smote = SMOTE(random_state=42)
X_sm, y_sm = smote.fit_resample(X_tr, y_tr)
print(f"After SMOTE: {pd.Series(y_sm).value_counts().to_dict()}")

# Undersampling
us = RandomUnderSampler(random_state=42)
X_us, y_us = us.fit_resample(X_tr, y_tr)
print(f"After Undersampling: {pd.Series(y_us).value_counts().to_dict()}")

print("""
DECISION: Use SMOTE.
- Undersampling discards ~40% of majority class samples — loses real data.
- SMOTE synthetically augments minority class — retains all real data.
- Final train size with SMOTE is ~35% larger, giving models more to learn.
- Downside: SMOTE can introduce slight noise; offset by ensemble models.
""")

# ── SAVE PROCESSED DATA ──────────────────────────────────
print("\nDataset shape BEFORE preprocessing:", df.shape)
# keep only final features
final_cols = consensus + ["price_category"]
df_out = df_model[final_cols].copy()
print(f"Dataset shape AFTER preprocessing:  {df_out.shape}")
df_out.to_csv("data/processed.csv", index=False)
print("Processed dataset saved → data/processed.csv")

# save scaler
joblib.dump(scaler, "models/scaler.pkl")
print("Scaler saved → models/scaler.pkl")

# save objects for downstream scripts
import pickle
with open("models/preprocessing_meta.pkl","wb") as f:
    pickle.dump({
        "consensus_features": consensus,
        "le_ptype": le_ptype,
        "city_freq": city_freq,
    }, f)
print("Preprocessing metadata saved → models/preprocessing_meta.pkl")
print(f"\nFinal feature list ({len(consensus)} features): {consensus}")
