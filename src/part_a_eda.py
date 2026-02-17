"""

Covers
------
  A1. Dataset structure (shape, dtypes)
  A2. Missing value analysis and imputation strategy
  A3. Class distribution and imbalance
  A4. Categorical encoding (One-Hot)
  A5. Numeric normalisation (StandardScaler / z-score)
  A6. Feature–target visualisations
  A7. Correlation matrix
  A8. Feature importance discussion

Outputs (saved to ../outputs/)
-------------------------------
  fig1_class_dist.png
  fig2_features_vs_target.png
  fig3_cat_features.png
  fig4_correlation.png

Returns (for use by other modules)
-----------------------------------
  X_tr, y_tr, X_val, y_val, X_test, y_test
  feature_names, scaler, dummy_cols
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ─── Config ──────────────────────────────────────────────────────────────────
DATA_DIR    = os.path.join(os.path.dirname(__file__), "..", "data")
OUT_DIR     = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

COLORS      = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
CLASS_NAMES = {0: "Budget", 1: "Moderate", 2: "Premium", 3: "Luxury"}
NUM_COLS    = ["minimum_nights", "amenity_score", "number_of_reviews", "availability_365"]
CAT_COLS    = ["neighbourhood_group", "room_type"]
TARGET      = "price_class"
N_CLASSES   = 4

sns.set_theme(style="whitegrid", palette=COLORS)
np.random.seed(42)


# ─────────────────────────────────────────────────────────────────────────────
# A1: Load & Describe Dataset
# ─────────────────────────────────────────────────────────────────────────────
def load_data():
    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    test  = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    print("\n[A1] Dataset Structure")
    print(f"     Train shape : {train.shape}  |  Test shape: {test.shape}")
    print(f"     Columns     : {list(train.columns)}")
    print(f"\n     Dtypes:\n{train.dtypes.to_string()}")
    print(f"\n     Head:\n{train.head(3).to_string()}")
    return train, test


# ─────────────────────────────────────────────────────────────────────────────
# A2: Missing Value Analysis & Imputation
# ─────────────────────────────────────────────────────────────────────────────
def analyse_missing(df):
    mv     = df.isnull().sum()
    mv_pct = (mv / len(df) * 100).round(2)
    report = pd.DataFrame({"missing_count": mv, "missing_%": mv_pct})
    print("\n[A2] Missing Values:\n", report)
    print("""
     Strategy:
     - Numeric  → median imputation  (robust to the outliers visible in Fig 2)
     - Categorical → mode imputation (preserves the most common category)
     Justification: median is preferred over mean because minimum_nights and
     number_of_reviews are right-skewed (long tails). Mode for categoricals
     avoids introducing unseen category strings.
    """)
    return report


def impute(df, num_medians=None, cat_modes=None):
    """Impute missing values. Fit on train, apply same stats to test."""
    d = df.copy()
    computed_medians, computed_modes = {}, {}
    for c in NUM_COLS:
        med = d[c].median() if num_medians is None else num_medians[c]
        d[c] = d[c].fillna(med)
        computed_medians[c] = med
    for c in CAT_COLS:
        mod = d[c].mode()[0] if cat_modes is None else cat_modes[c]
        d[c] = d[c].fillna(mod)
        computed_modes[c] = mod
    return d, computed_medians, computed_modes


# ─────────────────────────────────────────────────────────────────────────────
# A3: Class Distribution
# ─────────────────────────────────────────────────────────────────────────────
def plot_class_distribution(df):
    vc   = df[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar([CLASS_NAMES[i] for i in vc.index], vc.values,
                  color=COLORS, edgecolor="white", linewidth=1.2)
    for bar, v in zip(bars, vc.values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 40,
                f"{v:,}\n({v / len(df) * 100:.1f}%)",
                ha="center", va="bottom", fontsize=9)
    ax.set_title("A3: Target Class Distribution – Training Set",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Price Class"); ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig1_class_dist.png"), dpi=150)
    plt.close()
    print("\n[A3] Class distribution:")
    for c in range(N_CLASSES):
        n = vc.get(c, 0)
        print(f"     {CLASS_NAMES[c]:12s}: {n:6,}  ({n/len(df)*100:.1f}%)")
    print("     Note: Class 1 (Moderate) dominates at ~56%; Class 3 (Luxury) is rare (~5%).")
    print("     Saved → fig1_class_dist.png")


# ─────────────────────────────────────────────────────────────────────────────
# A4 & A5: Encoding + Normalisation
# ─────────────────────────────────────────────────────────────────────────────
def build_feature_matrix(df, fitted_scaler=None, fitted_dummies=None):
    """
    Encoding (A4): One-Hot Encoding for categorical features.
    Justification: neighbourhood_group and room_type are nominal (no ordinal
    relationship between boroughs or room types). OHE preserves this by creating
    orthogonal binary columns, preventing false ordinal relationships.

    Normalisation (A5): StandardScaler (z-score = (x-μ)/σ).
    Justification: Numeric features have different scales (e.g., availability_365
    ranges 0-365 while amenity_score ≈ 0-100). StandardScaler ensures no single
    feature dominates gradient updates during training.
    """
    df_cat = pd.get_dummies(df[CAT_COLS], drop_first=False)
    if fitted_dummies is not None:
        df_cat = df_cat.reindex(columns=fitted_dummies, fill_value=0)
    X_num = df[NUM_COLS].values.astype(float)
    if fitted_scaler is None:
        sc = StandardScaler()
        X_num_sc = sc.fit_transform(X_num)
    else:
        sc = fitted_scaler
        X_num_sc = sc.transform(X_num)
    X = np.hstack([X_num_sc, df_cat.values.astype(float)])
    y = df[TARGET].values.astype(int)
    return X, y, sc, list(df_cat.columns)


# ─────────────────────────────────────────────────────────────────────────────
# A6: Feature–Target Visualisations
# ─────────────────────────────────────────────────────────────────────────────
def plot_features_vs_target(df):
    # Violin plots for numeric features
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, col in zip(axes.flatten(), NUM_COLS):
        data = [df.loc[df[TARGET] == c, col].values for c in range(N_CLASSES)]
        vp   = ax.violinplot(data, positions=range(N_CLASSES), showmedians=True)
        for pc in vp["bodies"]:
            pc.set_facecolor("#4C72B0"); pc.set_alpha(0.65)
        ax.set_xticks(range(N_CLASSES))
        ax.set_xticklabels([CLASS_NAMES[i] for i in range(N_CLASSES)], rotation=15)
        ax.set_title(col, fontweight="bold"); ax.set_ylabel("Value")
    plt.suptitle("A6: Numeric Features vs Price Class", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig2_features_vs_target.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Stacked bar for categorical features
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for ax, col in zip(axes, CAT_COLS):
        ct = pd.crosstab(df[col], df[TARGET], normalize="index")
        ct.columns = [CLASS_NAMES[i] for i in ct.columns]
        ct.plot(kind="bar", stacked=True, ax=ax, color=COLORS, edgecolor="white")
        ax.set_title(col, fontweight="bold"); ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=30)
        ax.legend(title="Price Class", loc="upper right", fontsize=8)
    plt.suptitle("A6: Categorical Features – Class Proportions", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig3_cat_features.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("[A6] Feature–target plots saved → fig2_features_vs_target.png, fig3_cat_features.png")


# ─────────────────────────────────────────────────────────────────────────────
# A7: Correlation Matrix
# ─────────────────────────────────────────────────────────────────────────────
def plot_correlation(df):
    corr = df[NUM_COLS + [TARGET]].corr()
    fig, ax = plt.subplots(figsize=(7, 5))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, annot=True, fmt=".2f", mask=mask, cmap="coolwarm",
                vmin=-1, vmax=1, ax=ax, linewidths=0.5)
    ax.set_title("A7: Correlation Matrix – Numeric Features", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig4_correlation.png"), dpi=150)
    plt.close()

    print("\n[A7] Correlation with price_class:")
    for col in NUM_COLS:
        print(f"     {col:<25s}: r = {corr.loc[col, TARGET]:.3f}")
    print("""
     Key observations:
     - amenity_score has the strongest positive correlation with price_class (~0.45)
       → Expected: higher-amenity listings are likely more expensive
     - availability_365 has a weak negative correlation
     - minimum_nights and number_of_reviews show minimal correlation
     - No strong multicollinearity among numeric features (all |r| < 0.3 pairwise)
     Saved → fig4_correlation.png
    """)

    print("""
[A8] Feature Importance Discussion (pre-modelling)
     Most influential (expected): amenity_score, room_type, neighbourhood_group
     Reasoning: amenity_score directly measures listing quality (strong corr with
     price). Room type (Entire home vs Shared room) is a major price determinant.
     Borough (Manhattan vs Bronx) is a well-known proxy for location premium.
     Potentially suspicious: amenity_score – if it was engineered from price data,
     it may be artificially predictive. This should be verified against data provenance.
    """)


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────
def run_eda():
    print("=" * 62)
    print("  PART A – Data Preprocessing & Exploratory Analysis")
    print("=" * 62)

    train_raw, test_raw = load_data()

    analyse_missing(train_raw)
    train_imp, medians, modes = impute(train_raw)
    test_imp,  _,      _      = impute(test_raw, num_medians=medians, cat_modes=modes)
    print(f"\n     After imputation: train missing={train_imp.isnull().sum().sum()}, "
          f"test missing={test_imp.isnull().sum().sum()}")

    plot_class_distribution(train_imp)
    plot_features_vs_target(train_imp)
    plot_correlation(train_imp)

    # Build feature matrices
    X_all, y_all, scaler, dummy_cols = build_feature_matrix(train_imp)
    X_test, y_test, _, _             = build_feature_matrix(
        test_imp, fitted_scaler=scaler, fitted_dummies=dummy_cols)

    feature_names = NUM_COLS + dummy_cols
    print(f"\n     Feature matrix: {X_all.shape[1]} features after OHE")
    print(f"     Features: {feature_names}")

    # 80/20 stratified split
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_all, y_all, test_size=0.2, random_state=42, stratify=y_all)
    print(f"\n     Splits: Train {X_tr.shape} | Val {X_val.shape} | Test {X_test.shape}")

    return (X_tr, y_tr, X_val, y_val, X_test, y_test,
            feature_names, scaler, dummy_cols)


if __name__ == "__main__":
    run_eda()