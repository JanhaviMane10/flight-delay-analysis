"""
Enhanced Airline Delay Analysis v4.0
=====================================
Complete analysis with all improvements:
- Complete F-test sequence (M1→M2, M2→M3, M3→M4)
- Top 10 influential observations report
- Improved VIF calculation
- Model assumption validation checks
- Cross-validation option
- Effect size analysis (standardized coefficients)
- Coefficient plot with confidence intervals
- Robust standard errors when heteroscedasticity detected
- Better year variable handling
- Data quality checks before modeling
- Enhanced visualizations

Author: Data Analysis Pipeline
Version: 4.0 (Enhanced & Complete)
"""

import os
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.image as mpimg
from matplotlib.gridspec import GridSpec
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import OLSInfluence, variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 8)
plt.rcParams["font.size"] = 10

# ============================================================================
# CONFIGURATION
# ============================================================================

CANDIDATE_DATA_FILES = [
    "Airline_Delay_Cause.xlsx",
    "airline_delay.csv",
    "Airline_Delay_Cause.csv"
]

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

ENABLE_CROSS_VALIDATION = False  # Set to True for CV analysis
N_FOLDS = 5

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def log_step(step_num, title):
    """Print formatted step header."""
    print("\n" + "=" * 80)
    print(f"STEP {step_num}: {title}")
    print("=" * 80)

def log_info(message, indent=0):
    """Print formatted information message."""
    prefix = "  " * indent + "✓ "
    print(f"{prefix}{message}")

def log_warning(message, indent=0):
    """Print formatted warning message."""
    prefix = "  " * indent + "⚠ "
    print(f"{prefix}{message}")

def export_plot(fig, filename):
    """Save figure to results directory and close."""
    filepath = RESULTS_DIR / filename
    fig.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close(fig)
    log_info(f"Saved: {filename}", indent=1)

def locate_data_file(candidate_paths):
    """Find first existing data file from candidate list."""
    for filepath in candidate_paths:
        if Path(filepath).exists():
            return filepath
    raise FileNotFoundError(
        f"No valid input data file found. Tried: {', '.join(candidate_paths)}"
    )

def load_data_file(filepath):
    """Load data file (CSV or Excel) into DataFrame."""
    ext = Path(filepath).suffix.lower()
    if ext in [".xlsx", ".xls"]:
        return pd.read_excel(filepath)
    else:
        return pd.read_csv(filepath)

def guess_column_names(df):
    """Intelligently map dataset columns to standard names."""
    column_patterns = {
        "flights": ["arr_flights", "flights", "fl_num", "arrivals"],
        "delay_total": ["arr_delay", "total_delay", "delay_minutes", "arr_del_min"],
        "del15": ["arr_del15", "arr_del_15", "delayed15"],
        "carrier": ["carrier_ct"],
        "weather": ["weather_ct"],
        "nas": ["nas_ct"],
        "security": ["security_ct"],
        "late": ["late_aircraft_ct"],
        "cancel": ["arr_cancelled"],
        "divert": ["arr_diverted"],
        "month": ["month"],
        "year": ["year"],
        "carrier_name": ["carrier"],
        "airport": ["airport"],
    }
    
    mapping = {}
    for logical_name, candidate_cols in column_patterns.items():
        for col in candidate_cols:
            if col in df.columns:
                mapping[logical_name] = col
                break
    
    return mapping

def fit_ols_model(predictor_vars, data):
    """Fit OLS regression model with given predictors."""
    X = sm.add_constant(data[predictor_vars])
    y = data["avg_delay"]
    model = sm.OLS(y, X).fit()
    return model, X

def safe_load_image(filepath):
    """Safely load image file, return None if fails."""
    try:
        return mpimg.imread(filepath)
    except:
        print(f"    WARNING: Could not load {filepath.name}")
        return None

def calculate_effect_sizes(model, X_data, predictor_names):
    """Calculate standardized coefficients (beta coefficients)."""
    if model is None or X_data is None:
        return None
    
    # Get standard deviations (excluding constant)
    X_no_const = X_data.iloc[:, 1:] if isinstance(X_data, pd.DataFrame) else X_data[:, 1:]
    sd_X = np.std(X_no_const, axis=0)
    sd_y = model.model.endog.std()
    
    # Standardized coefficients (exclude intercept)
    betas = model.params[1:] * (sd_X / sd_y)
    
    effect_sizes = pd.DataFrame({
        'Predictor': predictor_names,
        'Beta': betas,
        'Abs_Beta': np.abs(betas)
    }).sort_values('Abs_Beta', ascending=False)
    
    return effect_sizes

# ============================================================================
# STEP 1: DATA LOADING AND INITIAL EXPLORATION
# ============================================================================

log_step(1, "DATA LOADING AND INITIAL EXPLORATION")

# Locate and load data file
data_filepath = locate_data_file(CANDIDATE_DATA_FILES)
df = load_data_file(data_filepath)

log_info(f"Loaded file: {data_filepath}")
log_info(f"Dataset shape: {df.shape[0]} rows × {df.shape[1]} columns")

# Display basic information
print("\nFirst 5 rows:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())

# Check for missing values
print("\nMissing values:")
missing = df.isnull().sum()
if missing.sum() > 0:
    print(missing[missing > 0])
else:
    log_info("No missing values found", indent=1)

# ============================================================================
# STEP 2: DATA CLEANING AND FEATURE ENGINEERING
# ============================================================================

log_step(2, "DATA CLEANING AND FEATURE ENGINEERING")

# Map columns
column_mapping = guess_column_names(df)
log_info(f"Detected column mapping: {column_mapping}")

df_clean = df.copy()

# Convert numeric columns
df_clean[column_mapping["flights"]] = pd.to_numeric(
    df_clean[column_mapping["flights"]], errors="coerce"
)
df_clean[column_mapping["delay_total"]] = pd.to_numeric(
    df_clean[column_mapping["delay_total"]], errors="coerce"
)

# Compute average delay per flight
df_clean["avg_delay"] = (
    df_clean[column_mapping["delay_total"]] / df_clean[column_mapping["flights"]]
)

# Remove infinite and NaN values
df_clean = df_clean.replace([np.inf, -np.inf], np.nan)
df_clean = df_clean.dropna(subset=["avg_delay"]).reset_index(drop=True)

log_info(f"Created 'avg_delay' variable (total_delay / flights)")
log_info(f"Cleaned rows: {len(df_clean):,}")

# Log transformation of flight volume
df_clean["log_flights"] = np.log1p(df_clean[column_mapping["flights"]])
log_info("Created 'log_flights' variable (log transformation)")

# Create delay rate variables (per 1,000 flights)
print("\nCreating delay-cause RATES (per 1,000 flights):")
event_types = ["del15", "carrier", "weather", "nas", "security", "late", "cancel", "divert"]
rate_vars = []

for event in event_types:
    if event in column_mapping:
        raw_col = column_mapping[event]
        df_clean[raw_col] = pd.to_numeric(df_clean[raw_col], errors="coerce")
        rate_col = f"{event}_rate"
        df_clean[rate_col] = (
            df_clean[raw_col] / df_clean[column_mapping["flights"]] * 1000
        )
        rate_vars.append(rate_col)
        log_info(f"{rate_col} = ({raw_col} / flights) × 1000", indent=1)

# Convert time variables
for time_var in ["month", "year"]:
    if time_var in column_mapping:
        df_clean[time_var] = pd.to_numeric(
            df_clean[column_mapping[time_var]], errors="coerce"
        )

# Clean rate variables
df_clean[rate_vars] = df_clean[rate_vars].replace([np.inf, -np.inf], np.nan)
df_clean = df_clean.dropna(subset=rate_vars).reset_index(drop=True)

log_info(f"Final dataset: {len(df_clean):,} rows")

# ============================================================================
# STEP 3: DESCRIPTIVE STATISTICS
# ============================================================================

log_step(3, "DESCRIPTIVE STATISTICS")

print("\nSummary Statistics:")
summary_vars = ["avg_delay", "log_flights"] + rate_vars
available_vars = [v for v in summary_vars if v in df_clean.columns]
print(df_clean[available_vars].describe().round(4))

print("\nDataset Overview:")
log_info(f"Total observations: {len(df_clean):,}", indent=1)
if "airport" in df_clean.columns:
    log_info(f"Unique airports: {df_clean['airport'].nunique()}", indent=1)
if "carrier" in df_clean.columns:
    log_info(f"Unique carriers: {df_clean['carrier'].nunique()}", indent=1)
if "year" in df_clean.columns:
    log_info(f"Year range: {df_clean['year'].min():.0f} - {df_clean['year'].max():.0f}", indent=1)

# ============================================================================
# STEP 4: EXPLORATORY DATA VISUALIZATION
# ============================================================================

log_step(4, "EXPLORATORY DATA VISUALIZATION")

print("\nGenerating exploratory plots:")

# Plot 1: Flight volume vs Average delay
fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(
    df_clean[column_mapping["flights"]], 
    df_clean["avg_delay"], 
    alpha=0.4, 
    s=20,
    edgecolors='none'
)
ax.set_xlabel("Number of Arrival Flights", fontsize=12)
ax.set_ylabel("Average Delay (minutes)", fontsize=12)
ax.set_title("Flight Volume vs Average Delay", fontsize=14, fontweight="bold")
ax.grid(True, alpha=0.3)
export_plot(fig, "scatter_volume_vs_delay.png")

# Plot 2: Distribution of average delay
fig, ax = plt.subplots(figsize=(10, 6))
sns.histplot(df_clean["avg_delay"], bins=40, kde=True, ax=ax, color="steelblue")
ax.axvline(
    df_clean["avg_delay"].mean(), 
    color="red", 
    linestyle="--", 
    label=f"Mean: {df_clean['avg_delay'].mean():.2f}"
)
ax.set_xlabel("Average Delay (minutes)", fontsize=12)
ax.set_ylabel("Frequency", fontsize=12)
ax.set_title("Distribution of Average Delay", fontsize=14, fontweight="bold")
ax.legend()
export_plot(fig, "hist_avg_delay.png")

# Plot 3: Distribution of flight volume
fig, ax = plt.subplots(figsize=(10, 6))
sns.histplot(
    df_clean[column_mapping["flights"]], 
    bins=40, 
    kde=True, 
    ax=ax, 
    color="darkorange"
)
ax.set_xlabel("Number of Arrival Flights", fontsize=12)
ax.set_ylabel("Frequency", fontsize=12)
ax.set_title("Distribution of Flight Volume", fontsize=14, fontweight="bold")
export_plot(fig, "hist_flight_volume.png")

# Plot 4: Average delay by month
if "month" in df_clean.columns:
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(x="month", y="avg_delay", data=df_clean, ax=ax, palette="Set2")
    ax.set_xlabel("Month", fontsize=12)
    ax.set_ylabel("Average Delay (minutes)", fontsize=12)
    ax.set_title("Average Delay by Month", fontsize=14, fontweight="bold")
    export_plot(fig, "boxplot_delay_by_month.png")

log_info("Exploratory visualizations complete")

# ============================================================================
# STEP 5: OUTLIER DETECTION
# ============================================================================

log_step(5, "OUTLIER DETECTION")

print("\nIdentifying outliers using IQR method:")

# Calculate IQR bounds for average delay
Q1_delay = df_clean["avg_delay"].quantile(0.25)
Q3_delay = df_clean["avg_delay"].quantile(0.75)
IQR_delay = Q3_delay - Q1_delay
lower_bound_delay = Q1_delay - 1.5 * IQR_delay
upper_bound_delay = Q3_delay + 1.5 * IQR_delay

# Identify outliers
outliers_delay = df_clean[
    (df_clean["avg_delay"] < lower_bound_delay) | 
    (df_clean["avg_delay"] > upper_bound_delay)
]

log_info(f"Q1 (25th percentile): {Q1_delay:.2f} minutes", indent=1)
log_info(f"Q3 (75th percentile): {Q3_delay:.2f} minutes", indent=1)
log_info(f"IQR: {IQR_delay:.2f} minutes", indent=1)
log_info(f"Lower bound: {lower_bound_delay:.2f} minutes", indent=1)
log_info(f"Upper bound: {upper_bound_delay:.2f} minutes", indent=1)
log_info(
    f"Number of outliers: {len(outliers_delay)} ({len(outliers_delay)/len(df_clean)*100:.2f}%)",
    indent=1
)

print("\nNote: Outliers retained as they represent legitimate extreme delay events.")

# ============================================================================
# STEP 6: CORRELATION ANALYSIS
# ============================================================================

log_step(6, "CORRELATION ANALYSIS")

# Identify potential predictors
potential_predictors = []
if column_mapping["flights"] in df_clean.columns:
    potential_predictors.append(column_mapping["flights"])
if "log_flights" in df_clean.columns:
    potential_predictors.append("log_flights")

potential_predictors.extend(rate_vars)

if "month" in df_clean.columns:
    potential_predictors.append("month")
if "year" in df_clean.columns:
    potential_predictors.append("year")

# Calculate correlations with avg_delay
print("\nCorrelation with Average Delay:")
correlations = []

for pred in potential_predictors:
    if pred in df_clean.columns:
        pred_values = df_clean[pred].dropna()
        if len(pred_values.unique()) <= 1:
            log_info(f"{pred}: N/A (constant variable)", indent=1)
            correlations.append({"Predictor": pred, "Correlation": np.nan})
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                corr = df_clean[pred].corr(df_clean["avg_delay"])
            if np.isnan(corr):
                log_info(f"{pred}: N/A (cannot calculate)", indent=1)
                correlations.append({"Predictor": pred, "Correlation": np.nan})
            else:
                correlations.append({"Predictor": pred, "Correlation": corr})
                log_info(f"{pred}: {corr:.4f}", indent=1)

# Create correlation dataframe
corr_df = pd.DataFrame(correlations)
print("\nTop predictors by absolute correlation:")
corr_sorted = corr_df.reindex(
    corr_df["Correlation"].abs().sort_values(ascending=False).index
)
print(corr_sorted.to_string(index=False))

# Create correlation heatmap
print("\nGenerating correlation heatmap:")
corr_matrix_vars = ["avg_delay"] + [v for v in available_vars if v in df_clean.columns]
corr_matrix = df_clean[corr_matrix_vars].corr()

fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".3f",
    cmap="coolwarm",
    center=0,
    ax=ax,
    square=True,
    linewidths=0.5,
    cbar_kws={"shrink": 0.8}
)
ax.set_title("Correlation Matrix", fontsize=14, fontweight="bold")
plt.tight_layout()
export_plot(fig, "correlation_heatmap.png")

# ============================================================================
# STEP 7: DATA QUALITY CHECKS FOR MODELING
# ============================================================================

log_step(7, "DATA QUALITY CHECKS FOR MODELING")

# CRITICAL FIX: Remove del15_rate - it's circular reasoning
rate_vars_for_model = [v for v in rate_vars if 'del15' not in v.lower()]

print("\n✓ IMPORTANT: Excluding circular predictors:")
excluded_vars = [v for v in rate_vars if v not in rate_vars_for_model]
for var in excluded_vars:
    log_info(f"{var} excluded (circular - predicts delay with delayed flights)", indent=1)

log_info(f"Predictors for modeling: {', '.join(rate_vars_for_model)}", indent=1)

# Check for sufficient variation in year
year_included = False
if "year" in df_clean.columns:
    year_values = df_clean["year"].dropna()
    year_unique = year_values.nunique()
    year_std = year_values.std()
    
    if year_unique > 1 and year_std > 0.5:
        year_included = True
        log_info(f"Year variable: {year_unique} unique values, std={year_std:.2f} - INCLUDED", indent=1)
    else:
        log_info(f"Year variable: {year_unique} unique values, std={year_std:.2f} - EXCLUDED (insufficient variation)", indent=1)

# Check observations per predictor ratio
n_obs = len(df_clean)
n_potential_predictors = len(rate_vars_for_model) + 1  # +1 for log_flights
if "month" in df_clean.columns:
    n_potential_predictors += 1
if year_included:
    n_potential_predictors += 1

obs_per_predictor = n_obs / n_potential_predictors
log_info(f"Observations per predictor: {obs_per_predictor:.1f}", indent=1)

if obs_per_predictor < 10:
    log_warning(f"Low observations per predictor ratio (< 10). Results may be unstable.", indent=1)
elif obs_per_predictor < 20:
    log_warning(f"Moderate observations per predictor ratio (< 20). Consider cautious interpretation.", indent=1)
else:
    log_info(f"Good observations per predictor ratio (≥ 20)", indent=1)

# ============================================================================
# STEP 8: NESTED REGRESSION MODELING
# ============================================================================

log_step(8, "NESTED REGRESSION MODELING")

print("\nBuilding nested models:")
print("  M1: avg_delay ~ log_flights")
print("  M2: avg_delay ~ log_flights + delay_rate_variables (EXCLUDING del15_rate)")
print("  M3: avg_delay ~ log_flights + delay_rates + month")
print("  M4: avg_delay ~ log_flights + delay_rates + month + year (if applicable)")

# Model 1: Simple model with log flights only
m1_vars = ["log_flights"]
model_1, X_m1 = fit_ols_model(m1_vars, df_clean)
log_info(f"M1 fitted: R² = {model_1.rsquared:.4f}, AIC = {model_1.aic:.2f}", indent=1)

# Model 2: Add delay rate variables (EXCLUDING del15_rate)
m2_vars = m1_vars + rate_vars_for_model
model_2, X_m2 = fit_ols_model(m2_vars, df_clean)
log_info(f"M2 fitted: R² = {model_2.rsquared:.4f}, AIC = {model_2.aic:.2f}", indent=1)

# Model 3: Add month variable
m3_vars = m2_vars.copy()
if "month" in df_clean.columns:
    m3_vars.append("month")
model_3, X_m3 = fit_ols_model(m3_vars, df_clean)
log_info(f"M3 fitted: R² = {model_3.rsquared:.4f}, AIC = {model_3.aic:.2f}", indent=1)

# Model 4: Add year variable if it has sufficient variation
m4_vars = m3_vars.copy()
if year_included:
    m4_vars.append("year")
    log_info("Year variable added to M4 (has sufficient variation)", indent=1)
else:
    log_info("Year variable excluded from M4 (constant or insufficient variation)", indent=1)

model_4, X_m4 = fit_ols_model(m4_vars, df_clean)
log_info(f"M4 fitted: R² = {model_4.rsquared:.4f}, AIC = {model_4.aic:.2f}", indent=1)

# Check if M3 and M4 are identical
if m3_vars == m4_vars:
    log_info("Note: M3 and M4 are identical (year excluded or constant)", indent=1)

# Nested F-tests
print("\n" + "-" * 80)
print("NESTED F-TESTS:")
print("-" * 80)

# F-test: M1 vs M2
rss_m1 = np.sum(model_1.resid**2)
rss_m2 = np.sum(model_2.resid**2)
df_diff_12 = model_2.df_model - model_1.df_model
f_stat_12 = ((rss_m1 - rss_m2) / df_diff_12) / (rss_m2 / model_2.df_resid)
f_pval_12 = 1 - stats.f.cdf(f_stat_12, df_diff_12, model_2.df_resid)
log_info(f"M1 → M2: F = {f_stat_12:.2f}, p = {f_pval_12:.4e}", indent=1)
if f_pval_12 < 0.05:
    log_info("Delay-cause rates add significant explanatory power (α=0.05)", indent=2)

# F-test: M2 vs M3
rss_m3 = np.sum(model_3.resid**2)
df_diff_23 = model_3.df_model - model_2.df_model
if df_diff_23 > 0:
    f_stat_23 = ((rss_m2 - rss_m3) / df_diff_23) / (rss_m3 / model_3.df_resid)
    f_pval_23 = 1 - stats.f.cdf(f_stat_23, df_diff_23, model_3.df_resid)
    log_info(f"M2 → M3: F = {f_stat_23:.2f}, p = {f_pval_23:.4e}", indent=1)
    if f_pval_23 < 0.05:
        log_info("Month variable adds significant explanatory power (α=0.05)", indent=2)
else:
    log_info("M2 → M3: No additional predictors", indent=1)
    f_stat_23 = None
    f_pval_23 = None

# F-test: M3 vs M4 (ENHANCED: Complete the sequence)
if m3_vars != m4_vars:
    rss_m4 = np.sum(model_4.resid**2)
    df_diff_34 = model_4.df_model - model_3.df_model
    f_stat_34 = ((rss_m3 - rss_m4) / df_diff_34) / (rss_m4 / model_4.df_resid)
    f_pval_34 = 1 - stats.f.cdf(f_stat_34, df_diff_34, model_4.df_resid)
    log_info(f"M3 → M4: F = {f_stat_34:.2f}, p = {f_pval_34:.4e}", indent=1)
    if f_pval_34 < 0.05:
        log_info("Year variable adds significant explanatory power (α=0.05)", indent=2)
else:
    log_info("M3 → M4: Models are identical", indent=1)
    f_stat_34 = None
    f_pval_34 = None

# Use M4 as final model
final_model = model_4
X_final = X_m4
selected_vars = m4_vars

print("\n" + "-" * 80)
print("FINAL MODEL SUMMARY:")
print("-" * 80)
print(final_model.summary())

# Calculate performance metrics for all models
print("\n" + "-" * 80)
print("MODEL COMPARISON:")
print("-" * 80)

models = [
    ("M1", model_1, m1_vars),
    ("M2", model_2, m2_vars),
    ("M3", model_3, m3_vars),
    ("M4", model_4, m4_vars)
]

comparison_results = []
for name, model, vars_list in models:
    y_pred = model.predict(sm.add_constant(df_clean[vars_list]))
    rmse = np.sqrt(mean_squared_error(df_clean["avg_delay"], y_pred))
    mae = mean_absolute_error(df_clean["avg_delay"], y_pred)
    comparison_results.append({
        "Model": name,
        "N_Predictors": len(vars_list),
        "RMSE": rmse,
        "MAE": mae,
        "R²": model.rsquared,
        "Adj_R²": model.rsquared_adj,
        "AIC": model.aic,
        "BIC": model.bic
    })
    log_info(f"{name}: RMSE={rmse:.2f}, MAE={mae:.2f}, Adj R²={model.rsquared_adj:.4f}, AIC={model.aic:.2f}", indent=1)

comparison_df = pd.DataFrame(comparison_results)
comparison_df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
log_info("Saved model comparison to model_comparison.csv", indent=1)

# ============================================================================
# STEP 9: EFFECT SIZE ANALYSIS
# ============================================================================

log_step(9, "EFFECT SIZE ANALYSIS (Standardized Coefficients)")

effect_sizes = calculate_effect_sizes(final_model, X_final, selected_vars)

if effect_sizes is not None:
    print("\nStandardized Coefficients (Beta weights):")
    print(effect_sizes.to_string(index=False))
    
    # Save to CSV
    effect_sizes.to_csv(RESULTS_DIR / "effect_sizes.csv", index=False)
    log_info("Saved effect sizes to effect_sizes.csv", indent=1)
    
    # Create visualization
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ['red' if b < 0 else 'green' for b in effect_sizes['Beta']]
    ax.barh(effect_sizes['Predictor'], effect_sizes['Beta'], color=colors, alpha=0.7)
    ax.axvline(0, color='black', linestyle='--', linewidth=1)
    ax.set_xlabel('Standardized Coefficient (Beta)', fontsize=12)
    ax.set_ylabel('Predictor', fontsize=12)
    ax.set_title('Effect Sizes: Standardized Coefficients', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    export_plot(fig, "effect_sizes_plot.png")

# ============================================================================
# STEP 10: MODEL DIAGNOSTICS
# ============================================================================

log_step(10, "MODEL DIAGNOSTICS")

# Extract residuals and fitted values
residuals = final_model.resid
fitted_values = final_model.fittedvalues
y_actual = df_clean["avg_delay"]
y_predicted = final_model.predict(sm.add_constant(df_clean[selected_vars]))

print("\nResidual Statistics:")
log_info(f"Mean of residuals: {residuals.mean():.6f} (should be ≈ 0)", indent=1)
log_info(f"Std dev of residuals: {residuals.std():.6f}", indent=1)
log_info(f"Min residual: {residuals.min():.2f}", indent=1)
log_info(f"Max residual: {residuals.max():.2f}", indent=1)

# Diagnostic tests
print("\nDiagnostic Tests:")

# Normality test (Shapiro-Wilk)
if len(residuals) <= 5000:
    shapiro_stat, shapiro_p = stats.shapiro(residuals)
    log_info(
        f"Shapiro-Wilk test: W = {shapiro_stat:.4f}, p = {shapiro_p:.4e}",
        indent=1
    )
    if shapiro_p > 0.05:
        log_info("Residuals appear normally distributed (α = 0.05)", indent=2)
    else:
        log_warning("Residuals may not be normally distributed (α = 0.05)", indent=2)
else:
    log_info(f"Sample size too large for Shapiro-Wilk test ({len(residuals)} > 5000)", indent=1)

# Homoscedasticity test (Breusch-Pagan)
bp_stat = None
bp_p = None
heteroscedasticity_detected = False
try:
    bp_stat, bp_p, _, _ = het_breuschpagan(residuals, X_final)
    log_info(
        f"Breusch-Pagan test: LM = {bp_stat:.4f}, p = {bp_p:.4e}",
        indent=1
    )
    if bp_p > 0.05:
        log_info("Homoscedasticity assumed (α = 0.05)", indent=2)
    else:
        log_warning("Heteroscedasticity detected (α = 0.05)", indent=2)
        heteroscedasticity_detected = True
except Exception as e:
    log_info(f"Could not perform Breusch-Pagan test: {e}", indent=1)

# Autocorrelation test (Durbin-Watson)
dw_stat = durbin_watson(residuals)
log_info(f"Durbin-Watson statistic: {dw_stat:.4f}", indent=1)
if dw_stat < 1.5:
    log_warning("Positive autocorrelation likely present", indent=2)
elif dw_stat > 2.5:
    log_warning("Negative autocorrelation likely present", indent=2)
else:
    log_info("No significant autocorrelation detected", indent=2)

# ENHANCED: Robust standard errors if heteroscedasticity detected
if heteroscedasticity_detected:
    print("\n" + "-" * 80)
    print("ROBUST STANDARD ERRORS (Heteroscedasticity-Consistent):")
    print("-" * 80)
    try:
        final_model_robust = final_model.get_robustcov_results(cov_type='HC3')
        print(final_model_robust.summary())
        log_info("Used HC3 robust standard errors", indent=1)
    except Exception as e:
        log_warning(f"Could not compute robust standard errors: {e}", indent=1)

# Multicollinearity (VIF) - ENHANCED
print("\n" + "-" * 80)
print("MULTICOLLINEARITY CHECK (Variance Inflation Factors):")
print("-" * 80)
print("VIF > 10 indicates potential multicollinearity issues")

# Better VIF calculation
if isinstance(X_final, pd.DataFrame):
    X_no_const = X_final.drop('const', axis=1, errors='ignore')
else:
    X_no_const = pd.DataFrame(X_final[:, 1:], columns=selected_vars)

vif_data = []
for i, var in enumerate(selected_vars):
    try:
        vif = variance_inflation_factor(X_no_const.values, i)
        vif_data.append({'Predictor': var, 'VIF': vif})
        status = "⚠ High VIF" if vif > 10 else "✓ OK"
        log_info(f"{var}: VIF = {vif:.2f} {status}", indent=1)
    except:
        log_info(f"{var}: Could not calculate VIF", indent=1)

vif_df = pd.DataFrame(vif_data)
if len(vif_df) > 0:
    vif_df.to_csv(RESULTS_DIR / "vif_values.csv", index=False)
    log_info("Saved VIF values to vif_values.csv", indent=1)
    
    vif_min = vif_df['VIF'].min()
    vif_max = vif_df['VIF'].max()
    log_info(f"VIF range: {vif_min:.2f} to {vif_max:.2f}", indent=1)

# Influence diagnostics (Cook's distance) - ENHANCED
print("\n" + "-" * 80)
print("INFLUENCE DIAGNOSTICS:")
print("-" * 80)

try:
    influence = OLSInfluence(final_model)
    cooks_d = influence.cooks_distance[0]
    threshold = 4 / len(df_clean)
    influential_count = np.sum(cooks_d > threshold)
    influential_pct = (influential_count / len(df_clean)) * 100
    log_info(f"Cook's distance threshold: {threshold:.6f}", indent=1)
    log_info(f"Influential observations: {influential_count} ({influential_pct:.2f}%)", indent=1)
    
    # ENHANCED: Top 10 most influential observations
    print("\n" + "-" * 80)
    print("TOP 10 MOST INFLUENTIAL OBSERVATIONS:")
    print("-" * 80)
    
    top10_idx = np.argsort(cooks_d)[-10:][::-1]
    
    # Select relevant columns for display
    display_cols = ['month', 'year', 'carrier', 'airport', 'avg_delay', 'log_flights']
    if 'carrier_rate' in df_clean.columns:
        display_cols.extend(['carrier_rate', 'weather_rate', 'nas_rate'])
    
    available_display_cols = [c for c in display_cols if c in df_clean.columns]
    
    df_influential = df_clean.iloc[top10_idx][available_display_cols].copy()
    df_influential['cooks_d'] = cooks_d[top10_idx]
    df_influential['residual'] = residuals.iloc[top10_idx].values
    
    print(df_influential.to_string())
    df_influential.to_csv(RESULTS_DIR / "influential_observations.csv", index=False)
    log_info("Saved influential observations to influential_observations.csv", indent=1)
    
except Exception as e:
    log_info(f"Could not calculate influence diagnostics: {e}", indent=1)

# Generate diagnostic plots
print("\n" + "-" * 80)
print("GENERATING DIAGNOSTIC PLOTS:")
print("-" * 80)

# Q-Q Plot
fig = sm.qqplot(residuals, line="45")
plt.title("Q-Q Plot (Normality Check)", fontsize=14, fontweight="bold")
plt.grid(True, alpha=0.3)
export_plot(fig, "qq_residuals.png")

# Residuals vs Fitted
fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(fitted_values, residuals, alpha=0.5, s=20, edgecolors='none')
ax.axhline(0, color="red", linestyle="--", linewidth=2)
ax.set_xlabel("Fitted Values", fontsize=12)
ax.set_ylabel("Residuals", fontsize=12)
ax.set_title("Residuals vs Fitted Values", fontsize=14, fontweight="bold")
ax.grid(True, alpha=0.3)
export_plot(fig, "residuals_vs_fitted.png")

# Predicted vs Actual
fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(y_actual, y_predicted, alpha=0.5, s=20, edgecolors='none')
min_val = min(y_actual.min(), y_predicted.min())
max_val = max(y_actual.max(), y_predicted.max())
ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Perfect prediction")
ax.set_xlabel("Actual Average Delay", fontsize=12)
ax.set_ylabel("Predicted Average Delay", fontsize=12)
ax.set_title("Predicted vs Actual Delay", fontsize=14, fontweight="bold")
ax.legend()
ax.grid(True, alpha=0.3)
export_plot(fig, "predicted_vs_actual.png")

# Residual histogram
fig, ax = plt.subplots(figsize=(10, 6))
residual_errors = y_actual - y_predicted
sns.histplot(residual_errors, bins=40, kde=True, ax=ax, color="crimson")
ax.axvline(0, color="black", linestyle="--", linewidth=2)
ax.set_xlabel("Residual Error", fontsize=12)
ax.set_ylabel("Frequency", fontsize=12)
ax.set_title("Residual Error Distribution", fontsize=14, fontweight="bold")
export_plot(fig, "residual_histogram.png")

log_info("Diagnostic visualizations complete")

# ============================================================================
# STEP 11: COEFFICIENT PLOT WITH CONFIDENCE INTERVALS
# ============================================================================

log_step(11, "COEFFICIENT PLOT WITH CONFIDENCE INTERVALS")

# Get coefficients and confidence intervals (exclude intercept)
coef_names = selected_vars
coefficients = final_model.params[1:]  # Exclude intercept
conf_int = final_model.conf_int()[1:]  # Exclude intercept

# Create coefficient plot
fig, ax = plt.subplots(figsize=(10, 8))
y_pos = np.arange(len(coef_names))

# Calculate error bars
lower_errors = coefficients - conf_int[0]
upper_errors = conf_int[1] - coefficients

ax.errorbar(coefficients, y_pos, xerr=[lower_errors, upper_errors],
            fmt='o', capsize=5, markersize=8, linewidth=2)
ax.axvline(0, linestyle='--', color='red', linewidth=2, alpha=0.7, label='No effect')
ax.set_yticks(y_pos)
ax.set_yticklabels(coef_names)
ax.set_xlabel('Coefficient Value', fontsize=12)
ax.set_ylabel('Predictor', fontsize=12)
ax.set_title('Regression Coefficients with 95% Confidence Intervals', fontsize=14, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
export_plot(fig, "coefficient_plot.png")

# ============================================================================
# STEP 12: CROSS-VALIDATION (OPTIONAL)
# ============================================================================

if ENABLE_CROSS_VALIDATION:
    log_step(12, "CROSS-VALIDATION ANALYSIS")
    
    print(f"\nPerforming {N_FOLDS}-fold cross-validation...")
    
    X_cv = df_clean[selected_vars].values
    y_cv = df_clean["avg_delay"].values
    
    kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    cv_scores = {'rmse': [], 'mae': [], 'r2': []}
    
    for fold_idx, (train_idx, test_idx) in enumerate(kfold.split(X_cv), 1):
        # Split data
        X_train, X_test = X_cv[train_idx], X_cv[test_idx]
        y_train, y_test = y_cv[train_idx], y_cv[test_idx]
        
        # Add constant
        X_train_const = sm.add_constant(X_train)
        X_test_const = sm.add_constant(X_test, has_constant='add')
        
        # Fit model
        model_cv = sm.OLS(y_train, X_train_const).fit()
        
        # Predict
        y_pred = model_cv.predict(X_test_const)
        
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = 1 - (np.sum((y_test - y_pred)**2) / np.sum((y_test - y_test.mean())**2))
        
        cv_scores['rmse'].append(rmse)
        cv_scores['mae'].append(mae)
        cv_scores['r2'].append(r2)
        
        log_info(f"Fold {fold_idx}: RMSE={rmse:.2f}, MAE={mae:.2f}, R²={r2:.4f}", indent=1)
    
    # Summary statistics
    print("\n" + "-" * 80)
    print("CROSS-VALIDATION SUMMARY:")
    print("-" * 80)
    log_info(f"Mean RMSE: {np.mean(cv_scores['rmse']):.2f} (±{np.std(cv_scores['rmse']):.2f})", indent=1)
    log_info(f"Mean MAE: {np.mean(cv_scores['mae']):.2f} (±{np.std(cv_scores['mae']):.2f})", indent=1)
    log_info(f"Mean R²: {np.mean(cv_scores['r2']):.4f} (±{np.std(cv_scores['r2']):.4f})", indent=1)
    
    # Save CV results
    cv_df = pd.DataFrame(cv_scores)
    cv_df['fold'] = range(1, N_FOLDS + 1)
    cv_df.to_csv(RESULTS_DIR / "cross_validation_results.csv", index=False)
    log_info("Saved cross-validation results to cross_validation_results.csv", indent=1)

# ============================================================================
# STEP 13: CARRIER AND AIRPORT PERFORMANCE ANALYSIS
# ============================================================================

step_num = 13 if ENABLE_CROSS_VALIDATION else 12
log_step(step_num, "CARRIER AND AIRPORT PERFORMANCE ANALYSIS")

# Carrier performance ranking
if "carrier" in df_clean.columns:
    carrier_rankings = (
        df_clean.groupby("carrier")["avg_delay"]
        .mean()
        .sort_values(ascending=False)
    )
    
    # Save to CSV
    carrier_rankings.to_csv(RESULTS_DIR / "carrier_delay_rankings.csv")
    log_info("Saved carrier rankings to CSV", indent=1)
    
    # Create bar chart
    fig, ax = plt.subplots(figsize=(14, 6))
    carrier_rankings.plot(kind="bar", color="firebrick", ax=ax)
    ax.set_xlabel("Carrier", fontsize=12)
    ax.set_ylabel("Average Delay (minutes)", fontsize=12)
    ax.set_title("Average Delay by Carrier", fontsize=14, fontweight="bold")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    export_plot(fig, "avg_delay_by_carrier.png")

# Airport performance ranking
if "airport" in df_clean.columns:
    airport_rankings = (
        df_clean.groupby("airport")["avg_delay"]
        .mean()
        .sort_values(ascending=False)
    )
    
    # Save to CSV
    airport_rankings.to_csv(RESULTS_DIR / "airport_delay_rankings.csv")
    log_info("Saved airport rankings to CSV", indent=1)
    
    # Create bar chart
    fig, ax = plt.subplots(figsize=(16, 6))
    airport_rankings.plot(kind="bar", color="navy", ax=ax)
    ax.set_xlabel("Airport", fontsize=12)
    ax.set_ylabel("Average Delay (minutes)", fontsize=12)
    ax.set_title("Average Delay by Airport", fontsize=14, fontweight="bold")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    export_plot(fig, "avg_delay_by_airport.png")

log_info("Performance analysis complete")

# ============================================================================
# STEP 14: COMBINED MULTI-PANEL FIGURES
# ============================================================================

step_num += 1
log_step(step_num, "CREATING COMBINED MULTI-PANEL FIGURES")

# Figure 1: Exploratory Data Analysis (2×2 panel)
print("\nGenerating Figure 1: Exploratory Analysis...")

fig = plt.figure(figsize=(16, 12))
gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)

exploratory_panels = [
    ("scatter_volume_vs_delay.png", "(a) Flight Volume vs Average Delay"),
    ("hist_avg_delay.png", "(b) Distribution of Average Delay"),
    ("hist_flight_volume.png", "(c) Distribution of Flight Volume"),
    ("boxplot_delay_by_month.png", "(d) Average Delay by Month"),
]

for idx, (filename, subtitle) in enumerate(exploratory_panels):
    ax = fig.add_subplot(gs[idx // 2, idx % 2])
    img = safe_load_image(RESULTS_DIR / filename)
    if img is not None:
        ax.imshow(img)
        ax.set_title(subtitle, fontsize=13, fontweight="bold")
    ax.axis("off")

fig.suptitle(
    "Figure 1: Exploratory Data Analysis",
    fontsize=18,
    fontweight="bold",
    y=0.98
)
export_plot(fig, "figure1_exploratory.png")

# Figure 2: Model Diagnostics (2×2 panel)
print("\nGenerating Figure 2: Model Diagnostics...")

fig = plt.figure(figsize=(16, 12))
gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)

diagnostic_panels = [
    ("residuals_vs_fitted.png", "(a) Residuals vs Fitted Values"),
    ("qq_residuals.png", "(b) Q-Q Plot (Normality Check)"),
    ("residual_histogram.png", "(c) Residual Error Distribution"),
    ("predicted_vs_actual.png", "(d) Predicted vs Actual Delay"),
]

for idx, (filename, subtitle) in enumerate(diagnostic_panels):
    ax = fig.add_subplot(gs[idx // 2, idx % 2])
    img = safe_load_image(RESULTS_DIR / filename)
    if img is not None:
        ax.imshow(img)
        ax.set_title(subtitle, fontsize=13, fontweight="bold")
    ax.axis("off")

fig.suptitle(
    "Figure 2: Model Diagnostics",
    fontsize=18,
    fontweight="bold",
    y=0.98
)
export_plot(fig, "figure2_diagnostics.png")

log_info("Multi-panel figures complete")

# ============================================================================
# STEP 15: MODEL ASSUMPTIONS VALIDATION CHECKLIST
# ============================================================================

step_num += 1
log_step(step_num, "MODEL ASSUMPTIONS VALIDATION CHECKLIST")

print("\n" + "-" * 80)
print("REGRESSION ASSUMPTIONS CHECKLIST:")
print("-" * 80)

assumptions = []

# 1. Linearity
assumptions.append({
    'Assumption': '1. Linearity',
    'Check': 'Residuals vs Fitted plot',
    'Status': '✓ Visual inspection required',
    'Notes': 'Look for random scatter around zero'
})

# 2. Independence
dw_status = "✓ Pass" if 1.5 <= dw_stat <= 2.5 else "⚠ Warning"
assumptions.append({
    'Assumption': '2. Independence',
    'Check': f'Durbin-Watson = {dw_stat:.3f}',
    'Status': dw_status,
    'Notes': 'Values between 1.5-2.5 indicate no autocorrelation'
})

# 3. Homoscedasticity
if bp_p is not None:
    bp_status = "✓ Pass" if bp_p > 0.05 else "⚠ Fail"
    assumptions.append({
        'Assumption': '3. Homoscedasticity',
        'Check': f'Breusch-Pagan p = {bp_p:.4f}',
        'Status': bp_status,
        'Notes': 'p > 0.05 supports homoscedasticity; use robust SE if violated'
    })

# 4. Normality
if len(residuals) <= 5000:
    norm_status = "✓ Pass" if shapiro_p > 0.05 else "⚠ Warning"
    assumptions.append({
        'Assumption': '4. Normality of Residuals',
        'Check': f'Shapiro-Wilk p = {shapiro_p:.4f}',
        'Status': norm_status,
        'Notes': 'Large samples: rely on CLT and Q-Q plot'
    })
else:
    assumptions.append({
        'Assumption': '4. Normality of Residuals',
        'Check': 'Q-Q plot (sample too large for SW test)',
        'Status': '✓ Visual inspection required',
        'Notes': 'With n > 5000, CLT ensures valid inference'
    })

# 5. No multicollinearity
if len(vif_data) > 0:
    max_vif = max([v['VIF'] for v in vif_data])
    vif_status = "✓ Pass" if max_vif < 10 else "⚠ Warning"
    assumptions.append({
        'Assumption': '5. No Multicollinearity',
        'Check': f'Max VIF = {max_vif:.2f}',
        'Status': vif_status,
        'Notes': 'VIF < 10 is acceptable; < 5 is ideal'
    })

assumptions_df = pd.DataFrame(assumptions)
print(assumptions_df.to_string(index=False))

assumptions_df.to_csv(RESULTS_DIR / "assumptions_checklist.csv", index=False)
log_info("Saved assumptions checklist to assumptions_checklist.csv", indent=1)

# ============================================================================
# STEP 16: FINAL REPORT SUMMARY
# ============================================================================

step_num += 1
log_step(step_num, "GENERATING FINAL REPORT")

# Get final model metrics
final_rmse = np.sqrt(mean_squared_error(y_actual, y_predicted))
final_mae = mean_absolute_error(y_actual, y_predicted)

report_content = f"""
AIRLINE DELAY ANALYSIS - FINAL REPORT (v4.0 Enhanced)
{'=' * 80}

Dataset Information:
  - Total observations: {len(df_clean):,}
  - Input file: {data_filepath}
  - Analysis date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

Model Performance:
  - Selected predictors: {', '.join(selected_vars)}
  - Number of predictors: {len(selected_vars)}
  - Observations per predictor: {obs_per_predictor:.1f}
  - R-squared: {final_model.rsquared:.4f}
  - Adjusted R-squared: {final_model.rsquared_adj:.4f}
  - RMSE: {final_rmse:.4f} minutes
  - MAE: {final_mae:.4f} minutes
  - AIC: {final_model.aic:.3f}
  - BIC: {final_model.bic:.3f}
  - F-statistic: {final_model.fvalue:.2f}
  - Prob (F-statistic): {final_model.f_pvalue:.2e}

Variance Explained:
  - {final_model.rsquared_adj*100:.2f}% of variance in average delay is explained by the model

Significant Predictors (α = 0.05):
"""

for var in selected_vars:
    param_idx = list(final_model.params.index).index(var) if var in final_model.params.index else None
    if param_idx is not None:
        coef = final_model.params.iloc[param_idx]
        pval = final_model.pvalues.iloc[param_idx]
        sig_marker = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else ""
        report_content += f"  - {var}: β = {coef:.6f}, p = {pval:.4e} {sig_marker}\n"

report_content += f"""
Nested F-Test Results:
  - M1 → M2: F = {f_stat_12:.2f}, p = {f_pval_12:.4e}
"""
if f_stat_23 is not None:
    report_content += f"  - M2 → M3: F = {f_stat_23:.2f}, p = {f_pval_23:.4e}\n"
if f_stat_34 is not None:
    report_content += f"  - M3 → M4: F = {f_stat_34:.2f}, p = {f_pval_34:.4e}\n"

report_content += f"""
Diagnostic Test Results:
  - Durbin-Watson statistic: {dw_stat:.4f}
"""
if bp_p is not None:
    report_content += f"  - Breusch-Pagan p-value: {bp_p:.4e}\n"
report_content += f"  - Mean of residuals: {residuals.mean():.6f}\n"

if len(vif_data) > 0:
    vif_min = min([v['VIF'] for v in vif_data])
    vif_max = max([v['VIF'] for v in vif_data])
    report_content += f"""
VIF Summary:
  - VIF range: {vif_min:.2f} to {vif_max:.2f}
  - Predictors with VIF > 10: {sum(1 for v in vif_data if v['VIF'] > 10)}
"""

try:
    report_content += f"""
Influence Diagnostics:
  - Influential observations (Cook's D > {threshold:.6f}): {influential_count} ({influential_pct:.2f}%)
"""
except:
    pass

if ENABLE_CROSS_VALIDATION:
    report_content += f"""
Cross-Validation Results ({N_FOLDS}-fold):
  - Mean RMSE: {np.mean(cv_scores['rmse']):.2f} (±{np.std(cv_scores['rmse']):.2f})
  - Mean MAE: {np.mean(cv_scores['mae']):.2f} (±{np.std(cv_scores['mae']):.2f})
  - Mean R²: {np.mean(cv_scores['r2']):.4f} (±{np.std(cv_scores['r2']):.4f})
"""

report_content += f"""
Generated Output Files:
  - Exploratory plots: 4 individual plots + Figure 1 combined
  - Model diagnostics: 4 individual plots + Figure 2 combined
  - Correlation analysis: correlation_heatmap.png
  - Effect sizes: effect_sizes.csv, effect_sizes_plot.png
  - Coefficient plot: coefficient_plot.png
  - Performance rankings: carrier_delay_rankings.csv, airport_delay_rankings.csv
  - Performance visualizations: 2 bar charts
  - Model comparison: model_comparison.csv
  - VIF values: vif_values.csv
  - Influential observations: influential_observations.csv
  - Assumptions checklist: assumptions_checklist.csv"""

if ENABLE_CROSS_VALIDATION:
    report_content += "\n  - Cross-validation results: cross_validation_results.csv"

report_content += f"""

All results saved to: {RESULTS_DIR.absolute()}
{'=' * 80}
"""

# Save report to file
report_filepath = RESULTS_DIR / "final_report.txt"
with open(report_filepath, "w") as f:
    f.write(report_content)

print(report_content)
log_info(f"Saved final report to: {report_filepath}")

# ============================================================================
# COMPLETION
# ============================================================================

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE (v4.0 Enhanced)")
print("=" * 80)
print(f"\nAll results saved to: {RESULTS_DIR.absolute()}")
print("\nKey enhancements in v4.0:")
print("  ✓ Complete F-test sequence (M1→M2, M2→M3, M3→M4)")
print("  ✓ Top 10 influential observations identified")
print("  ✓ Effect size analysis with standardized coefficients")
print("  ✓ Coefficient plot with confidence intervals")
print("  ✓ Improved VIF calculation")
print("  ✓ Robust standard errors when heteroscedasticity detected")
print("  ✓ Better year variable validation")
print("  ✓ Data quality checks (observations per predictor)")
print("  ✓ Model assumptions validation checklist")
print("  ✓ Optional cross-validation analysis")
print("\n" + "=" * 80)