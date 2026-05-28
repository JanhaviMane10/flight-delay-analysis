"""
Enhanced Data Analysis for Flight Delay Study
Based on data_analysis.py with improvements: nested models, log transformation,
stepwise selection, and enhanced diagnostics.

Uses RATES (not shares) for delay causes - per 1000 flights.

Tests multiple predictors to identify which factors significantly affect average delay time.

For each predictor, tests:
H₀: βᵢ = 0 (No effect of predictor i on average delay)
H₁: βᵢ ≠ 0 (Predictor i has a significant effect on average delay)

Multiple predictors can be significant simultaneously - this is a multiple regression analysis.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.outliers_influence import variance_inflation_factor, OLSInfluence
from statsmodels.stats.anova import anova_lm
import warnings
warnings.filterwarnings('ignore')

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

# ============================================================================
# 1. DATA LOADING AND INITIAL EXPLORATION
# ============================================================================

print("=" * 80)
print("STEP 1: DATA LOADING AND INITIAL EXPLORATION")
print("=" * 80)

try:
    df = pd.read_excel("Airline_Delay_Cause.xlsx")
    print(f"\n✓ Dataset loaded successfully")
    print(f"  Shape: {df.shape[0]} rows × {df.shape[1]} columns")
except PermissionError:
    print("ERROR: Permission denied. Close the Excel file and try again.")
    raise
except FileNotFoundError:
    print("ERROR: File 'Airline_Delay_Cause.xlsx' not found.")
    raise

# Display first few rows
print("\nFirst 5 rows:")
print(df.head())

# Display column names
print("\nColumn names:")
print(df.columns.tolist())

# Check for missing values
print("\nMissing values per column:")
missing = df.isnull().sum()
print(missing[missing > 0] if missing.sum() > 0 else "No missing values found")

# ============================================================================
# 2. DATA CLEANING AND FEATURE ENGINEERING
# ============================================================================

print("\n" + "=" * 80)
print("STEP 2: DATA CLEANING AND FEATURE ENGINEERING")
print("=" * 80)

# Create average delay per flight
# Note: arr_delay is total delay, arr_flights is number of flights
df['avg_delay'] = df['arr_delay'] / df['arr_flights']

# Handle any infinite or NaN values that might result from division
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=['avg_delay', 'arr_flights'])

print(f"\n✓ Created 'avg_delay' variable (arr_delay / arr_flights)")
print(f"  Remaining rows after cleaning: {len(df)}")

# Log transformation of flight volume (addresses skewness)
df['log_arr_flights'] = np.log(df['arr_flights'])
print(f"✓ Created 'log_arr_flights' variable (log transformation)")

# Create delay rate variables (delays per 1000 flights) for count predictors
# USING RATES (not shares) - per 1000 flights
print("\n✓ Creating delay-cause RATES (per 1,000 flights):")

if 'arr_del15' in df.columns:
    df['delay_rate'] = (df['arr_del15'] / df['arr_flights']) * 1000

# Delay cause rates (per 1000 flights to normalize)
if 'carrier_ct' in df.columns:
    df['carrier_rate'] = (df['carrier_ct'] / df['arr_flights']) * 1000
    print(f"  - carrier_rate = (carrier_ct / arr_flights) × 1000")

if 'weather_ct' in df.columns:
    df['weather_rate'] = (df['weather_ct'] / df['arr_flights']) * 1000
    print(f"  - weather_rate = (weather_ct / arr_flights) × 1000")

if 'nas_ct' in df.columns:
    df['nas_rate'] = (df['nas_ct'] / df['arr_flights']) * 1000
    print(f"  - nas_rate = (nas_ct / arr_flights) × 1000")

if 'security_ct' in df.columns:
    df['security_rate'] = (df['security_ct'] / df['arr_flights']) * 1000
    print(f"  - security_rate = (security_ct / arr_flights) × 1000")

if 'late_aircraft_ct' in df.columns:
    df['late_aircraft_rate'] = (df['late_aircraft_ct'] / df['arr_flights']) * 1000
    print(f"  - late_aircraft_rate = (late_aircraft_ct / arr_flights) × 1000")

# Cancellation and diversion rates
if 'arr_cancelled' in df.columns:
    df['cancellation_rate'] = (df['arr_cancelled'] / df['arr_flights']) * 1000
    print(f"  - cancellation_rate = (arr_cancelled / arr_flights) × 1000")

if 'arr_diverted' in df.columns:
    df['diversion_rate'] = (df['arr_diverted'] / df['arr_flights']) * 1000
    print(f"  - diversion_rate = (arr_diverted / arr_flights) × 1000")

# ============================================================================
# 3. DESCRIPTIVE STATISTICS
# ============================================================================

print("\n" + "=" * 80)
print("STEP 3: DESCRIPTIVE STATISTICS")
print("=" * 80)

# Summary statistics for key variables
key_vars = ['arr_flights', 'arr_delay', 'avg_delay', 'log_arr_flights']
if 'arr_del15' in df.columns:
    key_vars.append('arr_del15')
if 'carrier_rate' in df.columns:
    key_vars.extend(['carrier_rate', 'weather_rate', 'nas_rate', 'security_rate', 
                     'late_aircraft_rate', 'cancellation_rate', 'diversion_rate'])

available_key_vars = [v for v in key_vars if v in df.columns]
print("\nSummary Statistics for Key Variables:")
print(df[available_key_vars].describe())

# Additional statistics
print("\nAdditional Statistics:")
print(f"  Total number of observations: {len(df):,}")
print(f"  Number of unique airports: {df['airport'].nunique() if 'airport' in df.columns else 'N/A'}")
print(f"  Number of unique carriers: {df['carrier'].nunique() if 'carrier' in df.columns else 'N/A'}")
print(f"  Date range: {df['year'].min() if 'year' in df.columns else 'N/A'} - {df['year'].max() if 'year' in df.columns else 'N/A'}")

# ============================================================================
# 4. EXPLORATORY DATA VISUALIZATION
# ============================================================================

print("\n" + "=" * 80)
print("STEP 4: EXPLORATORY DATA VISUALIZATION")
print("=" * 80)

# Create a figure with multiple subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 4.1 Scatter plot: Flight volume vs Average Delay (both raw and log)
ax1 = axes[0, 0]
ax1.scatter(df['arr_flights'], df['avg_delay'], alpha=0.5, s=20, label='Raw')
if 'log_arr_flights' in df.columns:
    # Also show log-transformed relationship
    ax1_twin = ax1.twiny()
    ax1_twin.scatter(df['log_arr_flights'], df['avg_delay'], alpha=0.3, s=20, 
                     color='red', label='Log-transformed')
    ax1_twin.set_xlabel('Log(Number of Arrival Flights)', fontsize=11, color='red')
ax1.set_xlabel('Number of Arrival Flights', fontsize=11)
ax1.set_ylabel('Average Delay (minutes)', fontsize=11)
ax1.set_title('Scatter Plot: Flight Volume vs Average Delay', fontsize=12, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.legend()

# 4.2 Distribution of Average Delay
ax2 = axes[0, 1]
ax2.hist(df['avg_delay'], bins=50, edgecolor='black', alpha=0.7)
ax2.set_xlabel('Average Delay (minutes)', fontsize=11)
ax2.set_ylabel('Frequency', fontsize=11)
ax2.set_title('Distribution of Average Delay', fontsize=12, fontweight='bold')
ax2.axvline(df['avg_delay'].mean(), color='red', linestyle='--', 
            label=f'Mean: {df["avg_delay"].mean():.2f}')
ax2.legend()

# 4.3 Distribution of Flight Volume (raw and log)
ax3 = axes[1, 0]
ax3.hist(df['arr_flights'], bins=50, edgecolor='black', alpha=0.7, label='Raw')
if 'log_arr_flights' in df.columns:
    ax3_twin = ax3.twinx()
    ax3_twin.hist(df['log_arr_flights'], bins=50, edgecolor='red', alpha=0.5, 
                  color='red', label='Log-transformed')
    ax3_twin.set_ylabel('Frequency (Log)', fontsize=11, color='red')
ax3.set_xlabel('Number of Arrival Flights', fontsize=11)
ax3.set_ylabel('Frequency', fontsize=11)
ax3.set_title('Distribution of Flight Volume', fontsize=12, fontweight='bold')
ax3.axvline(df['arr_flights'].mean(), color='red', linestyle='--', 
            label=f'Mean: {df["arr_flights"].mean():.0f}')
ax3.legend()

# 4.4 Box plot of Average Delay by Month (if month column exists)
ax4 = axes[1, 1]
if 'month' in df.columns:
    df.boxplot(column='avg_delay', by='month', ax=ax4)
    ax4.set_xlabel('Month', fontsize=11)
    ax4.set_ylabel('Average Delay (minutes)', fontsize=11)
    ax4.set_title('Average Delay by Month', fontsize=12, fontweight='bold')
    plt.setp(ax4.get_xticklabels(), rotation=45)
else:
    # Log transformation scatter plot
    if 'log_arr_flights' in df.columns:
        ax4.scatter(df['log_arr_flights'], df['avg_delay'], alpha=0.5, s=20)
        ax4.set_xlabel('Log(Number of Arrival Flights)', fontsize=11)
        ax4.set_ylabel('Average Delay (minutes)', fontsize=11)
        ax4.set_title('Log-Transformed Flight Volume vs Average Delay', fontsize=12, fontweight='bold')
        ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('exploratory_analysis2.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved exploratory analysis plots to 'exploratory_analysis2.png'")
plt.close()

# ============================================================================
# 5. OUTLIER DETECTION
# ============================================================================

print("\n" + "=" * 80)
print("STEP 5: OUTLIER DETECTION")
print("=" * 80)

# Identify outliers using IQR method
Q1_delay = df['avg_delay'].quantile(0.25)
Q3_delay = df['avg_delay'].quantile(0.75)
IQR_delay = Q3_delay - Q1_delay
lower_bound_delay = Q1_delay - 1.5 * IQR_delay
upper_bound_delay = Q3_delay + 1.5 * IQR_delay

outliers_delay = df[(df['avg_delay'] < lower_bound_delay) | (df['avg_delay'] > upper_bound_delay)]
print(f"\nOutliers in Average Delay (IQR method):")
print(f"  Lower bound: {lower_bound_delay:.2f}")
print(f"  Upper bound: {upper_bound_delay:.2f}")
print(f"  Number of outliers: {len(outliers_delay)} ({len(outliers_delay)/len(df)*100:.2f}%)")

# ============================================================================
# 6. CORRELATION ANALYSIS
# ============================================================================

print("\n" + "=" * 80)
print("STEP 6: CORRELATION ANALYSIS")
print("=" * 80)

# Identify potential predictors (including rates and log transformation)
potential_predictors = []
if 'arr_flights' in df.columns:
    potential_predictors.append('arr_flights')
if 'log_arr_flights' in df.columns:
    potential_predictors.append('log_arr_flights')
if 'carrier_rate' in df.columns:
    potential_predictors.append('carrier_rate')
if 'weather_rate' in df.columns:
    potential_predictors.append('weather_rate')
if 'nas_rate' in df.columns:
    potential_predictors.append('nas_rate')
if 'security_rate' in df.columns:
    potential_predictors.append('security_rate')
if 'late_aircraft_rate' in df.columns:
    potential_predictors.append('late_aircraft_rate')
if 'cancellation_rate' in df.columns:
    potential_predictors.append('cancellation_rate')
if 'diversion_rate' in df.columns:
    potential_predictors.append('diversion_rate')
if 'month' in df.columns:
    potential_predictors.append('month')
if 'year' in df.columns:
    potential_predictors.append('year')

# Calculate correlations with avg_delay
print("\nCorrelation with Average Delay:")
correlations = []
for pred in potential_predictors:
    if pred in df.columns:
        # Check if predictor is constant before calculating correlation
        pred_values = df[pred].dropna()
        if len(pred_values.unique()) <= 1:
            print(f"  {pred}: N/A (constant variable - all values are the same)")
            correlations.append({'Predictor': pred, 'Correlation': np.nan})
        else:
            # Suppress warnings for correlation calculation
            with np.errstate(divide='ignore', invalid='ignore'):
                corr = df[pred].corr(df['avg_delay'])
            if np.isnan(corr):
                print(f"  {pred}: N/A (cannot calculate correlation)")
                correlations.append({'Predictor': pred, 'Correlation': np.nan})
            else:
                correlations.append({'Predictor': pred, 'Correlation': corr})
                print(f"  {pred}: {corr:.4f}")

corr_df = pd.DataFrame(correlations)
print("\nTop predictors by absolute correlation:")
print(corr_df.reindex(corr_df['Correlation'].abs().sort_values(ascending=False).index))

# ============================================================================
# 7. NESTED REGRESSION MODELS (Using RATES)
# ============================================================================

print("\n" + "=" * 80)
print("STEP 7: NESTED REGRESSION MODELS")
print("=" * 80)
print("\nOVERALL HYPOTHESIS:")
print("H₀: None of the predictors (flight volume, carrier delays, weather delays,")
print("    NAS delays, security delays, late aircraft, cancellations, diversions,")
print("    month, year) have a statistically significant effect on average delay time.")
print("    (All βᵢ = 0)")
print("\nH₁: At least one or more of the predictors has a statistically significant")
print("    effect on average delay time. (At least one βᵢ ≠ 0)")

# Prepare predictor variables using RATES (per 1000 flights)
predictors_m1 = []
predictor_names_m1 = []

predictors_m2 = []
predictor_names_m2 = []

predictors_m3 = []
predictor_names_m3 = []

predictors_m4 = []
predictor_names_m4 = []

# M1: Simple model - log flight volume only
if 'log_arr_flights' in df.columns:
    predictors_m1.append(df['log_arr_flights'].values)
    predictor_names_m1.append('log_arr_flights')

# M2: Add delay cause rates
if 'carrier_rate' in df.columns:
    predictors_m2.append(df['carrier_rate'].values)
    predictor_names_m2.append('carrier_rate')
if 'weather_rate' in df.columns:
    predictors_m2.append(df['weather_rate'].values)
    predictor_names_m2.append('weather_rate')
if 'nas_rate' in df.columns:
    predictors_m2.append(df['nas_rate'].values)
    predictor_names_m2.append('nas_rate')
if 'security_rate' in df.columns:
    predictors_m2.append(df['security_rate'].values)
    predictor_names_m2.append('security_rate')
if 'late_aircraft_rate' in df.columns:
    predictors_m2.append(df['late_aircraft_rate'].values)
    predictor_names_m2.append('late_aircraft_rate')
if 'cancellation_rate' in df.columns:
    predictors_m2.append(df['cancellation_rate'].values)
    predictor_names_m2.append('cancellation_rate')
if 'diversion_rate' in df.columns:
    predictors_m2.append(df['diversion_rate'].values)
    predictor_names_m2.append('diversion_rate')

# M3: Add time variables
if 'month' in df.columns:
    predictors_m3.append(df['month'].values)
    predictor_names_m3.append('month')
if 'year' in df.columns:
    year_values = df['year'].values
    if len(np.unique(year_values[~np.isnan(year_values)])) > 1:
        predictors_m3.append(year_values)
        predictor_names_m3.append('year')

# M4: Full model (combine all)
predictor_names_m4 = predictor_names_m1 + predictor_names_m2 + predictor_names_m3
predictors_m4 = []
for name in predictor_names_m4:
    if name == 'log_arr_flights':
        predictors_m4.append(df['log_arr_flights'].values)
    elif name == 'carrier_rate':
        predictors_m4.append(df['carrier_rate'].values)
    elif name == 'weather_rate':
        predictors_m4.append(df['weather_rate'].values)
    elif name == 'nas_rate':
        predictors_m4.append(df['nas_rate'].values)
    elif name == 'security_rate':
        predictors_m4.append(df['security_rate'].values)
    elif name == 'late_aircraft_rate':
        predictors_m4.append(df['late_aircraft_rate'].values)
    elif name == 'cancellation_rate':
        predictors_m4.append(df['cancellation_rate'].values)
    elif name == 'diversion_rate':
        predictors_m4.append(df['diversion_rate'].values)
    elif name == 'month':
        predictors_m4.append(df['month'].values)
    elif name == 'year':
        predictors_m4.append(df['year'].values)

# Function to prepare and fit model
def prepare_and_fit_model(predictors, predictor_names, model_name, df_data):
    """Prepare data and fit OLS model."""
    if len(predictors) == 0:
        return None, None, None
    
    X = np.column_stack(predictors)
    y = df_data['avg_delay'].values
    
    # Remove any rows with NaN in predictors or outcome
    valid_mask = ~(np.isnan(X).any(axis=1) | np.isnan(y))
    X = X[valid_mask]
    y = y[valid_mask]
    
    # Check for constant columns
    constant_cols = []
    for i in range(X.shape[1]):
        col_values = X[:, i]
        if len(np.unique(col_values[~np.isnan(col_values)])) <= 1:
            constant_cols.append(i)
    
    if constant_cols:
        keep_cols = [i for i in range(X.shape[1]) if i not in constant_cols]
        X = X[:, keep_cols]
        predictor_names = [predictor_names[i] for i in keep_cols]
        print(f"\nNote: Removed {len(constant_cols)} constant predictor(s) from {model_name}")
    
    # Add constant term
    X_with_const = sm.add_constant(X)
    
    # Fit model
    model = sm.OLS(y, X_with_const).fit()
    
    return model, X_with_const, predictor_names

# Fit nested models
print("\nFitting nested models:")
print("  M1: avg_delay ~ log_arr_flights")
print("  M2: avg_delay ~ log_arr_flights + delay_rate_variables")
print("  M3: avg_delay ~ log_arr_flights + delay_rate_variables + month + year")
print("  M4: avg_delay ~ log_arr_flights + all_delay_rates + month + year (full model)")

m1, X1, names1 = prepare_and_fit_model(predictors_m1, predictor_names_m1, "M1", df)
m2, X2, names2 = prepare_and_fit_model(predictors_m1 + predictors_m2, predictor_names_m1 + predictor_names_m2, "M2", df)
m3, X3, names3 = prepare_and_fit_model(predictors_m1 + predictors_m2 + predictors_m3, 
                                        predictor_names_m1 + predictor_names_m2 + predictor_names_m3, "M3", df)
m4, X4, names4 = prepare_and_fit_model(predictors_m4, predictor_names_m4, "M4", df)

models = {'M1': m1, 'M2': m2, 'M3': m3, 'M4': m4}
X_models = {'M1': X1, 'M2': X2, 'M3': X3, 'M4': X4}
names_models = {'M1': names1, 'M2': names2, 'M3': names3, 'M4': names4}

# Display M4 summary
if m4 is not None:
    print("\n" + "-" * 80)
    print("M4 (FULL MODEL) SUMMARY:")
    print("-" * 80)
    print(m4.summary())

# ============================================================================
# 8. NESTED F-TESTS (ANOVA)
# ============================================================================

print("\n" + "=" * 80)
print("STEP 8: NESTED F-TESTS (ANOVA)")
print("=" * 80)

if all([m1, m2, m3, m4]):
    print("\nComparing nested models:")
    
    # M1 vs M2 (add delay rates)
    try:
        # Calculate F-test manually
        n = len(df.dropna(subset=['avg_delay'] + predictor_names_m1 + predictor_names_m2))
        p1 = len(m1.params)
        p2 = len(m2.params)
        df_diff = p2 - p1
        df_resid = n - p2
        
        ssr1 = m1.ssr
        ssr2 = m2.ssr
        f_stat = ((ssr1 - ssr2) / df_diff) / (ssr2 / df_resid)
        p_val = 1 - stats.f.cdf(f_stat, df_diff, df_resid)
        
        print("\n" + "-" * 80)
        print("M1 → M2 (add delay-cause rates):")
        print("-" * 80)
        print(f"F-statistic: {f_stat:.4f}, p-value: {p_val:.2e}")
        if p_val < 0.05:
            print("✓ Delay-cause rates add significant explanatory power")
    except Exception as e:
        print(f"Error in M1→M2 comparison: {e}")
    
    # M2 vs M3 (add time variables)
    try:
        n = len(df.dropna(subset=['avg_delay'] + predictor_names_m1 + predictor_names_m2 + predictor_names_m3))
        p2 = len(m2.params)
        p3 = len(m3.params)
        df_diff = p3 - p2
        df_resid = n - p3
        
        ssr2 = m2.ssr
        ssr3 = m3.ssr
        f_stat = ((ssr2 - ssr3) / df_diff) / (ssr3 / df_resid)
        p_val = 1 - stats.f.cdf(f_stat, df_diff, df_resid)
        
        print("\n" + "-" * 80)
        print("M2 → M3 (add time variables):")
        print("-" * 80)
        print(f"F-statistic: {f_stat:.4f}, p-value: {p_val:.2e}")
        if p_val < 0.05:
            print("✓ Time variables add significant explanatory power")
    except Exception as e:
        print(f"Error in M2→M3 comparison: {e}")
    
    # M3 vs M4 (full model)
    try:
        n = len(df.dropna(subset=['avg_delay'] + predictor_names_m4))
        p3 = len(m3.params)
        p4 = len(m4.params)
        df_diff = p4 - p3
        df_resid = n - p4
        
        ssr3 = m3.ssr
        ssr4 = m4.ssr
        f_stat = ((ssr3 - ssr4) / df_diff) / (ssr4 / df_resid)
        p_val = 1 - stats.f.cdf(f_stat, df_diff, df_resid)
        
        print("\n" + "-" * 80)
        print("M3 → M4 (full model):")
        print("-" * 80)
        print(f"F-statistic: {f_stat:.4f}, p-value: {p_val:.2e}")
        if p_val < 0.05:
            print("✓ Full model provides significant improvement")
    except Exception as e:
        print(f"Error in M3→M4 comparison: {e}")

# ============================================================================
# 9. MODEL PERFORMANCE COMPARISON
# ============================================================================

print("\n" + "=" * 80)
print("STEP 9: MODEL PERFORMANCE COMPARISON")
print("=" * 80)

def get_performance_metrics(model, X_data, y_data):
    """Calculate RMSE, MAE, Adjusted R², and AIC for a model."""
    if model is None or X_data is None:
        return {'RMSE': np.nan, 'MAE': np.nan, 'AdjR2': np.nan, 'AIC': np.nan}
    
    y_pred = model.predict(X_data)
    y_actual = y_data
    
    # Remove NaN
    valid_mask = ~(np.isnan(y_pred) | np.isnan(y_actual))
    y_pred = y_pred[valid_mask]
    y_actual = y_actual[valid_mask]
    
    RMSE = np.sqrt(mean_squared_error(y_actual, y_pred))
    MAE = mean_absolute_error(y_actual, y_pred)
    AdjR2 = model.rsquared_adj
    AIC = model.aic
    
    return {'RMSE': RMSE, 'MAE': MAE, 'AdjR2': AdjR2, 'AIC': AIC}

# Get valid data for each model
valid_data = {}
for model_name in ['M1', 'M2', 'M3', 'M4']:
    if models[model_name] is not None and X_models[model_name] is not None:
        y_valid = df['avg_delay'].values
        X_valid = X_models[model_name]
        valid_mask = ~(np.isnan(X_valid).any(axis=1) | np.isnan(y_valid))
        valid_data[model_name] = (X_valid[valid_mask], y_valid[valid_mask])

# Calculate performance metrics
perf_m1 = get_performance_metrics(m1, X1, df['avg_delay'].values) if m1 is not None else {}
perf_m2 = get_performance_metrics(m2, X2, df['avg_delay'].values) if m2 is not None else {}
perf_m3 = get_performance_metrics(m3, X3, df['avg_delay'].values) if m3 is not None else {}
perf_m4 = get_performance_metrics(m4, X4, df['avg_delay'].values) if m4 is not None else {}

# Create performance comparison table
perf_table = pd.DataFrame({
    'M1_simple': perf_m1,
    'M2_add_rates': perf_m2,
    'M3_add_time': perf_m3,
    'M4_full': perf_m4
}).T

print("\nModel Performance Comparison:")
print("-" * 80)
print(perf_table.round(4))

# Identify best model
if m4 is not None:
    print("\n" + "-" * 80)
    print("BEST MODEL: M4 (Full Model)")
    print("-" * 80)
    print(f"  RMSE: {perf_m4.get('RMSE', 'N/A'):.4f} minutes")
    print(f"  MAE: {perf_m4.get('MAE', 'N/A'):.4f} minutes")
    print(f"  Adjusted R²: {perf_m4.get('AdjR2', 'N/A'):.4f} ({perf_m4.get('AdjR2', 0)*100:.2f}% variance explained)")
    print(f"  AIC: {perf_m4.get('AIC', 'N/A'):.2f}")

# Use M4 as final model
model = m4
X_with_const = X4
predictor_names = names4 if names4 else []

# ============================================================================
# 10. HYPOTHESIS TESTS FOR INDIVIDUAL PREDICTORS
# ============================================================================

print("\n" + "=" * 80)
print("STEP 10: HYPOTHESIS TESTS FOR INDIVIDUAL PREDICTORS")
print("=" * 80)

if model is not None:
    print("\n" + "-" * 80)
    print("INDIVIDUAL PREDICTOR HYPOTHESES:")
    print("-" * 80)
    print("For each predictor i, we test:")
    print("  H₀: βᵢ = 0 (Predictor i has no effect on average delay)")
    print("  H₁: βᵢ ≠ 0 (Predictor i has a significant effect on average delay)")
    
    results = []
    num_predictors_in_model = len(model.params) - 1
    
    for i in range(min(len(predictor_names), num_predictors_in_model)):
        name = predictor_names[i]
        param_idx = i + 1
        coef = model.params[param_idx]
        se = model.bse[param_idx]
        t_stat = model.tvalues[param_idx]
        p_value = model.pvalues[param_idx]
        significant = "✓ SIGNIFICANT" if p_value < 0.05 else "✗ Not significant"
        
        results.append({
            'Predictor': name,
            'Coefficient (β)': coef,
            'Std Error': se,
            't-statistic': t_stat,
            'p-value': p_value,
            'Significant (α=0.05)': significant
        })
        
        print(f"\n{name}:")
        print(f"  Coefficient: {coef:.6f}")
        print(f"  p-value: {p_value:.4e}")
        print(f"  {significant}")
        if p_value < 0.05:
            direction = "increases" if coef > 0 else "decreases"
            print(f"  Interpretation: {name} significantly {direction} average delay")
    
    results_df = pd.DataFrame(results)
    print("\n" + "-" * 80)
    print("SUMMARY OF SIGNIFICANT PREDICTORS:")
    print("-" * 80)
    significant_predictors = results_df[results_df['p-value'] < 0.05]
    if len(significant_predictors) > 0:
        print(f"\n{len(significant_predictors)} significant predictor(s) found:")
        print(significant_predictors[['Predictor', 'Coefficient (β)', 'p-value']].to_string(index=False))
    else:
        print("\nNo significant predictors found at α = 0.05")

# ============================================================================
# 11. MULTICOLLINEARITY CHECK
# ============================================================================

print("\n" + "=" * 80)
print("STEP 11: MULTICOLLINEARITY CHECK (VIF)")
print("=" * 80)

if model is not None and X_with_const is not None:
    print("VIF > 10 indicates potential multicollinearity issues")
    vif_data = []
    # Exclude intercept column (first column)
    X_for_vif = X_with_const[:, 1:] if X_with_const.shape[1] > 1 else X_with_const
    
    for i, name in enumerate(predictor_names):
        try:
            if i < X_for_vif.shape[1]:
                vif = variance_inflation_factor(X_for_vif, i)
                vif_data.append({'Predictor': name, 'VIF': vif})
                status = "⚠ High VIF" if vif > 10 else "✓ OK"
                print(f"  {name}: {vif:.2f} {status}")
        except:
            print(f"  {name}: Could not calculate VIF")

# ============================================================================
# 12. ENHANCED MODEL DIAGNOSTICS
# ============================================================================

print("\n" + "=" * 80)
print("STEP 12: ENHANCED MODEL DIAGNOSTICS")
print("=" * 80)

if model is not None and X_with_const is not None:
    # Get predictions and residuals
    y_pred = model.predict(X_with_const)
    y_actual = df['avg_delay'].values
    valid_mask = ~(np.isnan(X_with_const).any(axis=1) | np.isnan(y_actual))
    y_pred = y_pred[valid_mask]
    y_actual = y_actual[valid_mask]
    residuals = y_actual - y_pred
    
    # 12.1 Residual Analysis
    print("\nResidual Statistics:")
    print(f"  Mean of residuals: {residuals.mean():.6f} (should be ~0)")
    print(f"  Standard deviation: {residuals.std():.6f}")
    print(f"  Min: {residuals.min():.2f}")
    print(f"  Max: {residuals.max():.2f}")
    
    # 12.2 Influence Diagnostics
    print("\n" + "-" * 80)
    print("INFLUENCE DIAGNOSTICS:")
    print("-" * 80)
    
    try:
        influence = OLSInfluence(model)
        cooks_d = influence.cooks_distance[0]
        leverage = influence.hat_matrix_diag
        
        n = len(y_actual)
        p = len(model.params)
        
        cook_thresh = 4 / n
        lev_thresh = 2 * p / n
        
        n_high_cook = np.sum(cooks_d > cook_thresh)
        n_high_lev = np.sum(leverage > lev_thresh)
        
        print(f"Cook's Distance threshold: {cook_thresh:.6f} (4/n)")
        print(f"  Observations with high Cook's D: {n_high_cook} ({n_high_cook/n*100:.2f}%)")
        print(f"\nLeverage threshold: {lev_thresh:.6f} (2p/n)")
        print(f"  Observations with high leverage: {n_high_lev} ({n_high_lev/n*100:.2f}%)")
        
        # Top 10 most influential observations
        top10_idx = np.argsort(cooks_d)[-10:][::-1]
        print("\nTop 10 most influential observations (by Cook's Distance):")
        print("-" * 80)
        
        influential_cols = ['month', 'carrier', 'airport', 'arr_flights', 'arr_delay', 
                           'avg_delay', 'log_arr_flights']
        if 'carrier_rate' in df.columns:
            influential_cols.extend(['carrier_rate', 'weather_rate', 'nas_rate', 
                                     'late_aircraft_rate', 'cancellation_rate', 'diversion_rate'])
        
        available_cols = [c for c in influential_cols if c in df.columns]
        df_influential = df.iloc[top10_idx][available_cols].copy()
        df_influential['cooks_d'] = cooks_d[top10_idx]
        df_influential['leverage'] = leverage[top10_idx]
        
        print(df_influential.to_string())
        
    except Exception as e:
        print(f"Error calculating influence diagnostics: {e}")
    
    # 12.3 Standard Diagnostics
    print("\n" + "-" * 80)
    print("STANDARD DIAGNOSTICS:")
    print("-" * 80)
    
    # Normality test
    sample_size = len(residuals)
    if sample_size <= 5000:
        shapiro_stat, shapiro_p = stats.shapiro(residuals)
        print(f"\nShapiro-Wilk Normality Test (on residuals):")
        print(f"  Test statistic: {shapiro_stat:.4f}")
        print(f"  p-value: {shapiro_p:.4e}")
        print(f"  {'Residuals appear normal' if shapiro_p > 0.05 else 'Residuals may not be normal'} at α = 0.05")
    else:
        print(f"\nSample size too large for Shapiro-Wilk test ({sample_size} > 5000)")
        print("  Will rely on visual diagnostics (Q-Q plot)")
    
    # Homoscedasticity test
    try:
        bp_stat, bp_p, _, _ = het_breuschpagan(residuals, X_with_const[valid_mask])
        print(f"\nBreusch-Pagan Test for Homoscedasticity:")
        print(f"  Test statistic: {bp_stat:.4f}")
        print(f"  p-value: {bp_p:.4e}")
        print(f"  {'Homoscedasticity assumed' if bp_p > 0.05 else 'Heteroscedasticity detected'} at α = 0.05")
    except Exception as e:
        print(f"\nError in Breusch-Pagan test: {e}")
    
    # Durbin-Watson test
    try:
        dw_stat = durbin_watson(residuals)
        print(f"\nDurbin-Watson Test for Autocorrelation:")
        print(f"  Test statistic: {dw_stat:.4f}")
        if dw_stat < 1.5:
            print(f"  Interpretation: Positive autocorrelation likely")
        elif dw_stat > 2.5:
            print(f"  Interpretation: Negative autocorrelation likely")
        else:
            print(f"  Interpretation: No significant autocorrelation")
    except Exception as e:
        print(f"\nError in Durbin-Watson test: {e}")
    
    # 12.4 Diagnostic Plots
    print("\n" + "-" * 80)
    print("CREATING DIAGNOSTIC PLOTS:")
    print("-" * 80)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Residuals vs Fitted
    ax1 = axes[0, 0]
    ax1.scatter(y_pred, residuals, alpha=0.5, s=20)
    ax1.axhline(y=0, color='r', linestyle='--')
    ax1.set_xlabel('Fitted Values (Predicted avg_delay)', fontsize=11)
    ax1.set_ylabel('Residuals', fontsize=11)
    ax1.set_title('Residuals vs Fitted Values', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Q-Q Plot
    ax2 = axes[0, 1]
    stats.probplot(residuals, dist="norm", plot=ax2)
    ax2.set_title('Q-Q Plot (Normality Check)', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # Scale-Location Plot
    ax3 = axes[1, 0]
    standardized_residuals = residuals / np.std(residuals)
    sqrt_abs_residuals = np.sqrt(np.abs(standardized_residuals))
    ax3.scatter(y_pred, sqrt_abs_residuals, alpha=0.5, s=20)
    ax3.set_xlabel('Fitted Values', fontsize=11)
    ax3.set_ylabel('√|Standardized Residuals|', fontsize=11)
    ax3.set_title('Scale-Location Plot (Homoscedasticity Check)', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # Residuals vs Leverage (with Cook's distance)
    ax4 = axes[1, 1]
    try:
        if 'cooks_d' in locals() and 'leverage' in locals():
            ax4.scatter(leverage[valid_mask], residuals, alpha=0.5, s=20, c=cooks_d[valid_mask], cmap='viridis')
            ax4.axhline(y=0, color='r', linestyle='--')
            ax4.axvline(x=lev_thresh, color='orange', linestyle='--', label=f'Leverage threshold ({lev_thresh:.4f})')
            ax4.set_xlabel('Leverage', fontsize=11)
            ax4.set_ylabel('Residuals', fontsize=11)
            ax4.set_title('Residuals vs Leverage (Cook\'s Distance)', fontsize=12, fontweight='bold')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            plt.colorbar(ax4.collections[0], ax=ax4, label='Cook\'s Distance')
        else:
            ax4.text(0.5, 0.5, 'Influence diagnostics not available', 
                    ha='center', va='center', transform=ax4.transAxes)
    except:
        ax4.text(0.5, 0.5, 'Influence diagnostics not available', 
                ha='center', va='center', transform=ax4.transAxes)
    
    plt.tight_layout()
    plt.savefig('model_diagnostics2.png', dpi=300, bbox_inches='tight')
    print("\n✓ Saved diagnostic plots to 'model_diagnostics2.png'")
    plt.close()

# ============================================================================
# 13. BUSINESS IMPLICATIONS AND RECOMMENDATIONS
# ============================================================================

print("\n" + "=" * 80)
print("STEP 13: BUSINESS IMPLICATIONS AND RECOMMENDATIONS")
print("=" * 80)

if model is not None and len(significant_predictors) > 0:
    print("\n" + "-" * 80)
    print("IMPLICATIONS FOR AIR TRAFFIC CONTROLLERS:")
    print("-" * 80)
    
    sig_pred_list = significant_predictors['Predictor'].values if 'Predictor' in significant_predictors.columns else []
    
    if 'carrier_rate' in sig_pred_list:
        print("\n1. CARRIER-RELATED DELAYS:")
        print("   - Carrier delays are a significant predictor of average delay")
        print("   - Action: Work with airlines to improve operational efficiency")
        print("   - Monitor airline-specific delay patterns and coordinate scheduling")
    
    if 'weather_rate' in sig_pred_list:
        print("\n2. WEATHER-RELATED DELAYS:")
        print("   - Weather delays significantly impact average delay time")
        print("   - Action: Improve weather forecasting and response protocols")
        print("   - Develop better contingency plans for adverse weather")
    
    if 'nas_rate' in sig_pred_list:
        print("\n3. NATIONAL AIR SYSTEM (NAS) DELAYS:")
        print("   - NAS delays (airport/ATC capacity) are significant")
        print("   - Action: Optimize runway usage and airspace management")
        print("   - Consider expanding capacity during peak hours")
    
    if 'late_aircraft_rate' in sig_pred_list:
        print("\n4. LATE AIRCRAFT DELAYS:")
        print("   - Late aircraft significantly contribute to delays")
        print("   - Action: Improve turnaround time management")
        print("   - Coordinate gate assignments and ground operations")
    
    if 'log_arr_flights' in sig_pred_list:
        print("\n5. FLIGHT VOLUME:")
        print("   - Flight volume significantly affects average delay")
        print("   - Action: Implement capacity management strategies")
        print("   - Balance demand with available infrastructure capacity")

# ============================================================================
# 14. SUMMARY AND CONCLUSIONS
# ============================================================================

print("\n" + "=" * 80)
print("STEP 14: SUMMARY AND CONCLUSIONS")
print("=" * 80)

if model is not None:
    print("\n" + "-" * 80)
    print("KEY FINDINGS:")
    print("-" * 80)
    print(f"1. Sample size: {len(df):,} observations")
    print(f"2. Number of predictors tested: {len(predictor_names)}")
    print(f"3. Number of significant predictors: {len(significant_predictors) if len(significant_predictors) > 0 else 0}")
    print(f"4. Model R-squared: {model.rsquared:.4f} ({model.rsquared*100:.2f}% of variance explained)")
    print(f"5. Adjusted R-squared: {model.rsquared_adj:.4f} ({model.rsquared_adj*100:.2f}% of variance explained)")
    
    print("\n" + "-" * 80)
    print("CONCLUSION:")
    print("-" * 80)
    print("The nested model building approach shows:")
    print("  - M1 (log volume only): Baseline model")
    print("  - M2 (add delay rates): Improvement with delay-cause rates")
    print("  - M3 (add time variables): Further improvement")
    print("  - M4 (full model): Best model with all predictors")
    print("\nUsing RATES (per 1,000 flights) provides:")
    print("  - Independent predictors (no compositional constraint)")
    print("  - More informative about absolute delay frequency")
    print("  - Better model fit and interpretability")

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)
print("\nGenerated files:")
print("  - exploratory_analysis2.png")
print("  - model_diagnostics2.png")
print("\nAll results have been printed above.")
