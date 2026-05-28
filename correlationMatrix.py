import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# 1. Load the dataset
# -------------------------------
# Make sure this path matches where your file is stored
try:
    df = pd.read_excel("Airline_Delay_Cause.xlsx")
except PermissionError:
    print("ERROR: Permission denied. The file 'Airline_Delay_Cause.xlsx' is likely open in another program.")
    print("Please close the file in Excel or any other program and try again.")
    raise
except FileNotFoundError:
    print("ERROR: File 'Airline_Delay_Cause.xlsx' not found.")
    print("Please make sure the file exists in the current directory.")
    raise

# -------------------------------
# 2. Compute correlation matrix
# -------------------------------
# numeric_only=True avoids non-numeric columns (like airport names, etc.)
corr = df.corr(numeric_only=True)

# Optional: if you want to focus on a subset of columns, you can do:
# cols_of_interest = [
#     "arr_flights", "arr_del15", "carrier_ct", "weather_ct",
#     "nas_ct", "late_aircraft_ct", "arr_cancelled", "arr_delay",
#     "carrier_delay", "weather_delay", "nas_delay", "late_aircraft_delay"
# ]
# corr = df[cols_of_interest].corr()

# -------------------------------
# 3. Plot the heatmap
# -------------------------------
plt.figure(figsize=(12, 10))

sns.heatmap(
    corr,
    annot=True,          # show correlation values in the cells
    fmt=".2f",           # format for numbers
    cmap="coolwarm",     # color map (red/blue style)
    center=0,            # center color at 0 correlation
    square=True,         # make cells square
    cbar_kws={"shrink": 0.8}  # shrink colorbar a bit
)

plt.title("Correlation Heatmap – Airline Delay Predictors", fontsize=14, pad=12)
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()

plt.show()

# Optional: save to file
# plt.savefig("airline_delay_correlation_heatmap.png", dpi=300, bbox_inches="tight")
