import pandas as pd
from scipy.stats import ttest_ind

# Load PRNG and QRNG results
prng = pd.read_csv("prng_trials_results.csv")
qrng = pd.read_csv("qrng_trials_results.csv")

# Use F1-score for comparison
prng_f1 = prng["f1"]
qrng_f1 = qrng["f1"]

# Welch's t-test
t_stat, p_value = ttest_ind(prng_f1, qrng_f1, equal_var=False)

print("Welch's t-test Results")
print("----------------------")
print(f"T-statistic: {t_stat:.4f}")
print(f"P-value    : {p_value:.6f}")

if p_value < 0.05:
    print("Result: Statistically significant difference (p < 0.05)")
else:
    print("Result: No statistically significant difference (p >= 0.05)")
