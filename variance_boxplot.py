import pandas as pd
import matplotlib.pyplot as plt

# Load results
prng = pd.read_csv("prng_trials_results.csv")
qrng = pd.read_csv("qrng_trials_results.csv")

plt.figure()
plt.boxplot(
    [prng["f1"], qrng["f1"]],
    tick_labels=["PRNG", "QRNG"]
)

plt.ylabel("F1 Score")
plt.title("PRNG vs QRNG Performance Variability")
plt.grid(True)

plt.show()
