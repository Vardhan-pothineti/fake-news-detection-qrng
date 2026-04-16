import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load data
prng = pd.read_csv("prng_trials_results.csv")
qrng = pd.read_csv("qrng_trials_results.csv")

means = [prng["f1"].mean(), qrng["f1"].mean()]
stds = [prng["f1"].std(), qrng["f1"].std()]

labels = ["PRNG", "QRNG"]
x = np.arange(len(labels))

plt.figure()
plt.errorbar(x, means, yerr=stds, fmt='o', capsize=5)
plt.xticks(x, labels)
plt.ylabel("F1 Score")
plt.title("Mean ± Std Deviation of F1 Scores")
plt.grid(True)

plt.show()
