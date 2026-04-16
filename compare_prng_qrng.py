# compare_prng_qrng.py
import pandas as pd
import matplotlib.pyplot as plt

# Load results
prng = pd.read_csv("prng_trials_results.csv")
qrng = pd.read_csv("qrng_trials_results.csv")

print("PRNG Mean Scores:")
print(prng[['acc', 'f1']].mean())

print("\nQRNG Mean Scores:")
print(qrng[['acc', 'f1']].mean())

print("\nPRNG Std Dev:")
print(prng[['acc', 'f1']].std())

print("\nQRNG Std Dev:")
print(qrng[['acc', 'f1']].std())

# Boxplot comparison
plt.figure()
plt.boxplot([prng['f1'], qrng['f1']], labels=['PRNG', 'QRNG'])
plt.title("F1-score Comparison: PRNG vs QRNG")
plt.ylabel("F1 Score")
plt.show()

plt.figure()
plt.boxplot([prng['acc'], qrng['acc']], labels=['PRNG', 'QRNG'])
plt.title("Accuracy Comparison: PRNG vs QRNG")
plt.ylabel("Accuracy")
plt.show()
