# generate_qrng_seeds.py
# Simulated Quantum Random Number Generator (QRNG)

import numpy as np

N_SEEDS = 10
OUT_FILE = "qrng_seeds.txt"

print("Generating simulated QRNG seeds using quantum probability distribution...")

# Simulate quantum randomness using uniform distribution
# (In real QRNG this comes from quantum measurement)
seeds = np.random.default_rng().integers(
    low=1,
    high=2**31 - 1,
    size=N_SEEDS,
    dtype=np.int64
)

with open(OUT_FILE, "w") as f:
    for s in seeds:
        f.write(str(int(s)) + "\n")

print(f"Saved {N_SEEDS} simulated QRNG seeds to {OUT_FILE}")
print("QRNG Seeds:")
for s in seeds:
    print(int(s))
