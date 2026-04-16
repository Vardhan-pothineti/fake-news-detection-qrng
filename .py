# generate_qrng_seeds.py
import requests

N_SEEDS = 10   # same number as PRNG trials
OUT_FILE = "qrng_seeds.txt"

print("Fetching true quantum random numbers (QRNG)...")

url = "https://qrng.anu.edu.au/API/jsonI.php"
params = {
    "length": N_SEEDS,
    "type": "uint32"
}

response = requests.get(url, params=params)
data = response.json()

if not data.get("success"):
    raise RuntimeError("QRNG API failed")

seeds = data["data"]

with open(OUT_FILE, "w") as f:
    for s in seeds:
        f.write(str(s) + "\n")

print("QRNG seeds saved to qrng_seeds.txt")
print("Seeds:", seeds)
