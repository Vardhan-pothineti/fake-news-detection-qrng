import pandas as pd
import matplotlib.pyplot as plt

plt.style.use('default')
plt.rcParams.update({'font.size': 10})

df = pd.read_csv("Sarcasm_Headlines_CLEAN.csv")
counts = df["label"].value_counts()

plt.figure(figsize=(5,3), facecolor='white')
counts.plot(kind="bar", color=["blue","orange"])

plt.title("Sarcasm Dataset Distribution")
plt.xlabel("Class")
plt.ylabel("Number of Samples")
plt.xticks([0,1], ["Non-Sarcastic","Sarcastic"], rotation=0)

plt.gca().spines['top'].set_visible(False)
plt.gca().spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig("Fig_3_Sarcasm_Distribution.png", dpi=300)
plt.show()