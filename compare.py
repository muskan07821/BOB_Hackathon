import pandas as pd

df = pd.read_csv("dummy_transactions_CAI.csv")

# Counts
print("UEBA flagged:", df["UEBA_flagged"].sum())
print("CAI flagged:", df["CAI_flagged"].sum())

# Accuracy comparison
ueba_accuracy = (df["UEBA_flagged"] == df["is_fraud_demo"]).mean()
cai_accuracy = (df["CAI_flagged"] == df["is_fraud_demo"]).mean()
print("UEBA Accuracy:", ueba_accuracy)
print("CAI Accuracy:", cai_accuracy)
